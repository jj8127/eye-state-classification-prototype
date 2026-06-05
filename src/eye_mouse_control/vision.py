from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from pathlib import Path
from time import monotonic
from typing import Mapping
from urllib.request import urlopen


Point = tuple[float, float]
LandmarkMap = Mapping[int, Point]
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

LEFT_EYE_INDICES = {
    "outer": 362,
    "inner": 263,
    "upper_1": 385,
    "lower_1": 380,
    "upper_2": 387,
    "lower_2": 373,
}
RIGHT_EYE_INDICES = {
    "outer": 33,
    "inner": 133,
    "upper_1": 160,
    "lower_1": 144,
    "upper_2": 158,
    "lower_2": 153,
}
LEFT_IRIS_INDICES = (473, 474, 475, 476, 477)
RIGHT_IRIS_INDICES = (468, 469, 470, 471, 472)


@dataclass(frozen=True)
class EyeFeatures:
    iris: Point
    ear: float
    tracking_confidence: float
    timestamp_ms: int

    def is_tracking(self, min_confidence: float = 0.5) -> bool:
        return self.tracking_confidence >= min_confidence


def eye_aspect_ratio(landmarks: LandmarkMap, left_eye: bool) -> float:
    indices = LEFT_EYE_INDICES if left_eye else RIGHT_EYE_INDICES
    width = _distance(landmarks[indices["outer"]], landmarks[indices["inner"]])
    if width == 0:
        return 0.0
    vertical_1 = _distance(landmarks[indices["upper_1"]], landmarks[indices["lower_1"]])
    vertical_2 = _distance(landmarks[indices["upper_2"]], landmarks[indices["lower_2"]])
    return (vertical_1 + vertical_2) / (2.0 * width)


def iris_center(landmarks: LandmarkMap, left_eye: bool) -> Point:
    indices = LEFT_IRIS_INDICES if left_eye else RIGHT_IRIS_INDICES
    points = [landmarks[index] for index in indices]
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def eye_space_iris(landmarks: LandmarkMap, left_eye: bool) -> Point:
    indices = LEFT_EYE_INDICES if left_eye else RIGHT_EYE_INDICES
    outer = landmarks[indices["outer"]]
    inner = landmarks[indices["inner"]]
    center = iris_center(landmarks, left_eye=left_eye)
    eye_width = _distance(outer, inner)
    if eye_width == 0:
        return (0.0, 0.0)

    eye_center = ((outer[0] + inner[0]) / 2.0, (outer[1] + inner[1]) / 2.0)
    return (
        (center[0] - eye_center[0]) / eye_width,
        (center[1] - eye_center[1]) / eye_width,
    )


def features_from_landmarks(landmarks: LandmarkMap, timestamp_ms: int) -> EyeFeatures:
    left_iris = eye_space_iris(landmarks, left_eye=True)
    right_iris = eye_space_iris(landmarks, left_eye=False)
    left_ear = eye_aspect_ratio(landmarks, left_eye=True)
    right_ear = eye_aspect_ratio(landmarks, left_eye=False)
    return EyeFeatures(
        iris=((left_iris[0] + right_iris[0]) / 2.0, (left_iris[1] + right_iris[1]) / 2.0),
        ear=(left_ear + right_ear) / 2.0,
        tracking_confidence=1.0,
        timestamp_ms=timestamp_ms,
    )


def _distance(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def default_model_path() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"


def ensure_face_landmarker_model(
    model_path: str | Path | None = None,
    downloader=None,
) -> Path:
    path = Path(model_path) if model_path is not None else default_model_path()
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    fetch = downloader or _download_model_bytes
    data = fetch(FACE_LANDMARKER_MODEL_URL)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(path)
    return path


def _download_model_bytes(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def create_face_landmarker_options(
    model_path: str | Path,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
):
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    return vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=min_detection_confidence,
        min_face_presence_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )


class FaceMeshTracker:
    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: str | Path | None = None,
    ) -> None:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        self._cv2 = cv2
        self._mp = mp
        self._capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self._capture.isOpened():
            self._capture.release()
            self._capture = cv2.VideoCapture(camera_index)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self._capture.isOpened():
            raise RuntimeError(f"Cannot open webcam at index {camera_index}.")

        resolved_model_path = ensure_face_landmarker_model(model_path)
        options = create_face_landmarker_options(
            model_path=resolved_model_path,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def read(self) -> tuple[object, EyeFeatures | None]:
        ok, frame = self._capture.read()
        if not ok:
            raise RuntimeError("Cannot read frame from webcam.")

        image = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        timestamp_ms = int(monotonic() * 1000)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=image)
        results = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not results.face_landmarks:
            return frame, None

        raw_landmarks = results.face_landmarks[0]
        landmarks = {index: (landmark.x, landmark.y) for index, landmark in enumerate(raw_landmarks)}
        try:
            return frame, features_from_landmarks(landmarks, timestamp_ms=timestamp_ms)
        except KeyError:
            return frame, None

    def release(self) -> None:
        self._landmarker.close()
        self._capture.release()


class WebcamReader:
    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self._capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self._capture.isOpened():
            self._capture.release()
            self._capture = cv2.VideoCapture(camera_index)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self._capture.isOpened():
            raise RuntimeError(f"Cannot open webcam at index {camera_index}.")

    def read(self) -> object:
        ok, frame = self._capture.read()
        if not ok:
            raise RuntimeError("Cannot read frame from webcam.")
        return frame

    def release(self) -> None:
        self._capture.release()
