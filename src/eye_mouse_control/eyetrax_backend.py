from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import Any, Iterable

import numpy as np

from eye_mouse_control.vision import default_model_path, ensure_face_landmarker_model


Point = tuple[float, float]
FeatureVector = tuple[float, ...]


@dataclass(frozen=True)
class EyeTraxFeature:
    vector: FeatureVector
    blink: bool
    timestamp_ms: int
    tracking_confidence: float = 1.0

    def is_tracking(self, min_confidence: float = 0.5) -> bool:
        return self.tracking_confidence >= min_confidence


class EyeTraxGazeEngine:
    def __init__(
        self,
        estimator: Any | None = None,
        *,
        min_samples: int = 1,
        model_name: str = "ridge",
    ) -> None:
        self.estimator = estimator or self._create_estimator(model_name=model_name)
        self.min_samples = min_samples
        self._features: list[FeatureVector] = []
        self._targets: list[Point] = []
        self._trained = False

    @property
    def is_trained(self) -> bool:
        return self._trained

    @property
    def sample_count(self) -> int:
        return len(self._features)

    def extract(self, frame: object, timestamp_ms: int | None = None) -> EyeTraxFeature | None:
        features, blink = self.estimator.extract_features(frame)
        if features is None:
            return None

        vector = _as_feature_vector(features)
        timestamp = timestamp_ms if timestamp_ms is not None else int(monotonic() * 1000)
        return EyeTraxFeature(vector=vector, blink=bool(blink), timestamp_ms=timestamp)

    def add_calibration_sample(self, features: Iterable[float], target: Point) -> None:
        self._features.append(_as_feature_vector(features))
        self._targets.append((float(target[0]), float(target[1])))
        self._trained = False

    def clear_calibration(self) -> None:
        self._features = []
        self._targets = []
        self._trained = False

    def train(self) -> None:
        if len(self._features) < self.min_samples:
            raise ValueError(f"At least {self.min_samples} calibration samples are required.")

        self.estimator.train(
            np.asarray(self._features, dtype=float),
            np.asarray(self._targets, dtype=float),
        )
        self._trained = True

    def predict(self, features: Iterable[float]) -> Point:
        if not self._trained:
            raise RuntimeError("EyeTraxGazeEngine must be trained before prediction.")

        prediction = self.estimator.predict(np.asarray([_as_feature_vector(features)], dtype=float))
        point = np.asarray(prediction, dtype=float).reshape(-1)
        if point.size < 2:
            raise RuntimeError("EyeTrax estimator returned an invalid gaze prediction.")
        return (float(point[0]), float(point[1]))

    def close(self) -> None:
        close = getattr(self.estimator, "close", None)
        if close is not None:
            close()

    @staticmethod
    def _create_estimator(*, model_name: str):
        from eyetrax import GazeEstimator

        model_path = ensure_face_landmarker_model(default_model_path())
        return GazeEstimator(model_name=model_name, face_landmarker_model=str(model_path))


def _as_feature_vector(features: Iterable[float]) -> FeatureVector:
    return tuple(float(value) for value in np.asarray(features, dtype=float).reshape(-1))
