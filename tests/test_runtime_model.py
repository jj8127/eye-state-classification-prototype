from eye_mouse_control.vision import (
    create_face_landmarker_options,
    default_model_path,
    ensure_face_landmarker_model,
)


def test_default_face_landmarker_model_path_stays_inside_project():
    path = default_model_path()

    assert str(path).endswith(r"eye-mouse-control\models\face_landmarker.task")


def test_existing_model_is_not_downloaded(tmp_path):
    model_path = tmp_path / "face_landmarker.task"
    model_path.write_bytes(b"existing")

    result = ensure_face_landmarker_model(model_path, downloader=lambda _url: b"new")

    assert result == model_path
    assert model_path.read_bytes() == b"existing"


def test_face_landmarker_options_use_current_mediapipe_keywords(tmp_path):
    model_path = tmp_path / "face_landmarker.task"
    model_path.write_bytes(b"model")

    options = create_face_landmarker_options(
        model_path=model_path,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.75,
    )

    assert options.min_face_detection_confidence == 0.65
    assert options.min_face_presence_confidence == 0.65
    assert options.min_tracking_confidence == 0.75
