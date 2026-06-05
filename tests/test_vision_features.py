import pytest

from eye_mouse_control.vision import (
    EyeFeatures,
    eye_aspect_ratio,
    eye_space_iris,
    features_from_landmarks,
    iris_center,
)


def test_eye_aspect_ratio_uses_vertical_distance_over_eye_width():
    landmarks = {
        362: (0.0, 0.0),
        263: (2.0, 0.0),
        385: (0.5, -0.5),
        380: (0.5, 0.5),
        387: (1.5, -0.5),
        373: (1.5, 0.5),
    }

    assert eye_aspect_ratio(landmarks, left_eye=True) == pytest.approx(0.5)


def test_iris_center_averages_iris_landmarks():
    landmarks = {
        473: (0.4, 0.4),
        474: (0.6, 0.4),
        475: (0.6, 0.6),
        476: (0.4, 0.6),
        477: (0.5, 0.5),
    }

    assert iris_center(landmarks, left_eye=True) == pytest.approx((0.5, 0.5))


def test_eye_space_iris_uses_eye_center_and_width():
    landmarks = {
        362: (0.0, 0.0),
        263: (2.0, 0.0),
        473: (1.5, 0.25),
        474: (1.5, 0.25),
        475: (1.5, 0.25),
        476: (1.5, 0.25),
        477: (1.5, 0.25),
    }

    assert eye_space_iris(landmarks, left_eye=True) == pytest.approx((0.25, 0.125))


def test_features_from_landmarks_uses_eye_relative_iris_instead_of_absolute_position():
    landmarks = {
        362: (10.0, 0.0),
        263: (12.0, 0.0),
        385: (10.5, -0.5),
        380: (10.5, 0.5),
        387: (11.5, -0.5),
        373: (11.5, 0.5),
        473: (11.5, 0.25),
        474: (11.5, 0.25),
        475: (11.5, 0.25),
        476: (11.5, 0.25),
        477: (11.5, 0.25),
        33: (20.0, 0.0),
        133: (22.0, 0.0),
        160: (20.5, -0.5),
        144: (20.5, 0.5),
        158: (21.5, -0.5),
        153: (21.5, 0.5),
        468: (21.5, 0.25),
        469: (21.5, 0.25),
        470: (21.5, 0.25),
        471: (21.5, 0.25),
        472: (21.5, 0.25),
    }

    features = features_from_landmarks(landmarks, timestamp_ms=123)

    assert features.iris == pytest.approx((0.25, 0.125))


def test_eye_features_reports_tracking_only_when_confident():
    features = EyeFeatures(
        iris=(0.5, 0.4),
        ear=0.28,
        tracking_confidence=0.7,
        timestamp_ms=1000,
    )

    assert features.is_tracking(min_confidence=0.6) is True
    assert features.is_tracking(min_confidence=0.8) is False
