import numpy as np
import pytest

from eye_mouse_control.eyetrax_backend import EyeTraxFeature, EyeTraxGazeEngine


class FakeEstimator:
    def __init__(self):
        self.next_extract = (np.array([1.0, 2.0, 3.0]), False)
        self.trained_x = None
        self.trained_y = None
        self.next_prediction = np.array([[320.0, 240.0]])
        self.closed = False

    def extract_features(self, frame):
        return self.next_extract

    def train(self, x, y):
        self.trained_x = x
        self.trained_y = y

    def predict(self, x):
        return self.next_prediction

    def close(self):
        self.closed = True


def test_extract_returns_feature_vector_and_blink_flag():
    estimator = FakeEstimator()
    engine = EyeTraxGazeEngine(estimator=estimator)

    result = engine.extract(frame=object(), timestamp_ms=123)

    assert result == EyeTraxFeature(vector=(1.0, 2.0, 3.0), blink=False, timestamp_ms=123)


def test_extract_returns_none_when_estimator_has_no_face_features():
    estimator = FakeEstimator()
    estimator.next_extract = (None, False)
    engine = EyeTraxGazeEngine(estimator=estimator)

    assert engine.extract(frame=object(), timestamp_ms=123) is None


def test_training_uses_all_collected_feature_frames():
    estimator = FakeEstimator()
    engine = EyeTraxGazeEngine(estimator=estimator)

    engine.add_calibration_sample((1.0, 2.0), (100, 200))
    engine.add_calibration_sample((3.0, 4.0), (100, 200))
    engine.train()

    assert engine.is_trained is True
    assert estimator.trained_x.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert estimator.trained_y.tolist() == [[100.0, 200.0], [100.0, 200.0]]


def test_training_rejects_too_few_samples():
    engine = EyeTraxGazeEngine(estimator=FakeEstimator(), min_samples=2)
    engine.add_calibration_sample((1.0, 2.0), (100, 200))

    with pytest.raises(ValueError, match="At least 2"):
        engine.train()


def test_predict_requires_training_and_returns_point():
    estimator = FakeEstimator()
    engine = EyeTraxGazeEngine(estimator=estimator)
    engine.add_calibration_sample((1.0, 2.0), (100, 200))
    engine.train()

    assert engine.predict((9.0, 8.0)) == pytest.approx((320.0, 240.0))


def test_close_delegates_to_estimator():
    estimator = FakeEstimator()
    engine = EyeTraxGazeEngine(estimator=estimator)

    engine.close()

    assert estimator.closed is True
