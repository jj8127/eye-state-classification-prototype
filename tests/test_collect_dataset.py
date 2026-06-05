from eye_mouse_control.collect_dataset import sample_from_feature, should_capture_feature
from eye_mouse_control.collection_targets import assignment_target_for_label
from eye_mouse_control.eyetrax_backend import EyeTraxFeature


def test_sample_from_feature_preserves_label_blink_and_vector():
    feature = EyeTraxFeature(
        vector=(0.1, 0.2, 0.3),
        blink=True,
        timestamp_ms=1234,
    )

    target = assignment_target_for_label("blink")
    sample = sample_from_feature("blink", feature, target=target, screen_size=(1920, 1080))

    assert sample.label == "blink"
    assert sample.features == (0.1, 0.2, 0.3)
    assert sample.blink is True
    assert sample.timestamp_ms == 1234
    assert sample.target_id == "blink@0.50,0.50"
    assert sample.target_x == 960
    assert sample.target_y == 540
    assert sample.target_x_ratio == 0.5
    assert sample.target_y_ratio == 0.5


def test_should_capture_feature_supports_blink_filters():
    blink_feature = EyeTraxFeature(vector=(1.0,), blink=True, timestamp_ms=1)
    open_feature = EyeTraxFeature(vector=(1.0,), blink=False, timestamp_ms=2)

    assert should_capture_feature(open_feature)
    assert not should_capture_feature(blink_feature, reject_blink=True)
    assert should_capture_feature(blink_feature, require_blink=True, reject_blink=False)
    assert not should_capture_feature(open_feature, require_blink=True)
