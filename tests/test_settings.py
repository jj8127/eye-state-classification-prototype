from eye_mouse_control.settings import AppSettings, load_settings, save_settings


def test_missing_settings_file_returns_defaults(tmp_path):
    settings = load_settings(tmp_path / "missing.json")

    assert settings == AppSettings()


def test_default_calibration_collects_more_frames_per_point_for_accuracy():
    settings = AppSettings()

    assert settings.calibration_frames_per_point == 45


def test_default_calibration_uses_25_point_auto_capture():
    settings = AppSettings()

    assert settings.calibration_points_per_axis == 5
    assert settings.calibration_candidate_frames_per_point == 75
    assert settings.calibration_selected_frames_per_point == 35
    assert settings.calibration_validation_frames_per_point == 8
    assert settings.calibration_auto_start_frames == 30


def test_default_gaze_ignores_frames_after_blink():
    settings = AppSettings()

    assert settings.blink_recovery_frames == 6


def test_default_blink_effect_lasts_long_enough_to_see():
    settings = AppSettings()

    assert settings.blink_effect_frames == 14


def test_settings_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    settings = AppSettings(camera_index=2, move_confidence_min=0.7, click_confidence_min=0.85)

    save_settings(path, settings)

    assert load_settings(path) == settings
