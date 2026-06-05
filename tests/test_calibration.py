import pytest

from eye_mouse_control.calibration import (
    CalibrationSample,
    GazeCalibrator,
    Smoother,
    average_points,
    grid_point_targets,
    nine_point_targets,
    rank_stable_feature_vectors,
    select_stable_feature_vectors,
    summarize_gaze_error,
)


def test_uncalibrated_mapper_refuses_prediction():
    calibrator = GazeCalibrator()

    with pytest.raises(RuntimeError, match="calibrated"):
        calibrator.predict((0.5, 0.5))


def test_linear_calibration_maps_eye_features_to_screen_coordinates():
    samples = [
        CalibrationSample((0.0, 0.0), (0, 0)),
        CalibrationSample((0.5, 0.0), (500, 0)),
        CalibrationSample((1.0, 0.0), (1000, 0)),
        CalibrationSample((0.0, 0.5), (0, 250)),
        CalibrationSample((0.5, 0.5), (500, 250)),
        CalibrationSample((1.0, 0.5), (1000, 250)),
        CalibrationSample((0.0, 1.0), (0, 500)),
        CalibrationSample((0.5, 1.0), (500, 500)),
        CalibrationSample((1.0, 1.0), (1000, 500)),
    ]
    calibrator = GazeCalibrator()

    calibrator.fit(samples)

    assert calibrator.predict((0.25, 0.75)) == pytest.approx((250, 375), abs=1)


def test_smoother_applies_dead_zone_and_exponential_smoothing():
    smoother = Smoother(alpha=0.5, dead_zone_px=5)

    assert smoother.update((100, 100)) == (100, 100)
    assert smoother.update((103, 104)) == (100, 100)
    assert smoother.update((120, 100)) == (110, 100)


def test_nine_point_targets_start_at_center_and_stay_inside_safe_margin():
    targets = nine_point_targets(1920, 1080)

    assert targets[0] == (960, 540)
    assert targets == [
        (960, 540),
        (129, 129),
        (1791, 129),
        (1791, 951),
        (129, 951),
        (960, 129),
        (1791, 540),
        (960, 951),
        (129, 540),
    ]


def test_average_points_reduces_calibration_sample_jitter():
    assert average_points([(0.10, 0.20), (0.20, 0.40), (0.30, 0.60)]) == pytest.approx(
        (0.20, 0.40)
    )


def test_average_points_rejects_empty_input():
    with pytest.raises(ValueError, match="At least one"):
        average_points([])


def test_grid_point_targets_create_center_first_25_point_layout():
    targets = grid_point_targets(1000, 500, points_per_axis=5, margin_ratio=0.10)

    assert len(targets) == 25
    assert targets[0] == (500, 250)
    assert (50, 50) in targets
    assert (950, 450) in targets
    assert len(set(targets)) == 25


def test_grid_point_targets_rejects_too_small_grid():
    with pytest.raises(ValueError, match="at least 3"):
        grid_point_targets(1000, 500, points_per_axis=2)


def test_rank_stable_feature_vectors_sorts_by_distance_from_median():
    ranked = rank_stable_feature_vectors(
        [
            (1.0, 1.0),
            (1.1, 1.0),
            (0.9, 1.0),
            (40.0, 40.0),
        ]
    )

    assert ranked[-1] == (40.0, 40.0)
    assert ranked[:3] == pytest.approx([(1.0, 1.0), (1.1, 1.0), (0.9, 1.0)])


def test_select_stable_feature_vectors_keeps_closest_vectors():
    selected = select_stable_feature_vectors(
        [
            (10.0, 10.0),
            (10.1, 10.0),
            (9.9, 10.0),
            (100.0, 100.0),
        ],
        keep_count=2,
    )

    assert selected == pytest.approx([(10.0, 10.0), (10.1, 10.0)])


def test_select_stable_feature_vectors_rejects_invalid_vectors():
    with pytest.raises(ValueError, match="finite"):
        select_stable_feature_vectors([(1.0, 2.0), (float("nan"), 3.0)], keep_count=1)


def test_summarize_gaze_error_reports_mean_and_max_error():
    summary = summarize_gaze_error(
        predictions=[(100, 100), (130, 140)],
        targets=[(100, 100), (100, 100)],
    )

    assert summary.count == 2
    assert summary.mean_px == pytest.approx(25.0)
    assert summary.max_px == pytest.approx(50.0)
