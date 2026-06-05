from pathlib import Path

import eye_mouse_control


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_package_exports_eyetrax_runtime_not_webgazer():
    assert "eyetrax_backend" in eye_mouse_control.__all__
    assert "webgazer_bridge" not in eye_mouse_control.__all__


def test_pyproject_has_no_webgazer_entrypoint_or_package_data():
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert "eye-mouse-control = \"eye_mouse_control.app:main\"" in pyproject
    assert "webgazer" not in pyproject.lower()


def test_readme_documents_eyetrax_run_path_without_webgazer():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    assert "EyeTrax 0.4.0" in readme
    assert "ridge" in readme
    assert "webgazer" not in readme.lower()


def test_app_contract_uses_25_point_stable_auto_calibration():
    app_source = (PROJECT_ROOT / "src" / "eye_mouse_control" / "app.py").read_text(
        encoding="utf-8"
    )

    assert "Calibrate 25 Points" in app_source
    assert "grid_point_targets" in app_source
    assert "calibration_candidate_frames_per_point" in app_source
    assert "rank_stable_feature_vectors" in app_source
    assert "summarize_gaze_error" in app_source
    assert "Calibrate 9 Points" not in app_source
