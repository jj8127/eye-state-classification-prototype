from pathlib import Path

from eye_mouse_control.dataset import EyeStateSample, append_samples
from eye_mouse_control.experiment import run_assignment_experiment
from eye_mouse_control.train_experiment import main as train_experiment_main


def _write_separable_dataset(path: Path) -> None:
    samples: list[EyeStateSample] = []
    for index in range(60):
        class_index = index % 3
        label = ("center", "left", "blink")[class_index]
        offset = float(class_index * 10)
        samples.append(
            EyeStateSample(
                label=label,
                features=(offset + index * 0.01, offset + 0.5, offset - 0.5),
                blink=label == "blink",
                timestamp_ms=index,
            )
        )
    append_samples(path, samples)


def test_run_assignment_experiment_trains_two_models_and_writes_report(tmp_path):
    data_path = tmp_path / "eye_state_samples.csv"
    output_dir = tmp_path / "reports"
    _write_separable_dataset(data_path)

    result = run_assignment_experiment(data_path, output_dir, random_state=7)

    assert set(result.model_results) == {"logistic_regression", "random_forest"}
    assert result.best_model_name in result.model_results
    assert result.sample_count == 60
    assert result.class_names == ["blink", "center", "left"]
    assert 0.0 <= result.baseline_accuracy <= 1.0
    for model_result in result.model_results.values():
        assert 0.0 <= model_result.accuracy <= 1.0
        assert len(model_result.cross_validation_scores) == 5
        assert 0.0 <= model_result.cross_validation_mean <= 1.0
        assert model_result.cross_validation_std >= 0.0
        assert len(model_result.confusion_matrix) == 3
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "confusion_matrix_logistic_regression.csv").exists()
    assert (output_dir / "confusion_matrix_random_forest.csv").exists()
    assert (output_dir / "models" / "logistic_regression.joblib").exists()
    assert (output_dir / "models" / "random_forest.joblib").exists()
    report = (output_dir / "report.md").read_text(encoding="utf-8")
    assert "Accuracy" in report
    assert "Baseline" in report
    assert "Cross-validation" in report
    assert "고정 타겟" in report
    assert "랜덤 trial" in report
    assert "Confusion Matrix" in report
    assert "데이터 수집 과정의 한계점" in report
    assert "실제로 상태 구분이 가능했는가" in report


def test_run_assignment_experiment_rejects_too_small_dataset(tmp_path):
    data_path = tmp_path / "eye_state_samples.csv"
    append_samples(
        data_path,
        [
            EyeStateSample(
                label="center" if index % 2 == 0 else "left",
                features=(float(index), float(index % 3)),
                blink=False,
                timestamp_ms=index,
            )
            for index in range(20)
        ],
    )

    try:
        run_assignment_experiment(data_path, tmp_path / "reports")
    except ValueError as exc:
        assert "at least 50 samples" in str(exc)
    else:
        raise AssertionError("expected small assignment dataset to be rejected")


def test_train_experiment_cli_writes_assignment_report(tmp_path):
    data_path = tmp_path / "eye_state_samples.csv"
    output_dir = tmp_path / "cli-report"
    _write_separable_dataset(data_path)

    train_experiment_main(
        [
            "--data",
            str(data_path),
            "--output-dir",
            str(output_dir),
            "--random-state",
            "9",
        ]
    )

    assert (output_dir / "report.md").exists()
    assert (output_dir / "metrics.json").exists()
