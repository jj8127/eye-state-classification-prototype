from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib

from eye_mouse_control.dataset import load_eye_state_dataset, validate_assignment_dataset


@dataclass(frozen=True)
class ModelResult:
    name: str
    accuracy: float
    cross_validation_scores: list[float]
    cross_validation_mean: float
    cross_validation_std: float
    confusion_matrix: list[list[int]]
    classification_report: dict[str, Any]


@dataclass(frozen=True)
class ExperimentResult:
    sample_count: int
    class_names: list[str]
    baseline_accuracy: float
    best_model_name: str
    model_results: dict[str, ModelResult]


def run_assignment_experiment(
    data_path: str | Path,
    output_dir: str | Path,
    *,
    random_state: int = 42,
) -> ExperimentResult:
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    dataset = load_eye_state_dataset(data_path)
    validation = validate_assignment_dataset(dataset, min_samples=50)
    if not validation.ok:
        raise ValueError(validation.message)

    class_names = dataset.class_names
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.features,
        dataset.labels,
        test_size=0.25,
        random_state=random_state,
        stratify=dataset.labels,
    )
    baseline = DummyClassifier(strategy="most_frequent", random_state=random_state)
    baseline.fit(x_train, y_train)
    baseline_accuracy = float(accuracy_score(y_test, baseline.predict(x_test)))
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
            ),
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=150,
            random_state=random_state,
        ),
    }

    resolved_output_dir = Path(output_dir)
    models_dir = resolved_output_dir / "models"
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, ModelResult] = {}
    cv = StratifiedKFold(
        n_splits=_cross_validation_folds(dataset.labels),
        shuffle=True,
        random_state=random_state,
    )
    for name, model in models.items():
        cv_scores = cross_val_score(
            model,
            dataset.features,
            dataset.labels,
            scoring="accuracy",
            cv=cv,
        )
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        matrix = confusion_matrix(y_test, predictions, labels=class_names)
        report = classification_report(
            y_test,
            predictions,
            labels=class_names,
            output_dict=True,
            zero_division=0,
        )
        model_result = ModelResult(
            name=name,
            accuracy=float(accuracy_score(y_test, predictions)),
            cross_validation_scores=[float(score) for score in cv_scores],
            cross_validation_mean=float(cv_scores.mean()),
            cross_validation_std=float(cv_scores.std()),
            confusion_matrix=matrix.astype(int).tolist(),
            classification_report=_json_safe(report),
        )
        results[name] = model_result
        _write_confusion_matrix(
            resolved_output_dir / f"confusion_matrix_{name}.csv",
            class_names=class_names,
            matrix=model_result.confusion_matrix,
        )
        joblib.dump(model, models_dir / f"{name}.joblib")

    best_model_name = max(results, key=lambda name: results[name].accuracy)
    experiment = ExperimentResult(
        sample_count=dataset.sample_count,
        class_names=class_names,
        baseline_accuracy=baseline_accuracy,
        best_model_name=best_model_name,
        model_results=results,
    )
    _write_metrics(resolved_output_dir / "metrics.json", experiment)
    _write_report(resolved_output_dir / "report.md", experiment)
    return experiment


def _write_confusion_matrix(
    path: Path,
    *,
    class_names: list[str],
    matrix: list[list[int]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual\\predicted", *class_names])
        for label, row in zip(class_names, matrix):
            writer.writerow([label, *row])


def _write_metrics(path: Path, experiment: ExperimentResult) -> None:
    payload = {
        "sample_count": experiment.sample_count,
        "class_names": experiment.class_names,
        "baseline_accuracy": experiment.baseline_accuracy,
        "best_model_name": experiment.best_model_name,
        "model_results": {
            name: asdict(result) for name, result in experiment.model_results.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_report(path: Path, experiment: ExperimentResult) -> None:
    best = experiment.model_results[experiment.best_model_name]
    lines = [
        "# Eye State Classification Report",
        "",
        "## 실험 개요",
        "",
        f"- 데이터 수: {experiment.sample_count}",
        f"- 라벨: {', '.join(experiment.class_names)}",
        "- Feature: EyeTrax feature vector + blink flag metadata",
        "- 데이터 수집 설계: 화면 비율로 정의한 고정 타겟을 랜덤 trial 순서로 제시",
        "- 사용 모델: Logistic Regression, Random Forest",
        f"- Baseline: DummyClassifier most_frequent Accuracy {experiment.baseline_accuracy:.4f}",
        "",
        "## Accuracy",
        "",
    ]
    for result in experiment.model_results.values():
        lines.append(f"- {result.name}: {result.accuracy:.4f}")
    lines.extend(
        [
            "",
            "Accuracy는 전체 테스트 샘플 중 모델이 올바른 상태 라벨을 맞힌 비율이다.",
            "값이 높을수록 전체 구분 성능은 좋지만, 클래스 불균형이 있으면 단독 지표로는 부족하다.",
            f"Baseline은 가장 많은 라벨만 예측하는 DummyClassifier이며 Accuracy는 {experiment.baseline_accuracy:.4f}이다.",
            "실제 모델 Accuracy가 baseline과 비슷하면 EyeTrax feature가 상태 구분에 충분한 정보를 제공했다고 보기 어렵다.",
            "",
            "## Cross-validation",
            "",
            "StratifiedKFold cross-validation은 라벨 비율을 유지하며 여러 번 학습/평가해 한 번의 train/test split에 결과가 과하게 의존하지 않는지 확인한다.",
        ]
    )
    for result in experiment.model_results.values():
        lines.append(
            f"- {result.name}: mean {result.cross_validation_mean:.4f}, "
            f"std {result.cross_validation_std:.4f}, scores "
            f"{[round(score, 4) for score in result.cross_validation_scores]}"
        )
    lines.extend(
        [
            "",
            "## Confusion Matrix",
            "",
            "행은 실제 라벨, 열은 예측 라벨이다. 대각선 값은 정답이고, 대각선 밖 값은 어떤 상태를 서로 헷갈렸는지 보여준다.",
        ]
    )
    for result in experiment.model_results.values():
        lines.extend(["", f"### {result.name}", ""])
        lines.append(_markdown_matrix(experiment.class_names, result.confusion_matrix))
    lines.extend(
        [
            "",
            "## 상세 성능평가",
            "",
            "각 모델의 precision, recall, f1-score는 `metrics.json`의 classification_report에 저장된다.",
            "Precision은 해당 상태라고 예측한 것 중 실제 정답 비율, recall은 실제 해당 상태 중 모델이 찾아낸 비율, f1-score는 둘의 균형 지표다.",
            "",
            "## 모델 성능결과 의미 해석",
            "",
            f"가장 높은 holdout Accuracy 모델은 `{experiment.best_model_name}`이며 Accuracy는 {best.accuracy:.4f}이다.",
            f"Baseline 대비 향상폭은 {best.accuracy - experiment.baseline_accuracy:.4f}이다.",
            "Confusion Matrix에서 특정 라벨 쌍의 오분류가 반복되면 두 상태의 눈 feature가 충분히 분리되지 않았다는 의미다.",
            "",
            "## 실제로 상태 구분이 가능했는가",
            "",
            _state_separation_sentence(best.accuracy),
            "",
            "## 데이터 수집 과정의 한계점",
            "",
            "- 일반 웹캠은 전용 아이트래커보다 눈동자/시선 방향 해상도가 낮다.",
            "- 조명, 안경 반사, 카메라 높이, 머리 움직임이 feature 분포를 크게 흔든다.",
            "- 같은 자세에서 연속으로 수집한 프레임은 서로 비슷해서 실제 독립 샘플 수보다 과대평가될 수 있다.",
            "- 50개 이상은 과제 최소 기준일 뿐, 사용자/환경 일반화를 말하기에는 부족하다.",
            "- Blink 라벨은 눈을 감는 순간과 다시 뜨는 순간이 섞이면 다른 상태와 혼동될 수 있다.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _markdown_matrix(class_names: list[str], matrix: list[list[int]]) -> str:
    header = "| actual \\ predicted | " + " | ".join(class_names) + " |"
    separator = "| --- | " + " | ".join("---" for _ in class_names) + " |"
    rows = [
        "| " + label + " | " + " | ".join(str(value) for value in row) + " |"
        for label, row in zip(class_names, matrix)
    ]
    return "\n".join([header, separator, *rows])


def _state_separation_sentence(accuracy: float) -> str:
    if accuracy >= 0.8:
        return "테스트 기준으로는 상태 구분이 비교적 가능했다. 다만 실제 사용 가능성은 별도 사용자/환경 검증이 필요하다."
    if accuracy >= 0.6:
        return "일부 상태 구분은 가능했지만 오분류가 남아 있어 안정적인 제어 입력으로 쓰기에는 추가 개선이 필요하다."
    return "현재 데이터와 feature만으로는 상태 구분이 충분히 안정적이라고 보기 어렵다."


def _cross_validation_folds(labels: list[str], *, max_folds: int = 5) -> int:
    counts = {label: labels.count(label) for label in set(labels)}
    return max(2, min(max_folds, min(counts.values())))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value
