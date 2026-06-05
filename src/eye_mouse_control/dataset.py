from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class EyeStateSample:
    label: str
    features: tuple[float, ...]
    blink: bool
    timestamp_ms: int
    target_id: str = ""
    target_x: int | None = None
    target_y: int | None = None
    target_x_ratio: float | None = None
    target_y_ratio: float | None = None


@dataclass(frozen=True)
class EyeStateDataset:
    features: np.ndarray
    labels: list[str]
    blinks: list[bool]
    timestamps_ms: list[int]
    feature_names: list[str]
    target_ids: list[str]
    target_points: list[tuple[int | None, int | None]]
    target_ratios: list[tuple[float | None, float | None]]

    @property
    def sample_count(self) -> int:
        return len(self.labels)

    @property
    def class_names(self) -> list[str]:
        return sorted(set(self.labels))


@dataclass(frozen=True)
class DatasetValidationResult:
    ok: bool
    message: str


def append_samples(path: str | Path, samples: Iterable[EyeStateSample]) -> int:
    sample_list = list(samples)
    if not sample_list:
        return 0

    feature_count = len(sample_list[0].features)
    if feature_count == 0:
        raise ValueError("Feature vectors must not be empty.")
    for sample in sample_list:
        if not sample.label:
            raise ValueError("Sample label must not be empty.")
        if len(sample.features) != feature_count:
            raise ValueError("All feature vectors must have the same length.")

    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    feature_names = [f"feature_{index}" for index in range(feature_count)]
    fieldnames = _dataset_fieldnames(feature_names)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if not write_header:
        existing = _read_header(csv_path)
        if existing != fieldnames:
            legacy_fieldnames = _legacy_dataset_fieldnames(feature_names)
            if existing == legacy_fieldnames:
                _migrate_legacy_dataset(csv_path, fieldnames=fieldnames)
            else:
                raise ValueError("Existing dataset header does not match feature shape.")

    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for sample in sample_list:
            row: dict[str, object] = {
                "timestamp_ms": int(sample.timestamp_ms),
                "label": sample.label,
                "blink": "1" if sample.blink else "0",
                "target_id": sample.target_id,
                "target_x": "" if sample.target_x is None else int(sample.target_x),
                "target_y": "" if sample.target_y is None else int(sample.target_y),
                "target_x_ratio": (
                    "" if sample.target_x_ratio is None else float(sample.target_x_ratio)
                ),
                "target_y_ratio": (
                    "" if sample.target_y_ratio is None else float(sample.target_y_ratio)
                ),
            }
            row.update(
                {
                    f"feature_{index}": float(value)
                    for index, value in enumerate(sample.features)
                }
            )
            writer.writerow(row)

    return len(sample_list)


def load_eye_state_dataset(path: str | Path) -> EyeStateDataset:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("Dataset CSV must have a header.")
        feature_names = _feature_names(reader.fieldnames)
        rows = list(reader)

    if not rows:
        raise ValueError("Dataset CSV must contain at least one sample.")

    labels: list[str] = []
    blinks: list[bool] = []
    timestamps: list[int] = []
    target_ids: list[str] = []
    target_points: list[tuple[int | None, int | None]] = []
    target_ratios: list[tuple[float | None, float | None]] = []
    features: list[list[float]] = []
    for row in rows:
        label = row.get("label", "").strip()
        if not label:
            raise ValueError("Dataset row has an empty label.")
        labels.append(label)
        blinks.append(_parse_bool(row.get("blink", "0")))
        timestamps.append(int(row.get("timestamp_ms", "0")))
        target_ids.append(row.get("target_id", ""))
        target_points.append(
            (
                _parse_optional_int(row.get("target_x", "")),
                _parse_optional_int(row.get("target_y", "")),
            )
        )
        target_ratios.append(
            (
                _parse_optional_float(row.get("target_x_ratio", "")),
                _parse_optional_float(row.get("target_y_ratio", "")),
            )
        )
        features.append([float(row[name]) for name in feature_names])

    return EyeStateDataset(
        features=np.asarray(features, dtype=float),
        labels=labels,
        blinks=blinks,
        timestamps_ms=timestamps,
        feature_names=feature_names,
        target_ids=target_ids,
        target_points=target_points,
        target_ratios=target_ratios,
    )


def validate_assignment_dataset(
    dataset: EyeStateDataset,
    *,
    min_samples: int = 50,
) -> DatasetValidationResult:
    if dataset.sample_count < min_samples:
        return DatasetValidationResult(
            ok=False,
            message=(
                f"Dataset has {dataset.sample_count} samples; "
                f"at least {min_samples} samples are required."
            ),
        )

    class_names = dataset.class_names
    if len(class_names) < 2:
        return DatasetValidationResult(
            ok=False,
            message="Dataset must contain at least 2 labels for model comparison.",
        )

    counts = {label: dataset.labels.count(label) for label in class_names}
    rare_labels = [label for label, count in counts.items() if count < 2]
    if rare_labels:
        return DatasetValidationResult(
            ok=False,
            message=f"Each label needs at least 2 samples; too rare: {rare_labels}.",
        )

    return DatasetValidationResult(
        ok=True,
        message=f"Dataset has {dataset.sample_count} samples and {len(class_names)} labels.",
    )


def _read_header(path: Path) -> list[str]:
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError("Existing dataset CSV has no header.") from exc


def _dataset_fieldnames(feature_names: list[str]) -> list[str]:
    return [
        "timestamp_ms",
        "label",
        "blink",
        "target_id",
        "target_x",
        "target_y",
        "target_x_ratio",
        "target_y_ratio",
        *feature_names,
    ]


def _legacy_dataset_fieldnames(feature_names: list[str]) -> list[str]:
    return ["timestamp_ms", "label", "blink", *feature_names]


def _migrate_legacy_dataset(path: Path, *, fieldnames: list[str]) -> None:
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            migrated = {name: row.get(name, "") for name in fieldnames}
            writer.writerow(migrated)
    tmp_path.replace(path)


def _feature_names(fieldnames: list[str]) -> list[str]:
    feature_names = [name for name in fieldnames if name.startswith("feature_")]
    if not feature_names:
        raise ValueError("Dataset CSV must include feature_ columns.")
    return sorted(feature_names, key=lambda name: int(name.split("_", maxsplit=1)[1]))


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def _parse_optional_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)
