from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Iterable

import numpy as np


Point = tuple[float, float]
FeatureVector = tuple[float, ...]


@dataclass(frozen=True)
class CalibrationSample:
    eye: Point
    screen: Point


class GazeCalibrator:
    def __init__(self) -> None:
        self._coef_x: np.ndarray | None = None
        self._coef_y: np.ndarray | None = None

    @property
    def is_calibrated(self) -> bool:
        return self._coef_x is not None and self._coef_y is not None

    def fit(self, samples: Iterable[CalibrationSample]) -> None:
        sample_list = list(samples)
        if len(sample_list) < 3:
            raise ValueError("At least three calibration samples are required.")

        design = np.array([self._features(sample.eye) for sample in sample_list], dtype=float)
        screen_x = np.array([sample.screen[0] for sample in sample_list], dtype=float)
        screen_y = np.array([sample.screen[1] for sample in sample_list], dtype=float)

        self._coef_x, *_ = np.linalg.lstsq(design, screen_x, rcond=None)
        self._coef_y, *_ = np.linalg.lstsq(design, screen_y, rcond=None)

    def predict(self, eye: Point) -> Point:
        if not self.is_calibrated:
            raise RuntimeError("GazeCalibrator must be calibrated before prediction.")

        features = np.array(self._features(eye), dtype=float)
        assert self._coef_x is not None
        assert self._coef_y is not None
        return (float(features @ self._coef_x), float(features @ self._coef_y))

    @staticmethod
    def _features(eye: Point) -> tuple[float, float, float, float, float, float]:
        x, y = eye
        return (1.0, x, y, x * y, x * x, y * y)


@dataclass
class Smoother:
    alpha: float = 0.35
    dead_zone_px: float = 4.0
    _previous: Point | None = None

    def update(self, target: Point) -> Point:
        if self._previous is None:
            self._previous = target
            return target

        distance = hypot(target[0] - self._previous[0], target[1] - self._previous[1])
        if distance <= self.dead_zone_px:
            return self._previous

        smoothed = (
            self.alpha * target[0] + (1.0 - self.alpha) * self._previous[0],
            self.alpha * target[1] + (1.0 - self.alpha) * self._previous[1],
        )
        self._previous = smoothed
        return smoothed


def average_points(points: Iterable[Point]) -> Point:
    point_list = list(points)
    if not point_list:
        raise ValueError("At least one point is required.")

    return (
        sum(point[0] for point in point_list) / len(point_list),
        sum(point[1] for point in point_list) / len(point_list),
    )


def nine_point_targets(width: int, height: int, margin_ratio: float = 0.12) -> list[tuple[int, int]]:
    margin = max(48, int(min(width, height) * margin_ratio))
    left = margin
    center_x = width // 2
    right = width - margin
    top = margin
    center_y = height // 2
    bottom = height - margin
    return [
        (center_x, center_y),
        (left, top),
        (right, top),
        (right, bottom),
        (left, bottom),
        (center_x, top),
        (right, center_y),
        (center_x, bottom),
        (left, center_y),
    ]


def grid_point_targets(
    width: int,
    height: int,
    *,
    points_per_axis: int = 5,
    margin_ratio: float = 0.10,
) -> list[tuple[int, int]]:
    if points_per_axis < 3:
        raise ValueError("points_per_axis must be at least 3.")

    margin = max(48, int(min(width, height) * margin_ratio))
    usable_w = max(width - margin * 2, 1)
    usable_h = max(height - margin * 2, 1)
    xs = [
        int(round(margin + usable_w * index / (points_per_axis - 1)))
        for index in range(points_per_axis)
    ]
    ys = [
        int(round(margin + usable_h * index / (points_per_axis - 1)))
        for index in range(points_per_axis)
    ]
    center = (width // 2, height // 2)
    row_major = [(x, y) for y in ys for x in xs]
    return [center] + [point for point in row_major if point != center]


def rank_stable_feature_vectors(vectors: Iterable[Iterable[float]]) -> list[FeatureVector]:
    matrix = _feature_matrix(vectors)
    median = np.median(matrix, axis=0)
    distances = np.linalg.norm(matrix - median, axis=1)
    ranked_indexes = sorted(
        range(len(matrix)),
        key=lambda index: (round(float(distances[index]), 12), index),
    )
    return [tuple(float(value) for value in matrix[index]) for index in ranked_indexes]


def select_stable_feature_vectors(
    vectors: Iterable[Iterable[float]],
    *,
    keep_count: int,
) -> list[FeatureVector]:
    if keep_count < 0:
        raise ValueError("keep_count must be non-negative.")
    return rank_stable_feature_vectors(vectors)[:keep_count]


@dataclass(frozen=True)
class GazeErrorSummary:
    count: int
    mean_px: float
    max_px: float


def summarize_gaze_error(
    predictions: Iterable[Point],
    targets: Iterable[Point],
) -> GazeErrorSummary:
    prediction_list = list(predictions)
    target_list = list(targets)
    if not prediction_list:
        raise ValueError("At least one prediction is required.")
    if len(prediction_list) != len(target_list):
        raise ValueError("predictions and targets must have the same length.")

    errors = [
        hypot(prediction[0] - target[0], prediction[1] - target[1])
        for prediction, target in zip(prediction_list, target_list)
    ]
    return GazeErrorSummary(
        count=len(errors),
        mean_px=sum(errors) / len(errors),
        max_px=max(errors),
    )


def _feature_matrix(vectors: Iterable[Iterable[float]]) -> np.ndarray:
    rows = [tuple(float(value) for value in vector) for vector in vectors]
    if not rows:
        raise ValueError("At least one feature vector is required.")

    width = len(rows[0])
    if width == 0:
        raise ValueError("Feature vectors must not be empty.")
    for row in rows:
        if len(row) != width:
            raise ValueError("Feature vectors must have the same length.")
        if not all(isfinite(value) for value in row):
            raise ValueError("Feature vectors must contain finite values.")

    return np.asarray(rows, dtype=float)
