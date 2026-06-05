from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AppSettings:
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    move_confidence_min: float = 0.5
    click_confidence_min: float = 0.6
    blink_open_ear_baseline: float = 0.28
    blink_closed_ratio: float = 0.70
    blink_min_closed_ms: int = 60
    blink_max_closed_ms: int = 700
    blink_cooldown_ms: int = 350
    blink_recovery_frames: int = 6
    blink_effect_frames: int = 14
    calibration_frames_per_point: int = 45
    calibration_points_per_axis: int = 5
    calibration_candidate_frames_per_point: int = 75
    calibration_selected_frames_per_point: int = 35
    calibration_validation_frames_per_point: int = 8
    calibration_auto_start_frames: int = 30
    smoothing_alpha: float = 0.25
    dead_zone_px: float = 6.0


def load_settings(path: str | Path) -> AppSettings:
    settings_path = Path(path)
    if not settings_path.exists():
        return AppSettings()

    data = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Settings file must contain a JSON object.")

    allowed = set(AppSettings.__dataclass_fields__)
    filtered: dict[str, Any] = {key: value for key, value in data.items() if key in allowed}
    return AppSettings(**filtered)


def save_settings(path: str | Path, settings: AppSettings) -> None:
    settings_path = Path(path)
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(asdict(settings), indent=2, sort_keys=True),
        encoding="utf-8",
    )
