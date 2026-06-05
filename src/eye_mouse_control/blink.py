from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BlinkDetector:
    open_ear_baseline: float = 0.28
    closed_ratio: float = 0.70
    min_closed_ms: int = 60
    max_closed_ms: int = 700
    cooldown_ms: int = 350
    min_confidence: float = 0.5

    _closed_since_ms: int | None = None
    _last_blink_ms: int | None = None

    def update(self, ear: float, timestamp_ms: int, tracking_confidence: float) -> bool:
        if tracking_confidence < self.min_confidence:
            self._closed_since_ms = None
            return False

        is_closed = ear <= self.open_ear_baseline * self.closed_ratio
        if is_closed:
            if self._closed_since_ms is None:
                self._closed_since_ms = timestamp_ms
            return False

        if self._closed_since_ms is None:
            return False

        closed_duration = timestamp_ms - self._closed_since_ms
        self._closed_since_ms = None

        if not (self.min_closed_ms <= closed_duration <= self.max_closed_ms):
            return False

        if self._last_blink_ms is not None:
            if timestamp_ms - self._last_blink_ms < self.cooldown_ms:
                return False

        self._last_blink_ms = timestamp_ms
        return True
