from __future__ import annotations

from dataclasses import dataclass, field


Point = tuple[float, float]
CanvasPoint = tuple[int, int]


def screen_to_canvas(
    point: Point,
    screen_size: tuple[int, int],
    canvas_size: tuple[int, int],
) -> CanvasPoint:
    screen_w, screen_h = screen_size
    canvas_w, canvas_h = canvas_size
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError("screen_size must contain positive dimensions.")
    if canvas_w <= 0 or canvas_h <= 0:
        raise ValueError("canvas_size must contain positive dimensions.")

    x = int(round(point[0] / screen_w * canvas_w))
    y = int(round(point[1] / screen_h * canvas_h))
    return (
        min(max(x, 0), canvas_w - 1),
        min(max(y, 0), canvas_h - 1),
    )


@dataclass
class GazeTrace:
    max_points: int = 24
    _points: list[CanvasPoint] = field(default_factory=list)

    @property
    def points(self) -> list[CanvasPoint]:
        return list(self._points)

    def add(self, point: CanvasPoint) -> None:
        if self.max_points <= 0:
            self._points = []
            return

        self._points.append(point)
        if len(self._points) > self.max_points:
            self._points = self._points[-self.max_points :]

    def clear(self) -> None:
        self._points = []


@dataclass
class BlinkRecoveryGate:
    recovery_frames: int = 6
    _remaining: int = 0

    def accept(self, *, blink: bool) -> bool:
        if blink:
            self._remaining = max(self.recovery_frames, 0)
            return False

        if self._remaining > 0:
            self._remaining -= 1
            return False

        return True

    def reset(self) -> None:
        self._remaining = 0


@dataclass
class BlinkEffect:
    duration_frames: int = 12
    _remaining: int = 0

    @property
    def active(self) -> bool:
        return self._remaining > 0

    @property
    def progress(self) -> float:
        if self.duration_frames <= 0 or self._remaining <= 0:
            return 0.0
        return self._remaining / self.duration_frames

    def trigger(self) -> None:
        self._remaining = max(self.duration_frames, 0)

    def tick(self) -> int:
        if self._remaining > 0:
            self._remaining -= 1
        return self._remaining

    def clear(self) -> None:
        self._remaining = 0
