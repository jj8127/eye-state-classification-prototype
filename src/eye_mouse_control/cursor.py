from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


Point = tuple[float, float]


class MouseBackend(Protocol):
    def move_to(self, x: int, y: int) -> None:
        ...

    def click(self) -> None:
        ...


@dataclass
class CursorController:
    backend: MouseBackend
    screen_size: tuple[int, int]
    min_confidence: float = 0.5
    edge_margin_px: int = 8

    def apply(
        self,
        target: Point | None,
        blink: bool,
        active: bool,
        tracking_confidence: float,
    ) -> bool:
        if not active or target is None or tracking_confidence < self.min_confidence:
            return False

        x, y = self.clamp_point(target)
        self.backend.move_to(x, y)
        if blink:
            self.backend.click()
        return True

    def clamp_point(self, target: Point) -> tuple[int, int]:
        width, height = self.screen_size
        margin = min(
            max(self.edge_margin_px, 0),
            max((width - 1) // 2, 0),
            max((height - 1) // 2, 0),
        )
        x = min(max(int(round(target[0])), margin), width - 1 - margin)
        y = min(max(int(round(target[1])), margin), height - 1 - margin)
        return x, y


class PyAutoGuiBackend:
    def __init__(self) -> None:
        import pyautogui

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0
        self._pyautogui = pyautogui

    @property
    def screen_size(self) -> tuple[int, int]:
        width, height = self._pyautogui.size()
        return int(width), int(height)

    def move_to(self, x: int, y: int) -> None:
        self._pyautogui.moveTo(x, y, duration=0)

    def click(self) -> None:
        self._pyautogui.click()
