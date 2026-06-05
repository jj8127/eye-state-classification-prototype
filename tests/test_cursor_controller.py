import sys
from types import SimpleNamespace

from eye_mouse_control.cursor import CursorController, PyAutoGuiBackend


class FakeMouseBackend:
    def __init__(self):
        self.moves = []
        self.clicks = 0

    def move_to(self, x, y):
        self.moves.append((x, y))

    def click(self):
        self.clicks += 1


def test_inactive_controller_never_moves_or_clicks():
    backend = FakeMouseBackend()
    controller = CursorController(backend=backend, screen_size=(1000, 500))

    moved = controller.apply(target=(400, 300), blink=True, active=False, tracking_confidence=1.0)

    assert moved is False
    assert backend.moves == []
    assert backend.clicks == 0


def test_active_controller_moves_clamped_target_away_from_corners_and_clicks_once():
    backend = FakeMouseBackend()
    controller = CursorController(backend=backend, screen_size=(1000, 500))

    moved = controller.apply(target=(1200, -10), blink=True, active=True, tracking_confidence=1.0)

    assert moved is True
    assert backend.moves == [(991, 8)]
    assert backend.clicks == 1
    assert controller.clamp_point((1200, -10)) == (991, 8)


def test_low_confidence_active_controller_does_not_inject():
    backend = FakeMouseBackend()
    controller = CursorController(backend=backend, screen_size=(1000, 500), min_confidence=0.6)

    moved = controller.apply(target=(400, 300), blink=True, active=True, tracking_confidence=0.2)

    assert moved is False
    assert backend.moves == []
    assert backend.clicks == 0


def test_pyautogui_backend_disables_default_pause(monkeypatch):
    move_calls = []
    fake_pyautogui = SimpleNamespace(
        FAILSAFE=False,
        PAUSE=0.1,
        size=lambda: (1920, 1080),
        moveTo=lambda x, y, duration=None: move_calls.append((x, y, duration)),
        click=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "pyautogui", fake_pyautogui)

    backend = PyAutoGuiBackend()
    backend.move_to(10, 20)

    assert fake_pyautogui.FAILSAFE is True
    assert fake_pyautogui.PAUSE == 0
    assert move_calls == [(10, 20, 0)]
