from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any


SHIFT_KEYS = {"shift", "shift_l", "shift_r", "key.shift", "key.shift_l", "key.shift_r"}
ALT_KEYS = {"alt", "alt_l", "alt_r", "key.alt", "key.alt_l", "key.alt_r", "key.alt_gr"}
E_KEYS = {"e", "vk_69"}
ESC_KEYS = {"esc", "key.esc"}


@dataclass(frozen=True)
class KeyEvent:
    raw: Any

    @classmethod
    def from_pynput(cls, key: Any) -> "KeyEvent":
        char = getattr(key, "char", None)
        if char and str(char).isprintable():
            return cls(char)
        vk = getattr(key, "vk", None)
        if vk is not None:
            return cls(f"vk_{vk}")
        return cls(str(key))

    @property
    def normalized(self) -> str:
        value = str(self.raw).strip().lower()
        if value.startswith("'") and value.endswith("'") and len(value) >= 3:
            value = value[1:-1]
        if value.startswith("key."):
            return value
        return value.replace(" ", "_")


@dataclass
class ActivationGate:
    _held_keys: dict[str, set[str]] = field(
        default_factory=lambda: {"shift": set(), "alt": set(), "e": set()}
    )
    stop_requested: bool = False
    _lock: Lock = field(default_factory=Lock, repr=False)

    def press(self, event: KeyEvent) -> None:
        group = self._group_for(event)
        with self._lock:
            if group == "esc":
                self.stop_requested = True
                for held in self._held_keys.values():
                    held.clear()
                return
            if group:
                self._held_keys[group].add(event.normalized)

    def release(self, event: KeyEvent) -> None:
        group = self._group_for(event)
        with self._lock:
            if group:
                self._held_keys[group].discard(event.normalized)

    @property
    def is_active(self) -> bool:
        with self._lock:
            return (
                bool(self._held_keys["shift"])
                and bool(self._held_keys["alt"])
                and bool(self._held_keys["e"])
                and not self.stop_requested
            )

    def reset_stop(self) -> None:
        with self._lock:
            self.stop_requested = False

    def snapshot(self) -> dict[str, bool]:
        with self._lock:
            return {name: bool(values) for name, values in self._held_keys.items()}

    @staticmethod
    def _group_for(event: KeyEvent) -> str | None:
        key = event.normalized
        if key in SHIFT_KEYS:
            return "shift"
        if key in ALT_KEYS:
            return "alt"
        if key in E_KEYS:
            return "e"
        if key in ESC_KEYS:
            return "esc"
        return None


class PynputActivationListener:
    def __init__(self, gate: ActivationGate):
        self.gate = gate
        self._listener = None

    def start(self) -> None:
        from pynput import keyboard

        def on_press(key: Any) -> None:
            self.gate.press(KeyEvent.from_pynput(key))

        def on_release(key: Any) -> None:
            self.gate.release(KeyEvent.from_pynput(key))

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
