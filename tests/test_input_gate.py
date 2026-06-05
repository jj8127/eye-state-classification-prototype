from eye_mouse_control.input_gate import ActivationGate, KeyEvent


class FakePynputKey:
    def __init__(self, char=None, vk=None):
        self.char = char
        self.vk = vk

    def __str__(self):
        return f"<{self.vk}>"


def test_shift_alt_e_must_all_be_held_for_activation():
    gate = ActivationGate()

    gate.press(KeyEvent("shift_l"))
    gate.press(KeyEvent("alt_r"))

    assert gate.is_active is False

    gate.press(KeyEvent("e"))

    assert gate.is_active is True

    gate.release(KeyEvent("e"))

    assert gate.is_active is False


def test_release_any_activation_key_disables_activation():
    gate = ActivationGate()
    gate.press(KeyEvent("shift_r"))
    gate.press(KeyEvent("alt_l"))
    gate.press(KeyEvent("E"))

    assert gate.is_active is True

    gate.release(KeyEvent("shift_r"))

    assert gate.is_active is False


def test_escape_requests_emergency_stop():
    gate = ActivationGate()

    gate.press(KeyEvent("esc"))

    assert gate.stop_requested is True


def test_releasing_one_shift_variant_keeps_activation_if_other_shift_is_held():
    gate = ActivationGate()
    gate.press(KeyEvent("shift_l"))
    gate.press(KeyEvent("shift_r"))
    gate.press(KeyEvent("alt_l"))
    gate.press(KeyEvent("e"))

    gate.release(KeyEvent("shift_l"))

    assert gate.is_active is True


def test_virtual_key_e_activates_when_alt_combo_has_no_printable_char():
    gate = ActivationGate()
    gate.press(KeyEvent("shift_l"))
    gate.press(KeyEvent("alt_l"))

    e_key = KeyEvent.from_pynput(FakePynputKey(char=None, vk=69))
    gate.press(e_key)

    assert e_key.normalized == "vk_69"
    assert gate.is_active is True

    gate.release(e_key)

    assert gate.is_active is False


def test_hotkey_snapshot_reports_each_key_group():
    gate = ActivationGate()
    gate.press(KeyEvent("shift_l"))
    gate.press(KeyEvent("alt_l"))

    assert gate.snapshot() == {"shift": True, "alt": True, "e": False}
