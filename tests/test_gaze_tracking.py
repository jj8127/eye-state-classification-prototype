from eye_mouse_control.gaze import BlinkEffect, BlinkRecoveryGate, GazeTrace, screen_to_canvas


def test_screen_to_canvas_maps_center_point():
    assert screen_to_canvas((960, 540), screen_size=(1920, 1080), canvas_size=(640, 360)) == (320, 180)


def test_screen_to_canvas_clamps_out_of_bounds_points():
    assert screen_to_canvas((-20, 2000), screen_size=(1920, 1080), canvas_size=(640, 360)) == (0, 359)


def test_gaze_trace_keeps_only_recent_points():
    trace = GazeTrace(max_points=3)

    trace.add((1, 1))
    trace.add((2, 2))
    trace.add((3, 3))
    trace.add((4, 4))

    assert trace.points == [(2, 2), (3, 3), (4, 4)]


def test_blink_recovery_gate_rejects_blink_and_recovery_frames():
    gate = BlinkRecoveryGate(recovery_frames=2)

    assert gate.accept(blink=False) is True
    assert gate.accept(blink=True) is False
    assert gate.accept(blink=False) is False
    assert gate.accept(blink=False) is False
    assert gate.accept(blink=False) is True


def test_blink_recovery_gate_rejects_only_blink_when_recovery_is_zero():
    gate = BlinkRecoveryGate(recovery_frames=0)

    assert gate.accept(blink=True) is False
    assert gate.accept(blink=False) is True


def test_blink_recovery_gate_can_be_reset():
    gate = BlinkRecoveryGate(recovery_frames=3)
    gate.accept(blink=True)

    gate.reset()

    assert gate.accept(blink=False) is True


def test_blink_effect_triggers_and_counts_down():
    effect = BlinkEffect(duration_frames=3)

    assert effect.active is False

    effect.trigger()

    assert effect.active is True
    assert effect.progress == 1.0
    assert effect.tick() == 2
    assert effect.progress == 2 / 3
    assert effect.tick() == 1
    assert effect.tick() == 0
    assert effect.active is False


def test_blink_effect_ignores_non_positive_duration():
    effect = BlinkEffect(duration_frames=0)

    effect.trigger()

    assert effect.active is False
    assert effect.progress == 0.0
