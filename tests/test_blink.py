from eye_mouse_control.blink import BlinkDetector


def test_blink_fires_once_after_short_closed_then_open_sequence():
    detector = BlinkDetector(
        open_ear_baseline=0.30,
        closed_ratio=0.70,
        min_closed_ms=60,
        max_closed_ms=700,
        cooldown_ms=300,
    )

    assert detector.update(ear=0.30, timestamp_ms=0, tracking_confidence=1.0) is False
    assert detector.update(ear=0.18, timestamp_ms=100, tracking_confidence=1.0) is False

    assert detector.update(ear=0.31, timestamp_ms=210, tracking_confidence=1.0) is True
    assert detector.update(ear=0.31, timestamp_ms=220, tracking_confidence=1.0) is False


def test_blink_cooldown_suppresses_duplicate_clicks():
    detector = BlinkDetector(
        open_ear_baseline=0.30,
        closed_ratio=0.70,
        min_closed_ms=60,
        max_closed_ms=700,
        cooldown_ms=300,
    )

    detector.update(ear=0.18, timestamp_ms=100, tracking_confidence=1.0)
    assert detector.update(ear=0.31, timestamp_ms=200, tracking_confidence=1.0) is True

    detector.update(ear=0.18, timestamp_ms=260, tracking_confidence=1.0)

    assert detector.update(ear=0.31, timestamp_ms=340, tracking_confidence=1.0) is False


def test_low_confidence_never_fires_blink():
    detector = BlinkDetector(open_ear_baseline=0.30)

    detector.update(ear=0.10, timestamp_ms=100, tracking_confidence=0.2)

    assert detector.update(ear=0.31, timestamp_ms=220, tracking_confidence=0.2) is False
