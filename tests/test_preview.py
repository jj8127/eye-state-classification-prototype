import numpy as np
import pytest

from eye_mouse_control.preview import bgr_frame_to_ppm_data


def test_bgr_frame_to_ppm_data_returns_binary_ppm_header_and_rgb_payload():
    frame = np.array([[[0, 0, 255], [0, 255, 0]]], dtype=np.uint8)

    data = bgr_frame_to_ppm_data(frame, max_size=(2, 1))

    assert data.startswith(b"P6\n2 1\n255\n")
    assert data.endswith(bytes([255, 0, 0, 0, 255, 0]))


def test_bgr_frame_to_ppm_data_resizes_to_fit_max_size():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    data = bgr_frame_to_ppm_data(frame, max_size=(50, 50))

    assert data.startswith(b"P6\n50 25\n255\n")


def test_bgr_frame_to_ppm_data_rejects_invalid_frame_shape():
    with pytest.raises(ValueError, match="BGR"):
        bgr_frame_to_ppm_data(np.zeros((10, 10), dtype=np.uint8), max_size=(50, 50))
