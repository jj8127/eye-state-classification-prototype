from __future__ import annotations

import numpy as np


def bgr_frame_to_ppm_data(frame: np.ndarray, max_size: tuple[int, int]) -> bytes:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a BGR frame with shape (height, width, 3).")

    max_width, max_height = max_size
    if max_width <= 0 or max_height <= 0:
        raise ValueError("max_size must contain positive dimensions.")

    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height)
    if scale <= 0:
        raise ValueError("Cannot scale frame to non-positive dimensions.")

    target_width = max(1, int(round(width * scale)))
    target_height = max(1, int(round(height * scale)))

    resized = frame
    if (target_width, target_height) != (width, height):
        import cv2

        resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)

    rgb = resized[:, :, ::-1]
    header = f"P6\n{target_width} {target_height}\n255\n".encode("ascii")
    return header + rgb.tobytes()
