"""sensor_msgs/Image <-> numpy conversion without cv_bridge.

cv_bridge is avoided on purpose: the pip-installed ultralytics/torch stack and
the apt-installed cv_bridge are frequently built against different numpy/OpenCV
ABIs, which is a common source of crashes inside Docker. Only 8-bit encodings
are needed for a colour camera feed. The ZED wrapper publishes ``bgra8``.
"""

import cv2
import numpy as np
from sensor_msgs.msg import Image

# encoding -> (channels, cv2 colour conversion code to BGR, or None if already BGR)
_ENCODINGS = {
    'bgr8': (3, None),
    '8uc3': (3, None),
    'rgb8': (3, cv2.COLOR_RGB2BGR),
    'bgra8': (4, cv2.COLOR_BGRA2BGR),
    '8uc4': (4, cv2.COLOR_BGRA2BGR),
    'rgba8': (4, cv2.COLOR_RGBA2BGR),
    'mono8': (1, cv2.COLOR_GRAY2BGR),
    '8uc1': (1, cv2.COLOR_GRAY2BGR),
}

SUPPORTED_ENCODINGS = tuple(sorted(_ENCODINGS))


def imgmsg_to_bgr(msg: Image) -> np.ndarray:
    """Convert an 8-bit sensor_msgs/Image to a contiguous HxWx3 BGR array.

    The message buffer is wrapped without copying; ``cv2.cvtColor`` then does the
    channel conversion in one SIMD pass (about 5x faster than numpy indexing).
    """
    encoding = msg.encoding.lower()
    if encoding not in _ENCODINGS:
        raise ValueError(
            f"Unsupported image encoding '{msg.encoding}'. "
            f'Supported: {", ".join(SUPPORTED_ENCODINGS)}')
    channels, code = _ENCODINGS[encoding]
    height, width = int(msg.height), int(msg.width)
    row_bytes = width * channels
    step = int(msg.step) if msg.step else row_bytes
    if step < row_bytes:
        raise ValueError(f'Image step {step} is smaller than width*channels {row_bytes}')

    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size < step * height:
        raise ValueError(
            f'Image data has {buf.size} bytes, expected at least {step * height}')

    rows = buf[:step * height].reshape(height, step)
    if step != row_bytes:  # drop per-row padding (rare)
        rows = np.ascontiguousarray(rows[:, :row_bytes])
    img = rows.reshape(height, width, channels)

    if code is None:
        return np.ascontiguousarray(img)
    return cv2.cvtColor(img, code)


def bgr_to_imgmsg(img: np.ndarray, header=None, encoding: str = 'bgr8') -> Image:
    """Convert an HxWx3 BGR array to sensor_msgs/Image (bgr8/rgb8/bgra8)."""
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError('Expected an HxWx3 uint8 BGR image')
    if encoding == 'bgr8':
        out = img
    elif encoding == 'rgb8':
        out = img[:, :, ::-1]
    elif encoding == 'bgra8':
        alpha = np.full(img.shape[:2] + (1,), 255, dtype=np.uint8)
        out = np.concatenate([img, alpha], axis=2)
    else:
        raise ValueError(f"Unsupported output encoding '{encoding}'")
    out = np.ascontiguousarray(out)

    msg = Image()
    if header is not None:
        msg.header = header
    msg.height, msg.width = int(out.shape[0]), int(out.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(out.shape[1] * out.shape[2])
    # array.array.frombytes is O(1) python work; assigning `bytes` directly
    # makes rosidl validate every element in python (very slow for images).
    msg.data.frombytes(memoryview(out).cast('B'))
    return msg
