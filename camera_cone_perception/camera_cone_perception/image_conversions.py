"""sensor_msgs/Image <-> numpy conversion without cv_bridge.

cv_bridge is avoided on purpose: the pip-installed ultralytics/torch stack and
the apt-installed cv_bridge are frequently built against different numpy/OpenCV
ABIs, which is a common source of crashes inside Docker. Only 8-bit encodings
are needed for a colour camera feed. The ZED wrapper publishes ``bgra8``.
"""

import numpy as np
from sensor_msgs.msg import Image

# encoding -> (channels, index order to obtain BGR, or None for mono)
_ENCODINGS = {
    'bgr8': (3, [0, 1, 2]),
    'rgb8': (3, [2, 1, 0]),
    'bgra8': (4, [0, 1, 2]),
    'rgba8': (4, [2, 1, 0]),
    '8uc3': (3, [0, 1, 2]),
    '8uc4': (4, [0, 1, 2]),
    'mono8': (1, None),
    '8uc1': (1, None),
}

SUPPORTED_ENCODINGS = tuple(sorted(_ENCODINGS))


def imgmsg_to_bgr(msg: Image) -> np.ndarray:
    """Convert an 8-bit sensor_msgs/Image to a contiguous HxWx3 BGR array."""
    encoding = msg.encoding.lower()
    if encoding not in _ENCODINGS:
        raise ValueError(
            f"Unsupported image encoding '{msg.encoding}'. "
            f'Supported: {", ".join(SUPPORTED_ENCODINGS)}')
    channels, order = _ENCODINGS[encoding]
    height, width = int(msg.height), int(msg.width)
    row_bytes = width * channels
    step = int(msg.step) if msg.step else row_bytes
    if step < row_bytes:
        raise ValueError(f'Image step {step} is smaller than width*channels {row_bytes}')

    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size < step * height:
        raise ValueError(
            f'Image data has {buf.size} bytes, expected at least {step * height}')

    # Drop any per-row padding, then reshape to HxWxC.
    img = buf[:step * height].reshape(height, step)[:, :row_bytes]
    img = img.reshape(height, width, channels)

    if order is None:
        img = np.repeat(img, 3, axis=2)
    else:
        img = img[:, :, order]
    return np.ascontiguousarray(img)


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
    msg.data.frombytes(out.tobytes())
    return msg
