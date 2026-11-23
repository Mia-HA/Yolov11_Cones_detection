"""Debug-image drawing helpers."""

import hashlib
from typing import Iterable, Tuple

import cv2
import numpy as np

Color = Tuple[int, int, int]


def class_color(name: str) -> Color:
    """BGR colour for a class name. Derived from the name, not a class index,
    so it keeps working if the model's class order changes."""
    n = name.lower()
    if 'blue' in n:
        return (255, 80, 0)
    if 'yellow' in n:
        return (0, 230, 255)
    if 'orange' in n and ('large' in n or 'big' in n):
        return (0, 90, 255)
    if 'orange' in n:
        return (0, 165, 255)
    if 'unknown' in n or 'other' in n:
        return (180, 180, 180)
    digest = hashlib.md5(name.encode('utf-8')).digest()
    return (64 + digest[0] % 192, 64 + digest[1] % 192, 64 + digest[2] % 192)


def draw_detections(
    image: np.ndarray,
    detections: Iterable[Tuple[float, float, float, float, float, str]],
    status_text: str = '',
) -> np.ndarray:
    """Draw (x1, y1, x2, y2, conf, class_name) boxes on a copy of ``image``."""
    out = image.copy()
    h, w = out.shape[:2]
    scale = max(0.4, min(1.0, w / 1600.0))
    thickness = max(1, int(round(2 * scale)))

    for x1, y1, x2, y2, conf, name in detections:
        color = class_color(name)
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(out, p1, p2, color, thickness)
        label = f'{name} {conf:.2f}'
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, 1)
        ty = max(th + base, p1[1])
        cv2.rectangle(out, (p1[0], ty - th - base), (p1[0] + tw, ty), color, -1)
        cv2.putText(out, label, (p1[0], ty - base), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7 * scale, (0, 0, 0), 1, cv2.LINE_AA)

    if status_text:
        (tw, th), base = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 1)
        cv2.rectangle(out, (0, 0), (tw + 12, th + base + 12), (0, 0, 0), -1)
        cv2.putText(out, status_text, (6, th + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out
