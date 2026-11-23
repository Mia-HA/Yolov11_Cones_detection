"""Unit tests that need rclpy message types but no running ROS graph or model."""

import numpy as np
import pytest
from sensor_msgs.msg import Image

from camera_cone_perception.cone_detector_node import class_names_from_model, clamp_rate
from camera_cone_perception.frame_buffer import LatestFrameBuffer
from camera_cone_perception.image_conversions import bgr_to_imgmsg, imgmsg_to_bgr
from camera_cone_perception.visualization import class_color, draw_detections
from camera_cone_perception.weights import resolve_weights_path


def _bgr(h=4, w=5):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize('encoding', ['bgr8', 'rgb8', 'bgra8'])
def test_roundtrip(encoding):
    img = _bgr()
    msg = bgr_to_imgmsg(img, encoding=encoding)
    assert msg.encoding == encoding
    assert np.array_equal(imgmsg_to_bgr(msg), img)


def test_rgba_and_padding():
    img = _bgr()
    rgba = np.concatenate([img[:, :, ::-1], np.full((4, 5, 1), 7, np.uint8)], axis=2)
    padded = np.zeros((4, 5 * 4 + 12), np.uint8)  # 12 bytes row padding
    padded[:, :20] = rgba.reshape(4, 20)
    msg = Image(height=4, width=5, encoding='rgba8', step=32)
    msg.data.frombytes(padded.tobytes())
    assert np.array_equal(imgmsg_to_bgr(msg), img)


def test_mono():
    msg = Image(height=2, width=3, encoding='mono8', step=3)
    msg.data.frombytes(bytes(range(6)))
    out = imgmsg_to_bgr(msg)
    assert out.shape == (2, 3, 3) and out[1, 2].tolist() == [5, 5, 5]


def test_unsupported_encoding():
    msg = Image(height=1, width=1, encoding='32FC1', step=4)
    msg.data.frombytes(bytes(4))
    with pytest.raises(ValueError):
        imgmsg_to_bgr(msg)


def test_frame_buffer_keeps_only_newest():
    t = [0.0]
    buf = LatestFrameBuffer(clock=lambda: t[0])
    assert buf.put('a') is False
    assert buf.put('b') is True   # 'a' dropped
    assert buf.put('c') is True   # 'b' dropped
    assert buf.take().msg == 'c'
    assert buf.take() is None     # nothing new -> no re-processing
    assert (buf.received, buf.taken, buf.dropped) == (3, 1, 2)


def test_frame_buffer_drops_stale():
    t = [0.0]
    buf = LatestFrameBuffer(clock=lambda: t[0])
    buf.put('old')
    t[0] = 1.0
    assert buf.take(max_age_s=0.5) is None
    assert buf.dropped_stale == 1
    buf.put('new')
    t[0] = 1.1
    assert buf.take(max_age_s=0.5).msg == 'new'


def test_class_names_dynamic():
    assert class_names_from_model({0: 'blue_cone', 3: 'large_orange_cone'}) == {
        0: 'blue_cone', 3: 'large_orange_cone'}
    assert class_names_from_model(['a', 'b']) == {0: 'a', 1: 'b'}


def test_rate_clamped():
    assert clamp_rate(30) == 15.0
    assert clamp_rate(1) == 10.0
    assert clamp_rate(12) == 12.0


def test_colors_from_names():
    assert class_color('blue_cone') != class_color('yellow_cone')
    assert class_color('orange_cone') != class_color('large_orange_cone')
    assert class_color('something') == class_color('something')
    out = draw_detections(np.zeros((50, 80, 3), np.uint8), [(1, 1, 20, 30, 0.9, 'blue_cone')], 'x')
    assert out.shape == (50, 80, 3) and out.any()


def test_weights_explicit_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_weights_path(str(tmp_path / 'nope.pt'))
    f = tmp_path / 'w.pt'
    f.write_bytes(b'x')
    assert resolve_weights_path(str(f)) == f
