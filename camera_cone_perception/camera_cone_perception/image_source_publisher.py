"""Fake ZED publisher for testing without the camera.

Publishes a video file, an image folder (e.g. fsoco-dataset-yolo/test/images)
or a single image as /zed/left/image_rect_color + /zed/left/camera_info, using
the same QoS (sensor data) and encoding (bgra8) as the ZED ROS 2 wrapper.

Publish faster than the detector runs (default 30 Hz) to exercise the
frame-dropping logic.
"""

import math
from pathlib import Path
from typing import Iterator, List, Optional

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from camera_cone_perception.image_conversions import bgr_to_imgmsg

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


def list_files(folder: Path, exts) -> List[Path]:
    return sorted(p for p in folder.rglob('*') if p.suffix.lower() in exts)


def _read_images(paths: List[Path]) -> Iterator[np.ndarray]:
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            yield img


def _read_video(path: Path) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video {path}')
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                return
            yield img
    finally:
        cap.release()


def make_camera_info(width: int, height: int, hfov_deg: float, frame_id: str) -> CameraInfo:
    """Pinhole intrinsics from a horizontal FOV (no distortion: image is 'rectified')."""
    fx = 0.5 * width / math.tan(math.radians(hfov_deg) / 2.0)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    info = CameraInfo()
    info.header.frame_id = frame_id
    info.width, info.height = width, height
    info.distortion_model = 'plumb_bob'
    info.d = [0.0] * 5
    info.k = [fx, 0.0, cx, 0.0, fx, cy, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [fx, 0.0, cx, 0.0, 0.0, fx, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return info


class ImageSourcePublisher(Node):

    def __init__(self):
        super().__init__('image_source_publisher')
        self.declare_parameter('source', '')
        self.declare_parameter('rate_hz', 30.0)
        self.declare_parameter('loop', True)
        self.declare_parameter('encoding', 'bgra8')
        self.declare_parameter('width', 1280)   # 0 keeps the source size
        self.declare_parameter('frame_id', 'zed_left_camera_optical_frame')
        self.declare_parameter('hfov_deg', 90.0)
        # >0: decode/resize/convert the first N frames once and replay them from
        # RAM. Keeps the fake camera's CPU load low (like a real driver on
        # another machine) so detector timings are not distorted. ~3.7 MB/frame.
        self.declare_parameter('preload_frames', 0)
        self.declare_parameter('image_topic', '/zed/left/image_rect_color')
        self.declare_parameter('camera_info_topic', '/zed/left/camera_info')

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.source = Path(gp('source')).expanduser()
        self.loop = bool(gp('loop'))
        self.encoding = gp('encoding')
        self.width = int(gp('width'))
        self.frame_id = gp('frame_id')
        self.hfov = float(gp('hfov_deg'))

        if not str(gp('source')) or not self.source.exists():
            raise FileNotFoundError(f"Parameter 'source' must be a video, image or folder: {self.source}")

        self.image_pub = self.create_publisher(Image, gp('image_topic'), qos_profile_sensor_data)
        self.info_pub = self.create_publisher(CameraInfo, gp('camera_info_topic'), qos_profile_sensor_data)
        self.frames = self._frame_iter()
        self.cache: Optional[List[Image]] = None
        if int(gp('preload_frames')) > 0:
            self.cache = self._preload(int(gp('preload_frames')))
        self.camera_info: Optional[CameraInfo] = None
        self.count = 0
        self.create_timer(1.0 / float(gp('rate_hz')), self._tick)
        self.get_logger().info(
            f"Publishing {self.source} at {gp('rate_hz')} Hz as {self.encoding} on {gp('image_topic')}")

    def _frame_iter(self) -> Iterator[np.ndarray]:
        """Image file, video file, or folder of images (or of videos)."""
        src = self.source
        while True:
            if src.is_dir():
                images = list_files(src, IMAGE_EXTS)
                videos = [] if images else list_files(src, VIDEO_EXTS)
                if not images and not videos:
                    raise FileNotFoundError(f'No images or videos in {src}')
                yield from _read_images(images)
                for v in videos:
                    yield from _read_video(v)
            elif src.suffix.lower() in IMAGE_EXTS:
                yield from _read_images([src])
            else:
                yield from _read_video(src)
            if not self.loop:
                return

    def _resize(self, img: np.ndarray) -> np.ndarray:
        if self.width <= 0 or img.shape[1] == self.width:
            return img
        h = int(round(img.shape[0] * self.width / img.shape[1]))
        return cv2.resize(img, (self.width, h), interpolation=cv2.INTER_AREA)

    def _build_msg(self, img: np.ndarray) -> Image:
        msg = bgr_to_imgmsg(self._resize(img), encoding=self.encoding)
        msg.header.frame_id = self.frame_id
        return msg

    def _preload(self, n: int) -> List[Image]:
        msgs = []
        for img in self.frames:
            msgs.append(self._build_msg(img))
            if len(msgs) >= n:
                break
        if not msgs:
            raise FileNotFoundError(f'No frames could be read from {self.source}')
        self.get_logger().info(f'Preloaded {len(msgs)} frames into RAM, replaying in a loop')
        return msgs

    def _tick(self):
        stamp = self.get_clock().now().to_msg()
        if self.cache is not None:
            msg = self.cache[self.count % len(self.cache)]
        else:
            img = next(self.frames, None)
            if img is None:
                self.get_logger().info(f'Source finished after {self.count} frames')
                raise SystemExit
            msg = self._build_msg(img)
        msg.header.stamp = stamp

        h, w = msg.height, msg.width
        if self.camera_info is None or (self.camera_info.width, self.camera_info.height) != (w, h):
            self.camera_info = make_camera_info(w, h, self.hfov, self.frame_id)
        self.camera_info.header.stamp = stamp

        self.image_pub.publish(msg)
        self.info_pub.publish(self.camera_info)
        self.count += 1


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ImageSourcePublisher()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        for fn in ((node.destroy_node,) if node is not None else ()) + (
                (rclpy.shutdown,) if rclpy.ok() else ()):
            try:  # a second SIGINT during cleanup must not print a traceback
                fn()
            except (KeyboardInterrupt, ExternalShutdownException):
                pass


if __name__ == '__main__':
    main()
