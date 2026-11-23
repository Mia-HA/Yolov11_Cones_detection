"""YOLOv11 cone detector node.

Subscribes : /zed/left/image_rect_color  (sensor_msgs/Image)       qos_profile_sensor_data, depth 1
             /zed/left/camera_info       (sensor_msgs/CameraInfo)  qos_profile_sensor_data
Publishes  : /camera/cones_2d            (eufs_msgs/BoundingBoxes)
             /camera/cones_debug_image   (sensor_msgs/Image, bgr8)

Pipeline
--------
* Images use qos_profile_sensor_data (best effort, volatile) with history depth
  1 (``image_queue_depth``), so the middleware already discards older frames.
* The image callback only stores the message in a single-slot buffer
  (LatestFrameBuffer). A newer frame overwrites an unprocessed older one, which
  is counted as dropped. Nothing ever queues up behind inference.
* A timer running at ``inference_rate_hz`` (clamped to 10-15 Hz) takes the newest
  frame and runs YOLO on it. The timer and the subscriptions are in separate
  callback groups of a MultiThreadedExecutor, so frames keep arriving (and
  old ones keep being discarded) while the network is busy.
* Class labels come from ``model.names``, never from hard-coded indices.
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from eufs_msgs.msg import BoundingBox, BoundingBoxes
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from camera_cone_perception.frame_buffer import LatestFrameBuffer
from camera_cone_perception.image_conversions import bgr_to_imgmsg, imgmsg_to_bgr
from camera_cone_perception.visualization import draw_detections
from camera_cone_perception.weights import resolve_weights_path

MIN_RATE_HZ = 10.0
MAX_RATE_HZ = 15.0

Detection = Tuple[float, float, float, float, float, str]


def class_names_from_model(names) -> Dict[int, str]:
    """Normalise ultralytics ``model.names`` (dict or list) to {id: name}."""
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def sensor_qos(depth: int) -> QoSProfile:
    """qos_profile_sensor_data (best effort, volatile) with a custom history depth.

    The stock profile keeps 5 samples. With depth 1 the middleware itself
    discards older frames, so a busy executor never hands us a stale image.
    """
    qos = QoSProfile(depth=qos_profile_sensor_data.depth)
    qos.history = qos_profile_sensor_data.history
    qos.reliability = qos_profile_sensor_data.reliability
    qos.durability = qos_profile_sensor_data.durability
    qos.depth = max(1, int(depth))
    return qos


def fp16_predict_kwargs() -> dict:
    """ultralytics >= 8.4 replaced `half=True` with `quantize=16`."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if 'quantize' in DEFAULT_CFG_DICT:
            return {'quantize': 16}
    except Exception:
        pass
    return {'half': True}


def clamp_rate(rate_hz: float) -> float:
    return float(min(MAX_RATE_HZ, max(MIN_RATE_HZ, rate_hz)))


class ConeDetectorNode(Node):

    def __init__(self):
        super().__init__('cone_detector')

        p = self._declare_parameters()

        # ---------------------------------------------------------------- model
        weights = resolve_weights_path(p['weights_path'])
        self.get_logger().info(f'Loading YOLO weights: {weights}')
        from ultralytics import YOLO  # heavy import, keep it after rclpy init

        self.model = YOLO(str(weights), task='detect')
        self.class_names = class_names_from_model(self.model.names)
        self.get_logger().info(
            'Classes from model.names: '
            + ', '.join(f'{k}={v}' for k, v in sorted(self.class_names.items())))

        self.device = p['device'] or self._auto_device()
        if int(p['cpu_threads']) > 0:
            import torch
            torch.set_num_threads(int(p['cpu_threads']))
        self.half = bool(p['half']) and self.device.startswith('cuda')
        trained_imgsz = self.model.overrides.get('imgsz', 640)
        self.imgsz = int(p['imgsz']) if int(p['imgsz']) > 0 else int(
            trained_imgsz if isinstance(trained_imgsz, int) else max(trained_imgsz))
        self.conf = float(p['confidence_threshold'])
        self.iou = float(p['iou_threshold'])
        self.max_det = int(p['max_detections'])
        self.max_frame_age_s = float(p['max_frame_age_s'])
        self.publish_debug = bool(p['publish_debug_image'])
        self.debug_always = bool(p['debug_image_always'])
        self.get_logger().info(
            f'Inference: device={self.device} imgsz={self.imgsz} half={self.half} '
            f'conf={self.conf} iou={self.iou}')
        self._warmup()

        # -------------------------------------------------------------- ROS I/O
        self.frames = LatestFrameBuffer()
        self.camera_info: Optional[CameraInfo] = None
        self._size_mismatch_warned = False

        io_group = MutuallyExclusiveCallbackGroup()
        infer_group = MutuallyExclusiveCallbackGroup()

        self.create_subscription(
            Image, p['image_topic'], self._on_image, sensor_qos(p['image_queue_depth']),
            callback_group=io_group)
        self.create_subscription(
            CameraInfo, p['camera_info_topic'], self._on_camera_info,
            qos_profile_sensor_data, callback_group=io_group)

        self.boxes_pub = self.create_publisher(BoundingBoxes, p['detections_topic'], 10)
        self.debug_pub = self.create_publisher(Image, p['debug_image_topic'], 1)

        requested = float(p['inference_rate_hz'])
        self.rate_hz = clamp_rate(requested)
        if self.rate_hz != requested:
            self.get_logger().warn(
                f'inference_rate_hz={requested} outside [{MIN_RATE_HZ}, {MAX_RATE_HZ}] Hz, '
                f'clamped to {self.rate_hz}')
        self.timer = self.create_timer(
            1.0 / self.rate_hz, self._on_timer, callback_group=infer_group)

        # ---------------------------------------------------------------- stats
        self._ema_infer_ms = None
        self._ema_period_s = None
        self._last_infer_wall = None
        self._started = time.monotonic()
        self._camera_info_warned = False
        self.create_timer(5.0, self._log_stats, callback_group=io_group)

        self.get_logger().info(
            f"Listening on {p['image_topic']} + {p['camera_info_topic']}, "
            f"publishing {p['detections_topic']} and {p['debug_image_topic']} "
            f'at <= {self.rate_hz:.1f} Hz')

    # ------------------------------------------------------------------ setup
    def _declare_parameters(self) -> dict:
        defaults = {
            'weights_path': ('', 'Path to .pt weights. Empty: yolov11_nano.pt from the repo root.'),
            'image_topic': ('/zed/left/image_rect_color', 'Input image topic'),
            'camera_info_topic': ('/zed/left/camera_info', 'Input camera info topic'),
            'detections_topic': ('/camera/cones_2d', 'Output eufs_msgs/BoundingBoxes'),
            'debug_image_topic': ('/camera/cones_debug_image', 'Output annotated image'),
            'inference_rate_hz': (12.0, f'Inference rate, clamped to [{MIN_RATE_HZ}, {MAX_RATE_HZ}]'),
            'confidence_threshold': (0.5, 'Minimum detection confidence'),
            'iou_threshold': (0.45, 'NMS IoU threshold'),
            'max_detections': (100, 'Max detections per image'),
            'imgsz': (0, 'Inference image size. 0: use the size the model was trained with'),
            'device': ('', "'cpu', 'cuda:0', 'mps'. Empty: auto"),
            'half': (False, 'FP16 inference (CUDA only)'),
            'image_queue_depth': (1, 'History depth of qos_profile_sensor_data for images '
                                     '(stock profile: 5). 1 = middleware keeps only the newest frame'),
            'cpu_threads': (0, 'torch CPU threads, 0 = torch default. Leave a core for ROS callbacks'),
            'max_frame_age_s': (0.5, 'Drop frames older than this when inference picks them up. <=0 disables'),
            'publish_debug_image': (True, 'Publish the annotated debug image'),
            'debug_image_always': (False, 'Draw/publish debug image even without subscribers'),
        }
        values = {}
        for name, (default, desc) in defaults.items():
            self.declare_parameter(name, default, ParameterDescriptor(description=desc))
            values[name] = self.get_parameter(name).value
        return values

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return 'cuda:0'
            if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
                return 'mps'
        except Exception:
            pass
        return 'cpu'

    def _warmup(self):
        t0 = time.monotonic()
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self._predict(dummy)
        self.get_logger().info(f'Warm-up inference took {(time.monotonic() - t0) * 1e3:.0f} ms')

    # -------------------------------------------------------------- callbacks
    def _on_image(self, msg: Image):
        self.frames.put(msg)

    def _on_camera_info(self, msg: CameraInfo):
        self.camera_info = msg

    def _on_timer(self):
        frame = self.frames.take(self.max_frame_age_s)
        if frame is None:
            return
        msg: Image = frame.msg

        try:
            bgr = imgmsg_to_bgr(msg)
        except ValueError as exc:
            self.get_logger().error(f'Cannot convert image: {exc}', throttle_duration_sec=5.0)
            return
        self._check_camera_info(msg)

        t0 = time.monotonic()
        detections = self._predict(bgr)
        infer_ms = (time.monotonic() - t0) * 1e3
        self._update_stats(infer_ms)

        try:
            self.boxes_pub.publish(self._to_bounding_boxes(msg, detections))
            if self.publish_debug and (
                    self.debug_always or self.debug_pub.get_subscription_count() > 0):
                status = (f'{len(detections)} cones | {infer_ms:.0f} ms | '
                          f'{self._loop_hz():.1f} Hz | dropped {self.frames.dropped}')
                debug = draw_detections(bgr, detections, status)
                self.debug_pub.publish(bgr_to_imgmsg(debug, msg.header))
        except Exception:
            # Ctrl-C can invalidate the context while inference is running.
            if self.context.ok():
                raise

    # -------------------------------------------------------------- inference
    def _predict(self, bgr: np.ndarray) -> List[Detection]:
        kwargs = dict(imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                      max_det=self.max_det, device=self.device, verbose=False)
        if self.half:
            kwargs.update(fp16_predict_kwargs())
        result = self.model.predict(source=bgr, **kwargs)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        return [
            (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c),
             self.class_names.get(int(k), f'class_{int(k)}'))
            for b, c, k in zip(xyxy, confs, classes)
        ]

    def _to_bounding_boxes(self, image: Image, detections: List[Detection]) -> BoundingBoxes:
        out = BoundingBoxes()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = image.header.frame_id or (
            self.camera_info.header.frame_id if self.camera_info else '')
        out.image_header = image.header
        for x1, y1, x2, y2, conf, name in detections:
            box = BoundingBox()
            box.color = name
            box.probability = conf
            box.type = BoundingBox.PIXEL
            box.xmin, box.ymin, box.xmax, box.ymax = x1, y1, x2, y2
            out.bounding_boxes.append(box)
        return out

    # ------------------------------------------------------------ diagnostics
    def _check_camera_info(self, image: Image):
        info = self.camera_info
        if info is None:
            if not self._camera_info_warned and time.monotonic() - self._started > 5.0:
                self.get_logger().warn('No CameraInfo received yet; detections are still published')
                self._camera_info_warned = True
            return
        if (info.width, info.height) != (image.width, image.height) and not self._size_mismatch_warned:
            self.get_logger().warn(
                f'CameraInfo size {info.width}x{info.height} != image size '
                f'{image.width}x{image.height}')
            self._size_mismatch_warned = True

    def _update_stats(self, infer_ms: float):
        now = time.monotonic()
        a = 0.2
        self._ema_infer_ms = infer_ms if self._ema_infer_ms is None else (
            (1 - a) * self._ema_infer_ms + a * infer_ms)
        if self._last_infer_wall is not None:
            period = now - self._last_infer_wall
            self._ema_period_s = period if self._ema_period_s is None else (
                (1 - a) * self._ema_period_s + a * period)
        self._last_infer_wall = now

    def _loop_hz(self) -> float:
        return 1.0 / self._ema_period_s if self._ema_period_s else 0.0

    def _log_stats(self):
        f = self.frames
        if f.received == 0:
            self.get_logger().info('Waiting for images...')
            return
        msg = (f'rx={f.received} processed={f.taken} dropped={f.dropped} '
               f'(overwritten={f.dropped_overwritten}, stale={f.dropped_stale}) '
               f'infer={self._ema_infer_ms or 0:.0f} ms rate={self._loop_hz():.1f} Hz')
        self.get_logger().info(msg)
        if self._ema_infer_ms and self._ema_infer_ms > 1e3 / self.rate_hz:
            self.get_logger().warn(
                f'Inference ({self._ema_infer_ms:.0f} ms) is slower than the '
                f'{self.rate_hz:.0f} Hz budget; lower imgsz or use a GPU',
                throttle_duration_sec=30.0)


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = MultiThreadedExecutor(num_threads=3)
    try:
        node = ConeDetectorNode()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()  # stop callbacks before destroying the node
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
