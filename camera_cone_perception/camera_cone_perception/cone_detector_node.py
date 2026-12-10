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
* YOLO runs in the MAIN thread (``ConeDetectorNode.run``) while rclpy spins in a
  background thread. This matters: PyTorch's CPU inference is ~1.5x slower and
  uses only ~half of its intra-op threads when ``predict()`` is called from a
  non-main Python thread (measured), which is where a ROS executor callback or
  a worker thread would run it.
  The loop starts the next inference as soon as
  (a) at least 1/``inference_rate_hz`` (clamped to 10-15 Hz) has passed since the
  previous one started and (b) a frame is available, then takes the NEWEST frame.
  Unlike a fixed-phase timer this never waits for a tick after the deadline, so
  there is no extra latency and no lost cycle when inference is close to the
  period. The ROS executor stays free to receive (and discard) frames meanwhile.
* Class labels come from ``model.names``, never from hard-coded indices.
"""

import os
import threading
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from eufs_msgs.msg import BoundingBox, BoundingBoxes
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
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


def auto_cpu_threads(cpu_count: Optional[int] = None) -> int:
    """Default torch CPU threads: half of the cores, at most 4.

    ultralytics would use cpu_count-1 (max 8). On a 4-core machine that starved
    the DDS/rclpy threads that receive the camera frames (measured: only ~8 of 30
    frames/s arrived and the output rate became erratic, 7-11 Hz), while 2 threads
    gave a steady rate and lower latency. The camera driver and DDS need cores too.
    """
    n = cpu_count if cpu_count is not None else (os.cpu_count() or 4)
    return max(1, min(4, n // 2))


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
        self.half = bool(p['half']) and self.device.startswith('cuda')
        trained_imgsz = self.model.overrides.get('imgsz', 640)
        if Path(str(weights)).suffix.lower() != '.pt':
            # Exported models (.onnx, ncnn, ...) have a static input shape (int or
            # [h, w]) fixed at export time: use it as is.
            self.imgsz = trained_imgsz
            if int(p['imgsz']) > 0:
                self.get_logger().warn(
                    f"imgsz={p['imgsz']} ignored: exported model has fixed input {trained_imgsz}")
        elif int(p['imgsz']) > 0:
            self.imgsz = int(p['imgsz'])
        else:
            self.imgsz = int(trained_imgsz if isinstance(trained_imgsz, int) else max(trained_imgsz))
        self.conf = float(p['confidence_threshold'])
        self.iou = float(p['iou_threshold'])
        self.max_det = int(p['max_detections'])
        self.max_frame_age_s = float(p['max_frame_age_s'])
        self.publish_debug = bool(p['publish_debug_image'])
        self.debug_always = bool(p['debug_image_always'])
        self.debug_scale = float(min(1.0, max(0.25, p['debug_image_scale'])))
        self.get_logger().info(
            f'Inference: device={self.device} imgsz={self.imgsz} half={self.half} '
            f'conf={self.conf} iou={self.iou}')
        self._warmup()
        self._apply_cpu_threads(int(p['cpu_threads']))

        # -------------------------------------------------------------- ROS I/O
        self.frames = LatestFrameBuffer()
        self.camera_info: Optional[CameraInfo] = None
        self._size_mismatch_warned = False

        self.create_subscription(
            Image, p['image_topic'], self._on_image, sensor_qos(p['image_queue_depth']))
        self.create_subscription(
            CameraInfo, p['camera_info_topic'], self._on_camera_info,
            qos_profile_sensor_data)

        self.boxes_pub = self.create_publisher(BoundingBoxes, p['detections_topic'], 10)
        self.debug_pub = self.create_publisher(Image, p['debug_image_topic'], 1)

        requested = float(p['inference_rate_hz'])
        self.rate_hz = clamp_rate(requested)
        if self.rate_hz != requested:
            self.get_logger().warn(
                f'inference_rate_hz={requested} outside [{MIN_RATE_HZ}, {MAX_RATE_HZ}] Hz, '
                f'clamped to {self.rate_hz}')

        # ---------------------------------------------------------------- stats
        self._ema_ms = {'convert': None, 'infer': None, 'publish': None}
        self._ema_period_s = None
        self._last_infer_wall = None
        self._started = time.monotonic()
        self._camera_info_warned = False
        self.create_timer(5.0, self._log_stats)

        # --------------------------------------------------------------- worker
        self._stop = threading.Event()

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
            'cpu_threads': (0, 'torch CPU threads (CPU inference only). 0 = auto: half of the cores, max 4'),
            'max_frame_age_s': (0.5, 'Drop frames older than this when inference picks them up. <=0 disables'),
            'publish_debug_image': (True, 'Publish the annotated debug image'),
            'debug_image_scale': (1.0, 'Scale of the debug image (0.25-1.0). 0.5 sends 4x fewer bytes, '
                                       'useful over rqt/X11 and on slow CPUs'),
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

    def _apply_cpu_threads(self, requested: int):
        """Set torch's CPU thread count.

        Must run AFTER the first predict(): ultralytics resets the count to
        cpu_count-1 (max 8) while it sets up the predictor on the first call.
        """
        if not self.device.startswith('cpu'):
            return
        import torch
        torch.set_num_threads(requested if requested > 0 else auto_cpu_threads())
        self.get_logger().info(f'torch CPU threads: {torch.get_num_threads()}')

    def _warmup(self):
        t0 = time.monotonic()
        # 16:9 like the ZED image: ultralytics uses rectangular inference for
        # .pt models, so warm up the same tensor shape the real frames will use.
        if isinstance(self.imgsz, (list, tuple)):
            h, w = int(self.imgsz[0]), int(self.imgsz[1])
        else:
            w = int(self.imgsz)
            h = w * 9 // 16
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        self._predict(dummy)
        self.get_logger().info(f'Warm-up inference took {(time.monotonic() - t0) * 1e3:.0f} ms')

    # -------------------------------------------------------------- callbacks
    def _on_image(self, msg: Image):
        self.frames.put(msg)

    def _on_camera_info(self, msg: CameraInfo):
        self.camera_info = msg

    # ---------------------------------------------------------- inference loop
    def run(self):
        """Blocking inference loop. Call from the main thread (see module docstring)."""
        period = 1.0 / self.rate_hz
        next_start = time.monotonic()
        while not self._stop.is_set() and self.context.ok():
            delay = next_start - time.monotonic()
            if delay > 0 and self._stop.wait(delay):
                break
            frame = self.frames.wait_take(0.25, self.max_frame_age_s)
            if frame is None:
                continue
            start = time.monotonic()
            next_start = start + period
            try:
                self._process(frame.msg)
            except Exception:
                if self._stop.is_set() or not self.context.ok():
                    break  # shutting down: publishing on a dead context is expected to fail
                self.get_logger().error(
                    'Frame skipped, processing failed:\n' + traceback.format_exc(),
                    throttle_duration_sec=5.0)

    def _process(self, msg: Image):
        t0 = time.monotonic()
        try:
            bgr = imgmsg_to_bgr(msg)
        except ValueError as exc:
            self.get_logger().error(f'Cannot convert image: {exc}', throttle_duration_sec=5.0)
            return
        self._check_camera_info(msg)

        t1 = time.monotonic()
        detections = self._predict(bgr)
        t2 = time.monotonic()
        self._update_stats((t1 - t0) * 1e3, (t2 - t1) * 1e3)

        self.boxes_pub.publish(self._to_bounding_boxes(msg, detections))
        if self.publish_debug and (
                self.debug_always or self.debug_pub.get_subscription_count() > 0):
            status = (f'{len(detections)} cones | {self._ema_ms["infer"]:.0f} ms | '
                      f'{self._loop_hz():.1f} Hz | dropped {self.frames.dropped}')
            debug = self._draw_debug(bgr, detections, status)
            self.debug_pub.publish(bgr_to_imgmsg(debug, msg.header))
        self._ema('publish', (time.monotonic() - t2) * 1e3)

    def _draw_debug(self, bgr: np.ndarray, detections: List[Detection], status: str) -> np.ndarray:
        k = self.debug_scale
        if k < 1.0:  # shrink first: drawing and publishing then touch k^2 fewer pixels
            bgr = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            detections = [(x1 * k, y1 * k, x2 * k, y2 * k, c, n) for x1, y1, x2, y2, c, n in detections]
        return draw_detections(bgr, detections, status)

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

    def _ema(self, key: str, value_ms: float, alpha: float = 0.2):
        prev = self._ema_ms[key]
        self._ema_ms[key] = value_ms if prev is None else (1 - alpha) * prev + alpha * value_ms

    def _update_stats(self, convert_ms: float, infer_ms: float):
        now = time.monotonic()
        self._ema('convert', convert_ms)
        self._ema('infer', infer_ms)
        if self._last_infer_wall is not None:
            period = now - self._last_infer_wall
            self._ema_period_s = period if self._ema_period_s is None else (
                0.8 * self._ema_period_s + 0.2 * period)
        self._last_infer_wall = now

    def _loop_hz(self) -> float:
        return 1.0 / self._ema_period_s if self._ema_period_s else 0.0

    def _log_stats(self):
        f = self.frames
        if f.received == 0:
            self.get_logger().info('Waiting for images...')
            return
        e = {k: (v or 0.0) for k, v in self._ema_ms.items()}
        msg = (f'rx={f.received} processed={f.taken} dropped={f.dropped} '
               f'(overwritten={f.dropped_overwritten}, stale={f.dropped_stale}) '
               f'convert={e["convert"]:.1f} infer={e["infer"]:.0f} publish={e["publish"]:.1f} ms '
               f'rate={self._loop_hz():.1f} Hz')
        self.get_logger().info(msg)
        if e['infer'] > 1e3 / self.rate_hz:
            self.get_logger().warn(
                f'Inference ({e["infer"]:.0f} ms) is slower than the '
                f'{self.rate_hz:.0f} Hz budget; lower imgsz or use a GPU',
                throttle_duration_sec=30.0)

    def stop(self):
        """Make :meth:`run` return."""
        self._stop.set()
        self.frames.close()


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = None
    spin_thread = None
    try:
        node = ConeDetectorNode()
        executor = SingleThreadedExecutor()
        executor.add_node(node)

        def spin():
            try:
                executor.spin()
            except (ExternalShutdownException, KeyboardInterrupt):
                pass
            finally:
                node.stop()  # context shut down (Ctrl-C / launch) -> end the main loop

        spin_thread = threading.Thread(target=spin, name='rclpy_spin', daemon=True)
        spin_thread.start()
        node.run()  # YOLO inference in the main thread
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # A second SIGINT (terminal Ctrl-C + the one `ros2 launch` forwards) can
        # arrive while cleaning up: ignore it instead of printing a traceback.
        def quietly(fn, *a):
            try:
                fn(*a)
            except (KeyboardInterrupt, ExternalShutdownException):
                pass
            except Exception:
                pass

        if node is not None:
            quietly(node.stop)
        if executor is not None:
            quietly(executor.shutdown)
        if spin_thread is not None:
            quietly(spin_thread.join, 3.0)
        if node is not None:
            quietly(node.destroy_node)
        if rclpy.ok():
            quietly(rclpy.shutdown)


if __name__ == '__main__':
    main()
