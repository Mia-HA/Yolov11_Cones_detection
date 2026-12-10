# camera_cone_perception

ROS 2 (Humble) node that runs the YOLOv11-nano cone detector (`yolov11_nano.pt`
in the repository root) on the ZED left camera with
[ultralytics](https://github.com/ultralytics/ultralytics).

| | Topic | Type | QoS |
|---|---|---|---|
| in | `/zed/left/image_rect_color` | `sensor_msgs/Image` (bgra8/bgr8/rgb8/mono8) | `qos_profile_sensor_data`, depth 1 |
| in | `/zed/left/camera_info` | `sensor_msgs/CameraInfo` | `qos_profile_sensor_data` |
| out | `/camera/cones_2d` | `eufs_msgs/BoundingBoxes` | reliable, depth 10 |
| out | `/camera/cones_debug_image` | `sensor_msgs/Image` (bgr8) | depth 1 |

## How it works

* **Classes from `model.names`**: `BoundingBox.color` is set to the
  model's class name (`blue_cone`, `yellow_cone`, `orange_cone`,
  `large_orange_cone` for the current weights). No class index is hard-coded,
  so retrained weights with other classes or another class order work as-is.
  Debug colours are also derived from the name.
* **Throttled to 10–15 Hz**: a new inference starts when at least
  `1/inference_rate_hz` (default 12 Hz, clamped to [10, 15]) has passed since the
  previous one started *and* a frame is available. There is no fixed-phase timer,
  so a frame is processed as soon as the deadline passes instead of waiting for the next tick.
* **Only the newest frame is processed**:
  1. the image subscription uses `qos_profile_sensor_data` with history depth 1,
     so DDS itself discards older samples;
  2. the image callback only writes the message into a single-slot buffer.
     A frame that is overwritten before inference takes it is dropped;
  3. frames older than `max_frame_age_s` when inference picks them up are dropped.

  **YOLO runs in the main thread and rclpy spins in a background thread**, so
  new frames keep replacing old ones while the network runs. This is deliberate:
  PyTorch CPU inference called from a non-main Python thread (an executor callback
  or a worker thread) was measured ~1.5x slower, using about half the CPU cores
  (32 ms vs 50 ms, 2.98 vs 1.62 cores for the same `predict()` call).
  Drop counts and per-stage timings (convert / infer / publish) are logged every 5 s.
* `BoundingBoxes.image_header` = header of the processed image (use this stamp
  to sync with other sensors). `header.stamp` = publish time. `BoundingBox.type`
  = `PIXEL`, and `xmin..ymax` are pixels in the input image.
* The debug image (boxes, labels, inference ms, rate, dropped count) is only
  drawn when something subscribes to it.
* No `cv_bridge` dependency. The message buffer is wrapped without a copy and
  converted with `cv2.cvtColor` (bgra8 → bgr8 in ~0.5 ms, was ~4.5 ms with numpy
  indexing), which also avoids the usual numpy/OpenCV ABI clashes between apt
  ROS packages and pip torch.

## Parameters (`config/cone_detector.yaml`)

| name | default | |
|---|---|---|
| `weights_path` | `""` | empty → `yolov11_nano.pt` from the repo root (also `$CONE_DETECTOR_WEIGHTS`). Exported `.onnx` / `*_ncnn_model` work too (class names come from the model; `imgsz` is then fixed by the export) |
| `inference_rate_hz` | `12.0` | clamped to 10–15 Hz |
| `imgsz` | `0` | 0 → training size (1216). **Use 640 on CPU** |
| `device` | `""` | auto: `cuda:0` → `mps` → `cpu` |
| `confidence_threshold` / `iou_threshold` | `0.5` / `0.45` | |
| `image_queue_depth` | `1` | `qos_profile_sensor_data` depth (stock profile: 5) |
| `max_frame_age_s` | `0.5` | |
| `cpu_threads` | `0` | torch CPU threads. 0 = auto: half of the cores, max 4 (see Tuning) |
| `half` | `false` | FP16 (CUDA only) |
| `publish_debug_image` / `debug_image_always` | `true` / `false` | |
| `debug_image_scale` | `1.0` | 0.25–1.0. `0.5` sends 4x fewer bytes (rqt over X11 on a Mac) |

The weights are reached through the relative symlink
`camera_cone_perception/weights/yolov11_nano.pt -> ../../yolov11_nano.pt` and
installed to `share/camera_cone_perception/weights/`. Replace the `.pt` in the
repo root and rebuild to change the model.

## Run with Docker on a Mac (Apple Silicon M1/M2/M3)

Docker on macOS runs a Linux VM, so the container **cannot use the M2 GPU (MPS)**.
Inference runs on the CPU, so use `imgsz:=640`, which is the compose default.
The image builds natively for `linux/arm64`.

From the repository root:

```bash
# 1. Build: ROS 2 Humble + CPU torch + ultralytics + eufs_msgs (first build ~10 min)
docker compose -f docker/docker-compose.yml build

# 2. Self-test without the car. A fake ZED publisher sends a video or image folder
#    at 30 Hz as bgra8 on /zed/left/image_rect_color plus camera_info
TEST_DATA=~/TLSeRacing/fsoco-dataset-yolo/test/images \
  docker compose -f docker/docker-compose.yml --profile test up test
#    (no TEST_DATA: uses runs/detect/predict/test_video.mp4 from this repo)

# 3. In another terminal, inspect the outputs
docker compose -f docker/docker-compose.yml run --rm detector bash -c \
  "ros2 topic hz /camera/cones_2d & ros2 topic echo /camera/cones_2d --once; sleep 6; kill %1"

# 4. Real camera / rosbag (ZED topics on the same ROS_DOMAIN_ID)
docker compose -f docker/docker-compose.yml up detector
```

Compose environment knobs: `IMGSZ` (640), `RATE` (12.0), `DEVICE` (cpu),
`CPU_THREADS`, `TEST_DATA`, `TEST_FILE`, `TEST_RATE`, `TEST_PRELOAD`, `ROS_DOMAIN_ID`.

### Viewing the debug image in rqt_image_view (XQuartz)

1. `brew install --cask xquartz`, open XQuartz → *Settings → Security* →
   enable **Allow connections from network clients**, then log out and back in.
2. Start XQuartz and run `xhost +localhost` in a Mac terminal.
3. `docker compose -f docker/docker-compose.yml --profile gui up rqt`
   It opens `rqt_image_view` on `/camera/cones_debug_image`.

### Playing a rosbag

Mount the bag folder and play it inside the compose network, for example:
`docker compose -f docker/docker-compose.yml run --rm -v ~/bags:/bags detector ros2 bag play /bags/<bag> --loop`

## Build natively (Ubuntu 22.04 + ROS 2 Humble)

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip3 install -r camera_cone_perception/requirements.txt
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://gitlab.com/eufs/eufs_msgs.git
ln -s /path/to/Yolov11_Cones_detection .
cd ~/ros2_ws && colcon build --symlink-install --packages-up-to camera_cone_perception
source install/setup.bash
ros2 launch camera_cone_perception cone_detector.launch.py            # real camera
ros2 launch camera_cone_perception cone_detector.launch.py test_source:=/path/to/video_or_images
ros2 run rqt_image_view rqt_image_view /camera/cones_debug_image
```

## Tests

```bash
cd camera_cone_perception && python3 -m pytest test   # inside a sourced workspace
```

## Tuning on your machine

Run the benchmark. It calls `predict()` from the main thread exactly like the node:

```bash
ros2 run camera_cone_perception benchmark_model --source <video|image|folder> \
    --weights yolov11_nano.pt --imgsz 640 480 320 --threads 1 2 4
```

* **`cpu_threads`**: ultralytics resets torch to `cpu_count-1` threads on the first
  `predict()`, so the node applies `cpu_threads` *after* its warm-up inference.
  On the 4-core test VM, 3 threads starved the DDS/rclpy threads that receive the
  camera (output swung between 7 and 11 Hz); 2 gave a steady rate and lower
  latency. The default (half the cores, max 4) leaves cores for ROS and the camera
  driver. Try more with `cpu_threads:=N` if you have spare cores.
* **`imgsz`**: the biggest lever on a CPU (320: 21 ms, 640: ~50 ms, 1216: ~100 ms
  per frame, below). Smaller means worse detection of far cones: check on your data.
* **Model format**: on the x86 test VM, `.pt`, ONNX and NCNN were within ~10% of
  each other when exported in the camera's 16:9 shape, e.g.
  `yolo export model=yolov11_nano.pt format=onnx imgsz=384,640`. A default square
  export (640x640) is ~1.7x slower because of the padding. The numbers on an
  M-series Mac may differ: measure with `benchmark_model --weights a.pt b.onnx`.
* **`debug_image_scale:=0.5`** if rqt is slow (X11 forwarding).
* **`test_preload:=60`** (launch arg of the fake camera) replays frames from RAM,
  so the fake camera does not steal the CPU from the detector while testing.

## Measured performance (CPU only, 4-vCPU x86 cloud VM, Docker)

1280×700 fake camera at 30 Hz, `inference_rate_hz:=12`, default settings. Numbers are
approximate: this VM's speed varied ±40% between runs, so only interleaved A/B
comparisons are meaningful.

| imgsz | inference / frame | output rate | image → detections latency p50 (max) |
|---|---|---|---|
| 320 | ~21 ms | ~9.5 Hz | 50 ms (100) |
| 640 | ~45–55 ms | ~8.6 Hz | 69 ms (135) |
| 1216 (trained size) | ~104 ms | ~7.8 Hz | 158 ms (331) |

Before/after of the optimisation at imgsz 640 (4 interleaved runs each):

| | previous version | now |
|---|---|---|
| latency p50 / max | 100–123 ms / 199–366 ms | 65–75 ms / 122–135 ms |
| output rate | ~9.0 Hz | ~8.6 Hz (same within noise) |
| bgra8 → bgr8 conversion | 4.5 ms | 0.5 ms |

The output rate on this VM is limited by delivery, not inference: it could pass only
13–15 of the 30 camera frames per second (3.7 MB each) through DDS to the node. It
will not reach 10–15 Hz here. With a real camera driver on a CPU with more cores, or
a GPU (`device:=cuda:0 half:=true` on the Jetson), the 10–15 Hz cap becomes the limit.
When inference is slower than the cap, the node runs as fast as it can and still
processes only the newest frame (it logs a warning).
