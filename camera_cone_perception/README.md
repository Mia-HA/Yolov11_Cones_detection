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
* **Throttled to 10–15 Hz**: inference runs on a timer at
  `inference_rate_hz` (default 12, clamped to [10, 15]).
* **Only the newest frame is processed**:
  1. the image subscription uses `qos_profile_sensor_data` with history depth 1,
     so DDS itself discards older samples;
  2. the image callback only writes the message into a single-slot buffer.
     A frame that is overwritten before inference takes it is dropped;
  3. frames older than `max_frame_age_s` when inference picks them up are dropped.

  The subscriptions and the inference timer run in separate callback groups
  of a `MultiThreadedExecutor`, so new frames keep replacing old ones while
  the network runs. Drop counts are logged every 5 s.
* `BoundingBoxes.image_header` = header of the processed image (use this stamp
  to sync with other sensors). `header.stamp` = publish time. `BoundingBox.type`
  = `PIXEL`, and `xmin..ymax` are pixels in the input image.
* The debug image (boxes, labels, inference ms, rate, dropped count) is only
  drawn when something subscribes to it.
* No `cv_bridge` dependency. Conversion is done with numpy, which avoids the
  usual numpy/OpenCV ABI clashes between apt ROS packages and pip torch.

## Parameters (`config/cone_detector.yaml`)

| name | default | |
|---|---|---|
| `weights_path` | `""` | empty → `yolov11_nano.pt` from the repo root (also `$CONE_DETECTOR_WEIGHTS`) |
| `inference_rate_hz` | `12.0` | clamped to 10–15 Hz |
| `imgsz` | `0` | 0 → training size (1216). **Use 640 on CPU** |
| `device` | `""` | auto: `cuda:0` → `mps` → `cpu` |
| `confidence_threshold` / `iou_threshold` | `0.5` / `0.45` | |
| `image_queue_depth` | `1` | `qos_profile_sensor_data` depth (stock profile: 5) |
| `max_frame_age_s` | `0.5` | |
| `cpu_threads` | `0` | torch threads (0 = default). On CPU, leave one core free for ROS |
| `half` | `false` | FP16 (CUDA only) |
| `publish_debug_image` / `debug_image_always` | `true` / `false` | |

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
`CPU_THREADS`, `TEST_DATA`, `TEST_FILE`, `TEST_RATE`, `ROS_DOMAIN_ID`.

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

## Measured performance (CPU only, 4-core x86 cloud VM, Docker)

1280×700 input, 30 Hz fake camera:

| imgsz | inference | output rate | image → detections latency (p50) |
|---|---|---|---|
| 320 | ~38 ms | 10.0 Hz with cap 10, ~14 Hz with cap 15 | ~50 ms |
| 640 | ~61 ms | ~8–10 Hz | ~120 ms |
| 1216 (trained size) | ~131 ms | ~6 Hz | ~200 ms |

When inference is slower than the cap, the node runs as fast as it can and
still processes only the newest frame (it logs a warning). For the full
10–15 Hz at 1216, use a CUDA GPU (e.g. Jetson: `device:=cuda:0 half:=true`).
