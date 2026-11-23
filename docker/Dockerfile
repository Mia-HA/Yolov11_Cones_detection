# ROS 2 Humble + ultralytics image for camera_cone_perception.
# Multi-arch: builds natively on Apple Silicon (linux/arm64) and on x86_64.
#
#   docker compose -f docker/docker-compose.yml build      (from the repo root)
#
# Build context = repository root (see .dockerignore).

ARG ROS_DISTRO=humble
ARG BASE_IMAGE=ros:${ROS_DISTRO}-ros-base
FROM ${BASE_IMAGE}

ARG ROS_DISTRO=humble
# rqt_image_view for viewing /camera/cones_debug_image (needs X11, see README)
ARG INSTALL_GUI=true
# CPU wheels: no CUDA download. Use https://download.pytorch.org/whl/cu121 on a
# CUDA machine, or https://pypi.org/simple for the default PyPI wheel.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG EUFS_MSGS_REPO=https://gitlab.com/eufs/eufs_msgs.git
ARG EUFS_MSGS_REF=master

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    ROS_DISTRO=${ROS_DISTRO} \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-pip git libgl1 libglib2.0-0 \
 && if [ "$INSTALL_GUI" = "true" ]; then \
      apt-get install -y --no-install-recommends ros-${ROS_DISTRO}-rqt-image-view ; \
    fi \
 && rm -rf /var/lib/apt/lists/*

# Python deps (own layer so code changes don't reinstall torch)
COPY camera_cone_perception/requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX_URL} \
 && pip3 install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /ros2_ws

# eufs_msgs (BoundingBox / BoundingBoxes) from the EUFS GitLab
RUN git clone --depth 1 --branch ${EUFS_MSGS_REF} ${EUFS_MSGS_REPO} src/eufs_msgs \
 && . /opt/ros/${ROS_DISTRO}/setup.sh \
 && colcon build --packages-select eufs_msgs --cmake-args -DBUILD_TESTING=OFF \
 && rm -rf build log

# This repo: package + yolov11_nano.pt in the repo root
COPY . src/Yolov11_Cones_detection
RUN . /opt/ros/${ROS_DISTRO}/setup.sh \
 && colcon build --symlink-install --packages-select camera_cone_perception

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ros2", "launch", "camera_cone_perception", "cone_detector.launch.py"]
