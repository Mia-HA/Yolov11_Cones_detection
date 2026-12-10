"""Launch the YOLOv11 cone detector.

  ros2 launch camera_cone_perception cone_detector.launch.py
  ros2 launch camera_cone_perception cone_detector.launch.py imgsz:=640 device:=cpu

Test without the camera (fake ZED publisher from a video / image folder):
  ros2 launch camera_cone_perception cone_detector.launch.py \
      test_source:=/path/to/fsoco-dataset-yolo/test/images
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('camera_cone_perception')
    default_params = os.path.join(pkg, 'config', 'cone_detector.yaml')

    args = [
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('weights_path', default_value='',
                              description='Empty: yolov11_nano.pt from the repo root'),
        DeclareLaunchArgument('imgsz', default_value='0',
                              description='0: training size (1216). 640 is faster on CPU'),
        DeclareLaunchArgument('device', default_value='', description='cpu | cuda:0 | mps | empty=auto'),
        DeclareLaunchArgument('inference_rate_hz', default_value='12.0'),
        DeclareLaunchArgument('cpu_threads', default_value='0',
                              description='torch CPU threads, 0 = default'),
        DeclareLaunchArgument('confidence_threshold', default_value='0.5'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('test_source', default_value='',
                              description='Video/image/folder to publish as a fake ZED feed'),
        DeclareLaunchArgument('test_rate_hz', default_value='30.0'),
        DeclareLaunchArgument('test_preload', default_value='0',
                              description='>0: replay this many pre-decoded frames from RAM '
                                          '(low-CPU fake camera, ~3.7 MB per frame)'),
        DeclareLaunchArgument('test_width', default_value='1280',
                              description='Resize fake camera frames to this width (0 = keep)'),
    ]

    lc = LaunchConfiguration
    detector = Node(
        package='camera_cone_perception',
        executable='cone_detector',
        name='cone_detector',
        output='screen',
        emulate_tty=True,
        parameters=[
            lc('params_file'),
            {
                'weights_path': lc('weights_path'),
                'imgsz': lc('imgsz'),
                'device': lc('device'),
                'inference_rate_hz': lc('inference_rate_hz'),
                'cpu_threads': lc('cpu_threads'),
                'confidence_threshold': lc('confidence_threshold'),
                'use_sim_time': lc('use_sim_time'),
            },
        ],
    )

    fake_camera = Node(
        package='camera_cone_perception',
        executable='image_source_publisher',
        name='image_source_publisher',
        output='screen',
        parameters=[{'source': lc('test_source'), 'rate_hz': lc('test_rate_hz'),
                     'width': lc('test_width'),
                     'preload_frames': lc('test_preload')}],
        condition=IfCondition(PythonExpression(["'", lc('test_source'), "' != ''"])),
    )

    return LaunchDescription(args + [detector, fake_camera])
