import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'camera_cone_perception'
here = os.path.dirname(os.path.abspath(__file__))

# The trained weights live in the repository root. weights/yolov11_nano.pt is a
# relative symlink to ../../yolov11_nano.pt (colcon only accepts data_files
# inside the package), installed to share/<pkg>/weights so the node finds it at
# runtime without a hard-coded absolute path.
WEIGHTS_LINK = os.path.join('weights', 'yolov11_nano.pt')

data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml', 'requirements.txt']),
    (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
]
if os.path.isfile(os.path.join(here, WEIGHTS_LINK)):  # follows the symlink
    data_files.append((os.path.join('share', package_name, 'weights'), [WEIGHTS_LINK]))

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='TLSeRacing Perception',
    maintainer_email='noreply@example.com',
    description='YOLOv11 cone detection on the ZED camera feed.',
    license='MIT',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'cone_detector = camera_cone_perception.cone_detector_node:main',
            'image_source_publisher = camera_cone_perception.image_source_publisher:main',
            'benchmark_model = camera_cone_perception.benchmark_model:main',
        ],
    },
)
