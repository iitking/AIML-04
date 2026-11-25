"""ROS 2 launch file for the perception pipeline."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="autonomous_perception",
            executable="perception_node",
            name="autonomous_perception_node",
            output="screen",
            parameters=[{
                "weights_path": "yolov8n.pt",
                "depth_model": "MiDaS_small",
                "device": "auto",
                "image_topic": "/carla/ego_vehicle/camera/rgb/front/image_color"
            }]
        )
    ])
