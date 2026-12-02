"""Launch joint_cmd_relay for ros2_control."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg = get_package_share_directory("robolang_ros2")
    default_config = os.path.join(pkg, "config", "relay_params.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=default_config),
        DeclareLaunchArgument("output_mode", default_value="trajectory"),
        Node(
            package="robolang_ros2",
            executable="joint_cmd_relay",
            name="robolang_joint_cmd_relay",
            output="screen",
            parameters=[
                LaunchConfiguration("config"),
                {"output_mode": LaunchConfiguration("output_mode")},
            ],
        ),
    ])
