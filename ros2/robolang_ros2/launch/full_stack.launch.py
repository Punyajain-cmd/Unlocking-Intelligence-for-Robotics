"""
Full stack launch (documentation / template).

Terminal 1 — robot + ros2_control + MoveIt (your robot bringup):
  ros2 launch ur_moveit_config ur_moveit.launch.py

Terminal 2 — relay OR moveit bridge:
  ros2 launch robolang_ros2 moveit_bridge.launch.py

Terminal 3 — RoboLang policy (from repo root):
  python robot_connect.py run --robot ur5 --ros2 --command "Pick up the cup."
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg = get_package_share_directory("robolang_ros2")
    relay_cfg = os.path.join(pkg, "config", "relay_params.yaml")
    moveit_cfg = os.path.join(pkg, "config", "moveit_params.yaml")

    use_moveit = LaunchConfiguration("use_moveit", default="true")

    relay_node = Node(
        package="robolang_ros2",
        executable="joint_cmd_relay",
        name="robolang_joint_cmd_relay",
        parameters=[relay_cfg],
        condition=None,  # always start relay as fallback
    )

    moveit_node = Node(
        package="robolang_ros2",
        executable="moveit_bridge",
        name="robolang_moveit_bridge",
        parameters=[moveit_cfg],
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_moveit", default_value="true"),
        LogInfo(msg=[
            "RoboLang ROS2 bridge started. Run policy: ",
            "python robot_connect.py run --robot ur5 --ros2 --command '...'",
        ]),
        relay_node,
        moveit_node,
    ])
