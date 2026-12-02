"""Launch MoveIt FollowJointTrajectory bridge."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg = get_package_share_directory("robolang_ros2")
    default_config = os.path.join(pkg, "config", "moveit_params.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=default_config),
        DeclareLaunchArgument(
            "action_name",
            default_value="/joint_trajectory_controller/follow_joint_trajectory",
        ),
        Node(
            package="robolang_ros2",
            executable="moveit_bridge",
            name="robolang_moveit_bridge",
            output="screen",
            parameters=[
                LaunchConfiguration("config"),
                {"action_name": LaunchConfiguration("action_name")},
            ],
        ),
    ])
