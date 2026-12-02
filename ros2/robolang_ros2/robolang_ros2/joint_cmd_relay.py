#!/usr/bin/env python3
"""
joint_cmd_relay.py
──────────────────
Relay RoboLang policy output to ros2_control trajectory controllers.

Subscribes
  /robolang/joint_cmd          sensor_msgs/JointState  (from robot_connect / EdgeRuntime)

Publishes (select via parameter `output_mode`)
  trajectory  → /joint_trajectory_controller/joint_trajectory  (trajectory_msgs/JointTrajectory)
  position    → /forward_position_controller/commands           (std_msgs/Float64MultiArray)
  joint_group → /position_controllers/joint_trajectory         (alias for some stacks)

Usage
─────
  ros2 run robolang_ros2 joint_cmd_relay --ros-args \\
    -p output_mode:=trajectory \\
    -p joint_names:="['shoulder_pan_joint','shoulder_lift_joint',...]"
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from std_msgs.msg import Float64MultiArray
from builtin_interfaces.msg import Duration


class JointCmdRelay(Node):
    def __init__(self):
        super().__init__("robolang_joint_cmd_relay")

        self.declare_parameter("input_topic", "/robolang/joint_cmd")
        self.declare_parameter("trajectory_topic", "/joint_trajectory_controller/joint_trajectory")
        self.declare_parameter("position_topic", "/forward_position_controller/commands")
        self.declare_parameter("output_mode", "trajectory")  # trajectory | position
        self.declare_parameter("joint_names", [
            "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
        ])
        self.declare_parameter("trajectory_time_s", 0.1)
        self.declare_parameter("rate_limit_hz", 50.0)

        self._joint_names = list(self.get_parameter("joint_names").value)
        self._mode = self.get_parameter("output_mode").value
        self._traj_time = float(self.get_parameter("trajectory_time_s").value)
        in_topic = self.get_parameter("input_topic").value

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._traj_pub = self.create_publisher(
            JointTrajectory,
            self.get_parameter("trajectory_topic").value,
            10,
        )
        self._pos_pub = self.create_publisher(
            Float64MultiArray,
            self.get_parameter("position_topic").value,
            10,
        )

        self.create_subscription(JointState, in_topic, self._on_joint_cmd, qos)
        self.get_logger().info(
            f"Relay active: {in_topic} -> mode={self._mode} "
            f"joints={self._joint_names}"
        )

    def _on_joint_cmd(self, msg: JointState):
        positions = self._align_positions(msg)
        if positions is None:
            return

        if self._mode == "position":
            out = Float64MultiArray()
            out.data = positions
            self._pos_pub.publish(out)
        else:
            traj = JointTrajectory()
            traj.joint_names = list(self._joint_names)
            pt = JointTrajectoryPoint()
            pt.positions = positions
            pt.time_from_start = Duration(
                sec=int(self._traj_time),
                nanosec=int((self._traj_time % 1) * 1e9),
            )
            traj.points = [pt]
            self._traj_pub.publish(traj)

    def _align_positions(self, msg: JointState):
        """Map incoming JointState to ordered joint_names list."""
        if msg.name and msg.position:
            name_to_pos = dict(zip(msg.name, msg.position))
            try:
                return [float(name_to_pos[n]) for n in self._joint_names]
            except KeyError:
                self.get_logger().warn(
                    f"Joint name mismatch. Got {msg.name}, expected {self._joint_names}",
                    throttle_duration_sec=5.0,
                )
        if len(msg.position) >= len(self._joint_names):
            return [float(p) for p in msg.position[: len(self._joint_names)]]
        return None


def main(args=None):
    rclpy.init(args=args)
    node = JointCmdRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
