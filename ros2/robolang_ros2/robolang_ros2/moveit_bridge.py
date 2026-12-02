#!/usr/bin/env python3
"""
moveit_bridge.py
────────────────
Forward RoboLang /robolang/joint_cmd to a MoveIt 2 trajectory controller
via FollowJointTrajectory action (control_msgs).

Requires
  • moveit_configs / ros2_control running for your robot
  • Action server: typically
    /joint_trajectory_controller/follow_joint_trajectory

Usage
─────
  ros2 run robolang_ros2 moveit_bridge --ros-args \\
    -p action_name:=/joint_trajectory_controller/follow_joint_trajectory
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import JointState
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration


class MoveItBridge(Node):
    def __init__(self):
        super().__init__("robolang_moveit_bridge")

        self.declare_parameter("input_topic", "/robolang/joint_cmd")
        self.declare_parameter(
            "action_name",
            "/joint_trajectory_controller/follow_joint_trajectory",
        )
        self.declare_parameter("joint_names", [
            "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
        ])
        self.declare_parameter("segment_duration_s", 0.15)
        self.declare_parameter("max_pending_goals", 1)

        self._joint_names = list(self.get_parameter("joint_names").value)
        self._duration = float(self.get_parameter("segment_duration_s").value)
        self._pending = 0
        self._max_pending = int(self.get_parameter("max_pending_goals").value)

        action_name = self.get_parameter("action_name").value
        self._client = ActionClient(self, FollowJointTrajectory, action_name)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(
            JointState,
            self.get_parameter("input_topic").value,
            self._on_cmd,
            qos,
        )
        self.get_logger().info(f"MoveIt bridge waiting for action: {action_name}")

    def _on_cmd(self, msg: JointState):
        if self._pending >= self._max_pending:
            return
        if not self._client.wait_for_server(timeout_sec=0.05):
            self.get_logger().warn("Action server not ready", throttle_duration_sec=5.0)
            return

        positions = self._positions(msg)
        if positions is None:
            return

        traj = JointTrajectory()
        traj.joint_names = self._joint_names
        pt = JointTrajectoryPoint()
        pt.positions = positions
        pt.time_from_start = Duration(
            sec=int(self._duration),
            nanosec=int((self._duration % 1) * 1e9),
        )
        traj.points = [pt]

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj

        self._pending += 1
        future = self._client.send_goal_async(goal)
        future.add_done_callback(self._goal_response_cb)

    def _goal_response_cb(self, future):
        self._pending = max(0, self._pending - 1)
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn("Trajectory goal rejected")

    def _positions(self, msg: JointState):
        if msg.name and msg.position:
            m = dict(zip(msg.name, msg.position))
            try:
                return [float(m[n]) for n in self._joint_names]
            except KeyError:
                pass
        if len(msg.position) >= len(self._joint_names):
            return [float(p) for p in msg.position[: len(self._joint_names)]]
        return None


def main(args=None):
    rclpy.init(args=args)
    node = MoveItBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
