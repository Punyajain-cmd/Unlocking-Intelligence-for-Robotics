"""
sensors/ros2_bridge.py
──────────────────────
ROS 2 sensor bridge for real robot deployment.

Subscribes to standard ROS 2 topics and exposes them through SensorHub callbacks.
Works when `rclpy` is installed (ROS 2 Humble / Jazzy on Linux, or Windows with ROS2).

Configure topics in deploy/ros2_manifest.yaml or robot_manifest.yaml under `ros2:`.

Standard topic defaults
───────────────────────
  camera   → /camera/color/image_raw   (sensor_msgs/Image)
  lidar    → /scan                      (sensor_msgs/LaserScan)
  tactile  → /tactile/forces            (std_msgs/Float32MultiArray)
  thermal  → /thermal/image             (sensor_msgs/Image, mono)
  proprio  → /joint_states              (sensor_msgs/JointState)
  command  → /robolang/command          (std_msgs/String)  optional
  action   → /robolang/joint_cmd        (sensor_msgs/JointState) published
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Optional

import numpy as np

_ROS2_AVAILABLE = False
_rclpy = None
_Node = None

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    _ROS2_AVAILABLE = True
    _rclpy = rclpy
    _Node = Node
except ImportError:
    pass


def ros2_available() -> bool:
    return _ROS2_AVAILABLE


def _imgmsg_to_rgb(msg) -> Optional[np.ndarray]:
    """Convert sensor_msgs/Image to RGB uint8 (H, W, 3)."""
    try:
        from cv_bridge import CvBridge
        bridge = CvBridge()
        if msg.encoding in ("rgb8", "bgr8"):
            cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            return cv_img
        cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if len(cv_img.shape) == 2:
            return np.stack([cv_img] * 3, axis=-1)
        if cv_img.shape[2] == 3:
            return cv_img
        return cv_img[..., :3]
    except Exception:
        pass
    # Manual decode (no cv_bridge)
    h, w = msg.height, msg.width
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.encoding == "rgb8":
        return data.reshape(h, w, 3)
    if msg.encoding == "bgr8":
        img = data.reshape(h, w, 3)
        return img[..., ::-1]
    if msg.encoding in ("mono8", "8UC1"):
        g = data.reshape(h, w)
        return np.stack([g, g, g], axis=-1)
    return None


def _scan_to_bev(scan_msg, size: int = 64) -> np.ndarray:
    """LaserScan → 2D BEV grid for lidar encoder."""
    ranges = np.array(scan_msg.ranges, dtype=np.float32)
    ranges = np.nan_to_num(ranges, nan=scan_msg.range_max, posinf=scan_msg.range_max)
    ranges = np.clip(ranges, scan_msg.range_min, scan_msg.range_max)
    n = len(ranges)
    if n == 0:
        return np.zeros((size, size), dtype=np.float32)
    # Polar → simple 2D histogram
    angles = np.linspace(scan_msg.angle_min, scan_msg.angle_max, n)
    bev = np.zeros((size, size), dtype=np.float32)
    cx, cy = size // 2, size // 2
    scale = (size / 2 - 2) / max(scan_msg.range_max, 0.1)
    for r, a in zip(ranges, angles):
        x = int(cx + r * scale * np.cos(a))
        y = int(cy + r * scale * np.sin(a))
        if 0 <= x < size and 0 <= y < size:
            bev[y, x] = 1.0 - r / max(scan_msg.range_max, 0.1)
    return bev


if _ROS2_AVAILABLE:

    class RoboLangROS2Node(_Node):
        """ROS 2 node that caches latest sensor messages."""

        def __init__(self, topics: Dict[str, str], proprio_dim: int = 7):
            super().__init__("robolang_sensor_bridge")
            qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self._lock = threading.Lock()
            self._camera: Optional[np.ndarray] = None
            self._lidar: Optional[np.ndarray] = None
            self._tactile: Optional[np.ndarray] = None
            self._thermal: Optional[np.ndarray] = None
            self._proprio: Optional[np.ndarray] = None
            self._proprio_dim = proprio_dim
            self._joint_cmd_pub = None

            from sensor_msgs.msg import Image, LaserScan, JointState
            from std_msgs.msg import Float32MultiArray, String

            cam_topic = topics.get("camera", "/camera/color/image_raw")
            self.create_subscription(Image, cam_topic, self._on_camera, qos)

            lidar_topic = topics.get("lidar", "/scan")
            self.create_subscription(LaserScan, lidar_topic, self._on_lidar, qos)

            tact_topic = topics.get("tactile", "/tactile/forces")
            self.create_subscription(Float32MultiArray, tact_topic, self._on_tactile, qos)

            therm_topic = topics.get("thermal", "/thermal/image")
            self.create_subscription(Image, therm_topic, self._on_thermal, qos)

            js_topic = topics.get("joint_states", "/joint_states")
            self.create_subscription(JointState, js_topic, self._on_joint_states, qos)

            cmd_out = topics.get("joint_cmd", "/robolang/joint_cmd")
            self._joint_cmd_pub = self.create_publisher(JointState, cmd_out, 10)

            self.get_logger().info(
                f"RoboLang bridge listening: cam={cam_topic} lidar={lidar_topic}"
            )

        def _on_camera(self, msg):
            rgb = _imgmsg_to_rgb(msg)
            if rgb is not None:
                try:
                    import cv2
                    rgb = cv2.resize(rgb, (224, 224))
                except Exception:
                    pass
                with self._lock:
                    self._camera = rgb

        def _on_lidar(self, msg):
            bev = _scan_to_bev(msg)
            with self._lock:
                self._lidar = bev

        def _on_tactile(self, msg):
            arr = np.array(msg.data, dtype=np.float32)
            with self._lock:
                self._tactile = arr

        def _on_thermal(self, msg):
            img = _imgmsg_to_rgb(msg)
            if img is not None:
                gray = img.mean(axis=-1).astype(np.float32) / 255.0
                with self._lock:
                    self._thermal = gray

        def _on_joint_states(self, msg):
            pos = np.array(msg.position, dtype=np.float32)
            if len(pos) < self._proprio_dim:
                pos = np.pad(pos, (0, self._proprio_dim - len(pos)))
            with self._lock:
                self._proprio = pos[: self._proprio_dim]

        def get_camera(self) -> Optional[np.ndarray]:
            with self._lock:
                return self._camera.copy() if self._camera is not None else None

        def get_lidar(self) -> Optional[np.ndarray]:
            with self._lock:
                return self._lidar.copy() if self._lidar is not None else None

        def get_tactile(self) -> Optional[np.ndarray]:
            with self._lock:
                return self._tactile.copy() if self._tactile is not None else None

        def get_thermal(self) -> Optional[np.ndarray]:
            with self._lock:
                return self._thermal.copy() if self._thermal is not None else None

        def get_proprio(self) -> Optional[np.ndarray]:
            with self._lock:
                return self._proprio.copy() if self._proprio is not None else None

        def publish_joint_command(
            self,
            joint_names: list,
            positions: np.ndarray,
            gripper_width: float = 0.08,
        ):
            if self._joint_cmd_pub is None:
                return
            from sensor_msgs.msg import JointState
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(joint_names)
            msg.position = positions.tolist()
            self._joint_cmd_pub.publish(msg)


class ROS2SensorBridge:
    """
    Runs rclpy spin in background thread; provides SensorHub-compatible callables.
    """

    def __init__(self, topics: Optional[Dict[str, str]] = None, proprio_dim: int = 7):
        self._topics = topics or {}
        self._proprio_dim = proprio_dim
        self._node: Optional[Any] = None
        self._spin_thread: Optional[threading.Thread] = None
        self._running = False

    def start(self):
        if not _ROS2_AVAILABLE:
            raise RuntimeError(
                "ROS 2 not available. Install ROS 2 + rclpy, or use mode: mock|live in manifest."
            )
        if not _rclpy.ok():
            _rclpy.init()
        self._node = RoboLangROS2Node(self._topics, self._proprio_dim)
        self._running = True
        self._spin_thread = threading.Thread(target=self._spin, daemon=True)
        self._spin_thread.start()
        time.sleep(0.5)

    def _spin(self):
        while self._running and _rclpy.ok():
            _rclpy.spin_once(self._node, timeout_sec=0.05)

    def stop(self):
        self._running = False
        if self._spin_thread:
            self._spin_thread.join(timeout=2.0)
        if self._node is not None:
            self._node.destroy_node()
            self._node = None

    def camera_fn(self):
        if self._node is None:
            return None
        return self._node.get_camera()

    def lidar_fn(self):
        if self._node is None:
            return None
        return self._node.get_lidar()

    def tactile_fn(self):
        if self._node is None:
            return None
        return self._node.get_tactile()

    def thermal_fn(self):
        if self._node is None:
            return None
        return self._node.get_thermal()

    def proprio_fn(self):
        if self._node is None:
            return None
        return self._node.get_proprio()

    def publish_motor_command(self, cmd) -> None:
        """Publish MotorCommand to ROS 2 (optional)."""
        if self._node is None or cmd is None:
            return
        names = [f"joint_{i}" for i in range(len(cmd.joint_positions))]
        self._node.publish_joint_command(names, cmd.joint_positions, cmd.gripper_width)
