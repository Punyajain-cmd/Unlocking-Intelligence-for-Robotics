"""
discover.py — probe what robot / sensors / compute are available.

Designed to run on the robot computer at boot. Never assumes a fixed arm:
presets, YAML morphologies, ROS 2 joint_states, and webcams are all optional
plugins that fill the same DiscoveryReport.
"""
from __future__ import annotations

import json
import platform
import socket
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DiscoveryReport:
    hostname: str = ""
    platform: str = ""
    python: str = ""
    cuda_available: bool = False
    cuda_device: str = ""
    torch_version: str = ""
    robot_candidates: List[str] = field(default_factory=list)
    selected_robot: str = ""
    robot_dof: int = 0
    robot_description: str = ""
    joint_names: List[str] = field(default_factory=list)
    sensors: Dict[str, bool] = field(default_factory=dict)
    webcam_indices: List[int] = field(default_factory=list)
    ros2_available: bool = False
    checkpoints: List[str] = field(default_factory=list)
    preferred_checkpoint: str = ""
    joint_states_seen: bool = False
    joint_positions: List[float] = field(default_factory=list)
    joint_limits_probed: Dict[str, List[float]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class SystemDiscovery:
    """Hardware/software discovery for multi-robot deployment."""

    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else ROOT

    def run(
        self,
        robot_hint: Optional[str] = None,
        probe_webcam: bool = True,
        probe_ros2: bool = True,
    ) -> DiscoveryReport:
        rep = DiscoveryReport(
            hostname=socket.gethostname(),
            platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
            python=platform.python_version(),
        )

        # Torch / CUDA
        try:
            import torch
            rep.torch_version = torch.__version__
            rep.cuda_available = bool(torch.cuda.is_available())
            if rep.cuda_available:
                rep.cuda_device = torch.cuda.get_device_name(0)
        except Exception as e:
            rep.notes.append(f"torch probe failed: {e}")

        # Robot candidates: presets + YAML configs
        from robot.robot_config import list_presets, get_robot
        presets = list(list_presets())
        yaml_cfgs = sorted((self.root / "robot_configs").glob("*.yaml"))
        rep.robot_candidates = presets + [str(p.relative_to(self.root)) for p in yaml_cfgs]

        selected = robot_hint or self._default_robot(presets, yaml_cfgs)
        rep.selected_robot = selected
        try:
            cfg = get_robot(selected)
            rep.robot_dof = cfg.dof
            rep.robot_description = getattr(cfg, "description", "") or cfg.name
            rep.joint_names = list(getattr(cfg, "joint_names", []) or [j.name for j in cfg.active_joints])
        except Exception as e:
            rep.notes.append(f"robot load failed for {selected!r}: {e}")

        # Sensors
        cams = self._probe_webcams() if probe_webcam else []
        rep.webcam_indices = cams
        ros2_ok = False
        if probe_ros2:
            try:
                from sensors.ros2_bridge import ros2_available
                ros2_ok = bool(ros2_available())
            except Exception:
                ros2_ok = False
        rep.ros2_available = ros2_ok
        if ros2_ok:
            self._probe_joint_states(rep)
        rep.sensors = {
            "camera": bool(cams) or True,  # mock camera always possible
            "webcam_live": bool(cams),
            "lidar": ros2_ok,
            "tactile": ros2_ok,
            "thermal": False,
            "proprio": True,
            "ros2": ros2_ok,
        }

        # Checkpoints (prefer laptop then champion)
        ckpt_dirs = [
            self.root / "checkpoints" / "champion_laptop",
            self.root / "checkpoints" / "champion",
            self.root / "checkpoints",
        ]
        found = []
        for d in ckpt_dirs:
            if not d.exists():
                continue
            for p in d.glob("*.pt"):
                if p.stat().st_size > 1024:
                    found.append(str(p.relative_to(self.root)))
        # de-dupe preserve order
        seen = set()
        rep.checkpoints = []
        for f in found:
            if f not in seen:
                seen.add(f)
                rep.checkpoints.append(f)
        for pref in (
            "checkpoints/champion_laptop/embodied_champion_best.pt",
            "checkpoints/champion/embodied_champion_best.pt",
            "checkpoints/champion_laptop/best_model.pt",
            "checkpoints/champion/best_model.pt",
        ):
            if pref in rep.checkpoints:
                rep.preferred_checkpoint = pref
                break
        if not rep.preferred_checkpoint and rep.checkpoints:
            rep.preferred_checkpoint = rep.checkpoints[0]

        return rep


    def _probe_joint_states(self, rep: DiscoveryReport, timeout_sec: float = 1.5) -> None:
        """Best-effort read of /joint_states for live joint names/positions."""
        try:
            import threading
            import time

            try:
                import rclpy
                from sensor_msgs.msg import JointState
            except Exception as e:
                rep.notes.append(f"joint_states probe skipped (rclpy): {e}")
                return

            positions: List[float] = []
            names: List[str] = []
            seen = {"ok": False}

            def _spin() -> None:
                try:
                    if not rclpy.ok():
                        rclpy.init(args=None)
                    node = rclpy.create_node("robolang_joint_probe")

                    def _cb(msg) -> None:
                        if seen["ok"]:
                            return
                        names[:] = list(msg.name)
                        positions[:] = [float(x) for x in msg.position]
                        seen["ok"] = True

                    node.create_subscription(JointState, "/joint_states", _cb, 10)
                    end = time.time() + timeout_sec
                    while time.time() < end and not seen["ok"]:
                        rclpy.spin_once(node, timeout_sec=0.1)
                    node.destroy_node()
                except Exception as e:
                    rep.notes.append(f"joint_states probe error: {e}")

            t = threading.Thread(target=_spin, daemon=True)
            t.start()
            t.join(timeout_sec + 1.0)
            if seen["ok"]:
                rep.joint_states_seen = True
                rep.joint_positions = list(positions)
                if names:
                    rep.joint_names = list(names)
                    rep.robot_dof = len(names)
                # Soft limits around observed pose (±π) until URDF limits are available
                for i, n in enumerate(names):
                    q = positions[i] if i < len(positions) else 0.0
                    rep.joint_limits_probed[n] = [q - 3.1416, q + 3.1416]
                rep.notes.append(f"Probed /joint_states: {len(names)} joints")
            else:
                rep.notes.append("ROS 2 up but /joint_states not seen within timeout")
        except Exception as e:
            rep.notes.append(f"joint_states probe failed: {e}")

    def _default_robot(self, presets, yaml_cfgs) -> str:
        for name in ("ur5", "franka_panda", "kuka_iiwa7"):
            if name in presets:
                return name
        if presets:
            return presets[0]
        if yaml_cfgs:
            return str(yaml_cfgs[0])
        return "ur5"

    def _probe_webcams(self, max_index: int = 3) -> List[int]:
        found = []
        try:
            import cv2
        except Exception:
            return found
        for i in range(max_index):
            try:
                cap = cv2.VideoCapture(i, cv2.CAP_MSMF)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(i)
                ok = cap.isOpened()
                if ok:
                    ret, _ = cap.read()
                    ok = bool(ret)
                cap.release()
                if ok:
                    found.append(i)
            except Exception:
                continue
        return found
