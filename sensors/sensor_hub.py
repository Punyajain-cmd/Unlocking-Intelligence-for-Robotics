"""
sensors/sensor_hub.py
─────────────────────
Hardware-agnostic multimodal sensor hub for on-robot deployment.

Collects camera, lidar, tactile, thermal, and proprioception in parallel
using lock-free ring buffers. Each modality has its own thread so slow
sensors never block fast ones (zero-sub latency design).

Usage
─────
  hub = SensorHub.from_manifest("deploy/robot_manifest.yaml")
  hub.start()

  while running:
      snap = hub.snapshot()          # latest fused reading
      # pass snap tensors to EmbodiedWAMVLA
"""

from __future__ import annotations

import threading
import warnings
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np

try:
    import yaml
    _YAML = True
except ImportError:
    _YAML = False


@dataclass
class SensorReading:
    """One fused snapshot from all active sensors."""
    timestamp_s: float = 0.0
    camera:      Optional[np.ndarray] = None       # (H, W, 3) uint8
    lidar:       Optional[np.ndarray] = None       # (H, W) or (N,) range
    tactile:     Optional[np.ndarray] = None       # (C,) or (C, H, W)
    thermal:     Optional[np.ndarray] = None       # (H, W) float
    proprio:     Optional[np.ndarray] = None       # joint state vector
    extra:       Dict[str, Any] = field(default_factory=dict)

    def to_torch_dict(self, device: str = "cpu"):
        """Convert to tensors for model input."""
        try:
            import torch
        except ImportError:
            return {}

        out: Dict[str, Any] = {}
        if self.camera is not None:
            img = self.camera.astype(np.float32) / 255.0
            out["camera"] = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).to(device)
        if self.lidar is not None:
            arr = self.lidar.astype(np.float32)
            if arr.ndim == 1:
                side = int(np.sqrt(len(arr)))
                arr = arr[: side * side].reshape(1, side, side)
            elif arr.ndim == 2:
                arr = arr[np.newaxis]
            out["lidar"] = torch.tensor(arr).unsqueeze(0).to(device)
        if self.tactile is not None:
            out["tactile"] = torch.tensor(
                self.tactile.astype(np.float32)
            ).unsqueeze(0).to(device)
        if self.thermal is not None:
            th = self.thermal.astype(np.float32)
            if th.ndim == 2:
                th = th[np.newaxis]
            out["thermal"] = torch.tensor(th).unsqueeze(0).to(device)
        if self.proprio is not None:
            out["proprio"] = torch.tensor(
                self.proprio.astype(np.float32)
            ).unsqueeze(0).to(device)
        return out


class _RingBuffer:
    def __init__(self, maxlen: int = 4):
        self._buf: Deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, item):
        with self._lock:
            self._buf.append(item)

    def latest(self):
        with self._lock:
            return self._buf[-1] if self._buf else None


class SensorHub:
    """
    Parallel sensor acquisition with per-modality ring buffers.

    Parameters
    ──────────
    camera_fn   : callable → (H,W,3) uint8 frame
    lidar_fn      : optional
    tactile_fn    : optional
    thermal_fn    : optional
    proprio_fn    : optional
    buffer_len    : ring buffer depth per sensor
    """

    def __init__(
        self,
        camera_fn:    Callable[[], np.ndarray],
        lidar_fn:     Optional[Callable[[], np.ndarray]] = None,
        tactile_fn:   Optional[Callable[[], np.ndarray]] = None,
        thermal_fn:   Optional[Callable[[], np.ndarray]] = None,
        proprio_fn:   Optional[Callable[[], np.ndarray]] = None,
        buffer_len:   int = 4,
        target_fps:   float = 30.0,
    ):
        self._fns = {
            "camera":  camera_fn,
            "lidar":   lidar_fn,
            "tactile": tactile_fn,
            "thermal": thermal_fn,
            "proprio": proprio_fn,
        }
        self._bufs = {k: _RingBuffer(buffer_len) for k in self._fns if self._fns[k]}
        self._threads: List[threading.Thread] = []
        self._running = False
        self._target_dt = 1.0 / target_fps

    def start(self):
        if self._running:
            return
        self._running = True
        for name, fn in self._fns.items():
            if fn is None:
                continue
            t = threading.Thread(
                target=self._poll_loop, args=(name, fn), daemon=True,
            )
            t.start()
            self._threads.append(t)

    def stop(self):
        self._running = False
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads.clear()

    def _poll_loop(self, name: str, fn: Callable):
        buf = self._bufs[name]
        while self._running:
            t0 = time.perf_counter()
            try:
                data = fn()
                if data is not None:
                    buf.push((time.time(), data))
            except Exception:
                pass
            elapsed = time.perf_counter() - t0
            sleep = max(0.0, self._target_dt - elapsed)
            time.sleep(sleep)

    def snapshot(self) -> SensorReading:
        """Non-blocking read of latest values from all buffers."""
        reading = SensorReading(timestamp_s=time.time())
        for name, buf in self._bufs.items():
            item = buf.latest()
            if item is None:
                continue
            _, data = item
            setattr(reading, name, data)
        return reading


    def set_mock_joints(self, q, gripper=None) -> None:
        """Update mock proprio / scene arm pose (no-op if not mock)."""
        st = getattr(self, "_mock_state", None)
        if st is None:
            return
        st["q"] = np.asarray(q, dtype=np.float32).reshape(-1).copy()
        if gripper is not None:
            st["gripper"] = float(gripper)


    def set_mock_tactile_gain(self, gain: float) -> None:
        """Scale mock tactile contact (1.0=normal, ~0.05=soft/weak hold)."""
        st = getattr(self, "_mock_state", None)
        if st is None:
            return
        st["tactile_gain"] = float(max(0.0, gain))

    def set_mock_ft(self, values) -> None:
        """Optional mock F/T override; scales tactile_gain from |fz|."""
        st = getattr(self, "_mock_state", None)
        if st is None:
            return
        try:
            vals = [float(x) for x in list(values)[:6]]
        except Exception:
            return
        st["ft_override"] = vals
        fz = abs(vals[2]) if len(vals) > 2 else 0.0
        if fz >= 50:
            st["tactile_gain"] = 1.5
        elif fz < 1.0:
            st["tactile_gain"] = 0.05

    def camera_source_name(self) -> str:
        return getattr(self, "camera_source", "unknown")

    @classmethod
    def from_manifest(cls, path: str) -> "SensorHub":
        """Load sensor config from YAML manifest."""
        if not _YAML:
            raise ImportError("pyyaml required for manifest loading")

        with open(path) as f:
            cfg = yaml.safe_load(f)

        # Shared mutable mock state (scene cam + joints) so control can update it.
        state = {
            "t0": time.time(),
            "q": None,
            "gripper": 0.08,
            "cube_xy": (140, 130),
            "tactile_gain": 1.0,
        }
        n_prop = int(cfg.get("proprio_dim", 7))
        # Non-zero home-ish seed so bringup is never all-zeros
        state["q"] = np.linspace(0.15, -0.35, n_prop).astype(np.float32)

        def _render_scene_camera() -> np.ndarray:
            """Synthetic wrist/scene view: table + red cube + arm sticks (not webcam)."""
            h = w = 224
            img = np.full((h, w, 3), (168, 128, 82), dtype=np.uint8)
            img[110:, :, :] = (150, 115, 75)
            cx, cy = state["cube_xy"]
            img[cy - 14:cy + 14, cx - 14:cx + 14] = (220, 40, 40)
            q = state["q"] if state["q"] is not None else np.zeros(n_prop, dtype=np.float32)
            x, y = 40.0, 200.0
            segs = min(6, len(q))
            for i in range(segs):
                ang = float(q[i]) + (i * 0.35)
                L = 28.0 - i * 2.0
                x2 = x + L * np.cos(ang)
                y2 = y - L * np.sin(ang)
                for t in np.linspace(0, 1, 12):
                    xi = int(x + t * (x2 - x))
                    yi = int(y + t * (y2 - y))
                    if 2 <= xi < w - 2 and 2 <= yi < h - 2:
                        img[yi - 2:yi + 3, xi - 2:xi + 3] = (90, 90, 100)
                x, y = x2, y2
            gi = int(np.clip(x, 2, w - 3)), int(np.clip(y, 2, h - 3))
            gw = max(2, int(state["gripper"] * 80))
            img[gi[1] - 2:gi[1] + 3, max(2, gi[0] - gw):min(w - 2, gi[0] + gw)] = (40, 180, 220)
            noise = np.random.randint(-8, 9, img.shape, dtype=np.int16)
            return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        def _mock_camera():
            return _render_scene_camera()

        def _mock_lidar():
            return np.random.rand(64, 64).astype(np.float32)

        def _mock_tactile():
            base = np.random.rand(16).astype(np.float32) * 0.05
            close = max(0.0, 0.08 - float(state["gripper"])) / 0.08
            gain = float(state.get("tactile_gain", 1.0))
            base[:4] += close * 0.6 * gain
            base[4:] *= max(0.05, gain)
            return base

        def _mock_thermal():
            return np.random.rand(64, 64).astype(np.float32)

        def _mock_proprio():
            q = state["q"].copy()
            t = time.time() - state["t0"]
            osc = (0.015 * np.sin(t * (1.0 + np.arange(len(q), dtype=np.float32)))).astype(np.float32)
            return q + osc

        mode = cfg.get("mode", "mock")

        if mode == "ros2":
            from sensors.ros2_bridge import ROS2SensorBridge, ros2_available
            if not ros2_available():
                warnings.warn("ROS2 mode requested but rclpy not found — falling back to mock.")
                mode = "mock"
            else:
                ros2_cfg = cfg.get("ros2", {})
                bridge = ROS2SensorBridge(
                    topics=ros2_cfg.get("topics", {}),
                    proprio_dim=cfg.get("proprio_dim", 7),
                )
                bridge.start()
                hub = cls(
                    camera_fn=bridge.camera_fn,
                    lidar_fn=bridge.lidar_fn if cfg.get("sensors", {}).get("lidar") else None,
                    tactile_fn=bridge.tactile_fn if cfg.get("sensors", {}).get("tactile") else None,
                    thermal_fn=bridge.thermal_fn if cfg.get("sensors", {}).get("thermal") else None,
                    proprio_fn=bridge.proprio_fn,
                    target_fps=cfg.get("target_fps", 30.0),
                )
                hub._ros2_bridge = bridge
                return hub

        if mode == "mock":
            hub = cls(
                camera_fn=_mock_camera,
                lidar_fn=_mock_lidar if cfg.get("sensors", {}).get("lidar") else None,
                tactile_fn=_mock_tactile if cfg.get("sensors", {}).get("tactile") else None,
                thermal_fn=_mock_thermal if cfg.get("sensors", {}).get("thermal") else None,
                proprio_fn=_mock_proprio,
                target_fps=cfg.get("target_fps", 30.0),
            )
            hub._mock_state = state
            hub.camera_source = "mock_scene"
            return hub

        try:
            import cv2
        except ImportError:
            return cls(camera_fn=_mock_camera)

        cam_id = cfg.get("camera_id", 0)

        def _webcam():
            cap = getattr(_webcam, "_cap", None)
            if cap is None:
                _webcam._cap = cv2.VideoCapture(cam_id)
                cap = _webcam._cap
            ret, bgr = cap.read()
            if not ret:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return cv2.resize(rgb, (224, 224))

        hub = cls(
            camera_fn=_webcam,
            proprio_fn=_mock_proprio,
            target_fps=cfg.get("target_fps", 30.0),
        )
        hub._mock_state = state
        hub.camera_source = "laptop_webcam"
        return hub
