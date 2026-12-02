"""
deploy/edge_runtime.py
──────────────────────
On-robot real-time inference runtime.

Design goals (zero-sub latency):
  1. All inference runs locally — no cloud round-trips
  2. Parallel sensor polling (SensorHub threads)
  3. Action chunking — model predicts H steps; robot executes while
     next chunk is computed (π₀ / Gemini Robotics pattern)
  4. Speculative execution — publish last command if inference over budget
  5. INT8/FP16 quantization + warm-up (LatencyOptimizer)
  6. Sliding-window video buffer — never wait for full clip

Target: < 20 ms effective control latency at 50 Hz on edge GPU,
         < 2 ms on action-chunk cache hits.

Usage
─────
  runtime = EdgeRuntime.for_robot("ur5", model_path="checkpoints/best_model.pt")
  runtime.start()

  runtime.set_command("Pick up the red cube.")
  while True:
      cmd = runtime.step()    # MotorCommand or None
      if cmd:
          robot.send(cmd)
"""

from __future__ import annotations

import time
import warnings
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional

import numpy as np

from robot.robot_adapter import RobotAdapter, MotorCommand
from robot.robot_config import get_robot
from sensors.sensor_hub import SensorHub, SensorReading


try:
    import torch
    _TORCH = True
except ImportError:
    _TORCH = False


class EdgeRuntime:
    """
    Local on-robot control loop integrating sensors → policy → actuators.
    """

    def __init__(
        self,
        robot_name:      str,
        model_path:      Optional[str] = None,
        sensor_manifest: Optional[str] = None,
        clip_len:        int   = 8,
        control_hz:      float = 50.0,
        inference_every: int   = 1,
        use_embodied:    bool  = True,
        quantize:        str   = "auto",   # "auto" | "int8" | "fp16" | "none"
        device:          str   = "auto",
        model_type:      str   = "embodied_wam",  # embodied_wam | universal_vla | openpi
        openpi_checkpoint: Optional[str] = None,
        openpi_hf_repo:  Optional[str] = None,
    ):
        self.robot_cfg = get_robot(robot_name)
        self.adapter   = RobotAdapter(self.robot_cfg)
        self.clip_len  = clip_len
        self.control_dt = 1.0 / control_hz
        self.inference_every = inference_every

        if device == "auto":
            if _TORCH and torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device

        manifest_path = sensor_manifest or str(
            Path(__file__).parent / "robot_manifest.yaml"
        )
        self._manifest_cfg = self._load_manifest(manifest_path)
        self.sensor_hub = SensorHub.from_manifest(manifest_path)
        self._ros2_bridge = getattr(self.sensor_hub, "_ros2_bridge", None)
        # Seed mock proprio from adapter home so drops are never all-zeros.
        try:
            q0 = self.adapter.current_joints
            if hasattr(self.sensor_hub, "set_mock_joints"):
                self.sensor_hub.set_mock_joints(q0, gripper=0.08)
        except Exception:
            pass

        if model_type == "auto":
            model_type = self._manifest_cfg.get("model", {}).get("type", "embodied_wam")
        self.model_type = model_type
        if openpi_checkpoint is None:
            openpi_checkpoint = self._manifest_cfg.get("model", {}).get("openpi_checkpoint")
        if openpi_hf_repo is None:
            openpi_hf_repo = self._manifest_cfg.get("model", {}).get("openpi_hf_repo")
        if model_path is None:
            model_path = self._manifest_cfg.get("model", {}).get("checkpoint")

        self._frame_buf: Deque[np.ndarray] = deque(maxlen=clip_len)
        self._command: str = ""
        self._step_count = 0
        self._last_cmd: Optional[MotorCommand] = None
        self._last_infer_ms = 0.0

        self.model = None
        self._joint_feats = None
        self._latency_opt = None

        if model_path is None:
            for candidate in (
                "checkpoints/champion/embodied_champion_best.pt",
                "checkpoints/champion/best_model.pt",
                "checkpoints/best_model.pt",
            ):
                if Path(candidate).exists():
                    model_path = candidate
                    break

        if _TORCH:
            self._init_model(
                model_path, use_embodied, quantize,
                openpi_checkpoint, openpi_hf_repo,
            )

    @staticmethod
    def _load_manifest(path: str) -> dict:
        try:
            import yaml
            with open(path) as f:
                return yaml.safe_load(f) or {}
        except Exception:
            return {}

    def _init_model(
        self,
        model_path: Optional[str],
        use_embodied: bool,
        quantize: str,
        openpi_checkpoint: Optional[str] = None,
        openpi_hf_repo: Optional[str] = None,
    ):
        from models.latency_optimizer import LatencyOptimizer, warmup_model

        if self.model_type == "openpi":
            from models.openpi_loader import load_openpi_policy
            fallback = None
            for c in (
                model_path,
                "checkpoints/champion/embodied_champion_best.pt",
                "checkpoints/champion/best_model.pt",
            ):
                if c and Path(c).exists():
                    fallback = c
                    break
            self.model = load_openpi_policy(
                checkpoint=openpi_checkpoint,
                hf_repo=openpi_hf_repo,
                device=self.device,
                n_dof=self.robot_cfg.dof,
                fallback_embodied_pt=fallback,
            )
            from models.universal_vla import RobotMorphologyEmbedding
            self._joint_feats = RobotMorphologyEmbedding.from_robot_config(
                self.robot_cfg, device=self.device,
            )
            if hasattr(self.model, "parameters") and any(True for _ in self.model.parameters()):
                self._latency_opt = LatencyOptimizer(self.model, device=self.device)
                self._latency_opt.enable_inference_cache(maxsize=64)
                warmup_model(
                    self.model, n_dof=self.robot_cfg.dof,
                    clip_len=self.clip_len, device=self.device,
                )
            else:
                self._latency_opt = None
            return

        if use_embodied and self.model_type != "universal_vla":
            from models.embodied_wam_vla import EmbodiedWAMVLA, load_embodied_checkpoint
            from models.universal_vla import RobotMorphologyEmbedding, infer_model_dims_from_checkpoint

            dims = {"hidden_dim": 256, "num_bins": 128, "num_heads": 4, "num_layers": 2}
            if model_path and Path(model_path).exists():
                dims = infer_model_dims_from_checkpoint(model_path)

            self.model = EmbodiedWAMVLA(
                hidden_dim=dims["hidden_dim"],
                num_bins=dims["num_bins"],
                max_dof=32,
                num_heads=dims["num_heads"],
                num_layers=dims["num_layers"],
                use_flow=True, use_wam=True, use_thinking=True,
                use_bert=False, action_horizon=8,
            ).to(self.device).eval()

            if model_path and Path(model_path).exists():
                load_embodied_checkpoint(self.model, model_path)
        else:
            from models.universal_vla import (
                UniversalVLAModel, RobotMorphologyEmbedding, load_universal_checkpoint,
            )
            self.model = UniversalVLAModel(
                hidden_dim=256, num_bins=128, max_dof=32,
                num_heads=4, num_layers=2, use_bert=False,
            ).to(self.device).eval()
            if model_path and Path(model_path).exists():
                load_universal_checkpoint(self.model, model_path)

        from models.universal_vla import RobotMorphologyEmbedding
        self._joint_feats = RobotMorphologyEmbedding.from_robot_config(
            self.robot_cfg, device=self.device,
        )

        self._latency_opt = LatencyOptimizer(self.model, device=self.device)
        self._latency_opt.enable_inference_cache(maxsize=64)

        if quantize == "int8" or (quantize == "auto" and self.device == "cpu"):
            self._latency_opt.quantize_dynamic()
        elif quantize in ("fp16", "auto") and self.device == "cuda":
            self._latency_opt.quantize_fp16()

        warmup_model(
            self.model, n_dof=self.robot_cfg.dof,
            clip_len=self.clip_len, device=self.device,
        )

    @classmethod
    def for_robot(cls, robot_name: str, **kwargs) -> "EdgeRuntime":
        return cls(robot_name, **kwargs)

    def start(self):
        self.sensor_hub.start()

    def stop(self):
        self.sensor_hub.stop()

    def set_command(self, command: str):
        self._command = command
        if self.model is not None and hasattr(self.model, "reset_chunk_cache"):
            self.model.reset_chunk_cache()

    def step(self) -> Optional[MotorCommand]:
        """
        One control tick. Call at control_hz (e.g. 50 Hz).

        Returns MotorCommand immediately from chunk cache when available,
        otherwise runs inference or reuses last command (speculative).
        """
        snap = self.sensor_hub.snapshot()
        if snap.camera is not None:
            self._frame_buf.append(snap.camera)

        self._step_count += 1

        if len(self._frame_buf) < self.clip_len:
            return self._last_cmd

        if self._step_count % self.inference_every != 0:
            return self._last_cmd

        if not _TORCH or self.model is None:
            return self._last_cmd

        t0 = time.perf_counter()
        cmd = self._infer(snap)
        self._last_infer_ms = (time.perf_counter() - t0) * 1000

        if cmd is not None:
            self._last_cmd = cmd
            try:
                self.adapter.set_joints(cmd.joint_positions)
                if hasattr(self.sensor_hub, "set_mock_joints"):
                    self.sensor_hub.set_mock_joints(
                        cmd.joint_positions, gripper=float(cmd.gripper_width)
                    )
            except Exception:
                pass
            if self._ros2_bridge is not None:
                try:
                    self._ros2_bridge.publish_motor_command(cmd)
                except Exception:
                    pass
        return self._last_cmd

    def _infer(self, snap: SensorReading) -> Optional[MotorCommand]:
        import torch

        frames = list(self._frame_buf)
        clip = self._frames_to_clip(frames)
        flow = self._estimate_flow(frames)

        ids, mask = self._tokenise(self._command)
        n_dof = len(self.robot_cfg.arm_joints)
        sensors = snap.to_torch_dict(self.device) if snap else {}
        sensor_tensors = {k: v for k, v in sensors.items() if k != "camera"}

        with torch.no_grad():
            if hasattr(self.model, "predict") and (
                "Embodied" in type(self.model).__name__
                or "OpenPI" in type(self.model).__name__
            ):
                action, gripper, _ = self.model.predict(
                    clip, ids, mask, self._joint_feats, n_dof,
                    flow, sensor_tensors, use_chunk_cache=True,
                )
            else:
                action, gripper = self.model.predict(
                    clip, ids, mask, self._joint_feats, n_dof, flow,
                )

        action_7 = np.zeros(7, dtype=np.float32)
        action_7[:min(n_dof, 3)] = action[:min(n_dof, 3)] * 0.05
        action_7[6] = gripper
        cmd = self.adapter.action_to_command(action_7, "delta_cartesian")
        cmd.gripper_width = gripper * 0.08
        cmd.timestamp_s = time.time()
        return cmd

    def _frames_to_clip(self, frames: List[np.ndarray]) -> "torch.Tensor":
        import torch
        imgs = []
        for f in frames[-self.clip_len:]:
            img = f.astype(np.float32) / 255.0
            if f.shape[:2] != (224, 224):
                import cv2
                f = cv2.resize(f, (224, 224))
                img = f.astype(np.float32) / 255.0
            imgs.append(torch.tensor(img).permute(2, 0, 1))
        clip = torch.stack(imgs).unsqueeze(0).to(self.device)
        return clip

    def _estimate_flow(self, frames: List[np.ndarray]):
        import torch
        T = len(frames)
        H, W = 224, 224
        flow = torch.zeros(1, T, 2, H, W, device=self.device)
        try:
            import cv2
            for t in range(1, T):
                g0 = cv2.cvtColor(frames[t-1], cv2.COLOR_RGB2GRAY)
                g1 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY)
                g0 = cv2.resize(g0, (W, H))
                g1 = cv2.resize(g1, (W, H))
                f = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                flow[0, t] = torch.tensor(f).permute(2, 0, 1).to(self.device)
        except Exception:
            pass
        return flow

    def _tokenise(self, command: str, max_len: int = 32):
        import torch
        tokens = [ord(c) % 1000 + 1 for c in command[:max_len]]
        tokens += [0] * (max_len - len(tokens))
        ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
        mask = (ids != 0).long()
        return ids, mask

    @property
    def stats(self) -> dict:
        cache_stats = {}
        if self._latency_opt and self._latency_opt._cache:
            cache_stats = self._latency_opt._cache.stats()
        return {
            "last_infer_ms": self._last_infer_ms,
            "control_hz": 1.0 / self.control_dt,
            "buffer_frames": len(self._frame_buf),
            "device": self.device,
            "cache": cache_stats,
        }


    def export_live_context(self) -> dict:
        """Bundle frames / proprio / gripper for EpiDebug live drops."""
        frames = list(self._frame_buf)
        snap = self.sensor_hub.snapshot()
        proprio = None
        if snap.proprio is not None:
            proprio = np.asarray(snap.proprio, dtype=np.float32).tolist()
        else:
            try:
                proprio = self.adapter.current_joints.astype(np.float32).tolist()
            except Exception:
                proprio = None
        gripper = float(self._last_cmd.gripper_width) if self._last_cmd is not None else 0.08
        force = float(getattr(self._last_cmd, "gripper_force", 20.0)) if self._last_cmd is not None else 20.0
        tactile = snap.tactile.astype(np.float32).tolist() if snap.tactile is not None else []
        ft = [
            float(np.mean(tactile[:4])) if tactile else 0.0,
            float(np.mean(tactile[4:8])) if len(tactile) >= 8 else 0.0,
            max(0.0, 0.08 - gripper) * force,
            float(np.std(tactile)) if tactile else 0.0,
            float(force),
            float(gripper),
        ]
        cam_src = (
            self.sensor_hub.camera_source_name()
            if hasattr(self.sensor_hub, "camera_source_name")
            else getattr(self.sensor_hub, "camera_source", "unknown")
        )
        return {
            "frames": frames,
            "proprio": proprio,
            "gripper_width": gripper,
            "gripper_force": force,
            "ft_proxy": ft,
            "tactile": tactile,
            "camera_source": cam_src,
            "last_cmd": self._last_cmd,
        }

    def report(self) -> str:
        s = self.stats
        return (
            f"EdgeRuntime [{self.robot_cfg.name}]  "
            f"device={s['device']}  "
            f"infer={s['last_infer_ms']:.1f}ms  "
            f"buf={s['buffer_frames']}/{self.clip_len}"
        )
