"""
bringup.py â€” ModularBringup orchestrator.

Boot sequence on the robot computer:
  1. Discover  â€” arms, sensors, compute, checkpoints
  2. Analyze   â€” pick mode / hz / quant / morphology plan
  3. Calibrate â€” calib frames + sim2real adapt + home sanity
  4. Control   â€” EdgeRuntime decide/plan/act loop (same weights, any DOF)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .analyze import AnalysisReport, SystemAnalyzer
from .calibrate import AutoCalibrator, CalibrationReport
from .discovery import DiscoveryReport, SystemDiscovery

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class BringupReport:
    discovery: Dict[str, Any] = field(default_factory=dict)
    analysis: Dict[str, Any] = field(default_factory=dict)
    calibration: Dict[str, Any] = field(default_factory=dict)
    control: Dict[str, Any] = field(default_factory=dict)
    ok: bool = False

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


class ModularBringup:
    """Cross-robot modular runtime entrypoint."""

    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else ROOT
        self.discovery_eng = SystemDiscovery(self.root)
        self.analyzer = SystemAnalyzer()
        self.calibrator = AutoCalibrator(self.root)
        self.discovery: Optional[DiscoveryReport] = None
        self.analysis: Optional[AnalysisReport] = None
        self.calibration: Optional[CalibrationReport] = None
        self.runtime = None

    def boot(
        self,
        robot: Optional[str] = None,
        checkpoint: Optional[str] = None,
        calib_dir: Optional[str] = None,
        capture_calib: bool = False,
        skip_control_init: bool = False,
    ) -> BringupReport:
        print("\n=== PHASE 1 / DISCOVER ===")
        self.discovery = self.discovery_eng.run(robot_hint=robot)
        print(f"  host     : {self.discovery.hostname} | {self.discovery.platform}")
        print(f"  robot    : {self.discovery.selected_robot} ({self.discovery.robot_dof} DOF)")
        print(f"  sensors  : {self.discovery.sensors}")
        print(f"  ckpt     : {self.discovery.preferred_checkpoint or '(none)'}")
        print(f"  cuda     : {self.discovery.cuda_available} {self.discovery.cuda_device}")

        print("\n=== PHASE 2 / ANALYZE ===")
        self.analysis = self.analyzer.run(self.discovery)
        if checkpoint:
            self.analysis.checkpoint = checkpoint
            self.analysis.plan["checkpoint"] = checkpoint
        print(f"  mode     : {self.analysis.sensor_mode}")
        print(f"  control  : {self.analysis.control_hz} Hz  quant={self.analysis.quantize}")
        print(f"  ready    : {self.analysis.ready}")
        for r in self.analysis.risks:
            print(f"  risk     : {r}")
        for r in self.analysis.recommendations:
            print(f"  note     : {r}")

        print("\n=== PHASE 3 / CALIBRATE ===")
        self.calibration = self.calibrator.run(
            self.discovery,
            self.analysis,
            calib_dir=calib_dir,
            capture_if_missing=capture_calib,
        )
        print(f"  frames   : {self.calibration.n_calib_frames} from {self.calibration.calib_dir}")
        for n in self.calibration.notes:
            print(f"  note     : {n}")

        control_info: Dict[str, Any] = {"initialized": False}
        if not skip_control_init and self.analysis.ready:
            print("\n=== PHASE 4 / CONTROL INIT ===")
            control_info = self._init_runtime()
            print(f"  runtime  : {control_info}")

        report = BringupReport(
            discovery=self.discovery.to_dict(),
            analysis=self.analysis.to_dict(),
            calibration=self.calibration.to_dict(),
            control=control_info,
            ok=bool(self.analysis.ready),
        )
        out = self.root / "deploy" / "last_bringup.json"
        report.save(out)
        self.discovery.save(self.root / "deploy" / "last_discovery.json")
        self.analysis.save(self.root / "deploy" / "last_analysis.json")
        self.calibration.save(self.root / "deploy" / "last_calibration.json")
        print(f"\nBringup report -> {out}")
        return report


    def _camera_ok(self, camera_id: int) -> bool:
        try:
            import cv2
            cap = cv2.VideoCapture(int(camera_id), cv2.CAP_MSMF)
            if not cap.isOpened():
                cap = cv2.VideoCapture(int(camera_id))
            ok = bool(cap.isOpened())
            if ok:
                ret, _ = cap.read()
                ok = bool(ret)
            cap.release()
            return ok
        except Exception:
            return False

    def _init_runtime(self) -> Dict[str, Any]:
        assert self.analysis is not None
        from deploy.edge_runtime import EdgeRuntime
        import yaml

        mode = self.analysis.sensor_mode
        # EdgeRuntime SensorHub expects mock|live|ros2
        if mode == "webcam":
            mode = "live"
        # Re-validate camera; flaky webcams must not stall the control loop.
        if mode == "live":
            cam_id = (self.discovery.webcam_indices[0]
                      if self.discovery and self.discovery.webcam_indices else 0)
            if not self._camera_ok(cam_id):
                print(f"  warn     : camera {cam_id} not readable â€” falling back to mock sensors")
                mode = "mock"
                self.analysis.sensor_mode = "mock"
                self.analysis.plan["sensor_mode"] = "mock"

        manifest = {
            "robot": self.analysis.robot,
            "mode": mode,
            "target_fps": 30,
            "control_hz": self.analysis.control_hz,
            "proprio_dim": max(self.analysis.dof, 1),
            "sensors": {
                "camera": True,
                "lidar": mode == "ros2",
                "tactile": True,  # enable for wrist F/T proxy in EpiDebug drops
                "thermal": False,
                "proprio": True,
            },
            "camera_id": (self.discovery.webcam_indices[0]
                          if self.discovery and self.discovery.webcam_indices else 0),
            "image_size": [224, 224],
            "model": {
                "type": self.analysis.model_type,
                "checkpoint": self.analysis.checkpoint,
                "quantize": self.analysis.quantize,
                "action_horizon": 8,
            },
        }

        mpath = self.root / "deploy" / "_bringup_manifest.yaml"
        mpath.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

        ckpt = self.analysis.checkpoint
        model_path = str(self.root / ckpt) if ckpt and not Path(ckpt).is_absolute() else ckpt
        if model_path and not Path(model_path).exists():
            model_path = None

        self.runtime = EdgeRuntime(
            robot_name=self.analysis.robot,
            model_path=model_path,
            sensor_manifest=str(mpath),
            control_hz=self.analysis.control_hz,
            model_type=self.analysis.model_type,
            quantize=self.analysis.quantize,
        )
        return {
            "initialized": True,
            "robot": self.analysis.robot,
            "dof": self.analysis.dof,
            "manifest": str(mpath),
            "checkpoint": self.analysis.checkpoint,
            "control_hz": self.analysis.control_hz,
        }

    def run_control(
        self,
        command: str,
        ticks: int = 30,
        verbose: bool = True,
        inject_fault: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.runtime is None:
            self._init_runtime()
        assert self.runtime is not None
        self.runtime.set_command(command)
        self.runtime.start()
        hz = self.analysis.control_hz if self.analysis else 5.0
        dt = 1.0 / max(hz, 1.0)
        cmds = 0
        last = None
        proprio_hist = []
        gripper_hist = []
        ft_timeseries = []
        phase_slices = {}  # grasp/lift: [tick, gw, Fz, tactile_peak]
        # Approach → grasp → lift windows (fractions of ticks)
        grasp_start = max(1, int(ticks * 0.45))
        lift_start = max(grasp_start + 1, int(ticks * 0.70))
        # Pre-arm soft_grasp tactile attenuation so grasp_tick sample is already weak.
        if (inject_fault or "").strip() == "soft_grasp":
            if hasattr(self.runtime.sensor_hub, "set_mock_tactile_gain"):
                self.runtime.sensor_hub.set_mock_tactile_gain(0.06)
        try:
            for i in range(ticks):
                t0 = time.perf_counter()
                cmd = self.runtime.step()
                # Explicit grasp phase for EpiDebug discrimination
                phase = "approach"
                if i >= lift_start:
                    phase = "lift"
                elif i >= grasp_start:
                    phase = "grasp"
                fault = (inject_fault or "").strip()
                try:
                    if phase == "grasp":
                        if fault == "gripper_never_closed":
                            # Leave gripper open throughout grasp (never commanded closed).
                            open_w = 0.08
                            if cmd is not None:
                                cmd.gripper_width = open_w
                                last = cmd
                            if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                                q = self.runtime.adapter.current_joints
                                self.runtime.sensor_hub.set_mock_joints(q, gripper=open_w)
                        else:
                            # Force close; update mock joints/tactile
                            gcmd = self.runtime.adapter.close_gripper()
                            if cmd is not None:
                                cmd.gripper_width = gcmd.gripper_width
                                last = cmd
                            else:
                                last = gcmd
                            # soft_grasp: close geometry OK but contact/force stay weak
                            if fault == "soft_grasp" and last is not None:
                                last.gripper_force = 1.5
                                self.runtime._last_cmd = last
                                if hasattr(self.runtime.sensor_hub, "set_mock_tactile_gain"):
                                    self.runtime.sensor_hub.set_mock_tactile_gain(0.06)
                            elif fault == "premature_open" and last is not None:
                                # Real firm close so hist min~0 before open-at-lift
                                last.gripper_force = 20.0
                                self.runtime._last_cmd = last
                                if hasattr(self.runtime.sensor_hub, "set_mock_tactile_gain"):
                                    self.runtime.sensor_hub.set_mock_tactile_gain(1.0)
                            if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                                q = self.runtime.adapter.current_joints
                                self.runtime.sensor_hub.set_mock_joints(
                                    q, gripper=float(gcmd.gripper_width)
                                )
                    elif phase == "lift":
                        # Keep closed; nudge joints slightly "up"
                        q = self.runtime.adapter.current_joints.copy()
                        if fault == "joint_limit" and len(q) > 0:
                            # Drive near a caricature joint limit for diagnosis.
                            q[0] = float(q[0]) + 1.2
                        elif len(q) > 1:
                            q[1] = float(q[1]) - 0.04  # shoulder lift proxy
                        self.runtime.adapter.set_joints(q)
                        # Prefer live cmd from this tick (export reads _last_cmd).
                        tgt = cmd if cmd is not None else last
                        if tgt is None:
                            tgt = getattr(self.runtime, "_last_cmd", None)
                        gw_lift = float(getattr(tgt, "gripper_width", 0.01)) if tgt is not None else 0.01
                        force_lift = float(getattr(tgt, "gripper_force", 20.0)) if tgt is not None else 20.0
                        if fault == "grasp_slip":
                            # Blended slip: reopen on lift (hist min shows prior close).
                            gw_lift = 0.08
                        elif fault == "premature_open":
                            # Clear policy/cmd open at lift after a real close.
                            gw_lift = 0.08
                            force_lift = 20.0
                        elif fault == "soft_grasp":
                            # Stay near-closed with slight drift; contact still weak.
                            gw_lift = 0.012
                            force_lift = 1.5
                            if hasattr(self.runtime.sensor_hub, "set_mock_tactile_gain"):
                                self.runtime.sensor_hub.set_mock_tactile_gain(0.06)
                        if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                            self.runtime.sensor_hub.set_mock_joints(q, gripper=gw_lift)
                        if tgt is not None:
                            tgt.gripper_width = gw_lift
                            tgt.gripper_force = force_lift
                            last = tgt
                            self.runtime._last_cmd = tgt
                    if fault == "force_spike" and hasattr(self.runtime.sensor_hub, "set_mock_ft"):
                        # Mid-episode force spike for FT anomaly path.
                        if grasp_start <= i <= lift_start:
                            try:
                                self.runtime.sensor_hub.set_mock_ft([80.0, 10.0, -90.0, 0.5, 120.0, 0.01])
                            except Exception:
                                pass
                except Exception as _inj_err:
                    print(f"  inject-fault warn tick={i} phase={phase} fault={fault}: {_inj_err}")

                if cmd is not None:
                    cmds += 1
                    if last is None:
                        last = cmd
                    if verbose and i % max(1, ticks // 5) == 0:
                        gw = getattr(last, "gripper_width", None)
                        print(f"  [{i:4d}] phase={phase} gw={gw} {self.runtime.report()} -> {last}")
                try:
                    snap = self.runtime.sensor_hub.snapshot()
                    if snap.proprio is not None:
                        proprio_hist.append(
                            [float(x) for x in list(snap.proprio)[:16]]
                        )
                    live_i = self.runtime.export_live_context()
                    gw = live_i.get("gripper_width")
                    ft = list(live_i.get("ft_proxy") or [])
                    tac = list(live_i.get("tactile") or [])
                    # Re-assert inject signatures onto the recorded sensors
                    # (export can lag / VLA may overwrite cmd between mutate and read).
                    if fault == "soft_grasp" and phase in ("grasp", "lift"):
                        gw = 0.0 if phase == "grasp" else 0.012
                        force_v = 1.5
                        fz = max(0.0, 0.08 - float(gw)) * force_v
                        if len(ft) < 6:
                            ft = [0.0] * 6
                        ft[2] = float(fz)
                        ft[4] = float(force_v)
                        ft[5] = float(gw)
                        # Keep tactile peaks weak
                        if tac:
                            tac = [min(float(x), 0.08) * 0.15 for x in tac]
                            live_i["tactile"] = tac
                        if hasattr(self.runtime, "_last_cmd") and self.runtime._last_cmd is not None:
                            self.runtime._last_cmd.gripper_width = float(gw)
                            self.runtime._last_cmd.gripper_force = force_v
                    elif fault == "premature_open":
                        if phase == "grasp":
                            gw = 0.0
                            force_v = 20.0
                        elif phase == "lift":
                            gw = 0.08
                            force_v = 20.0
                        else:
                            force_v = None
                        if force_v is not None:
                            fz = max(0.0, 0.08 - float(gw)) * force_v
                            if len(ft) < 6:
                                ft = [0.0] * 6
                            ft[2] = float(fz)
                            ft[4] = float(force_v)
                            ft[5] = float(gw)
                            if hasattr(self.runtime, "_last_cmd") and self.runtime._last_cmd is not None:
                                self.runtime._last_cmd.gripper_width = float(gw)
                                self.runtime._last_cmd.gripper_force = force_v
                    elif fault == "grasp_slip" and phase == "lift":
                        gw = 0.08
                        if len(ft) >= 6:
                            ft[2] = 0.0
                            ft[5] = 0.08
                        if hasattr(self.runtime, "_last_cmd") and self.runtime._last_cmd is not None:
                            self.runtime._last_cmd.gripper_width = 0.08
                    if gw is not None:
                        gripper_hist.append(float(gw))
                    if ft:
                        # [t_norm, fx, fy, fz, std, force, gripper]
                        ft_timeseries.append(
                            [i / max(ticks - 1, 1)] + [float(x) for x in ft[:6]]
                        )
                    # Phase-sliced metrics at grasp_tick / lift_tick (cheap every drop)
                    if i == grasp_start or i == lift_start:
                        tac_now = live_i.get("tactile") or tac or []
                        tac_peak = float(max(tac_now)) if tac_now else 0.0
                        fz = float(ft[2]) if len(ft) > 2 else 0.0
                        gw_v = float(gw) if gw is not None else (
                            float(ft[5]) if len(ft) > 5 else 0.0
                        )
                        slice_row = [float(i), gw_v, fz, tac_peak]
                        if i == grasp_start:
                            phase_slices["grasp"] = slice_row
                        else:
                            phase_slices["lift"] = slice_row
                except Exception:
                    pass
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        finally:
            self.runtime.stop()

        # Persist scene/wrist keyframes from the live buffer (never calib webcam).
        keyframe_paths = []
        live = {}
        try:
            live = self.runtime.export_live_context()
            frames = live.get("frames") or []
            out_dir = self.root / "deploy" / "mm_cache" / "scene_live"
            out_dir.mkdir(parents=True, exist_ok=True)
            import cv2
            import numpy as np
            # take up to 4 evenly spaced frames
            if frames:
                idxs = np.linspace(0, len(frames) - 1, num=min(4, len(frames)), dtype=int)
                for j, idx in enumerate(idxs):
                    fr = frames[int(idx)]
                    if (inject_fault or "").strip() == "vision_blackout":
                        fr = np.zeros_like(fr)
                    p = out_dir / f"scene_kf_{j:03d}.jpg"
                    bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR) if fr.ndim == 3 else fr
                    cv2.imwrite(str(p), bgr)
                    keyframe_paths.append(str(p))
        except Exception as e:
            live = {"error": str(e)}

        joint_stds = []
        if proprio_hist:
            import numpy as np
            arr = np.asarray(proprio_hist, dtype=np.float64)
            joint_stds = arr.std(axis=0).tolist()

        import numpy as np
        gw_std = float(np.std(gripper_hist)) if len(gripper_hist) > 1 else 0.0
        # Canonical gripper from hist[-1] (export snapshot can lag VLA overwrite).
        if gripper_hist:
            gw_canon = float(gripper_hist[-1])  # canonical gripper from hist
        else:
            gw_canon = live.get("gripper_width")
        hz = float(hz)
        duration_s = float(ticks) / max(hz, 1e-6)
        phase = {
            "grasp_start": grasp_start,
            "lift_start": lift_start,
            "ticks": ticks,
            "control_hz": hz,
            "duration_s": duration_s,
            "t_grasp_s": float(grasp_start) / max(hz, 1e-6),
            "t_lift_s": float(lift_start) / max(hz, 1e-6),
        }
        # Phase-mark each FT row: append phase_id 0=approach 1=grasp 2=lift
        ft_phased = []
        for row in ft_timeseries:
            t_norm = float(row[0]) if row else 0.0
            tick_i = int(round(t_norm * max(ticks - 1, 1)))
            if tick_i >= lift_start:
                pid = 2.0
            elif tick_i >= grasp_start:
                pid = 1.0
            else:
                pid = 0.0
            ft_phased.append(list(row[:7]) + [pid])
        return {
            "ticks": ticks,
            "commands": cmds,
            "last": str(last) if last else None,
            "keyframe_paths": keyframe_paths,
            "proprio": live.get("proprio"),
            "joint_stds": joint_stds,
            "gripper_width": gw_canon,
            "gripper_width_hist": gripper_hist,
            "gripper_width_std": gw_std,
            "ft_proxy": live.get("ft_proxy"),
            "ft_timeseries": ft_phased,
            "tactile": live.get("tactile"),
            "camera_source": live.get("camera_source", "unknown"),
            "grasp_phase": phase,
            "episode_duration_s": duration_s,
            "control_hz": hz,
            "inject_fault": (inject_fault or "").strip() or None,
            # Flat: [g_tick,g_gw,g_Fz,g_tac, l_tick,l_gw,l_Fz,l_tac]
            "phase_slices": (
                list(phase_slices.get("grasp") or [float(grasp_start), 0.0, 0.0, 0.0])
                + list(phase_slices.get("lift") or [float(lift_start), 0.0, 0.0, 0.0])
            ),
        }
