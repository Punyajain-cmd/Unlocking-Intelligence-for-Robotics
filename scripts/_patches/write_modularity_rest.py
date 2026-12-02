from pathlib import Path
mod = Path("deploy/modularity")

(mod / "analyze.py").write_text(r'''"""
analyze.py — turn DiscoveryReport into a deployment plan.

Decides sensor mode, quantisation, control rate, and whether the morphology
is ready for cross-robot generalisation (RobotMorphologyEmbedding).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .discovery import DiscoveryReport


@dataclass
class AnalysisReport:
    ready: bool = False
    sensor_mode: str = "mock"          # mock | webcam | ros2
    control_hz: float = 10.0
    quantize: str = "none"
    model_type: str = "embodied_wam"
    checkpoint: str = ""
    robot: str = ""
    dof: int = 0
    morphology_ok: bool = False
    risks: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    plan: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class SystemAnalyzer:
    def run(self, discovery: DiscoveryReport) -> AnalysisReport:
        a = AnalysisReport(
            robot=discovery.selected_robot,
            dof=discovery.robot_dof,
            checkpoint=discovery.preferred_checkpoint,
        )

        # Sensor mode preference: ros2 > webcam > mock
        if discovery.ros2_available:
            a.sensor_mode = "ros2"
            a.control_hz = 30.0
            a.recommendations.append("ROS 2 detected — using live joint_states / camera topics when configured.")
        elif discovery.webcam_indices:
            a.sensor_mode = "webcam"
            a.control_hz = 10.0
            a.recommendations.append(
                f"Webcam index {discovery.webcam_indices[0]} available — use for vision + calib."
            )
        else:
            a.sensor_mode = "mock"
            a.control_hz = 5.0
            a.recommendations.append("No live camera/ROS 2 — mock sensors for bringup smoke.")

        if discovery.cuda_available:
            a.quantize = "fp16"
            a.control_hz = max(a.control_hz, 30.0)
            a.recommendations.append(f"CUDA device: {discovery.cuda_device}")
        else:
            a.quantize = "none"
            a.control_hz = min(a.control_hz, 10.0)
            a.risks.append("CPU-only — keep control_hz low; action chunking still helps.")

        if not discovery.preferred_checkpoint:
            a.risks.append("No VLA checkpoint found — will fall back to rule-based / random init.")
        if discovery.robot_dof <= 0:
            a.risks.append("Robot DOF unknown — provide --robot preset or YAML.")
        else:
            a.morphology_ok = True

        a.ready = a.morphology_ok and bool(discovery.selected_robot)
        a.plan = {
            "phases": ["discover", "analyze", "calibrate", "control"],
            "robot": a.robot,
            "dof": a.dof,
            "sensor_mode": a.sensor_mode,
            "control_hz": a.control_hz,
            "checkpoint": a.checkpoint,
            "quantize": a.quantize,
            "model_type": a.model_type,
            "generalisation": {
                "morphology_embedding": a.morphology_ok,
                "motion_transfer": True,
                "sim2real_adapt": True,
            },
        }
        return a
''', encoding="utf-8")

(mod / "calibrate.py").write_text(r'''"""
calibrate.py — self-calibration before control.

1) Capture / load workspace calib frames
2) Run sim2real BN + TTA adaptation on the loaded policy
3) Sanity-check joint home + workspace gate
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .analyze import AnalysisReport
from .discovery import DiscoveryReport

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class CalibrationReport:
    ok: bool = False
    n_calib_frames: int = 0
    calib_dir: str = ""
    tta_loss: Optional[float] = None
    bn_layers: int = 0
    home_joints: List[float] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class AutoCalibrator:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else ROOT

    def run(
        self,
        discovery: DiscoveryReport,
        analysis: AnalysisReport,
        pipeline=None,
        calib_dir: Optional[str] = None,
        capture_if_missing: bool = False,
        n_frames: int = 16,
    ) -> CalibrationReport:
        rep = CalibrationReport()
        calib_path = Path(calib_dir) if calib_dir else self.root / "calib_images"
        rep.calib_dir = str(calib_path)

        frames = self._load_frames(calib_path)
        if len(frames) < 4 and capture_if_missing and discovery.webcam_indices:
            frames = self._capture(discovery.webcam_indices[0], n_frames, calib_path)
        rep.n_calib_frames = len(frames)

        from robot.robot_config import get_robot
        cfg = get_robot(analysis.robot)
        rep.home_joints = [float(x) for x in cfg.home_config.tolist()]

        if pipeline is None:
            if len(frames) < 4:
                rep.notes.append(
                    f"Need >=4 calib frames in {calib_path}; skipping TTA "
                    "(run scripts/capture_calib.py)."
                )
                rep.ok = True  # morphology home still valid
                return rep
            from universal_pipeline import UniversalPipeline
            ckpt = analysis.checkpoint
            model_path = str(self.root / ckpt) if ckpt and not Path(ckpt).is_absolute() else ckpt
            pipeline = UniversalPipeline.for_robot(
                analysis.robot,
                model_path=model_path if model_path and Path(model_path).exists() else None,
                adapt=True,
            )

        if len(frames) >= 4 and getattr(pipeline, "s2r_adapter", None) is not None:
            pipeline.adapt_to_environment(frames, verbose=True)
            # best-effort stats from adapter
            adapter = pipeline.s2r_adapter
            rep.bn_layers = getattr(adapter.bn_upd, "num_bn_layers", 0)
            rep.tta_loss = None
            rep.notes.append("Sim2real adaptation applied on real/workspace frames.")
            rep.ok = True
        elif len(frames) >= 4:
            rep.notes.append("Frames present but no s2r_adapter — model may be rule-fallback.")
            rep.ok = True
        else:
            rep.notes.append("Calibration skipped (insufficient frames).")
            rep.ok = True

        # Workspace gate smoke on home EE if kinematics available
        try:
            from robot.robot_adapter import RobotAdapter
            ad = RobotAdapter(cfg)
            ok = ad._workspace_ok((0.3, 0.0, 0.5))
            rep.notes.append(f"workspace_gate(0.3,0,0.5)={'ok' if ok else 'reject'}")
        except Exception as e:
            rep.notes.append(f"workspace probe failed: {e}")

        return rep

    def _load_frames(self, path: Path) -> List[np.ndarray]:
        if not path.is_dir():
            return []
        try:
            import cv2
        except Exception:
            return []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        frames = []
        for p in sorted(path.iterdir()):
            if p.suffix.lower() not in exts:
                continue
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return frames

    def _capture(self, camera: int, n: int, out: Path) -> List[np.ndarray]:
        import time
        import cv2
        out.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(camera, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera)
        frames = []
        for i in range(n):
            ret, bgr = cap.read()
            if not ret:
                continue
            time.sleep(0.08)
            path = out / f"calib_{i:03d}.jpg"
            cv2.imwrite(str(path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames
''', encoding="utf-8")

(mod / "bringup.py").write_text(r'''"""
bringup.py — ModularBringup orchestrator.

Boot sequence on the robot computer:
  1. Discover  — arms, sensors, compute, checkpoints
  2. Analyze   — pick mode / hz / quant / morphology plan
  3. Calibrate — calib frames + sim2real adapt + home sanity
  4. Control   — EdgeRuntime decide/plan/act loop (same weights, any DOF)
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

    def _init_runtime(self) -> Dict[str, Any]:
        assert self.analysis is not None
        from deploy.edge_runtime import EdgeRuntime
        import yaml

        manifest = {
            "robot": self.analysis.robot,
            "mode": "mock" if self.analysis.sensor_mode == "mock" else self.analysis.sensor_mode,
            "target_fps": 30,
            "control_hz": self.analysis.control_hz,
            "proprio_dim": max(self.analysis.dof, 1),
            "sensors": {
                "camera": True,
                "lidar": self.analysis.sensor_mode == "ros2",
                "tactile": False,
                "thermal": False,
                "proprio": True,
            },
            "camera_id": (self.discovery.webcam_indices[0] if self.discovery and self.discovery.webcam_indices else 0),
            "image_size": [224, 224],
            "model": {
                "type": self.analysis.model_type,
                "checkpoint": self.analysis.checkpoint,
                "quantize": self.analysis.quantize,
                "action_horizon": 8,
            },
        }
        # EdgeRuntime SensorHub expects mock|live|ros2
        if manifest["mode"] == "webcam":
            manifest["mode"] = "live"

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
        try:
            for i in range(ticks):
                t0 = time.perf_counter()
                cmd = self.runtime.step()
                if cmd is not None:
                    cmds += 1
                    last = cmd
                    if verbose and i % max(1, ticks // 5) == 0:
                        print(f"  [{i:4d}] {self.runtime.report()} -> {cmd}")
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        finally:
            self.runtime.stop()
        return {"ticks": ticks, "commands": cmds, "last": str(last) if last else None}
''', encoding="utf-8")

print("wrote analyze/calibrate/bringup")
