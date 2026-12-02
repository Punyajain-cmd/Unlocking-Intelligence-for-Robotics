"""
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
