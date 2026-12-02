"""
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

        # Prefer ROS 2 on real robots; otherwise mock for stable on-PC bringup.
        # Webcam can be enabled later once the device is exclusively available.
        if discovery.ros2_available:
            a.sensor_mode = "ros2"
            a.control_hz = 30.0
            a.recommendations.append(
                "ROS 2 detected — using live joint_states / camera topics when configured."
            )
        else:
            a.sensor_mode = "mock"
            a.control_hz = 5.0 if not discovery.cuda_available else 15.0
            a.recommendations.append(
                "Using mock sensors for modular bringup (swap to ROS 2 on the robot PC)."
            )
            if discovery.webcam_indices:
                a.recommendations.append(
                    f"Webcam index {discovery.webcam_indices[0]} seen — available for calib capture."
                )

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
