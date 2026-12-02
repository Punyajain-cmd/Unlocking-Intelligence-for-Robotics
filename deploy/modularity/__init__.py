"""Modular on-robot bringup: discover -> analyze -> calibrate -> control."""
from .bringup import ModularBringup, BringupReport
from .discovery import SystemDiscovery, DiscoveryReport
from .analyze import SystemAnalyzer, AnalysisReport
from .calibrate import AutoCalibrator, CalibrationReport

__all__ = [
    "ModularBringup",
    "BringupReport",
    "SystemDiscovery",
    "DiscoveryReport",
    "SystemAnalyzer",
    "AnalysisReport",
    "AutoCalibrator",
    "CalibrationReport",
]
