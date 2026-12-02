"""Unit tests for modular multi-robot bringup (no webcam / ROS required)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_presets_load():
    from robot.robot_config import list_presets, get_robot

    presets = list(list_presets())
    assert "ur5" in presets
    assert len(presets) >= 5
    for name in presets:
        cfg = get_robot(name)
        assert cfg.dof > 0


def test_discovery_analyze_ur5():
    from deploy.modularity import SystemDiscovery, SystemAnalyzer

    disc = SystemDiscovery(ROOT).run(robot_hint="ur5", probe_webcam=False, probe_ros2=False)
    assert disc.selected_robot == "ur5"
    assert disc.robot_dof > 0
    ana = SystemAnalyzer().run(disc)
    assert ana.morphology_ok
    assert ana.sensor_mode in ("mock", "webcam", "ros2")


def test_multi_smoke_all_presets():
    from deploy.modularity import SystemDiscovery, SystemAnalyzer
    from robot.robot_config import list_presets

    ok = 0
    presets = list(list_presets())
    for name in presets:
        disc = SystemDiscovery(ROOT).run(robot_hint=name, probe_webcam=False, probe_ros2=False)
        ana = SystemAnalyzer().run(disc)
        if ana.ready and ana.morphology_ok:
            ok += 1
    assert ok == len(presets)


def test_bringup_cli_importable():
    import bringup

    assert hasattr(bringup, "cmd_boot")
    assert hasattr(bringup, "cmd_multi_smoke")
