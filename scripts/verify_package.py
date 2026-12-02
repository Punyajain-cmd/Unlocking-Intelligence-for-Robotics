#!/usr/bin/env python3
"""Package health check for RoboLang.

Run from repo root:
  python scripts/verify_package.py
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


CHECKS = []


def ok(name: str, detail: str = "") -> None:
    CHECKS.append((True, name, detail))
    print(f"  [OK]   {name}" + (f" — {detail}" if detail else ""))


def fail(name: str, detail: str = "") -> None:
    CHECKS.append((False, name, detail))
    print(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))


def check_imports() -> None:
    print("\n=== Imports ===")
    for mod in (
        "torch",
        "cv2",
        "yaml",
        "numpy",
        "robot.robot_config",
        "deploy.modularity.discovery",
        "deploy.modularity.analyze",
        "deploy.modularity.calibrate",
        "deploy.modularity.bringup",
        "universal_pipeline",
    ):
        try:
            importlib.import_module(mod)
            ok(mod)
        except Exception as e:
            fail(mod, str(e)[:120])


def check_presets() -> None:
    print("\n=== Robot presets ===")
    from robot.robot_config import list_presets, get_robot

    presets = list(list_presets())
    if len(presets) >= 5:
        ok("presets", ", ".join(presets))
    else:
        fail("presets", f"only {presets}")
    for name in presets:
        try:
            cfg = get_robot(name)
            ok(f"load:{name}", f"dof={cfg.dof}")
        except Exception as e:
            fail(f"load:{name}", str(e)[:120])


def check_checkpoints() -> None:
    print("\n=== Checkpoints ===")
    prefs = [
        ROOT / "checkpoints" / "champion_laptop" / "embodied_champion_best.pt",
        ROOT / "checkpoints" / "champion" / "embodied_champion_best.pt",
        ROOT / "checkpoints" / "champion_laptop" / "best_model.pt",
    ]
    found = [p for p in prefs if p.is_file() and p.stat().st_size > 1024]
    if found:
        ok("checkpoint", str(found[0].relative_to(ROOT)))
    else:
        fail("checkpoint", "no champion .pt found")


def check_modularity() -> None:
    print("\n=== Modularity smoke ===")
    from deploy.modularity import SystemDiscovery, SystemAnalyzer
    from robot.robot_config import list_presets

    disc_eng = SystemDiscovery(ROOT)
    ana_eng = SystemAnalyzer()
    presets = list(list_presets())
    n_ok = 0
    for name in presets:
        disc = disc_eng.run(robot_hint=name, probe_webcam=False, probe_ros2=False)
        ana = ana_eng.run(disc)
        if ana.ready and ana.morphology_ok:
            n_ok += 1
            ok(f"mod:{name}", f"mode={ana.sensor_mode}")
        else:
            fail(f"mod:{name}", f"ready={ana.ready} morph={ana.morphology_ok}")
    print(f"  modularity {n_ok}/{len(presets)}")


def check_docs() -> None:
    print("\n=== Docs ===")
    for rel in (
        "README.md",
        "RUNNING.md",
        "CONNECT_YOUR_ROBOT.md",
        "PROJECT_STATUS.md",
        "deploy/modularity/README.md",
        "TECHNICAL_SESSIONS_REPORT.md",
    ):
        p = ROOT / rel
        if p.is_file() and p.stat().st_size > 100:
            ok(rel)
        else:
            fail(rel, "missing or empty")


def main() -> int:
    print("RoboLang package verify")
    print("root:", ROOT)
    check_imports()
    check_presets()
    check_checkpoints()
    check_modularity()
    check_docs()
    n_fail = sum(1 for c in CHECKS if not c[0])
    n_ok = sum(1 for c in CHECKS if c[0])
    print(f"\nResult: {n_ok} ok, {n_fail} fail")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
