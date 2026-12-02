"""
robot_connect.py
────────────────
The ONLY script most users need to connect this model to any robot.

3-step flow
───────────
  1. Describe your robot (or pick a preset)
  2. Choose sensors: mock | webcam | ros2
  3. Run with a language command — all inference stays on this machine

Examples
────────
  # List supported preset arms
  python robot_connect.py list

  # Demo on laptop (no hardware)
  python robot_connect.py run --robot ur5 --command "Pick up the red cube."

  # Webcam + your words
  python robot_connect.py run --robot franka_panda --webcam \\
      --command "Move the block to the left."

  # ROS 2 real robot (edit deploy/ros2_manifest.yaml first)
  python robot_connect.py run --robot robot_configs/ur5.yaml --ros2 \\
      --command "Grasp the object."

  # Physical Intelligence π₀ checkpoint (if installed)
  python robot_connect.py run --robot ur5 --openpi ./checkpoints/pi0 \\
      --command "fold the towel."

  # Create config for a new robot
  python robot_connect.py init --name my_cell
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def cmd_list():
    from robot.robot_config import list_presets
    print("\nPreset robots:")
    for n in list_presets():
        print(f"  • {n}")
    print("\nCustom YAML configs in robot_configs/:")
    for p in sorted((ROOT / "robot_configs").glob("*.yaml")):
        print(f"  • {p.name}")
    print("\nUse: python robot_connect.py run --robot <name_or_yaml> --command \"...\"\n")


def cmd_init(name: str):
    src = ROOT / "robot_configs" / "custom_template.yaml"
    dst = ROOT / "robot_configs" / f"{name}.yaml"
    if dst.exists():
        print(f"Already exists: {dst}")
        return
    shutil.copy(src, dst)
    print(f"Created {dst}")
    print("Edit joint names/limits, then:")
    print(f"  python robot_connect.py run --robot {dst} --command \"your task\"")


def cmd_run(args):
    manifest = _build_manifest(args)
    manifest_path = ROOT / "deploy" / "_user_manifest.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    import yaml
    with open(manifest_path, "w") as f:
        yaml.dump(manifest, f)

    robot = args.robot
    if not Path(robot).exists() and not robot.endswith(".yaml"):
        yaml_path = ROOT / "robot_configs" / f"{robot}.yaml"
        if yaml_path.exists():
            robot = str(yaml_path)

    from deploy.edge_runtime import EdgeRuntime

    print("\n" + "=" * 60)
    print("  RoboLang — Connect to your robot")
    print("=" * 60)
    print(f"  Robot    : {robot}")
    print(f"  Command  : {args.command}")
    print(f"  Sensors  : {manifest.get('mode')}")
    print(f"  Model    : {manifest.get('model', {}).get('type')}")
    print("=" * 60 + "\n")

    runtime = EdgeRuntime(
        robot_name=robot,
        model_path=args.checkpoint,
        sensor_manifest=str(manifest_path),
        control_hz=args.hz,
        model_type=manifest["model"]["type"],
        openpi_checkpoint=args.openpi,
        openpi_hf_repo=args.openpi_hf,
    )
    runtime.set_command(args.command)
    runtime.start()

    dt = 1.0 / args.hz
    ticks = args.ticks
    try:
        for i in range(ticks):
            t0 = time.perf_counter()
            cmd = runtime.step()
            if args.verbose and cmd and i % max(1, ticks // 10) == 0:
                print(f"  [{i:4d}] {runtime.report()}  ->  {cmd}")
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        runtime.stop()

    print(f"\nDone. Stats: {runtime.stats}")
    if manifest.get("mode") == "ros2":
        print("ROS2: joint commands published to",
              manifest.get("ros2", {}).get("topics", {}).get("joint_cmd", "/robolang/joint_cmd"))


def _build_manifest(args) -> dict:
    if args.ros2:
        mode = "ros2"
        base = ROOT / "deploy" / "ros2_manifest.yaml"
    elif args.webcam:
        mode = "live"
        base = ROOT / "deploy" / "robot_manifest.yaml"
    else:
        mode = "mock"
        base = ROOT / "deploy" / "robot_manifest.yaml"

    import yaml
    cfg = {}
    if base.exists():
        with open(base) as f:
            cfg = yaml.safe_load(f) or {}

    cfg["mode"] = mode
    cfg["control_hz"] = args.hz
    mtype = "openpi" if args.openpi or args.openpi_hf else "embodied_wam"
    cfg["model"] = {
        "type": mtype,
        "checkpoint": args.checkpoint or "checkpoints/champion/embodied_champion_best.pt",
        "openpi_checkpoint": args.openpi,
        "openpi_hf_repo": args.openpi_hf,
    }
    return cfg


def main():
    ap = argparse.ArgumentParser(description="Connect Embodied WAM model to any robot")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("list", help="List robot presets")

    p_init = sub.add_parser("init", help="Create robot_configs/<name>.yaml from template")
    p_init.add_argument("--name", required=True)

    p_run = sub.add_parser("run", help="Run real-time control loop")
    p_run.add_argument("--robot", default="ur5", help="Preset or path to robot YAML")
    p_run.add_argument("--command", default="Pick up the object and place it on the table.")
    p_run.add_argument("--checkpoint", default=None, help="Embodied .pt checkpoint")
    p_run.add_argument("--openpi", default=None, help="openpi checkpoint directory or .safetensors")
    p_run.add_argument("--openpi-hf", default=None, dest="openpi_hf", help="HF repo for pi weights")
    p_run.add_argument("--webcam", action="store_true")
    p_run.add_argument("--ros2", action="store_true", help="Use ROS2 sensors (rclpy)")
    p_run.add_argument("--hz", type=float, default=20.0, help="Control rate (lower on CPU)")
    p_run.add_argument("--ticks", type=int, default=200)
    p_run.add_argument("--verbose", action="store_true")
    p_run.add_argument("--demo", action="store_true", help="Short demo (50 ticks)")

    args = ap.parse_args()

    if args.cmd is None:
        ap.print_help()
        return

    if args.cmd == "list":
        cmd_list()
        return

    if args.cmd == "run" and getattr(args, "demo", False):
        args.ticks = 50
        args.verbose = True
        args.hz = min(args.hz, 15.0)

    if args.cmd == "init":
        cmd_init(args.name)
    elif args.cmd == "run":
        cmd_run(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
