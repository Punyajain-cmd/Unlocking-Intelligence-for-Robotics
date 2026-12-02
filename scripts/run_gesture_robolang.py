"""
scripts/run_gesture_robolang.py

Bridge the sibling Hand_Gesture_Project vocabulary into RoboLang inference.

Examples:
  python scripts/run_gesture_robolang.py --list
  python scripts/run_gesture_robolang.py --gesture pinch --robot ur5
  python scripts/run_gesture_robolang.py --gesture fist --adapt --calib-dir calib_images
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integrations.gesture_commands import command_for_gesture, list_gestures
from integrations.sibling_paths import describe


def main():
    ap = argparse.ArgumentParser(description="Gesture -> RoboLang command bridge")
    ap.add_argument("--list", action="store_true", help="List gesture mappings")
    ap.add_argument("--gesture", default="pinch", help="Gesture name")
    ap.add_argument("--robot", default="ur5")
    ap.add_argument("--model-path", default="checkpoints/champion/embodied_champion_best.pt")
    ap.add_argument("--adapt", action="store_true")
    ap.add_argument("--calib-dir", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Only print mapped command")
    args = ap.parse_args()

    info = describe()
    print("Sibling paths:")
    for k, v in info.items():
        print(f"  {k}: {v}")

    if args.list:
        from integrations.gesture_commands import GESTURE_COMMANDS
        for g, gc in GESTURE_COMMANDS.items():
            print(f"  {g:<12} -> {gc.command}  ({gc.notes})")
        return

    cmd = command_for_gesture(args.gesture)
    print(f"Gesture {args.gesture!r} -> {cmd!r}")
    if args.dry_run:
        return

    from inference import run_inference
    run_inference(
        robot=args.robot,
        command=cmd,
        model_path=args.model_path if Path(args.model_path).exists() else None,
        adapt=args.adapt,
        calib_dir=args.calib_dir,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
