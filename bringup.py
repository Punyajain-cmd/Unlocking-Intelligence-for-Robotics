"""
bringup.py — On-robot modular boot for ANY robot.

Deploy this repo on the robot computer, then:

  python bringup.py boot --robot ur5
  python bringup.py boot --robot franka_panda --capture-calib
  python bringup.py run  --robot ur5 --command "Pick up the red cube." --ticks 40
  python bringup.py multi-smoke   # discover+analyze across presets

Phases: discover → analyze → calibrate → control (decide / plan / act).
Same VLA checkpoint generalises across morphologies via RobotMorphologyEmbedding.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cmd_boot(args):
    from deploy.modularity import ModularBringup

    mb = ModularBringup(ROOT)
    report = mb.boot(
        robot=args.robot,
        checkpoint=args.checkpoint,
        calib_dir=args.calib_dir,
        capture_calib=args.capture_calib,
        skip_control_init=args.skip_control_init,
    )
    print("\nBOOT", "OK" if report.ok else "NOT READY")
    return 0 if report.ok else 2


def cmd_run(args):
    from deploy.modularity import ModularBringup

    mb = ModularBringup(ROOT)
    report = mb.boot(
        robot=args.robot,
        checkpoint=args.checkpoint,
        calib_dir=args.calib_dir,
        capture_calib=args.capture_calib,
        skip_control_init=False,
    )
    if not report.ok:
        print("Bringup not ready; aborting control.")
        return 2
    print("\n=== CONTROL LOOP ===")
    inject = (getattr(args, "inject_fault", None) or "").strip() or None
    stats = mb.run_control(
        command=args.command,
        ticks=args.ticks,
        verbose=args.verbose,
        inject_fault=inject,
    )
    print("Control stats:", stats)
    try:
        from preprocess.live_drop import drop_after_control
        cam_src = str(stats.get("camera_source") or "")
        # Prefer live scene/wrist keyframes from the control buffer.
        kf = stats.get("keyframe_paths") or []
        sensors = {}
        hist = stats.get("gripper_width_hist") or []
        # Canonical scalar = last hist sample (not lagging export snapshot).
        if hist:
            sensors["gripper_width"] = [float(hist[-1])]
        elif stats.get("gripper_width") is not None:
            sensors["gripper_width"] = [float(stats["gripper_width"])]
        if hist:
            sensors["gripper_width_hist"] = [float(x) for x in hist[:64]]
        if stats.get("gripper_width_std") is not None:
            sensors["gripper_width_std"] = [float(stats["gripper_width_std"])]
        if stats.get("ft_proxy"):
            sensors["wrist_ft_proxy"] = [float(x) for x in stats["ft_proxy"]]
        # Flatten F/T timeseries: [t,fx,fy,fz,std,force,gw,phase_id] * N
        # phase_id: 0=approach 1=grasp 2=lift
        if stats.get("ft_timeseries"):
            flat = []
            for row in stats["ft_timeseries"][:48]:
                flat.extend(float(x) for x in row[:8])
            sensors["wrist_ft_timeseries"] = flat
        gp = stats.get("grasp_phase") or {}
        if gp:
            sensors["control_phase_bounds"] = [
                float(gp.get("t_grasp_s", 0.0)),
                float(gp.get("t_lift_s", 0.0)),
                float(gp.get("duration_s", stats.get("episode_duration_s") or 0.0)),
                float(gp.get("control_hz", stats.get("control_hz") or 5.0)),
                float(gp.get("grasp_start", 0)),
                float(gp.get("lift_start", 0)),
                float(gp.get("ticks", 0)),
            ]
        if stats.get("tactile"):
            sensors["tactile"] = [float(x) for x in stats["tactile"][:16]]
        # Phase slices: [grasp_tick,gw,Fz,tac_peak, lift_tick,gw,Fz,tac_peak]
        if stats.get("phase_slices"):
            sensors["phase_slices"] = [float(x) for x in stats["phase_slices"][:8]]
        # Explicit CLI symptom wins; else map inject_fault; else camera heuristics.
        cli_symptom = (getattr(args, "failure_symptom", None) or "").strip()
        inject = (getattr(args, "inject_fault", None) or "").strip()
        _INJECT_SYMPTOM = {
            "grasp_slip": "grasp-slip/opened-on-lift",
            "soft_grasp": "soft-grasp/weak-hold",
            "premature_open": "premature-open/at-lift",
            "gripper_never_closed": "gripper-never-closed",
            "force_spike": "wrist-ft/force-spike",
            "vision_blackout": "vision/blackout",
            "joint_limit": "joint-limit/near-singularity",
        }
        symptom = cli_symptom
        if not symptom and inject:
            symptom = _INJECT_SYMPTOM.get(inject, f"inject/{inject}")
        if not symptom:
            symptom = "" if report.ok else "bringup not fully ready"
        if not symptom and cam_src == "laptop_webcam":
            symptom = "bringup/camera-miswire"
        elif not symptom and cam_src == "mock_scene" and report.ok:
            # Pipeline-only mock success — not a physics grasp claim
            symptom = "none/mock-ok"
        meta = drop_after_control(
            command=args.command,
            robot=args.robot or "ur5",
            keyframe_paths=kf,
            # Only fall back to calib if we truly have no live frames.
            calib_dir=(None if kf else getattr(args, "calib_dir", "calib_images")),
            proprio=stats.get("proprio"),
            joint_stds=stats.get("joint_stds"),
            sensors=sensors or None,
            camera_source=cam_src,
            episode_duration_s=float(stats.get("episode_duration_s") or 0.0) or None,
            control_hz=float(stats.get("control_hz") or 5.0),
            root=ROOT,
            failure_symptom=symptom,
            hypotheses_seed=[],
        )
        print("EpiDebug drop:", meta.get("packet_path"))
        print("  session_id:", meta.get("session_id"), "packet_id:", meta.get("packet_id"))
        print("  camera_source:", meta.get("camera_source"), "symptom:", meta.get("failure_symptom"))
    except Exception as e:
        print("EpiDebug drop skipped:", e)
    return 0


def cmd_multi_smoke(args):
    from deploy.modularity import SystemDiscovery, SystemAnalyzer
    from robot.robot_config import list_presets

    robots = args.robots or list_presets()
    print("Multi-robot modularity smoke")
    ok = 0
    for name in robots:
        disc = SystemDiscovery(ROOT).run(robot_hint=name, probe_webcam=False, probe_ros2=False)
        ana = SystemAnalyzer().run(disc)
        status = "OK" if ana.ready and ana.morphology_ok else "FAIL"
        if status == "OK":
            ok += 1
        print(
            f"  [{status}] {name:<16} dof={disc.robot_dof:<3} "
            f"ckpt={bool(ana.checkpoint)} mode={ana.sensor_mode}"
        )
    print(f"Passed {ok}/{len(robots)}")
    return 0 if ok == len(robots) else 1


def main():
    ap = argparse.ArgumentParser(description="Modular multi-robot bringup")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("boot", help="discover → analyze → calibrate → init control")
    b.add_argument("--robot", default=None, help="preset name or YAML path")
    b.add_argument("--checkpoint", default=None)
    b.add_argument("--calib-dir", default="calib_images")
    b.add_argument("--capture-calib", action="store_true")
    b.add_argument("--skip-control-init", action="store_true")
    b.set_defaults(func=cmd_boot)

    r = sub.add_parser("run", help="full boot + control loop")
    r.add_argument("--robot", default="ur5")
    r.add_argument("--checkpoint", default=None)
    r.add_argument("--calib-dir", default="calib_images")
    r.add_argument("--capture-calib", action="store_true")
    r.add_argument("--command", default="Pick up the red cube.")
    r.add_argument("--ticks", type=int, default=40)
    r.add_argument("--verbose", action="store_true")
    r.add_argument(
        "--failure-symptom",
        default="",
        help="concrete failure_symptom for EpiDebug (overrides none/mock-ok)",
    )
    r.add_argument(
        "--inject-fault",
        default="",
        choices=["", "grasp_slip", "soft_grasp", "premature_open", "gripper_never_closed", "force_spike", "vision_blackout", "joint_limit"],
        help="mock bringup fault injection during control ticks",
    )
    r.set_defaults(func=cmd_run)

    m = sub.add_parser("multi-smoke", help="analyze morphology readiness for many robots")
    m.add_argument(
        "--robots",
        nargs="*",
        default=None,
        help="subset of presets (default: all)",
    )
    m.set_defaults(func=cmd_multi_smoke)

    args = ap.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
