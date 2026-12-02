"""Grasp-window + FT timeseries + scene_kf artifact names for EpiDebug follow-ups."""
from __future__ import annotations
from pathlib import Path

ROOT = Path(r"C:\Users\Advait\Downloads\Unlocking-Intelligence-for-Robotics-main\Unlocking-Intelligence-for-Robotics-main")


def patch_handoff_names():
    p = ROOT / "preprocess" / "epidebug_handoff.py"
    t = p.read_text(encoding="utf-8")
    old = 'dst = art / f"kf_{i:03d}{src.suffix.lower() or \'.jpg\'}"'
    # try exact from file
    if "scene_kf_{i:03d}" in t:
        print("handoff names already scene_kf")
        return
    if 'f"kf_{i:03d}' not in t and "f'kf_{i:03d}" not in t:
        # dump lines 290-310
        lines = t.splitlines()
        for i in range(289, min(310, len(lines))):
            print(f"{i+1}:{lines[i]}")
        raise SystemExit("kf pattern missing")
    t = t.replace(
        'dst = art / f"kf_{i:03d}{src.suffix.lower() or \'.jpg\'}"',
        'dst = art / f"scene_kf_{i:03d}{src.suffix.lower() or \'.jpg\'}"  # never kf_000 webcam names',
    )
    if 'f"kf_{i:03d}' in t:
        # alternate quote style
        t = t.replace(
            "dst = art / f\"kf_{i:03d}{src.suffix.lower() or '.jpg'}\"",
            "dst = art / f\"scene_kf_{i:03d}{src.suffix.lower() or '.jpg'}\"  # never kf_000 webcam names",
        )
    if 'f"kf_{i:03d}' in t or "f'kf_{i:03d}" in t:
        raise SystemExit("replace failed for handoff")
    p.write_text(t, encoding="utf-8")
    print("patched handoff -> scene_kf_*")


def patch_run_control_grasp():
    p = ROOT / "deploy" / "modularity" / "bringup.py"
    t = p.read_text(encoding="utf-8")
    if "grasp_phase" in t and "ft_timeseries" in t:
        print("run_control already has grasp/ft")
        return

    old = '''        cmds = 0
        last = None
        proprio_hist = []
        try:
            for i in range(ticks):
                t0 = time.perf_counter()
                cmd = self.runtime.step()
                if cmd is not None:
                    cmds += 1
                    last = cmd
                    if verbose and i % max(1, ticks // 5) == 0:
                        print(f"  [{i:4d}] {self.runtime.report()} -> {cmd}")
                try:
                    snap = self.runtime.sensor_hub.snapshot()
                    if snap.proprio is not None:
                        proprio_hist.append(
                            [float(x) for x in list(snap.proprio)[:16]]
                        )
                except Exception:
                    pass
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        finally:
            self.runtime.stop()
'''
    new = '''        cmds = 0
        last = None
        proprio_hist = []
        gripper_hist = []
        ft_timeseries = []
        # Approach → grasp → lift windows (fractions of ticks)
        grasp_start = max(1, int(ticks * 0.45))
        lift_start = max(grasp_start + 1, int(ticks * 0.70))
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
                try:
                    if phase == "grasp":
                        # Force close; update mock joints/tactile
                        gcmd = self.runtime.adapter.close_gripper()
                        if cmd is not None:
                            cmd.gripper_width = gcmd.gripper_width
                            last = cmd
                        else:
                            last = gcmd
                        if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                            q = self.runtime.adapter.current_joints()
                            self.runtime.sensor_hub.set_mock_joints(
                                q, gripper=float(gcmd.gripper_width)
                            )
                    elif phase == "lift" and last is not None:
                        # Keep closed; nudge joints slightly "up"
                        q = self.runtime.adapter.current_joints().copy()
                        if len(q) > 1:
                            q[1] = float(q[1]) - 0.04  # shoulder lift proxy
                        self.runtime.adapter.set_joints(q)
                        if hasattr(self.runtime.sensor_hub, "set_mock_joints"):
                            self.runtime.sensor_hub.set_mock_joints(
                                q, gripper=float(getattr(last, "gripper_width", 0.01))
                            )
                        last.gripper_width = float(getattr(last, "gripper_width", 0.01))
                except Exception:
                    pass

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
                    if gw is not None:
                        gripper_hist.append(float(gw))
                    ft = live_i.get("ft_proxy") or []
                    if ft:
                        # [t_norm, fx, fy, fz, std, force, gripper]
                        ft_timeseries.append(
                            [i / max(ticks - 1, 1)] + [float(x) for x in ft[:6]]
                        )
                except Exception:
                    pass
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        finally:
            self.runtime.stop()
'''
    if old not in t:
        raise SystemExit("run_control loop block not found for grasp patch")
    t = t.replace(old, new)

    # Extend return dict
    old_ret = '''        return {
            "ticks": ticks,
            "commands": cmds,
            "last": str(last) if last else None,
            "keyframe_paths": keyframe_paths,
            "proprio": live.get("proprio"),
            "joint_stds": joint_stds,
            "gripper_width": live.get("gripper_width"),
            "ft_proxy": live.get("ft_proxy"),
            "tactile": live.get("tactile"),
            "camera_source": live.get("camera_source", "unknown"),
        }
'''
    new_ret = '''        import numpy as np
        gw_std = float(np.std(gripper_hist)) if len(gripper_hist) > 1 else 0.0
        return {
            "ticks": ticks,
            "commands": cmds,
            "last": str(last) if last else None,
            "keyframe_paths": keyframe_paths,
            "proprio": live.get("proprio"),
            "joint_stds": joint_stds,
            "gripper_width": live.get("gripper_width"),
            "gripper_width_hist": gripper_hist,
            "gripper_width_std": gw_std,
            "ft_proxy": live.get("ft_proxy"),
            "ft_timeseries": ft_timeseries,
            "tactile": live.get("tactile"),
            "camera_source": live.get("camera_source", "unknown"),
            "grasp_phase": {"grasp_start": grasp_start, "lift_start": lift_start, "ticks": ticks},
        }
'''
    if old_ret not in t:
        raise SystemExit("return dict not found")
    t = t.replace(old_ret, new_ret)
    p.write_text(t, encoding="utf-8")
    print("patched modularity bringup grasp/ft")


def patch_root_bringup_sensors():
    p = ROOT / "bringup.py"
    t = p.read_text(encoding="utf-8")
    if "ft_timeseries" in t and "none/mock-ok" in t:
        print("root bringup sensors already extended")
        return
    old = '''        sensors = {}
        if stats.get("gripper_width") is not None:
            sensors["gripper_width"] = [float(stats["gripper_width"])]
        if stats.get("ft_proxy"):
            sensors["wrist_ft_proxy"] = [float(x) for x in stats["ft_proxy"]]
        if stats.get("tactile"):
            sensors["tactile"] = [float(x) for x in stats["tactile"][:16]]
        symptom = "" if report.ok else "bringup not fully ready"
        if cam_src == "laptop_webcam":
            symptom = symptom or "bringup/camera-miswire"
'''
    new = '''        sensors = {}
        if stats.get("gripper_width") is not None:
            sensors["gripper_width"] = [float(stats["gripper_width"])]
        if stats.get("gripper_width_hist"):
            sensors["gripper_width_hist"] = [float(x) for x in stats["gripper_width_hist"][:64]]
        if stats.get("gripper_width_std") is not None:
            sensors["gripper_width_std"] = [float(stats["gripper_width_std"])]
        if stats.get("ft_proxy"):
            sensors["wrist_ft_proxy"] = [float(x) for x in stats["ft_proxy"]]
        # Flatten short F/T timeseries: [t,fx,fy,fz,std,force,gw] * N
        if stats.get("ft_timeseries"):
            flat = []
            for row in stats["ft_timeseries"][:48]:
                flat.extend(float(x) for x in row[:7])
            sensors["wrist_ft_timeseries"] = flat
        if stats.get("tactile"):
            sensors["tactile"] = [float(x) for x in stats["tactile"][:16]]
        symptom = "" if report.ok else "bringup not fully ready"
        if cam_src == "laptop_webcam":
            symptom = symptom or "bringup/camera-miswire"
        elif cam_src == "mock_scene" and report.ok:
            # Pipeline-only mock success — not a physics grasp claim
            symptom = symptom or "none/mock-ok"
'''
    if old not in t:
        raise SystemExit("root bringup sensor block not found")
    t = t.replace(old, new)
    # default ticks 40 (~8s at 5Hz) for approach-grasp-lift
    t = t.replace(
        'r.add_argument("--ticks", type=int, default=20)',
        'r.add_argument("--ticks", type=int, default=40)',
    )
    p.write_text(t, encoding="utf-8")
    print("patched root bringup sensors + ticks")


def main():
    patch_handoff_names()
    patch_run_control_grasp()
    patch_root_bringup_sensors()
    print("ALL OK")


if __name__ == "__main__":
    main()
