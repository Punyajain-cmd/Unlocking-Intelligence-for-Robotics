"""Residual fixes: canonical gripper, vision episode timing, FT phase marks."""
from __future__ import annotations
from pathlib import Path

ROOT = Path(r"C:\Users\Advait\Downloads\Unlocking-Intelligence-for-Robotics-main\Unlocking-Intelligence-for-Robotics-main")


def patch_modularity_return():
    p = ROOT / "deploy" / "modularity" / "bringup.py"
    t = p.read_text(encoding="utf-8")
    if "canonical gripper from hist" in t:
        print("modularity return already canonical")
        return
    old = '''        import numpy as np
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
    new = '''        import numpy as np
        gw_std = float(np.std(gripper_hist)) if len(gripper_hist) > 1 else 0.0
        # Canonical gripper from hist[-1] (export snapshot can lag VLA overwrite).
        if gripper_hist:
            gw_canon = float(gripper_hist[-1])  # canonical gripper from hist
        else:
            gw_canon = live.get("gripper_width")
        hz = float(hz)
        duration_s = float(ticks) / max(hz, 1e-6)
        phase = {
            "grasp_start": grasp_start,
            "lift_start": lift_start,
            "ticks": ticks,
            "control_hz": hz,
            "duration_s": duration_s,
            "t_grasp_s": float(grasp_start) / max(hz, 1e-6),
            "t_lift_s": float(lift_start) / max(hz, 1e-6),
        }
        # Phase-mark each FT row: append phase_id 0=approach 1=grasp 2=lift
        ft_phased = []
        for row in ft_timeseries:
            t_norm = float(row[0]) if row else 0.0
            tick_i = int(round(t_norm * max(ticks - 1, 1)))
            if tick_i >= lift_start:
                pid = 2.0
            elif tick_i >= grasp_start:
                pid = 1.0
            else:
                pid = 0.0
            ft_phased.append(list(row[:7]) + [pid])
        return {
            "ticks": ticks,
            "commands": cmds,
            "last": str(last) if last else None,
            "keyframe_paths": keyframe_paths,
            "proprio": live.get("proprio"),
            "joint_stds": joint_stds,
            "gripper_width": gw_canon,
            "gripper_width_hist": gripper_hist,
            "gripper_width_std": gw_std,
            "ft_proxy": live.get("ft_proxy"),
            "ft_timeseries": ft_phased,
            "tactile": live.get("tactile"),
            "camera_source": live.get("camera_source", "unknown"),
            "grasp_phase": phase,
            "episode_duration_s": duration_s,
            "control_hz": hz,
        }
'''
    if old not in t:
        raise SystemExit("modularity return block missing")
    p.write_text(t.replace(old, new), encoding="utf-8")
    print("patched modularity return")


def patch_root_bringup():
    p = ROOT / "bringup.py"
    t = p.read_text(encoding="utf-8")
    if "episode_duration_s=" in t and "control_phase_bounds" in t:
        print("root bringup already residual-patched")
        return
    old = '''        sensors = {}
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
            root=ROOT,
            failure_symptom=symptom,
            hypotheses_seed=[],
        )
'''
    new = '''        sensors = {}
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
        symptom = "" if report.ok else "bringup not fully ready"
        if cam_src == "laptop_webcam":
            symptom = symptom or "bringup/camera-miswire"
        elif cam_src == "mock_scene" and report.ok:
            # Pipeline-only mock success — not a physics grasp claim
            symptom = symptom or "none/mock-ok"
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
'''
    if old not in t:
        raise SystemExit("root bringup block missing")
    p.write_text(t.replace(old, new), encoding="utf-8")
    print("patched root bringup")


def patch_live_drop():
    p = ROOT / "preprocess" / "live_drop.py"
    t = p.read_text(encoding="utf-8")
    if "episode_duration_s" in t and "fps_hint" in t:
        print("live_drop already has episode timing")
        # still ensure write passes through
    # Rewrite file for clarity
    p.write_text('''"""Drop an EpiDebug evidence packet after a VLA/WAM control or inference step."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .epidebug_handoff import write_epidebug_packet
from .multimodal_ingest import MultimodalIngestor


def drop_after_control(
    *,
    command: str,
    robot: str = "ur5",
    keyframe_paths: Optional[Sequence[str]] = None,
    calib_dir: Optional[str] = None,
    proprio: Optional[Sequence[float]] = None,
    joint_stds: Optional[Sequence[float]] = None,
    sensors: Optional[Dict[str, Any]] = None,
    camera_source: str = "",
    failure_symptom: str = "",
    hypotheses_seed: Optional[List[Dict[str, Any]]] = None,
    session_id: Optional[str] = None,
    root: Optional[Path] = None,
    notify_meta_path: Optional[Path] = None,
    episode_duration_s: Optional[float] = None,
    control_hz: float = 5.0,
) -> Dict[str, Any]:
    """Build compact packet from control context and write EpiDebug v0.1 drop."""
    root = Path(root) if root else Path.cwd()
    images: List[str] = list(keyframe_paths or [])
    used_calib_fallback = False
    if not images and calib_dir:
        cdir = Path(calib_dir)
        if not cdir.is_absolute():
            cdir = root / cdir
        if cdir.is_dir():
            images = [str(p) for p in sorted(cdir.glob("*.jpg"))[:4]]
            images += [str(p) for p in sorted(cdir.glob("*.png"))[:4]]
            images = images[:4]
            used_calib_fallback = bool(images)

    symptom = (failure_symptom or "").strip()
    if used_calib_fallback or camera_source in ("laptop_webcam", "calib_images"):
        if not symptom:
            symptom = "bringup/camera-miswire"
    if proprio is None:
        if not symptom:
            symptom = "bringup/proprio-missing"
        proprio_list: Optional[List[float]] = None
    else:
        proprio_list = [float(x) for x in list(proprio)[:64]]

    sensor_payload: Dict[str, Any] = dict(sensors or {})
    if joint_stds is not None:
        sensor_payload["joint_stds"] = [float(x) for x in list(joint_stds)[:32]]
    if camera_source:
        sensor_payload.setdefault("camera_source_code", [hash(camera_source) % 1000 / 1000.0])

    # Canonicalize gripper_width from hist[-1] if both present
    hist = sensor_payload.get("gripper_width_hist")
    if hist:
        sensor_payload["gripper_width"] = [float(hist[-1])]

    ing = MultimodalIngestor(work_dir=root / "deploy" / "mm_cache")
    pkt = ing.ingest(
        instruction=command,
        text=command,
        images=images or None,
        robot_hint=robot,
        proprio=proprio_list,
        sensors=sensor_payload or None,
    )
    if camera_source:
        pkt.notes.append(f"camera_source={camera_source}")
    if used_calib_fallback:
        pkt.notes.append("vision_fallback=calib_images")
        pkt.scene_summary = (
            (pkt.scene_summary + " ").strip()
            + " [WARN: calib/webcam frames — not scene/wrist cam]"
        )[:400]

    # Align vision timing with control episode (keyframes are sparse samples).
    dur = float(episode_duration_s) if episode_duration_s else 0.0
    hz = float(control_hz) if control_hz else 5.0
    if dur <= 0 and sensor_payload.get("control_phase_bounds"):
        b = sensor_payload["control_phase_bounds"]
        if len(b) >= 3:
            dur = float(b[2])
        if len(b) >= 4 and b[3]:
            hz = float(b[3])
    if dur > 0:
        pkt.vision_stats["episode_duration_s"] = dur
        pkt.vision_stats["control_hz"] = hz
        pkt.vision_stats["sparse_keyframes"] = 1.0
        n_fr = float(pkt.vision_stats.get("n_frames", len(pkt.keyframe_paths) or 0))
        # Effective fps of sparse thumbs across the episode (not camera fps).
        pkt.vision_stats["keyframe_sample_fps"] = (n_fr / dur) if dur > 0 else 0.0
        pkt.notes.append(f"episode_duration_s={dur:.3f}")
        pkt.notes.append("vision_keyframes=sparse_episode_samples")

    path_out = write_epidebug_packet(
        pkt,
        session_id=session_id or f"robolang-live-{robot}",
        failure_symptom=symptom,
        hypotheses_seed=hypotheses_seed or [],
        also_local=True,
        fps_hint=max(hz, 1e-6),
        episode_duration_s=dur if dur > 0 else None,
    )
    import json
    data = json.loads(path_out.read_text(encoding="utf-8"))
    try:
        if joint_stds is not None:
            data["fused"]["proprio_key"]["joint_stds"] = [
                float(x) for x in list(joint_stds)[:32]
            ]
            path_out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass

    meta = {
        "session_id": data["session_id"],
        "packet_id": data["packet_id"],
        "packet_path": str(path_out),
        "schema": data["schema"],
        "camera_source": camera_source or ("calib_images" if used_calib_fallback else ""),
        "failure_symptom": symptom,
        "episode_duration_s": dur,
    }
    out = notify_meta_path or (root / "deploy" / "last_epidebug_drop.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
''', encoding="utf-8")
    print("rewrote live_drop")


def patch_handoff_timing():
    p = ROOT / "preprocess" / "epidebug_handoff.py"
    t = p.read_text(encoding="utf-8")
    if "episode_duration_s: Optional[float] = None" in t and "sparse episode samples" in t:
        print("handoff timing already patched")
        return

    # to_evidence_packet signature
    if "episode_duration_s" not in t.split("def to_evidence_packet")[1][:500]:
        t = t.replace(
            "    fps_hint: float = 10.0,\n) -> Dict[str, Any]:",
            "    fps_hint: float = 10.0,\n"
            "    episode_duration_s: Optional[float] = None,\n"
            ") -> Dict[str, Any]:",
        )

    old_vis = '''        n_fr = float(packet.vision_stats.get("n_frames", len(packet.keyframe_paths) or 0))
        duration_s = (n_fr / fps_hint) if n_fr > 0 else 0.0
'''
    new_vis = '''        n_fr = float(packet.vision_stats.get("n_frames", len(packet.keyframe_paths) or 0))
        # Prefer full control-episode duration; keyframes are sparse samples.
        if episode_duration_s and float(episode_duration_s) > 0:
            duration_s = float(episode_duration_s)
        elif packet.vision_stats.get("episode_duration_s"):
            duration_s = float(packet.vision_stats["episode_duration_s"])
        else:
            duration_s = (n_fr / fps_hint) if n_fr > 0 else 0.0
'''
    if old_vis not in t:
        raise SystemExit("vision duration block missing")
    t = t.replace(old_vis, new_vis)

    old_stats = '''            "stats": {
                **{k: float(v) for k, v in packet.vision_stats.items()},
                "fps": float(fps_hint),
                "duration_s": float(duration_s),
            },
            "anomaly_cues": [],
'''
    new_stats = '''            "stats": {
                **{k: float(v) for k, v in packet.vision_stats.items() if isinstance(v, (int, float))},
                "fps": float(packet.vision_stats.get("control_hz", fps_hint) or fps_hint),
                "duration_s": float(duration_s),
                "keyframe_count": float(n_fr),
                "sparse_keyframes": float(packet.vision_stats.get("sparse_keyframes", 1.0 if episode_duration_s else 0.0)),
            },
            "anomaly_cues": (
                ["vision_keyframes are sparse episode samples (not full video fps)"]
                if (episode_duration_s or packet.vision_stats.get("sparse_keyframes"))
                else []
            ),
'''
    if old_stats not in t:
        raise SystemExit("vision stats block missing")
    t = t.replace(old_stats, new_stats)

    # summary note
    t = t.replace(
        '"summary": (packet.scene_summary or "vision embedding")[:500],',
        '"summary": ((packet.scene_summary or "vision embedding") + '
        '(" | sparse episode samples" if (episode_duration_s or packet.vision_stats.get("sparse_keyframes")) else ""))[:500],',
    )

    # write_epidebug_packet pass-through
    if "episode_duration_s: Optional[float] = None" not in t.split("def write_epidebug_packet")[1][:800]:
        t = t.replace(
            "    fps_hint: float = 10.0,\n) -> Path:",
            "    fps_hint: float = 10.0,\n"
            "    episode_duration_s: Optional[float] = None,\n"
            ") -> Path:",
        )
    t = t.replace(
        "        fps_hint=fps_hint,\n    )",
        "        fps_hint=fps_hint,\n"
        "        episode_duration_s=episode_duration_s,\n"
        "    )",
    )

    # Phase note on FT modality
    old_ft_cues = '''        cues = list(packet.sensor_notes)[:5]
        if st.get("peak_abs", 0) > 1.0:
            cues.append(f"{name}: high peak_abs={st['peak_abs']:.3f}")
'''
    new_ft_cues = '''        cues = list(packet.sensor_notes)[:5]
        if st.get("peak_abs", 0) > 1.0:
            cues.append(f"{name}: high peak_abs={st['peak_abs']:.3f}")
        if name == "wrist_ft_timeseries":
            cues.append("phase_id column: 0=approach 1=grasp 2=lift (appended per sample)")
        if name == "control_phase_bounds":
            cues.append("bounds=[t_grasp_s,t_lift_s,duration_s,hz,grasp_tick,lift_tick,ticks]")
'''
    if old_ft_cues in t:
        t = t.replace(old_ft_cues, new_ft_cues)

    p.write_text(t, encoding="utf-8")
    print("patched handoff timing")


def main():
    patch_modularity_return()
    patch_root_bringup()
    patch_live_drop()
    patch_handoff_timing()
    print("ALL RESIDUAL PATCHES OK")


if __name__ == "__main__":
    main()
