"""Drop an EpiDebug evidence packet after a VLA/WAM control or inference step."""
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

    # Canonical scalar gripper_width = hist[-1] (last tick of the episode).
    # Post-lift open is expected/OK; gripper_width_hist.min shows grasp close.
    # Do not treat scalar mean as "never closed" when hist min is near 0.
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
        # Sparse keyframe luma-diff under-reports motion on long control episodes.
        # Refresh scene/fused summary from episode duration + proprio/gripper motion.
        js = list(sensor_payload.get("joint_stds") or (joint_stds or []) or [])
        max_jstd = max((abs(float(x)) for x in js), default=0.0)
        gw_std_raw = sensor_payload.get("gripper_width_std")
        if isinstance(gw_std_raw, (list, tuple)) and gw_std_raw:
            gw_std_v = float(gw_std_raw[0])
        elif gw_std_raw is not None:
            gw_std_v = float(gw_std_raw)
        else:
            gw_std_v = 0.0
        episode_moved = (dur >= 4.0 and (max_jstd > 1e-3 or gw_std_v > 0.005)) or max_jstd > 0.01
        if episode_moved and "mostly-static" in (pkt.scene_summary or ""):
            pkt.scene_summary = pkt.scene_summary.replace("mostly-static", "moving")
            pkt.keywords = [("moving" if k == "mostly-static" else k) for k in pkt.keywords]
            if "moving" not in pkt.keywords:
                pkt.keywords = (["moving"] + list(pkt.keywords))[:16]
            pkt.notes.append("scene_motion=refreshed_from_episode_duration_s")
        if hist:
            pkt.notes.append("gripper_width=hist[-1]_last_tick")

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
