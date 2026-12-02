"""Handoff compact packets to EpiDebug (evidence_packet/v0.1)."""
from __future__ import annotations

import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .compact_packet import CompactMultimodalPacket

SHARED_INBOX = Path("/workspace/shared/epidebug-inbox")
LOCAL_INBOX = Path("deploy/epidebug_inbox")


def _iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _as_float_list(vec: Sequence[float], max_dims: int = 512) -> List[float]:
    return [float(x) for x in list(vec)[:max_dims]]


def _save_embedding(
    vec: Sequence[float],
    path: Path,
    *,
    inline_budget: int = 64,
) -> Dict[str, Any]:
    """Prefer or_path for real vectors; tiny vectors may stay inline."""
    arr = np.asarray(_as_float_list(vec, 512), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), arr)
    # Also write JSON floats for consumers without numpy
    json_side = path.with_suffix(".json")
    json_side.write_text(json.dumps(arr.tolist()), encoding="utf-8")
    dims = int(arr.size)
    if dims <= inline_budget:
        return {
            "model": "",
            "dims": dims,
            "vector": arr.tolist(),
            "or_path": str(path.name),  # relative under artifacts/
        }
    return {
        "model": "",
        "dims": dims,
        "vector": [],
        "or_path": str(path.name),
    }


def _sensor_stats(feats: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(list(feats), dtype=np.float64)
    if a.size == 0:
        return {"dim": 0.0}
    return {
        "dim": float(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
        "peak_abs": float(np.abs(a).max()),
    }


def to_evidence_packet(
    packet: CompactMultimodalPacket,
    *,
    session_id: Optional[str] = None,
    run_id: Optional[str] = None,
    failure_symptom: str = "",
    domain_hint: str = "robotics",
    hypotheses_seed: Optional[List[Dict[str, Any]]] = None,
    embedding_dims: int = 384,
    artifacts_dir: Optional[Path] = None,
    fps_hint: float = 10.0,
    episode_duration_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Convert RoboLang CompactMultimodalPacket → epidebug.evidence_packet/v0.1."""
    session_id = session_id or f"robolang-{time.strftime('%Y%m%d')}"
    packet_id = str(uuid.uuid4())
    run_id = run_id or packet_id[:8]
    art = Path(artifacts_dir) if artifacts_dir else Path(".")
    art.mkdir(parents=True, exist_ok=True)

    modalities: List[Dict[str, Any]] = []

    if packet.instruction or packet.scene_summary:
        modalities.append({
            "modality": "text",
            "name": "instruction+scene",
            "summary": (packet.instruction or packet.scene_summary)[:500],
            "stats": {
                "keywords": float(len(packet.keywords)),
                "approx_tokens": float(packet.approx_tokens),
            },
            "anomaly_cues": [],
            "excerpts": [packet.to_model_context()[:200]],
            "embedding": {"model": "none", "dims": 0, "vector": [], "or_path": None},
            "artifact_ref": None,
            "time_range": {"t0": 0.0, "t1": 0.0, "unit": "s"},
        })

    if packet.keyframe_paths or packet.vision_embedding:
        n_fr = float(packet.vision_stats.get("n_frames", len(packet.keyframe_paths) or 0))
        # Prefer full control-episode duration; keyframes are sparse samples.
        if episode_duration_s and float(episode_duration_s) > 0:
            duration_s = float(episode_duration_s)
        elif packet.vision_stats.get("episode_duration_s"):
            duration_s = float(packet.vision_stats["episode_duration_s"])
        else:
            duration_s = (n_fr / fps_hint) if n_fr > 0 else 0.0
        emb = {"model": "none", "dims": 0, "vector": [], "or_path": None}
        if packet.vision_embedding:
            emb = _save_embedding(packet.vision_embedding, art / "vision_embedding.npy")
            emb["model"] = "robolang-vision-stats-v0"
            emb["or_path"] = f"artifacts/{Path(emb['or_path']).name}" if emb.get("or_path") else None
        modalities.append({
            "modality": "image" if not packet.modality_flags.get("video") else "video",
            "name": "vision_keyframes",
            "summary": ((packet.scene_summary or "vision embedding") + (" | sparse episode samples" if (episode_duration_s or packet.vision_stats.get("sparse_keyframes")) else ""))[:500],
            "stats": {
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
            "excerpts": [],
            "embedding": emb,
            "artifact_ref": None,  # filled when keyframes copied
            "time_range": {"t0": 0.0, "t1": float(duration_s), "unit": "s"},
        })

    if packet.audio_embedding or packet.audio_transcript_snippet:
        dur = float(packet.audio_stats.get("duration_s", 0.0))
        emb = {"model": "none", "dims": 0, "vector": [], "or_path": None}
        if packet.audio_embedding:
            emb = _save_embedding(packet.audio_embedding, art / "audio_embedding.npy")
            emb["model"] = "robolang-audio-energy-v0"
            emb["or_path"] = f"artifacts/{Path(emb['or_path']).name}" if emb.get("or_path") else None
        modalities.append({
            "modality": "audio",
            "name": "audio",
            "summary": (packet.audio_transcript_snippet or "audio embedding")[:500],
            "stats": {k: float(v) if isinstance(v, (int, float)) else v for k, v in packet.audio_stats.items()},
            "anomaly_cues": [],
            "excerpts": [packet.audio_transcript_snippet[:200]] if packet.audio_transcript_snippet else [],
            "embedding": emb,
            "artifact_ref": None,
            "time_range": {"t0": 0.0, "t1": dur, "unit": "s"},
        })

    if packet.proprio:
        arr = np.asarray(packet.proprio, dtype=np.float64)
        modalities.append({
            "modality": "proprio",
            "name": "joint_proprio",
            "summary": f"proprio dim={len(packet.proprio)}",
            "stats": _sensor_stats(packet.proprio),
            "anomaly_cues": [],
            "excerpts": [],
            "embedding": {"model": "none", "dims": 0, "vector": [], "or_path": None},
            "artifact_ref": None,
            "time_range": {"t0": 0.0, "t1": 0.0, "unit": "s"},
        })
        joint_means = arr.tolist()
        # Prefer trajectory stds from sensors if MultimodalIngestor packed them.  # joint_stds from sensors
        js = (packet.sensor_feats or {}).get("joint_stds")
        if js:
            joint_stds = [float(x) for x in list(js)[: len(arr)]]
            if len(joint_stds) < len(arr):
                joint_stds = joint_stds + [0.0] * (len(arr) - len(joint_stds))
        else:
            joint_stds = [0.0] * len(arr)  # single snapshot → std unknown
    else:
        joint_means, joint_stds = [], []

    # Metadata / schedule vectors (tick counts, phase bounds, source codes) are not
    # force/torque signals — exclude them from peak_abs / spike heuristics.
    _PEAK_ABS_EXCLUDE = (
        "control_phase_bounds",
        "camera_source_code",
        "joint_stds",
        "phase_slices",
    )
    def _skip_peak_abs(sensor_name: str) -> bool:
        n = sensor_name.lower()
        if sensor_name in _PEAK_ABS_EXCLUDE:
            return True
        return any(tag in n for tag in ("_bounds", "_code", "phase_bounds", "tick"))

    for name, feats in (packet.sensor_feats or {}).items():
        st = _sensor_stats(feats)
        cues = list(packet.sensor_notes)[:5]
        if (not _skip_peak_abs(name)) and st.get("peak_abs", 0) > 1.0:
            cues.append(f"{name}: high peak_abs={st['peak_abs']:.3f}")
        if name == "wrist_ft_timeseries":
            cues.append("phase_id column: 0=approach 1=grasp 2=lift (appended per sample)")
        if name == "control_phase_bounds":
            cues.append("bounds=[t_grasp_s,t_lift_s,duration_s,hz,grasp_tick,lift_tick,ticks] (metadata; not a force peak)")
        if name == "gripper_width":
            # Scalar gripper_width is hist[-1] (last tick). Post-lift open is fine;
            # use gripper_width_hist min to see close during grasp.
            cues.append("gripper_width=hist[-1] last-tick (post-lift open OK; hist min shows close)")
        excerpts: List[str] = []
        artifact_ref = None
        emb = {"model": "none", "dims": 0, "vector": [], "or_path": None}
        if name == "phase_slices":
            cues.append(
                "phase_slices=[grasp_tick,gw,Fz,tac_peak, lift_tick,gw,Fz,tac_peak] "
                "(falsify soft_grasp vs premature_open without re-deriving)"
            )
            # Export full 8-float vector (not stats-only): excerpts preferred + JSON artifact.
            vec8 = [float(x) for x in list(feats)[:8]]
            while len(vec8) < 8:
                vec8.append(0.0)
            excerpts = [json.dumps(vec8)]
            emb = {"model": "none", "dims": 8, "vector": list(vec8), "or_path": None}
            try:
                ps_path = art / "phase_slices.json"
                ps_path.write_text(
                    json.dumps(
                        {
                            "phase_slices": vec8,
                            "layout": [
                                "grasp_tick", "gw", "Fz", "tac_peak",
                                "lift_tick", "gw", "Fz", "tac_peak",
                            ],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                artifact_ref = "artifacts/phase_slices.json"
            except Exception:
                pass
        modalities.append({
            "modality": "sensor",
            "name": name,
            "summary": f"sensor {name} dim={int(st.get('dim', 0))} mean={st.get('mean', 0):.3f}",
            "stats": st,
            "anomaly_cues": cues,
            "excerpts": excerpts,
            "embedding": emb,
            "artifact_ref": artifact_ref,
            "time_range": {"t0": 0.0, "t1": 0.0, "unit": "s"},
        })

    fused_vec = list(packet.vision_embedding) if packet.vision_embedding else list(packet.audio_embedding)
    if fused_vec:
        # Pad/trim to target embedding_dims for a stable fused slot, store on disk
        target = min(embedding_dims, 384)
        if len(fused_vec) < target:
            fused_vec = fused_vec + [0.0] * (target - len(fused_vec))
        else:
            fused_vec = fused_vec[:target]
        fused_emb = _save_embedding(fused_vec, art / "fused_embedding.npy", inline_budget=0)
        fused_emb["model"] = "robolang-mm-v0"
        fused_emb["or_path"] = f"artifacts/{Path(fused_emb['or_path']).name}"
        # dims MUST equal vector length when inline; when or_path-only, dims = file length
        fused_emb["dims"] = int(np.load(art / "fused_embedding.npy").size)
        fused_emb["vector"] = []
    else:
        fused_emb = {"model": "robolang-mm-v0", "dims": 0, "vector": [], "or_path": None}

    evidence = {
        "schema": "epidebug.evidence_packet/v0.1",
        "packet_id": packet_id,
        "session_id": session_id,
        "source": {
            "system": "robolang",
            "run_id": run_id,
            "timestamp": _iso_now(),
        },
        "task": {
            "objective": (packet.instruction or packet.scene_summary or "diagnose")[:500],
            "domain_hint": domain_hint,
            "failure_symptom": failure_symptom[:500],
        },
        "budget": {
            "max_summary_chars": 4000,
            "max_embedding_dims": embedding_dims,
        },
        "modalities": modalities,
        "fused": {
            "summary": packet.to_model_context(max_chars=800),
            "embedding": fused_emb,
            "proprio_key": {
                "joint_means": joint_means[:32],
                "joint_stds": joint_stds[:32],
                "ee_pose": None,
                "extra": {"robot_hint": packet.robot_hint, "keywords": packet.keywords[:12]},
            },
        },
        "hypotheses_seed": hypotheses_seed or [],
        "epidebug": {
            "mode": "diagnose",
            "keep_competitors": True,
            "return_followups": True,
        },
    }
    return evidence


def _shared_inbox_root() -> Optional[Path]:
    """Use /workspace/shared when running on the agent box; else None (laptop)."""
    if Path("/workspace/shared").is_dir() or Path("/home/box").exists():
        try:
            SHARED_INBOX.mkdir(parents=True, exist_ok=True)
            return SHARED_INBOX
        except Exception:
            return None
    return None


def write_epidebug_packet(
    packet: CompactMultimodalPacket,
    drop_dir: Optional[Path] = None,
    tag: str = "mm",
    *,
    session_id: Optional[str] = None,
    failure_symptom: str = "",
    hypotheses_seed: Optional[List[Dict[str, Any]]] = None,
    also_local: bool = True,
    fps_hint: float = 10.0,
    episode_duration_s: Optional[float] = None,
) -> Path:
    """Write EpiDebug v0.1 evidence packet. Prefer shared inbox on the box."""
    sid = session_id or f"robolang-{time.strftime('%Y%m%d')}"
    shared_base = _shared_inbox_root()
    if shared_base is None:
        # Laptop / no shared mount: local deploy inbox only
        local_root = Path(drop_dir) if drop_dir else LOCAL_INBOX / sid
        if not local_root.is_absolute():
            local_root = Path.cwd() / local_root
        shared_root = local_root
        also_local = False  # already writing primary here
    else:
        shared_root = shared_base / sid
    art = shared_root / "artifacts"
    art.mkdir(parents=True, exist_ok=True)

    evidence = to_evidence_packet(
        packet,
        session_id=sid,
        failure_symptom=failure_symptom,
        hypotheses_seed=hypotheses_seed,
        artifacts_dir=art,
        fps_hint=fps_hint,
        episode_duration_s=episode_duration_s,
    )
    pid = evidence["packet_id"]

    # Copy keyframe thumbs into artifacts/
    for i, kp in enumerate(packet.keyframe_paths[:8]):
        src = Path(kp)
        if src.is_file():
            dst = art / f"scene_kf_{i:03d}{src.suffix.lower() or '.jpg'}"  # never kf_000 webcam names
            try:
                shutil.copy2(src, dst)
                for m in evidence["modalities"]:
                    if m.get("name") == "vision_keyframes":
                        m["artifact_ref"] = f"artifacts/{dst.name}"
                        break
            except Exception:
                pass

    # Reconcile embedding dims == file length for every modality with or_path
    for m in evidence["modalities"]:
        emb = m.get("embedding") or {}
        op = emb.get("or_path")
        if op:
            fname = Path(op).name
            npy = art / fname
            if npy.suffix != ".npy":
                npy = art / (Path(fname).stem + ".npy")
            if npy.is_file():
                emb["dims"] = int(np.load(npy).size)
                if emb.get("vector"):
                    # keep dims consistent if anything still inline
                    emb["dims"] = len(emb["vector"])
                m["embedding"] = emb
    femb = evidence["fused"]["embedding"]
    if femb.get("or_path"):
        npy = art / Path(femb["or_path"]).name
        if npy.suffix != ".npy":
            npy = art / (Path(npy.name).stem + ".npy")
        if npy.is_file():
            femb["dims"] = int(np.load(npy).size)
            femb["vector"] = []

    json_path = shared_root / f"{pid}.json"
    json_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    if also_local:
        local_root = Path(drop_dir) if drop_dir else LOCAL_INBOX / sid
        if not local_root.is_absolute():
            local_root = Path.cwd() / local_root
        local_root.mkdir(parents=True, exist_ok=True)
        (local_root / "artifacts").mkdir(exist_ok=True)
        (local_root / f"{pid}.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        (local_root / f"{pid}.context.txt").write_text(packet.to_model_context(), encoding="utf-8")

    return json_path


def run_epidebug_hook(
    packet: CompactMultimodalPacket,
    drop_dir: Optional[Path] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    path = write_epidebug_packet(packet, drop_dir=drop_dir, **kwargs)
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "schema": data.get("schema"),
        "session_id": data.get("session_id"),
        "packet_id": data.get("packet_id"),
        "packet_path": str(path),
        "approx_tokens": packet.approx_tokens,
        "message": "EpiDebug evidence_packet/v0.1 written",
    }
