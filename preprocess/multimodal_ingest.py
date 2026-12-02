"""Ingest raw multimodal inputs and emit CompactMultimodalPacket."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .compact_packet import CompactMultimodalPacket

PathLike = Union[str, Path]


class MultimodalIngestor:
    """Process video / audio / images / text / sensors â†’ compact packet.

    Design goals:
      - Never pass raw media into an LLM context
      - Bounded embeddings + short summaries only
      - Works on CPU laptop (lightweight CNNs / stats; optional torch)
    """

    def __init__(
        self,
        vision_dim: int = 128,
        audio_dim: int = 64,
        max_keyframes: int = 8,
        img_size: int = 224,
        work_dir: Optional[PathLike] = None,
    ):
        self.vision_dim = vision_dim
        self.audio_dim = audio_dim
        self.max_keyframes = max_keyframes
        self.img_size = img_size
        self.work_dir = Path(work_dir) if work_dir else Path("deploy/mm_cache")
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def ingest(
        self,
        *,
        text: str = "",
        images: Optional[Sequence[PathLike]] = None,
        video: Optional[PathLike] = None,
        audio: Optional[PathLike] = None,
        proprio: Optional[Sequence[float]] = None,
        sensors: Optional[Dict[str, Any]] = None,
        robot_hint: str = "",
        instruction: str = "",
    ) -> CompactMultimodalPacket:
        pkt = CompactMultimodalPacket(
            instruction=(instruction or text or "").strip()[:500],
            robot_hint=robot_hint,
        )
        flags = {"text": bool(pkt.instruction), "image": False, "video": False,
                 "audio": False, "proprio": False, "sensor": False}

        keyframes: List[np.ndarray] = []
        if images:
            for p in images:
                img = self._load_image(p)
                if img is not None:
                    keyframes.append(img)
                    pkt.source_ids.append(str(p))
                    flags["image"] = True

        if video:
            frames = self._sample_video_frames(Path(video), self.max_keyframes)
            keyframes.extend(frames)
            pkt.source_ids.append(str(video))
            flags["video"] = bool(frames)
            pkt.notes.append(f"video_frames={len(frames)}")

        if keyframes:
            # Persist a few keyframes for EpiDebug / training (not for LLM context)
            saved = self._save_keyframes(keyframes[: self.max_keyframes])
            pkt.keyframe_paths = [str(p) for p in saved]
            pkt.vision_embedding = self._vision_embed(keyframes).tolist()
            pkt.vision_stats = self._vision_stats(keyframes)
            pkt.scene_summary = self._scene_summary(keyframes, pkt.instruction)
            pkt.keywords = self._keywords(pkt.instruction, pkt.scene_summary)

        if audio:
            aemb, snippet, astats = self._audio_process(Path(audio))
            pkt.audio_embedding = aemb
            pkt.audio_transcript_snippet = snippet
            pkt.audio_stats = astats
            pkt.source_ids.append(str(audio))
            flags["audio"] = True

        if proprio is not None:
            pkt.proprio = [float(x) for x in list(proprio)[:64]]
            flags["proprio"] = True

        if sensors:
            feats, notes = self._sensor_pack(sensors)
            pkt.sensor_feats = feats
            pkt.sensor_notes = notes
            flags["sensor"] = True

        pkt.modality_flags = flags
        pkt.approx_tokens = self._estimate_tokens(pkt)
        pkt.notes.append(f"approx_tokens={pkt.approx_tokens}")
        return pkt

    # ---- helpers ----

    def _load_image(self, path: PathLike) -> Optional[np.ndarray]:
        try:
            import cv2
            img = cv2.imread(str(path))
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.img_size, self.img_size))
            return img
        except Exception:
            try:
                from PIL import Image
                img = np.array(Image.open(path).convert("RGB").resize((self.img_size, self.img_size)))
                return img
            except Exception:
                return None

    def _sample_video_frames(self, path: Path, n: int) -> List[np.ndarray]:
        frames: List[np.ndarray] = []
        try:
            import cv2
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                return frames
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            idxs = np.linspace(0, max(total - 1, 0), num=min(n, max(total, 1)), dtype=int)
            for i in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (self.img_size, self.img_size))
                frames.append(frame)
            cap.release()
        except Exception as e:
            frames = []
        return frames

    def _save_keyframes(self, frames: List[np.ndarray]) -> List[Path]:
        out: List[Path] = []
        try:
            import cv2
        except ImportError:
            return out
        for i, fr in enumerate(frames):
            h = hashlib.md5(fr.tobytes()[:4096]).hexdigest()[:10]
            path = self.work_dir / f"kf_{h}_{i}.jpg"
            bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(path), bgr)
            out.append(path)
        return out

    def _vision_embed(self, frames: List[np.ndarray]) -> np.ndarray:
        """Lightweight hash+stats embedding; swap for torch encoder when available."""
        stacked = np.stack(frames).astype(np.float32) / 255.0
        # Spatial pool
        mean = stacked.mean(axis=(0, 1, 2))  # 3
        std = stacked.std(axis=(0, 1, 2))
        # Block averages â†’ expand to vision_dim
        g = 8
        h = w = self.img_size
        gh, gw = h // g, w // g
        blocks = []
        for fr in stacked[:4]:
            for i in range(g):
                for j in range(g):
                    patch = fr[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
                    blocks.append(patch.mean())
        vec = np.concatenate([mean, std, np.asarray(blocks, dtype=np.float32)])
        if vec.size < self.vision_dim:
            vec = np.pad(vec, (0, self.vision_dim - vec.size))
        else:
            vec = vec[: self.vision_dim]
        n = np.linalg.norm(vec) + 1e-6
        return (vec / n).astype(np.float32)

    def _vision_stats(self, frames: List[np.ndarray]) -> Dict[str, float]:
        x = np.stack(frames).astype(np.float32)
        return {
            "n_frames": float(len(frames)),
            "mean_luma": float(x.mean()),
            "std_luma": float(x.std()),
            "motion_proxy": float(np.abs(np.diff(x.mean(axis=(1, 2, 3)))).mean()) if len(frames) > 1 else 0.0,
        }

    def _scene_summary(self, frames: List[np.ndarray], instruction: str) -> str:
        stats = self._vision_stats(frames)
        bright = "bright" if stats["mean_luma"] > 120 else "dim"
        motion = "moving" if stats["motion_proxy"] > 5 else "mostly-static"
        base = f"{len(frames)} keyframes, {bright}, {motion} scene"
        if instruction:
            return f"{base}. Task: {instruction[:180]}"
        return base

    def _keywords(self, instruction: str, summary: str) -> List[str]:
        stop = {"the", "a", "an", "and", "or", "to", "of", "on", "in", "it", "is", "for"}
        words = []
        for chunk in (instruction, summary):
            for w in chunk.lower().replace(",", " ").replace(".", " ").split():
                if len(w) > 2 and w not in stop:
                    words.append(w)
        # unique preserve order
        seen = set()
        out = []
        for w in words:
            if w not in seen:
                seen.add(w)
                out.append(w)
        return out[:16]

    def _audio_process(self, path: Path):
        """Stats + placeholder embedding; optional whisper later."""
        stats: Dict[str, float] = {"bytes": float(path.stat().st_size) if path.exists() else 0.0}
        emb = np.zeros(self.audio_dim, dtype=np.float32)
        snippet = ""
        try:
            # Try soundfile / wave for crude energy envelope
            import wave
            with wave.open(str(path), "rb") as wf:
                n = wf.getnframes()
                fr = wf.getframerate()
                ch = wf.getnchannels()
                raw = wf.readframes(min(n, fr * 5))
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                if audio.size:
                    audio = audio / (np.abs(audio).max() + 1e-6)
                    # downsample energy bins
                    bins = np.array_split(audio, self.audio_dim)
                    emb = np.array([float(np.sqrt((b ** 2).mean())) for b in bins], dtype=np.float32)
                    stats.update({"duration_s": n / max(fr, 1), "channels": float(ch), "rms": float(emb.mean())})
                    snippet = f"audio {stats.get('duration_s', 0):.1f}s rms={stats['rms']:.3f}"
        except Exception:
            # Non-wav: keep file-size embedding seed
            seed = hashlib.md5(str(path).encode()).digest()
            rng = np.random.RandomState(int.from_bytes(seed[:4], "little"))
            emb = rng.randn(self.audio_dim).astype(np.float32)
            emb /= np.linalg.norm(emb) + 1e-6
            snippet = f"audio-file {path.name}"
            stats["note"] = 1.0
        return emb.tolist(), snippet[:200], stats

    def _sensor_pack(self, sensors: Dict[str, Any]):
        feats: Dict[str, List[float]] = {}
        notes: List[str] = []
        for k, v in list(sensors.items())[:16]:
            arr = np.asarray(v, dtype=np.float32).flatten()
            if arr.size == 0:
                continue
            # Keep timeseries / histories intact for EpiDebug (up to 256 floats).
            keep_full = any(tag in k.lower() for tag in ("timeseries", "hist", "traj", "series"))
            limit = 400 if keep_full else 32
            if arr.size > limit:
                compact = np.concatenate([
                    [arr.mean(), arr.std(), arr.min(), arr.max()],
                    arr[: max(8, limit - 4)],
                ])[:limit]
                notes.append(f"{k}: compacted {arr.size}->{compact.size}")
            else:
                compact = arr
            feats[k] = compact.astype(float).tolist()
        return feats, notes

    def _estimate_tokens(self, pkt: CompactMultimodalPacket) -> int:
        # Rough: text chars/4 + embedding dims/4
        text = pkt.to_model_context()
        return len(text) // 4 + len(pkt.vision_embedding) // 4 + len(pkt.audio_embedding) // 8
