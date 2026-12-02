"""Compact multimodal packet — what the model and EpiDebug actually consume."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class CompactMultimodalPacket:
    """Distilled view of multimodal input. Bounded size by design.

    Raw video/audio/images never go into an LLM context window.
    Encoders produce fixed-size vectors; text is a short summary + keywords.
    """

    schema_version: str = "1.0"
    created_at: float = field(default_factory=time.time)
    source_ids: List[str] = field(default_factory=list)

    # Natural language (short)
    instruction: str = ""
    scene_summary: str = ""  # <= ~400 chars
    keywords: List[str] = field(default_factory=list)

    # Vision: keyframe paths + embedding refs (not raw pixels in JSON)
    keyframe_paths: List[str] = field(default_factory=list)
    vision_embedding: List[float] = field(default_factory=list)  # dim ~128–512
    vision_stats: Dict[str, float] = field(default_factory=dict)

    # Audio (optional)
    audio_embedding: List[float] = field(default_factory=list)
    audio_transcript_snippet: str = ""  # <= ~200 chars
    audio_stats: Dict[str, float] = field(default_factory=dict)

    # Proprio / sensors
    proprio: List[float] = field(default_factory=list)
    sensor_feats: Dict[str, List[float]] = field(default_factory=dict)
    sensor_notes: List[str] = field(default_factory=list)

    # Action / task hints for VLA training or control
    action_hint: List[float] = field(default_factory=list)
    robot_hint: str = ""
    modality_flags: Dict[str, bool] = field(default_factory=dict)

    # Budget accounting
    approx_tokens: int = 0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_model_context(self, max_chars: int = 1200) -> str:
        """Tiny text context for any language-facing stage (not raw media)."""
        parts = [
            f"instruction: {self.instruction}".strip(),
            f"scene: {self.scene_summary}".strip(),
            f"keywords: {', '.join(self.keywords[:12])}",
            f"robot: {self.robot_hint}",
            f"modalities: {', '.join(k for k, v in self.modality_flags.items() if v)}",
        ]
        if self.audio_transcript_snippet:
            parts.append(f"audio: {self.audio_transcript_snippet}")
        if self.sensor_notes:
            parts.append("sensors: " + "; ".join(self.sensor_notes[:5]))
        text = "\n".join(p for p in parts if p and not p.endswith(": "))
        return text[:max_chars]

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Embeddings can be large; keep JSON readable but cap float precision
        payload = self.to_dict()
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "CompactMultimodalPacket":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore
        return cls(**{k: v for k, v in data.items() if k in known})
