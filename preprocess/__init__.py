"""Multimodal ingest → compact packet (never dump raw media into context)."""
from .compact_packet import CompactMultimodalPacket
from .multimodal_ingest import MultimodalIngestor
from .epidebug_handoff import write_epidebug_packet, run_epidebug_hook
from .live_drop import drop_after_control

__all__ = [
    "CompactMultimodalPacket",
    "MultimodalIngestor",
    "write_epidebug_packet",
    "run_epidebug_hook",
    "drop_after_control",
]
