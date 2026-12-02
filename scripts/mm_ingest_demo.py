#!/usr/bin/env python3
"""Demo: ingest multimodal inputs → EpiDebug evidence_packet/v0.1."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="Pick up the red cube and place it on the green block.")
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--video", default=None)
    ap.add_argument("--audio", default=None)
    ap.add_argument("--robot", default="ur5")
    ap.add_argument("--session", default=None)
    ap.add_argument("--symptom", default="")
    args = ap.parse_args()

    from preprocess import MultimodalIngestor, write_epidebug_packet

    images = list(args.image)
    if not images and not args.video:
        calib = ROOT / "calib_images"
        if calib.is_dir():
            images = [str(p) for p in sorted(calib.glob("*.jpg"))[:4]]
            images += [str(p) for p in sorted(calib.glob("*.png"))[:4]]
            images = images[:4]

    ing = MultimodalIngestor(work_dir=ROOT / "deploy" / "mm_cache")
    pkt = ing.ingest(
        text=args.text,
        instruction=args.text,
        images=images or None,
        video=args.video,
        audio=args.audio,
        robot_hint=args.robot,
        proprio=[0.0] * 6,
        sensors={"force_proxy": [0.1, 0.0, -0.2]},
    )
    path = write_epidebug_packet(
        pkt,
        session_id=args.session,
        failure_symptom=args.symptom,
        also_local=True,
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    print("schema:", data["schema"])
    print("session_id:", data["session_id"])
    print("packet_id:", data["packet_id"])
    print("packet_path:", path)
    print("approx_tokens:", pkt.approx_tokens)
    print("modalities:", [m["modality"] for m in data["modalities"]])
    print("--- fused.summary ---")
    print(data["fused"]["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
