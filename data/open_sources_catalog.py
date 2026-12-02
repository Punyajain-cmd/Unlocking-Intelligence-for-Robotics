"""Curated *open* robotics / VLA / WAM data sources (HF Hub + papers).

We do NOT scrape arbitrary websites. Prefer Hugging Face streaming datasets
with clear licenses (LeRobot, Bridge, Open X mirrors).
"""
from __future__ import annotations

from typing import List, Tuple

# (repo_id, weight, notes)
GENERALIZE_HF_SOURCES: List[Tuple[str, float, str]] = [
    ("lerobot/pusht", 1.0, "PushT — contact-rich, small"),
    ("lerobot/aloha_sim_insertion_human", 1.0, "ALOHA insertion"),
    ("lerobot/aloha_sim_transfer_cube_human", 0.9, "ALOHA transfer"),
    ("lerobot/umi_cup_in_the_wild", 0.8, "UMI in-the-wild"),
    ("lerobot/droid_100", 1.3, "DROID subset — diversity"),
    ("lerobot/bridge_orig", 1.2, "Bridge — multi-task kitchen"),
    ("lerobot/jaco_play", 0.7, "Jaco play"),
    ("lerobot/berkeley_autolab_ur5", 1.0, "Berkeley UR5"),
    # Larger / optional — may need HF login or more disk; soft-fail in streamer
    ("nvidia/BridgeData2_LeRobot_v3", 1.4, "BridgeData V2 as LeRobot v3"),
]

# Future open video-pretrain (separate Phase 0 — not wired until licenses checked)
VIDEO_PRETRAIN_CANDIDATES = [
    {"name": "Something-Something V2", "use": "object interaction priors", "status": "license-check"},
    {"name": "Ego4D", "use": "egocentric manipulation priors", "status": "license-check"},
]

ANTI_OVERFIT = {
    "synthetic_ratio_max": 0.15,
    "min_hf_sources": 4,
    "label_smoothing": 0.08,
    "dropout": 0.15,
    "weight_decay": 2e-4,
    "robot_balance": True,
    "domain_rand": True,
}


def list_sources() -> None:
    print("Generalizable open HF sources:")
    for repo, w, note in GENERALIZE_HF_SOURCES:
        print(f"  [{w:3.1f}] {repo:45s}  {note}")
