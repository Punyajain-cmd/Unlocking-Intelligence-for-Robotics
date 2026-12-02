"""Sibling project path helpers for Unlocking-Intelligence / RoboLang."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent

CV_DIR = PARENT / "Computer Vision code"
GESTURE_DIR = CV_DIR / "Hand_Gesture_Project"
LEGACY_NLP_DIR = PARENT / "robotic_nlp_manipulation" / "robotic_nlp_manipulation"


def ensure_on_path(*paths: Path) -> list[str]:
    added = []
    for p in paths:
        s = str(p.resolve())
        if p.exists() and s not in sys.path:
            sys.path.insert(0, s)
            added.append(s)
    return added


def describe() -> dict:
    return {
        "robolang_root": str(ROOT),
        "computer_vision": str(CV_DIR),
        "gesture_project": str(GESTURE_DIR),
        "legacy_nlp": str(LEGACY_NLP_DIR),
        "cv_exists": CV_DIR.is_dir(),
        "gesture_exists": GESTURE_DIR.is_dir(),
        "legacy_nlp_exists": LEGACY_NLP_DIR.is_dir(),
    }
