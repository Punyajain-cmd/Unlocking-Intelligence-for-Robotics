"""
scripts/compare_sibling_pipeline.py

Run one NL command on the current RoboLang stack and, if present, the sibling
robotic_nlp_manipulation classic pipeline — side-by-side summary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from integrations.sibling_paths import LEGACY_NLP_DIR, ensure_on_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--command", default="Move the blue block to the right of the green cube.")
    ap.add_argument("--robot", default="ur5")
    args = ap.parse_args()

    print("=== Current RoboLang universal pipeline ===")
    from universal_pipeline import UniversalPipeline
    pipe = UniversalPipeline.for_robot(args.robot, adapt=False, model_path=None)
    # mock frames
    import numpy as np
    frames = [np.ones((224, 224, 3), dtype=np.uint8) * 180 for _ in range(8)]
    r = pipe.run(frames=frames, command=args.command)
    print(r.summary())

    print("\n=== Sibling legacy NLP pipeline ===")
    if not LEGACY_NLP_DIR.is_dir():
        print(f"Sibling not found at {LEGACY_NLP_DIR}")
        return
    ensure_on_path(LEGACY_NLP_DIR)
    try:
        from pipeline import RoboLangPipeline  # sibling
        legacy = RoboLangPipeline(use_mock=True)
        lr = legacy.run(args.command)
        print(lr.summary() if hasattr(lr, "summary") else lr)
    except Exception as e:
        print(f"Legacy pipeline failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
