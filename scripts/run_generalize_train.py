#!/usr/bin/env python3
"""Harder *generalizable* VLA/WAM training (open HF mix, low synthetic).

CPU laptop: use --smoke or --nightly (small HF stream).
GPU: omit those flags and raise --max-per-hf / epochs.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Generalizable champion training")
    ap.add_argument("--smoke", action="store_true", help="Tiny HF+IL smoke (~minutes)")
    ap.add_argument("--nightly", action="store_true", help="CPU-friendly overnight-ish HF stream")
    ap.add_argument("--max-per-hf", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--rl-epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--ckpt-dir", default="checkpoints/champion_general")
    args = ap.parse_args()

    cmd = [
        sys.executable,
        str(ROOT / "train_champion.py"),
        "--dataset", "hf_stream",
        "--generalize",
        "--ckpt-dir", args.ckpt_dir,
    ]
    if args.smoke:
        cmd += ["--smoke-test", "--max-per-hf", "8", "--epochs", "2", "--rl-epochs", "0"]
    elif args.nightly:
        # Still CPU-realistic: stream a bit of each source, small arch matching laptop ckpt
        cmd += [
            "--epochs", "6",
            "--rl-epochs", "2",
            "--batch", "2",
            "--hidden-dim", "128",
            "--num-layers", "2",
            "--num-heads", "2",
            "--num-bins", "64",
            "--img-size", "96",
            "--clip-len", "4",
            "--max-per-hf", "80",
            "--synthetic-ratio", "0.10",
            "--n-episodes", "400",
        ]
    else:
        cmd += [
            "--epochs", str(args.epochs or 20),
            "--rl-epochs", str(args.rl_epochs or 4),
            "--batch", str(args.batch or 4),
            "--max-per-hf", str(args.max_per_hf or 1500),
            "--synthetic-ratio", "0.10",
            "--n-episodes", "20000",
        ]

    if args.max_per_hf is not None and not args.smoke:
        # replace if user overrode
        if "--max-per-hf" in cmd:
            i = cmd.index("--max-per-hf")
            cmd[i + 1] = str(args.max_per_hf)
        else:
            cmd += ["--max-per-hf", str(args.max_per_hf)]

    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
