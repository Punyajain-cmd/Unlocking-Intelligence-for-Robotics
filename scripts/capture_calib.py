"""
scripts/capture_calib.py
Capture real webcam frames into calib_images/ for sim2real adaptation.

Usage:
  python scripts/capture_calib.py
  python scripts/capture_calib.py --out calib_images --n 32 --camera 0
  python scripts/capture_calib.py --from-dir path/to/photos   # copy/normalize existing photos
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path


def _capture_webcam(out: Path, n: int, camera: int, warmup: int = 8) -> list[dict]:
    import cv2

    cap = cv2.VideoCapture(camera, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera}")

    for _ in range(warmup):
        cap.read()
        time.sleep(0.05)

    frames_meta = []
    for i in range(n):
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            ret, frame = cap.read()
        if not ret:
            print(f"skip {i}: no frame")
            continue
        time.sleep(0.1)
        name = f"calib_{i:03d}.jpg"
        path = out / name
        cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        h, w = frame.shape[:2]
        frames_meta.append({"file": name, "width": w, "height": h})
        print(f"saved {name} {w}x{h}")
    cap.release()
    return frames_meta


def _import_dir(src: Path, out: Path, n: int) -> list[dict]:
    import cv2

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in exts)
    if not files:
        raise RuntimeError(f"No images found under {src}")
    frames_meta = []
    for i, src_path in enumerate(files[:n]):
        img = cv2.imread(str(src_path))
        if img is None:
            continue
        name = f"calib_{i:03d}.jpg"
        cv2.imwrite(str(out / name), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        h, w = img.shape[:2]
        frames_meta.append({"file": name, "width": w, "height": h, "source": str(src_path)})
        print(f"imported {src_path.name} -> {name} {w}x{h}")
    return frames_meta


def main():
    ap = argparse.ArgumentParser(description="Capture/import calib images for sim2real")
    ap.add_argument("--out", default="calib_images", help="Output directory")
    ap.add_argument("--n", type=int, default=24, help="Number of frames")
    ap.add_argument("--camera", type=int, default=0, help="Webcam index")
    ap.add_argument("--from-dir", default=None, help="Import existing photos instead of webcam")
    ap.add_argument("--keep-old", action="store_true", help="Do not delete previous calib_*.jpg")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.keep_old:
        for p in out.glob("calib_*.jpg"):
            p.unlink()

    if args.from_dir:
        meta_frames = _import_dir(Path(args.from_dir), out, args.n)
        source = f"import:{args.from_dir}"
    else:
        meta_frames = _capture_webcam(out, args.n, args.camera)
        source = f"webcam_index_{args.camera}"

    if len(meta_frames) < 4:
        raise SystemExit(f"Need at least 4 calib frames, got {len(meta_frames)}")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "n_frames": len(meta_frames),
        "frames": meta_frames,
        "notes": (
            "Point the camera at the real robot workspace (table, lighting, background). "
            "Re-run this script whenever the scene lighting or camera pose changes."
        ),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(meta_frames)} frames + manifest.json -> {out.resolve()}")


if __name__ == "__main__":
    main()
