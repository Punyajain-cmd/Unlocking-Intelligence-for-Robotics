from pathlib import Path
p = Path(r"C:\Users\Advait\Downloads\Unlocking-Intelligence-for-Robotics-main\Unlocking-Intelligence-for-Robotics-main\preprocess\epidebug_handoff.py")
t = p.read_text(encoding="utf-8")
marker = "BAN_WEBCAM_KF_NAMES"
if marker in t:
    print("handoff already guarded")
else:
    # Find keyframe copy loop — insert rename ban
    needle = None
    for cand in [
        'dst = art / f"kf_{i:03d}.jpg"',
        "dst = art / f\"kf_{i:03d}.jpg\"",
        "f\"kf_{i:03d}\"",
    ]:
        if cand in t or "kf_{i:03d}" in t:
            needle = "kf_{i:03d}"
            break
    if "kf_{i:03d}" not in t:
        # show relevant lines
        for i,line in enumerate(t.splitlines(),1):
            if "kf_" in line or "keyframe" in line.lower() or "artifact_ref" in line:
                if i>250 or "keyframe" in line.lower() or "kf_" in line:
                    print(f"{i}:{line}")
        raise SystemExit("pattern not found")
    t2 = t.replace(
        'art / f"kf_{i:03d}.jpg"',
        'art / f"scene_kf_{i:03d}.jpg"  # ' + marker + ': never kf_000..003 webcam names',
    )
    if t2 == t:
        t2 = t.replace(
            "art / f'kf_{i:03d}.jpg'",
            "art / f'scene_kf_{i:03d}.jpg'  # " + marker,
        )
    if t2 == t:
        raise SystemExit("replace failed")
    p.write_text(t2, encoding="utf-8")
    print("renamed artifact keyframes to scene_kf_*")
