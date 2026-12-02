# RoboLang — Project Status (living document)

**Last updated:** 2026-09-30 morning (Asia/Calcutta)
**Repo path (this machine):** Unlocking-Intelligence-for-Robotics-main (nested)  
**GitHub:** https://github.com/Punyajain-cmd/Unlocking-Intelligence-for-Robotics  
**Owner intent:** modular VLA/WAM that deploys on a robot PC, discovers systems, self-calibrates, and generalises control across many robots.

> Maintainers: update this file whenever a phase ships, a gap closes, or a smoke result changes. Prefer short dated bullets under Changelog; keep Package map and Gaps accurate.

---

## Package map (what ships)

| Area | Entry / path | Status |
|------|----------------|--------|
| Classic NL→act demo | demo.py, inference.py | Shipping (classic 7/8; universal smoke OK) |
| Embodied WAM VLA | models/, universal_pipeline.py, vla/ | Shipping; laptop champion ckpt |
| Multi-robot adapter | robot/, robot_configs/*.yaml, robot_connect.py | Shipping (5 presets) |
| Sim2real / calib | sim2real/, scripts/capture_calib.py, calib_images/ | Shipping (webcam capture + adapt) |
| Modular bringup | bringup.py, deploy/modularity/ | Shipping (discover→analyze→calibrate→control) |
| Sibling CV/NLP glue | integrations/, scripts/run_gesture_robolang.py | Shipping |
| ROS 2 package | ros2/robolang_ros2/ | Code present; needs Linux/WSL Humble |
| Edge runtime | deploy/edge_runtime.py | Shipping (mock/webcam/ros2 modes) |
| Docs | README.md, RUNNING.md, CONNECT_YOUR_ROBOT.md, this file | Living |
| Package verify | scripts/verify_package.py | Shipping |
| Multimodal ingest | preprocess/, scripts/mm_ingest_demo.py | Shipping |
| EpiDebug live drop | preprocess/live_drop.py, deploy/epidebug_inbox/ | Shipping (scene_kf_* only; camera_source required) |
| Generalize train | scripts/run_generalize_train.py, --generalize | Shipping (CPU/HF stream; champion_general ckpt) |

**Preferred checkpoint (CPU laptop):** checkpoints/champion_laptop/embodied_champion_best.pt  
**Fallback:** checkpoints/champion/embodied_champion_best.pt  
**Generalize (HF stream):** checkpoints/champion_general/embodied_champion_best.pt

---

## How to run (short)

```powershell
cd <this-repo>
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"

python scripts/verify_package.py          # package health
python bringup.py multi-smoke             # 5-robot discover/analyze
python bringup.py boot --robot ur5
python bringup.py run --robot ur5 --command "Pick up the red cube." --ticks 20

python demo.py --classic-only
python inference.py --list-robots
python inference.py --robot ur5 --command "Pick up the red sphere." --adapt
```

Python **3.10** venv is required on this laptop (system default may be newer).

---

## Gaps (still open)

1. **WSL + ROS 2 Humble** — user installs Ubuntu; then run scripts/setup_ros2_wsl.sh inside WSL (helper: scripts/setup_ros2_wsl.ps1).
2. **MoveIt / collision safety** in the live policy loop (params exist under ros2/.../moveit_*; not wired into EdgeRuntime yet).
3. **Stronger weights** — generalize HF stream path is in-tree (--generalize); full GPU mega-mix / openpi / licensed video pretrain still pending. CPU laptop runs are slow.
4. **Git sync** — local tree was a zip extract (no .git); push when ready.
5. **Production joint limits** — clamp + workspace checks exist; discovery now best-effort probes /joint_states when ROS 2 + rclpy are up.
6. **Webcam exclusivity** — prefer mock on shared laptop; use --capture-calib / calib_images for real frames. Never re-sync banned kf_000–kf_003 operator/room frames; use scene_kf_* names only.

---

## Changelog

### 2026-09-30 — Weekday status refresh
- Re-ran `scripts/verify_package.py`: **28 ok / 0 fail** (imports, 5 robot presets, champion_laptop ckpt, modularity 5/5, docs).
- No new scripts/gaps since 2026-09-24 evening; fixed control-character corruption in Package map / How to run (vla/, robot/, bringup.py, PYTHONUTF8).
- Documented EpiDebug live-drop conventions + champion_general checkpoint in Package map.

### 2026-09-24 (late) — EpiDebug live-drop + bringup hardening
- Live drop / handoff: `preprocess/live_drop.py`, `epidebug_handoff.py`; inbox under `deploy/epidebug_inbox/`; `camera_source` required; banned webcam keyframes `kf_000`–`kf_003` (use `scene_kf_*` only).
- Bringup/edge joint + grasp-window / premature-open residual patches landed after the earlier status write; `deploy/last_bringup.json` shows ur5 mock boot OK (24 calib frames, preferred laptop ckpt).
- `checkpoints/champion_general/` written from HF-stream generalize train.

### 2026-09-24 — Multimodal preprocess + generalize training
- Added preprocess/ : ingest video/audio/image/text/sensors → CompactMultimodalPacket (bounded embeddings + short text). Raw media never enters an LLM context.
- EpiDebug handoff: packets land in deploy/epidebug_inbox/ (scripts/mm_ingest_demo.py).
- Open data catalog: data/open_sources_catalog.py (LeRobot / Bridge / DROID / optional BridgeData2 v3). No arbitrary web scraping — HF Hub streaming only.
- train_champion.py --generalize + scripts/run_generalize_train.py : HF-heavy, synthetic_ratio≤0.12, higher dropout/WD, up to 8–9 HF sources. Checkpoints → checkpoints/champion_general/.
- Fixed IterableDataset len() crash in champion trainer for hf_stream.

### 2026-09-24 — Package completion pass
### 2026-09-24 — Smoke
- scripts/verify_package.py: **28 ok / 0 fail**
- bringup.py multi-smoke: **5/5** (ur5, kuka_iiwa7, franka_panda, shadow_hand, simple_2dof)
- tests/test_modularity.py: **4 passed** (root __init__.py softened; pytest --import-mode=importlib)

- Added living PROJECT_STATUS.md, pyproject.toml, scripts/verify_package.py, ROS2 WSL setup helpers, modularity unit tests.
- Discovery gains optional ROS 2 /joint_states joint-limit probe.
- Docs refreshed: README package section, RUNNING bringup, CONNECT modular boot, modularity README.

### Earlier (this engagement)
- Fixed Embodied WAM load order + checkpoint arch (hidden=128, bins=64).
- Sim2real adapt hardened; joint-limit approach trajectory fixes.
- Gesture / sibling integrations; laptop champion training.
- Modular discover→analyze→calibrate→control; multi-smoke 5/5.

---

## North star

Deploy one stack on the robot computer → discover → analyze → calibrate → decide / plan / control → generalise across morphologies without per-arm retraining.
