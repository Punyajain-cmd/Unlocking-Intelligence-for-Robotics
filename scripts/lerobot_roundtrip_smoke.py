"""Round-trip smoke for data/lerobot_adapter.py.

1. Hub LeRobot v3 dataset (default lerobot/xarm_lift_medium) -> RoboLang clips (checks vs cached clip if present).
2. Take N real episodes (state/action/frames) -> export as a local LeRobot v3 dataset (native writer).
3. Re-read with the adapter (and with lerobot.LeRobotDataset if installed) and compare.
4. Synthetic SO-101-style teleop tick log (6 joints incl. gripper) -> LeRobot dataset -> RoboLang cache npz.
Writes a JSON summary (default /workspace/rl_train/smolvla_work/roundtrip_smoke.json).
"""
import argparse, json, shutil, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from data.lerobot_adapter import LeRobotReader, RoboLangEpisode, episode_from_ticks, export_episodes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="lerobot/xarm_lift_medium"); ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--out", default="/workspace/rl_train/smolvla_work/roundtrip"); ap.add_argument("--cache", default="/workspace/rl_train/cache")
    a = ap.parse_args(); t0 = time.time(); rep = {"repo": a.repo}
    out = Path(a.out); shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    # 1. hub -> robolang
    r = LeRobotReader(a.repo); rep["source_version"] = r.version
    ss = list(r.iter_samples(max_clips=40))
    rep["robolang_clips"] = len(ss); rep["clip_shape"] = list(ss[0].frames.shape); rep["state_dim"] = int(ss[0].state.shape[1])
    cf = Path(a.cache) / (a.repo.replace("/", "__") + ".npz")
    if cf.exists():
        z = np.load(cf); n = min(len(ss), len(z["acts"]))
        rep["matches_cached_clips"] = bool(np.abs(np.stack([s.action_norm for s in ss[:n]]) - z["acts"][:n]).max() < 1e-6
                                           and np.abs(np.stack([s.frames for s in ss[:n]]).astype(int) - z["clips"][:n]).max() == 0)
    # 2. real episodes -> local LeRobot
    eps = []
    for e in range(a.episodes):
        df = r.read_episode(e)
        fr = np.stack(r.frames_for_rows(df, list(range(len(df)))))
        eps.append(RoboLangEpisode(task=r.instruction_for(df, 0) or "do the task",
                                   state=np.stack(df[r.state_key].values).astype(np.float32),
                                   action=np.stack(df[r.action_key].values).astype(np.float32), images={"main": fr}))
    dst = out / "xarm_reexport"
    export_episodes(eps, dst, "local/xarm_reexport", fps=int(r.fps), robot_type="xarm")
    # 3. re-read
    r2 = LeRobotReader(str(dst)); errs = []
    for e, ep in enumerate(eps):
        df2 = r2.read_episode(e)
        assert np.array_equal(np.stack(df2["action"].values), ep.action) and np.array_equal(np.stack(df2["observation.state"].values), ep.state)
        f2 = np.stack(r2.frames_for_rows(df2, list(range(len(df2)))))
        errs.append(float(np.abs(f2.astype(float) - ep.images["main"]).mean()))
    rep["reexport"] = {"episodes": len(eps), "frames": int(sum(len(x.action) for x in eps)), "state_action_exact": True,
                       "frame_mean_abs_err_0_255": round(float(np.mean(errs)), 2), "tasks": sorted(r2.tasks.values())}
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset("local/xarm_reexport", root=dst, video_backend="pyav")
        it = ds[len(eps[0].action) + 3]
        rep["lerobot_load"] = {"ok": True, "num_episodes": ds.num_episodes, "num_frames": ds.num_frames,
                               "action_match": bool(np.allclose(it["action"].numpy(), eps[1].action[3], atol=1e-6)),
                               "task": it["task"]}
    except Exception as ex:
        rep["lerobot_load"] = {"ok": False, "error": repr(ex)[:300]}
    # 4. SO-101 sim teleop ticks -> LeRobot -> RoboLang cache
    rng = np.random.default_rng(0); teleop = []
    for e in range(3):
        ticks = []
        for i in range(60):
            q = np.sin(np.linspace(0, 1, 5) * i / 10 + e).astype(np.float32)
            img = np.full((96, 128, 3), 30, np.uint8); x = i * 2; img[40:60, x:x + 12] = 220
            ticks.append({"joints": q, "action": q + 0.01 * rng.standard_normal(5).astype(np.float32),
                          "gripper": float(i > 30), "frame": img})
        teleop.append(episode_from_ticks(ticks, "pick up the red cube and place it in the bin", camera="front"))
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    so = out / "so101_sim_teleop"
    export_episodes(teleop, so, "local/so101_sim_teleop", fps=30, robot_type="so101", state_names=names, action_names=names)
    n = LeRobotReader(str(so), embodiment="so101").to_robolang_cache(str(out / "cache" / "local__so101_sim_teleop.npz"))
    zz = np.load(out / "cache" / "local__so101_sim_teleop.npz")
    rep["so101_teleop"] = {"episodes": 3, "robolang_cache_clips": n, "acts_shape": list(zz["acts"].shape), "embodiment": str(zz["embodiment"])}
    rep["sec"] = round(time.time() - t0, 1); rep["ok"] = True
    json.dump(rep, open(out.parent / "roundtrip_smoke.json", "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
