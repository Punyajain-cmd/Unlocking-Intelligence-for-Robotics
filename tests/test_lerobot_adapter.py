"""Unit tests for data/lerobot_adapter.py (offline; synthetic episodes)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.lerobot_adapter import (LeRobotEpisodeWriter, LeRobotReader, RoboLangEpisode, episode_from_ticks,  # noqa: E402
                                  export_episodes, percentile_norm_stats, robolang_gripper, robolang_normalize)


def _episodes(n_eps=3, n=40, H=64, W=80, seed=0):
    rng = np.random.default_rng(seed); eps = []
    for e in range(n_eps):
        t = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        q = np.concatenate([np.sin(t * (2 + np.arange(5)) + e), (t > 0.5).astype(np.float32)], 1).astype(np.float32)
        a = (q + 0.01 * rng.standard_normal(q.shape)).astype(np.float32)
        img = np.zeros((n, H, W, 3), np.uint8)
        for i in range(n):  # moving bright square -> checks frame/timestamp alignment
            x = int(i / n * (W - 16)); img[i, 20:36, x:x + 16] = 255; img[i, :, :, 2] = 40 * e
        eps.append(RoboLangEpisode(task=f"pick the cube {e % 2}", state=q, action=a, images={"front": img},
                                   extras={"gripper_width": q[:, -1:] * 0.08}))
    return eps


def test_normalize_contract():
    A = np.random.default_rng(1).normal(size=(500, 7)).astype(np.float32)
    lo, hi = percentile_norm_stats(A); An = robolang_normalize(A, lo, hi)
    assert An.min() >= -1 and An.max() <= 1 and An.shape == A.shape
    assert np.allclose(robolang_gripper(An, 7), (An[:, -1] + 1) / 2)
    assert np.all(robolang_gripper(An[:, :2], 2) == 0.5)


def test_native_roundtrip(tmp_path):
    eps = _episodes(); root = tmp_path / "ds"
    export_episodes(eps, root, "local/so101_sim_test", fps=10, robot_type="so101",
                    state_names=[f"j{i}" for i in range(6)], action_names=[f"j{i}" for i in range(6)])
    r = LeRobotReader(str(root))
    assert r.is_v3 and r.info["total_episodes"] == 3 and r.info["total_frames"] == 120
    assert r.video_key == "observation.images.front" and set(r.tasks.values()) == {"pick the cube 0", "pick the cube 1"}
    for e, ep in enumerate(eps):
        df = r.read_episode(e)
        S = np.stack(df["observation.state"].values); A = np.stack(df["action"].values)
        assert np.array_equal(S, ep.state) and np.array_equal(A, ep.action)
        assert r.tasks[int(df["task_index"].iloc[0])] == ep.task
        frames = r.frames_for_rows(df, [0, 17, 39])
        for f, i in zip(frames, [0, 17, 39]):
            assert f.shape == ep.images["front"][i].shape
            assert np.abs(f.astype(float) - ep.images["front"][i]).mean() < 12, "frame/timestamp misaligned"
    ss = list(r.iter_samples(img_size=32, max_clips=100))
    assert ss and ss[0].frames.shape == (4, 32, 32, 3) and ss[0].state.shape == (4, 6)
    assert ss[0].n_dof == 6 and ss[0].embodiment == "so101" and ss[0].instruction.startswith("pick the cube")
    assert all(len({int(x) for x in s.rows}) == 4 for s in ss)
    it = ss[0].to_robolang_item(); assert set(it) == {"clip", "acts", "grs", "cmd", "emb", "n_dof", "repo"}


def test_cache_npz_compatible_with_train_loader(tmp_path):
    eps = _episodes(n_eps=4, n=60); root = tmp_path / "ds"
    export_episodes(eps, root, "local/so101_sim_test", fps=10, robot_type="so101")
    n = LeRobotReader(str(root)).to_robolang_cache(str(tmp_path / "cache" / "local__so101.npz"))
    z = dict(np.load(tmp_path / "cache" / "local__so101.npz"))
    for k in ("clips", "acts", "grs", "cmds", "eps", "n_dof", "embodiment", "repo"):
        assert k in z
    assert z["clips"].shape == (n, 4, 96, 96, 3) and z["acts"].shape == (n, 4, 6)
    try:
        from scripts.train_general_v2 import load_cache
    except Exception as e:  # torch-heavy imports unavailable
        pytest.skip(f"train_general_v2 import failed: {e}")
    tr, vid, vood = load_cache(str(tmp_path / "cache"), 0.25)
    assert len(tr) + len(vid) + len(vood) >= min(n, 20) and tr[0]["emb"] == "so101"


def test_episode_from_ticks():
    ticks = [{"joints": [0.1 * i] * 6, "action": [0.1 * i + 0.05] * 6, "gripper": 0.04, "frame": np.zeros((8, 8, 3), np.uint8)}
             for i in range(5)]
    ep = episode_from_ticks(ticks, "pick up the red cube")
    assert ep.state.shape == (5, 7) and ep.action.shape == (5, 7) and ep.images["front"].shape == (5, 8, 8, 3)


def test_writer_refuses_nonempty_dir(tmp_path):
    (tmp_path / "x").mkdir(); (tmp_path / "x" / "f").write_text("1")
    with pytest.raises(FileExistsError):
        LeRobotEpisodeWriter(tmp_path / "x", "a/b", 10, "so101", ["j"], ["j"])


def test_native_output_loads_in_lerobot(tmp_path):
    pytest.importorskip("lerobot")
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except Exception as e:
        pytest.skip(f"lerobot not importable: {e}")
    eps = _episodes(n_eps=2, n=20); root = tmp_path / "so101_sim_test"
    export_episodes(eps, root, "local/so101_sim_test", fps=10, robot_type="so101")
    ds = LeRobotDataset("local/so101_sim_test", root=root, video_backend="pyav")
    assert ds.num_episodes == 2 and ds.num_frames == 40
    item = ds[25]
    assert np.allclose(item["observation.state"].numpy(), eps[1].state[5], atol=1e-6)
    assert np.allclose(item["action"].numpy(), eps[1].action[5], atol=1e-6)
    img = item["observation.images.front"].numpy()  # (3,H,W) float [0,1]
    assert img.shape == (3, 64, 80)
    assert np.abs(img.transpose(1, 2, 0) * 255 - eps[1].images["front"][5]).mean() < 12
    assert item["task"] == eps[1].task


def test_lerobot_backend_roundtrip(tmp_path):
    pytest.importorskip("lerobot")
    eps = _episodes(n_eps=2, n=20); root = tmp_path / "so101_lr"
    try:
        export_episodes(eps, root, "local/so101_lr", fps=10, robot_type="so101", backend="lerobot")
    except Exception as e:
        pytest.skip(f"lerobot writer unavailable here: {e!r}")
    r = LeRobotReader(str(root)); df = r.read_episode(1)
    assert np.allclose(np.stack(df["observation.state"].values), eps[1].state, atol=1e-6)
    f = r.frames_for_rows(df, [5])[0]
    assert np.abs(f.astype(float) - eps[1].images["front"][5]).mean() < 12
