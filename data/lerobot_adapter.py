"""
LeRobot <-> RoboLang data adapter.

Read  : LeRobot v2.x (per-episode parquet/mp4) and v3.0 (chunked file-XXX parquet/mp4) datasets, local or on the
        HF Hub, into RoboLang samples (clip frames, instruction, joint state, action, gripper, embodiment).
        `to_robolang_cache()` writes the exact .npz layout consumed by scripts/train_general_v2.py::load_cache.
Write : RoboLang / bringup / sim-teleop episodes -> LeRobot v3.0 dataset on disk (native writer, no lerobot
        dependency; output loads with `lerobot.datasets.lerobot_dataset.LeRobotDataset(repo_id, root=...)`).
        `LeRobotEpisodeWriter(backend="lerobot")` instead delegates to lerobot's own LeRobotDataset.create().

Only needs numpy / pandas / pyarrow / PyAV (+ huggingface_hub for Hub reads). lerobot is optional.

Normalisation contract (matches build_cache.py / train_general_v2.py):
    action_norm = clip(2*(a - p1)/(p99 - p1) - 1, -1, 1)    per dim, percentiles over the rows read
    gripper     = (action_norm[:, -1] + 1) / 2   if action_dim > 2 else 0.5
    n_dof       = min(action_dim, MAX_DOF=14)
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

MAX_DOF = 14
DEFAULT_T, DEFAULT_STRIDE, DEFAULT_HOP, DEFAULT_IMG = 4, 3, 8, 96

# embodiment tags used by the generalist v2 training mix (scripts/train_general_v2.py / build_cache.py)
KNOWN_EMBODIMENTS = {
    "lerobot/pusht": "pusht_2d", "lerobot/aloha_sim_insertion_human": "aloha_bimanual",
    "lerobot/aloha_sim_transfer_cube_human": "aloha_bimanual", "lerobot/droid_100": "franka_droid",
    "lerobot/berkeley_autolab_ur5": "ur5", "lerobot/stanford_kuka_multimodal_dataset": "kuka_iiwa",
    "lerobot/austin_sirius_dataset": "franka", "lerobot/fmb": "franka", "lerobot/utaustin_mutex": "franka",
    "lerobot/taco_play": "franka", "lerobot/nyu_franka_play_dataset": "franka",
    "lerobot/unitreeh1_fold_clothes": "unitree_h1", "lerobot/cmu_franka_exploration_dataset": "franka",
    "lerobot/xarm_lift_medium": "xarm", "lerobot/jaco_play": "jaco", "lerobot/toto": "franka_toto",
}


# --------------------------------------------------------------------------------------------- data types
@dataclass
class RoboLangSample:
    """One RoboLang training/eval clip (T frames)."""
    frames: np.ndarray            # (T, H, W, 3) uint8
    instruction: str
    state: Optional[np.ndarray]   # (T, Ds) float32 raw joint/proprio state (None if dataset has none)
    action: np.ndarray            # (T, Da) float32 raw action
    action_norm: np.ndarray       # (T, n_dof) float32 in [-1, 1]
    gripper: np.ndarray           # (T,) float32 in [0, 1]
    embodiment: str
    n_dof: int
    repo: str
    episode_index: int
    rows: List[int] = field(default_factory=list)   # global dataset row indices of the T frames

    def to_robolang_item(self) -> dict:
        """Dict in the in-memory format of train_general_v2.load_cache (clip/acts/grs/cmd/emb/n_dof/repo)."""
        return dict(clip=self.frames, acts=self.action_norm.astype(np.float32), grs=self.gripper.astype(np.float32),
                    cmd=self.instruction, emb=self.embodiment, n_dof=int(self.n_dof), repo=self.repo)


@dataclass
class RoboLangEpisode:
    """A recorded episode (sim teleop, bringup log, policy rollout) to export as LeRobot."""
    task: str
    state: np.ndarray                         # (N, Ds)
    action: np.ndarray                        # (N, Da)
    images: Dict[str, np.ndarray] = field(default_factory=dict)  # cam -> (N, H, W, 3) uint8
    extras: Dict[str, np.ndarray] = field(default_factory=dict)  # optional per-frame float columns, e.g. gripper_width


def percentile_norm_stats(A: np.ndarray):
    lo, hi = np.percentile(A, 1, 0), np.percentile(A, 99, 0)
    return lo.astype(np.float32), hi.astype(np.float32)


def robolang_normalize(A: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.clip(2 * (A - lo) / np.maximum(hi - lo, 1e-6) - 1, -1, 1).astype(np.float32)


def robolang_gripper(An: np.ndarray, raw_dim: int) -> np.ndarray:
    return ((An[:, -1] + 1) / 2).astype(np.float32) if raw_dim > 2 else np.full(len(An), 0.5, np.float32)


# --------------------------------------------------------------------------------------------- video io
def decode_video_frames(path: str, timestamps: Sequence[float], size: Optional[int] = None,
                        tol: float = 0.5) -> List[np.ndarray]:
    """Decode the frames nearest to each timestamp (seconds). Seeks once per large gap; works for AV1/H264/MPEG4."""
    import av
    want = sorted(set(round(float(t), 6) for t in timestamps))
    out: Dict[float, np.ndarray] = {}
    with av.open(str(path)) as c:
        s = c.streams.video[0]; s.thread_type = "AUTO"
        fps = float(s.average_rate or s.guessed_rate or 30)
        tb = float(s.time_base)
        i = 0
        while i < len(want):
            t0 = want[i]
            c.seek(max(0, int((t0 - 1.0) / tb)), stream=s, backward=True, any_frame=False)
            prev = None
            for fr in c.decode(s):
                ft = float(fr.pts * tb) if fr.pts is not None else 0.0
                # assign every wanted timestamp that is closest to this frame (or the previous one)
                while i < len(want) and ft >= want[i] - 0.5 / fps:
                    tgt = want[i]
                    cand = fr if prev is None or abs(ft - tgt) <= abs(prev[0] - tgt) else prev[1]
                    img = cand.to_ndarray(format="rgb24")
                    if size: img = _resize(img, size)
                    out[tgt] = img; i += 1
                if i >= len(want): break
                if want[i] - ft > 2.0:      # big jump -> re-seek
                    break
                prev = (ft, fr)
            else:
                # stream exhausted: give remaining timestamps the last frame
                while i < len(want) and prev is not None:
                    img = prev[1].to_ndarray(format="rgb24"); out[want[i]] = _resize(img, size) if size else img; i += 1
                break
    return [out[round(float(t), 6)] for t in timestamps]


def decode_video_sequential(path: str, n: int, size: Optional[int] = None, keep: Optional[set] = None):
    """Decode the first n frames in order (build_cache.py convention: frame i <-> row i of data file-000)."""
    import av
    frames = {}
    with av.open(str(path)) as c:
        s = c.streams.video[0]; s.thread_type = "AUTO"
        for k, fr in enumerate(c.decode(s)):
            if k >= n: break
            if keep is None or k in keep:
                img = fr.to_ndarray(format="rgb24"); frames[k] = _resize(img, size) if size else img
    return frames


def _resize(img, size):
    import cv2
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def encode_video(path: str, frames: np.ndarray, fps: float, codec: str = "auto") -> str:
    """Encode (N,H,W,3) uint8 to mp4. Prefers AV1 (LeRobot default), falls back to H.264 / MPEG-4."""
    import av
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cands = [codec] if codec != "auto" else ["libsvtav1", "libx264", "mpeg4"]
    last = None
    for cd in cands:
        if cd not in av.codecs_available: continue
        try:
            H, W = frames.shape[1:3]
            with av.open(str(path), "w") as c:
                s = c.add_stream(cd, rate=int(round(fps)))
                s.width, s.height = W + (W % 2), H + (H % 2); s.pix_fmt = "yuv420p"
                if cd == "libsvtav1": s.options = {"preset": "10", "crf": "30", "g": "2"}
                elif cd == "libx264": s.options = {"crf": "18", "g": "2"}
                for f in frames:
                    if (W % 2) or (H % 2): f = np.pad(f, ((0, H % 2), (0, W % 2), (0, 0)), mode="edge")
                    for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")): c.mux(p)
                for p in s.encode(): c.mux(p)
            return {"libsvtav1": "av1", "libx264": "h264"}.get(cd, cd)
        except Exception as e:  # pragma: no cover - codec specific
            last = e
    raise RuntimeError(f"no usable video encoder: {last!r}")


# --------------------------------------------------------------------------------------------- reader
class LeRobotReader:
    """Minimal LeRobot v2.x / v3.0 dataset reader (local root or HF Hub repo id)."""

    def __init__(self, repo_or_root: str, revision: Optional[str] = None, embodiment: Optional[str] = None,
                 video_key: Optional[str] = None):
        p = Path(repo_or_root)
        self.local = p.exists() and (p / "meta" / "info.json").exists()
        self.root = p if self.local else None
        self.repo_id = str(repo_or_root) if not self.local else p.name
        self.revision = revision
        self.info = json.load(open(self._file("meta/info.json")))
        self.version = str(self.info.get("codebase_version", "v2.0"))
        self.is_v3 = self.version.startswith("v3")
        self.fps = float(self.info.get("fps", 30))
        self.features = self.info.get("features", {})
        vids = [k for k, v in self.features.items() if v.get("dtype") in ("video", "image")]
        vids_rgb = [k for k in vids if not self.features[k].get("video_info", {}).get("video.is_depth_map")
                    and "depth" not in k]
        self.video_keys = vids_rgb or vids
        self.video_key = video_key or (sorted(self.video_keys)[0] if self.video_keys else None)
        self.state_key = "observation.state" if "observation.state" in self.features else None
        self.action_key = "action" if "action" in self.features else self.state_key
        self.embodiment = embodiment or KNOWN_EMBODIMENTS.get(self.repo_id) or self.info.get("robot_type") or "unknown"
        self._tasks = None; self._episodes = None

    # ---- file access
    def _file(self, rel: str) -> str:
        if self.local:
            return str(self.root / rel)
        from huggingface_hub import hf_hub_download
        return hf_hub_download(self.repo_id, rel, repo_type="dataset", revision=self.revision)

    def _list(self) -> List[str]:
        if self.local:
            return [str(q.relative_to(self.root)) for q in self.root.rglob("*") if q.is_file()]
        from huggingface_hub import HfApi
        return HfApi().list_repo_files(self.repo_id, repo_type="dataset", revision=self.revision)

    # ---- metadata
    @property
    def tasks(self) -> Dict[int, str]:
        if self._tasks is None:
            t = {}
            if self.is_v3:
                tp = pd.read_parquet(self._file("meta/tasks.parquet")).reset_index()
                tcol = [c for c in tp.columns if c != "task_index"][0]
                t = {int(r.task_index): str(r[tcol]) for _, r in tp.iterrows()}
            else:
                try:
                    for line in open(self._file("meta/tasks.jsonl")):
                        if line.strip():
                            d = json.loads(line); t[int(d["task_index"])] = str(d["task"])
                except Exception:
                    pass
            self._tasks = t
        return self._tasks

    @property
    def episodes(self) -> pd.DataFrame:
        if self._episodes is None:
            if self.is_v3:
                fs = sorted(f for f in self._list() if f.startswith("meta/episodes/") and f.endswith(".parquet"))
                self._episodes = pd.concat([pd.read_parquet(self._file(f)) for f in fs], ignore_index=True)
            else:
                rows = [json.loads(l) for l in open(self._file("meta/episodes.jsonl")) if l.strip()]
                self._episodes = pd.DataFrame(rows)
        return self._episodes

    def stats(self) -> dict:
        try:
            return json.load(open(self._file("meta/stats.json")))
        except Exception:
            return {}

    # ---- frame tables
    def read_data_file(self, file_index: int = 0, chunk_index: int = 0) -> pd.DataFrame:
        if not self.is_v3:
            raise ValueError("read_data_file is v3-only; use read_episode for v2")
        rel = self.info["data_path"].format(chunk_index=chunk_index, file_index=file_index)
        return pd.read_parquet(self._file(rel))

    def read_episode(self, ep: int) -> pd.DataFrame:
        if self.is_v3:
            e = self.episodes.set_index("episode_index").loc[ep]
            df = self.read_data_file(int(e["data/file_index"]), int(e["data/chunk_index"]))
            return df[df["episode_index"] == ep].reset_index(drop=True)
        chunk = ep // int(self.info.get("chunks_size", 1000))
        rel = self.info["data_path"].format(episode_chunk=chunk, episode_index=ep)
        return pd.read_parquet(self._file(rel))

    def video_path_for(self, ep: int, key: Optional[str] = None):
        """(local mp4 path, timestamp offset in that file) for an episode."""
        key = key or self.video_key
        if self.is_v3:
            e = self.episodes.set_index("episode_index").loc[ep]
            rel = self.info["video_path"].format(video_key=key, chunk_index=int(e[f"videos/{key}/chunk_index"]),
                                                 file_index=int(e[f"videos/{key}/file_index"]))
            return self._file(rel), float(e[f"videos/{key}/from_timestamp"])
        chunk = ep // int(self.info.get("chunks_size", 1000))
        rel = self.info["video_path"].format(episode_chunk=chunk, video_key=key, episode_index=ep)
        return self._file(rel), 0.0

    def frames_for_rows(self, df: pd.DataFrame, rows: Sequence[int], size: Optional[int] = None,
                        key: Optional[str] = None) -> List[np.ndarray]:
        """Decode the camera frames for positional rows of a frame table (timestamp-based, version aware)."""
        key = key or self.video_key
        df = df.reset_index(drop=True); rows = [int(r) for r in rows]
        out: List[Optional[np.ndarray]] = [None] * len(rows)
        sub = df.iloc[rows].assign(_pos=range(len(rows)))
        for ep, g in sub.groupby("episode_index", sort=False):
            path, off = self.video_path_for(int(ep), key)
            imgs = decode_video_frames(path, (g["timestamp"].astype(float) + off).tolist(), size=size)
            for pos, img in zip(g["_pos"].tolist(), imgs):
                out[pos] = img
        return out

    def instruction_for(self, df: pd.DataFrame, row: int) -> str:
        if "task_index" in df.columns:
            return self.tasks.get(int(df["task_index"].iloc[row]), "")
        return ""

    # ---- RoboLang samples
    def iter_samples(self, df: Optional[pd.DataFrame] = None, T: int = DEFAULT_T, stride: int = DEFAULT_STRIDE,
                     hop: int = DEFAULT_HOP, img_size: Optional[int] = DEFAULT_IMG, max_rows: int = 4000,
                     max_clips: int = 320, norm: Optional[tuple] = None, frame_mode: str = "timestamp",
                     decode_frames: bool = True) -> Iterator[RoboLangSample]:
        """Yield RoboLang clips. Defaults reproduce build_cache.py (first data file, first 4000 rows).

        frame_mode="timestamp": frames located via (episode video from_timestamp + row timestamp)  [correct]
        frame_mode="sequential": frame k of video file-000 <-> row k of data file-000 (build_cache.py legacy)
        """
        if df is None:
            df = self.read_data_file(0) if self.is_v3 else self.read_episode(int(self.episodes["episode_index"].iloc[0]))
        df = df.iloc[:max_rows].reset_index(drop=True)
        n = len(df)
        A = np.stack(df[self.action_key].map(lambda v: np.asarray(v, np.float32)).values)
        S = np.stack(df[self.state_key].map(lambda v: np.asarray(v, np.float32)).values) if self.state_key else None
        lo, hi = norm if norm is not None else percentile_norm_stats(A)
        An = robolang_normalize(A, lo, hi); g = robolang_gripper(An, A.shape[1]); nd = min(A.shape[1], MAX_DOF)
        ep = df["episode_index"].values
        starts = []
        for st in range(0, n - (T - 1) * stride, hop):
            idx = [st + k * stride for k in range(T)]
            if ep[idx[0]] != ep[idx[-1]]: continue
            starts.append(idx)
            if len(starts) >= max_clips: break
        frames = {}
        if decode_frames and self.video_key:
            need = sorted({i for idx in starts for i in idx})
            if frame_mode == "sequential":
                path, _ = self.video_path_for(int(ep[0]))
                frames = decode_video_sequential(path, n, size=img_size, keep=set(need))
            else:
                imgs = self.frames_for_rows(df, need, size=img_size)
                frames = dict(zip(need, imgs))
        gidx = df["index"].values if "index" in df.columns else np.arange(n)
        for idx in starts:
            if decode_frames and self.video_key and any(i not in frames for i in idx):
                continue
            fr = np.stack([frames[i] for i in idx]) if (decode_frames and self.video_key) else np.zeros((T, 1, 1, 3), np.uint8)
            yield RoboLangSample(frames=fr, instruction=self.instruction_for(df, idx[0]),
                                 state=S[idx] if S is not None else None, action=A[idx], action_norm=An[idx, :nd],
                                 gripper=g[idx], embodiment=self.embodiment, n_dof=nd, repo=self.repo_id,
                                 episode_index=int(ep[idx[0]]), rows=[int(gidx[i]) for i in idx])

    def to_robolang_cache(self, out_npz: str, **kw) -> int:
        """Write the build_cache.py / train_general_v2.py .npz layout. Returns #clips."""
        ss = list(self.iter_samples(**kw))
        if not ss: raise ValueError(f"no clips from {self.repo_id}")
        Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, clips=np.stack([s.frames for s in ss]), acts=np.stack([s.action_norm for s in ss]),
                            grs=np.stack([s.gripper for s in ss]).astype(np.float32),
                            cmds=np.array([s.instruction for s in ss]), eps=np.array([s.episode_index for s in ss]),
                            n_dof=ss[0].n_dof, embodiment=ss[0].embodiment, repo=self.repo_id,
                            states=np.stack([s.state for s in ss]) if ss[0].state is not None else np.zeros(0),
                            rows=np.array([s.rows for s in ss]))
        return len(ss)


def load_lerobot_with_library(repo_or_root: str, **kw):
    """Optional: open through the official lerobot library (returns LeRobotDataset) if installed."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    p = Path(repo_or_root)
    if p.exists():
        return LeRobotDataset(p.name, root=p, video_backend=kw.pop("video_backend", "pyav"), **kw)
    return LeRobotDataset(repo_or_root, video_backend=kw.pop("video_backend", "pyav"), **kw)


# --------------------------------------------------------------------------------------------- writer
def _feat_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64)
    if x.ndim == 1: x = x[:, None]
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
            "count": [int(len(x))], "q01": np.percentile(x, 1, 0).tolist(), "q99": np.percentile(x, 99, 0).tolist()}


def _img_stats(frames: np.ndarray) -> dict:
    f = frames[:: max(1, len(frames) // 50)].astype(np.float64) / 255.0  # (n,H,W,3)
    mean = f.mean((0, 1, 2)); std = f.std((0, 1, 2)); mn = f.min((0, 1, 2)); mx = f.max((0, 1, 2))
    rs = lambda v: [[[float(c)]] for c in v]  # (3,1,1) channel-first like lerobot
    return {"min": rs(mn), "max": rs(mx), "mean": rs(mean), "std": rs(std), "count": [int(len(frames))]}


class LeRobotEpisodeWriter:
    """Record episodes (sim teleop / bringup / rollouts) into a LeRobot v3.0 dataset.

    w = LeRobotEpisodeWriter("/data/so101_sim", "punyajain/so101_sim_teleop", fps=30, robot_type="so101",
                             state_names=[...6], action_names=[...6], cameras={"front": (480, 640)})
    for each tick: w.add_frame(state=q, action=a, images={"front": rgb}, task="pick the cube")
    w.save_episode();  ...;  w.finalize()

    backend="native" writes files directly (no lerobot dependency).
    backend="lerobot" uses lerobot.LeRobotDataset.create/add_frame/save_episode/finalize (requires lerobot).
    """

    def __init__(self, root: str, repo_id: str, fps: int, robot_type: str, state_names: Sequence[str],
                 action_names: Sequence[str], cameras: Optional[Dict[str, tuple]] = None,
                 extra_features: Optional[Dict[str, int]] = None, backend: str = "native", codec: str = "auto"):
        self.root = Path(root); self.repo_id = repo_id; self.fps = int(fps); self.robot_type = robot_type
        self.state_names = list(state_names); self.action_names = list(action_names)
        self.cameras = dict(cameras or {}); self.extra = dict(extra_features or {}); self.backend = backend
        self.codec = codec
        self._buf: List[dict] = []; self._eps: List[dict] = []
        if backend == "lerobot":
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            self._ds = LeRobotDataset.create(repo_id, fps=self.fps, features=self.features(), root=self.root,
                                             robot_type=robot_type, use_videos=bool(self.cameras))
        elif self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(f"{self.root} exists and is not empty")

    def features(self) -> dict:
        f = {"observation.state": {"dtype": "float32", "shape": [len(self.state_names)], "names": self.state_names},
             "action": {"dtype": "float32", "shape": [len(self.action_names)], "names": self.action_names}}
        for k, d in self.extra.items():
            f[k] = {"dtype": "float32", "shape": [int(d)], "names": None}
        for cam, (h, w) in self.cameras.items():
            f[f"observation.images.{cam}"] = {"dtype": "video", "shape": [int(h), int(w), 3],
                                              "names": ["height", "width", "channels"]}
        return f

    def add_frame(self, state, action, task: str, images: Optional[Dict[str, np.ndarray]] = None, **extra):
        fr = {"observation.state": np.asarray(state, np.float32).reshape(-1),
              "action": np.asarray(action, np.float32).reshape(-1), "task": str(task)}
        for k in self.extra:
            fr[k] = np.asarray(extra[k], np.float32).reshape(-1)
        for cam in self.cameras:
            fr[f"observation.images.{cam}"] = np.asarray(images[cam], np.uint8)
        if self.backend == "lerobot":
            self._ds.add_frame(fr)
        else:
            self._buf.append(fr)

    def add_episode(self, ep: RoboLangEpisode):
        for i in range(len(ep.action)):
            self.add_frame(ep.state[i], ep.action[i], ep.task, {c: ep.images[c][i] for c in self.cameras},
                           **{k: ep.extras[k][i] for k in self.extra})
        self.save_episode()

    def save_episode(self):
        if self.backend == "lerobot":
            self._ds.save_episode(); return
        if not self._buf: raise ValueError("empty episode")
        self._eps.append(self._buf); self._buf = []

    def finalize(self) -> Path:
        if self.backend == "lerobot":
            self._ds.finalize(); return self.root
        if self._buf: self.save_episode()
        import pyarrow as pa, pyarrow.parquet as pq
        root = self.root; (root / "meta").mkdir(parents=True, exist_ok=True)
        tasks = sorted({fr["task"] for ep in self._eps for fr in ep}, key=lambda t: [fr["task"] for ep in self._eps for fr in ep].index(t))
        tidx = {t: i for i, t in enumerate(tasks)}
        rows, ep_rows, gi = [], [], 0
        vids = {cam: [] for cam in self.cameras}; t_off = {cam: 0.0 for cam in self.cameras}
        all_cols: Dict[str, list] = {"observation.state": [], "action": [], **{k: [] for k in self.extra}}
        for e, ep in enumerate(self._eps):
            n = len(ep); start = gi
            for i, fr in enumerate(ep):
                r = {"observation.state": fr["observation.state"].tolist(), "action": fr["action"].tolist(),
                     "timestamp": np.float32(i / self.fps), "frame_index": i, "episode_index": e, "index": gi,
                     "task_index": tidx[fr["task"]]}
                for k, d in self.extra.items(): r[k] = float(fr[k][0]) if int(d) == 1 else fr[k].tolist()
                rows.append(r); gi += 1
                for k in all_cols: all_cols[k].append(fr[k])
            er = {"episode_index": e, "data/chunk_index": 0, "data/file_index": 0, "dataset_from_index": start,
                  "dataset_to_index": gi, "tasks": sorted({fr["task"] for fr in ep}), "length": n,
                  "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
            for cam in self.cameras:
                key = f"observation.images.{cam}"
                vids[cam].append(np.stack([fr[key] for fr in ep]))
                er[f"videos/{key}/chunk_index"] = 0; er[f"videos/{key}/file_index"] = 0
                er[f"videos/{key}/from_timestamp"] = t_off[cam]; er[f"videos/{key}/to_timestamp"] = t_off[cam] + n / self.fps
                t_off[cam] += n / self.fps
            for k in ["observation.state", "action", *self.extra]:
                st = _feat_stats(np.stack([fr[k] for fr in ep]))
                for sk, sv in st.items(): er[f"stats/{k}/{sk}"] = sv
            ep_rows.append(er)
        # data
        dpath = root / "data/chunk-000/file-000.parquet"; dpath.parent.mkdir(parents=True, exist_ok=True)
        schema = [pa.field("observation.state", pa.list_(pa.float32(), len(self.state_names))),
                  pa.field("action", pa.list_(pa.float32(), len(self.action_names)))]
        for k, d in self.extra.items():  # lerobot maps shape [1] -> scalar Value
            schema.append(pa.field(k, pa.float32() if int(d) == 1 else pa.list_(pa.float32(), int(d))))
        schema += [pa.field("timestamp", pa.float32()), pa.field("frame_index", pa.int64()),
                   pa.field("episode_index", pa.int64()), pa.field("index", pa.int64()), pa.field("task_index", pa.int64())]
        sch = pa.schema(schema)
        pq.write_table(pa.Table.from_pylist(rows, schema=sch), dpath)
        # videos
        codec_used = None
        for cam in self.cameras:
            key = f"observation.images.{cam}"
            codec_used = encode_video(str(root / f"videos/{key}/chunk-000/file-000.mp4"),
                                      np.concatenate(vids[cam]), self.fps, self.codec)
        # meta
        epath = root / "meta/episodes/chunk-000/file-000.parquet"; epath.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(ep_rows).to_parquet(epath)
        pd.DataFrame({"task_index": list(range(len(tasks)))}, index=pd.Index(tasks, name="task")).to_parquet(
            root / "meta/tasks.parquet")
        stats = {k: _feat_stats(np.stack(v)) for k, v in all_cols.items()}
        for cam in self.cameras: stats[f"observation.images.{cam}"] = _img_stats(np.concatenate(vids[cam]))
        json.dump(stats, open(root / "meta/stats.json", "w"), indent=1)
        feats = self.features()
        for cam, (h, w) in self.cameras.items():
            feats[f"observation.images.{cam}"]["info"] = {
                "video.height": int(h), "video.width": int(w), "video.codec": codec_used, "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False, "video.fps": self.fps, "video.channels": 3, "has_audio": False}
        for k, dt in [("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
                      ("index", "int64"), ("task_index", "int64")]:
            feats[k] = {"dtype": dt, "shape": [1], "names": None}
        info = {"codebase_version": "v3.0", "robot_type": self.robot_type, "total_episodes": len(self._eps),
                "total_frames": gi, "total_tasks": len(tasks), "chunks_size": 1000, "data_files_size_in_mb": 100,
                "video_files_size_in_mb": 200, "fps": self.fps, "splits": {"train": f"0:{len(self._eps)}"},
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4" if self.cameras else None,
                "features": feats}
        json.dump(info, open(root / "meta/info.json", "w"), indent=2)
        return root


def export_episodes(episodes: Iterable[RoboLangEpisode], root: str, repo_id: str, fps: int, robot_type: str,
                    state_names: Optional[Sequence[str]] = None, action_names: Optional[Sequence[str]] = None,
                    backend: str = "native") -> Path:
    eps = list(episodes); e0 = eps[0]
    cams = {c: tuple(v.shape[1:3]) for c, v in e0.images.items()}
    w = LeRobotEpisodeWriter(root, repo_id, fps, robot_type,
                             state_names or [f"joint_{i}" for i in range(e0.state.shape[1])],
                             action_names or [f"joint_{i}" for i in range(e0.action.shape[1])],
                             cams, {k: (v.shape[1] if v.ndim > 1 else 1) for k, v in e0.extras.items()}, backend=backend)
    for ep in eps: w.add_episode(ep)
    return w.finalize()


def episode_from_ticks(ticks: Sequence[dict], task: str, camera: str = "front") -> RoboLangEpisode:
    """Bringup / teleop tick log -> RoboLangEpisode.

    Each tick: {"joints": [..], "action": [..] (or "cmd"), "gripper": float (optional), "frame": HxWx3 (optional)}.
    The gripper (if given) is appended as the last state/action dim (LeRobot SO-10x convention)."""
    st, ac, fr = [], [], []
    for t in ticks:
        q = list(np.asarray(t["joints"], np.float32).reshape(-1)); a = list(np.asarray(t.get("action", t.get("cmd", q)), np.float32).reshape(-1))
        if "gripper" in t: q.append(float(t["gripper"])); a.append(float(t.get("gripper_cmd", t["gripper"])))
        st.append(q); ac.append(a)
        if "frame" in t: fr.append(np.asarray(t["frame"], np.uint8))
    imgs = {camera: np.stack(fr)} if fr and len(fr) == len(ticks) else {}
    return RoboLangEpisode(task=task, state=np.asarray(st, np.float32), action=np.asarray(ac, np.float32), images=imgs)
