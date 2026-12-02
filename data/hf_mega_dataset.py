"""
data/hf_mega_dataset.py
─────────────────────────
Large-scale robotics training data from Hugging Face Hub.

Streams the best open robot-learning datasets (no full download required):
  • LeRobot community datasets (ALOHA, PushT, DROID subsets, Bridge, …)
  • Bridge V2 via HF
  • Synthetic augmentation for diversity

Designed for EmbodiedWAMVLA champion training. Falls back gracefully when
a dataset is unavailable or requires authentication.

Usage
─────
  from data.hf_mega_dataset import build_champion_dataloader
  loader = build_champion_dataloader(batch_size=8, max_samples_per_source=5000)
"""

from __future__ import annotations

import random
import warnings
from typing import Dict, Iterator, List, Optional

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset, DataLoader, IterableDataset
    _TORCH = True
except ImportError:
    _TORCH = False

# Curated HF robotics datasets (name, weight, max_frames_hint)
CHAMPION_HF_SOURCES = [
    ("lerobot/pusht", 1.0),
    ("lerobot/aloha_sim_insertion_human", 1.0),
    ("lerobot/aloha_sim_transfer_cube_human", 0.8),
    ("lerobot/umi_cup_in_the_wild", 0.7),
    ("lerobot/droid_100", 1.2),
    ("lerobot/bridge_orig", 1.0),
    ("lerobot/jaco_play", 0.6),
    ("lerobot/berkeley_autolab_ur5", 0.8),
]

# Extra open sources for --generalize (streamer soft-fails if a repo is unavailable)
GENERALIZE_HF_SOURCES = list(CHAMPION_HF_SOURCES) + [
    ("nvidia/BridgeData2_LeRobot_v3", 1.4),
]


SYNTHETIC_COMMANDS = [
    "Pick up the object and place it on the target.",
    "Move the block to the right.",
    "Stack the cube on the platform.",
    "Push the cylinder forward.",
    "Grasp the red item and lift it.",
    "Place the blue block in the bin.",
    "Slide the object to the center.",
    "Open the gripper and release.",
]


def _resize_rgb(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    try:
        import cv2
        return cv2.resize(img.astype(np.uint8), (size, size))
    except Exception:
        from PIL import Image
        return np.array(Image.fromarray(img.astype(np.uint8)).resize((size, size)))


def _extract_image(sample: dict, size: int) -> np.ndarray:
    """Find first RGB image in a LeRobot / RLDS-style sample."""
    obs = sample.get("observation", sample)
    if isinstance(obs, dict):
        for key in sorted(obs.keys()):
            if "image" in key.lower() or "rgb" in key.lower() or key.startswith("cam"):
                val = obs[key]
                if isinstance(val, np.ndarray) and val.ndim >= 2:
                    img = val
                    if img.ndim == 4:
                        img = img[0]
                    if img.shape[-1] not in (1, 3, 4):
                        if img.shape[0] in (1, 3, 4):
                            img = np.transpose(img, (1, 2, 0))
                    if img.shape[-1] == 1:
                        img = np.repeat(img, 3, axis=-1)
                    return _resize_rgb(img[..., :3], size)
    for key in ("image", "rgb", "pixels"):
        if key in sample:
            img = np.asarray(sample[key])
            if img.ndim >= 2:
                return _resize_rgb(img[..., :3] if img.shape[-1] >= 3 else img, size)
    return np.zeros((size, size, 3), dtype=np.uint8)


def _extract_action(sample: dict, n_dof: int = 7) -> np.ndarray:
    act = sample.get("action", sample.get("actions", None))
    if act is None:
        return np.zeros(n_dof, dtype=np.float32)
    if hasattr(act, "numpy"):
        act = act.numpy()
    a = np.asarray(act, dtype=np.float32).flatten()
    a = a[:n_dof]
    if len(a) < n_dof:
        a = np.pad(a, (0, n_dof - len(a)))
    scale = np.abs(a).max() + 1e-6
    return np.clip(a / scale, -1.0, 1.0)


def _extract_language(sample: dict) -> str:
    for key in ("language_instruction", "task", "instruction", "prompt", "text"):
        if key in sample:
            v = sample[key]
            if hasattr(v, "numpy"):
                v = v.numpy()
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="ignore")
            if isinstance(v, (list, tuple)) and v:
                v = v[0]
            if isinstance(v, str) and v.strip():
                return v.strip()
    return random.choice(SYNTHETIC_COMMANDS)


if _TORCH:

    class HFStreamEpisodeDataset(IterableDataset):
        """
        Stream episodes from one HF dataset repo.
        Yields training dicts compatible with training_recipe collate.
        """

        def __init__(
            self,
            repo_id: str,
            clip_len: int = 8,
            img_size: int = 224,
            max_samples: int = 10_000,
            split: str = "train",
            n_dof: int = 7,
        ):
            self.repo_id = repo_id
            self.clip_len = clip_len
            self.img_size = img_size
            self.max_samples = max_samples
            self.split = split
            self.n_dof = n_dof
            self._buffer_frames: List[np.ndarray] = []
            self._buffer_actions: List[np.ndarray] = []
            self._command = ""

        def _flush_clip(self) -> Optional[Dict]:
            if len(self._buffer_frames) < 2:
                self._buffer_frames.clear()
                self._buffer_actions.clear()
                return None
            T = self.clip_len
            idx = np.linspace(0, len(self._buffer_frames) - 1, T).astype(int)
            frames = np.stack([self._buffer_frames[i] for i in idx])
            acts = np.stack([self._buffer_actions[i] for i in idx])
            grippers = np.clip(acts[:, -1] if acts.shape[1] > 0 else np.ones(T) * 0.5, 0, 1)

            clip = torch.tensor(frames, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            self._buffer_frames.clear()
            self._buffer_actions.clear()

            return {
                "clip": clip,
                "actions": torch.tensor(acts[:, : self.n_dof], dtype=torch.float32),
                "grippers": torch.tensor(grippers, dtype=torch.float32),
                "command": self._command or random.choice(SYNTHETIC_COMMANDS),
                "robot_name": "hf_generic",
                "n_dof": self.n_dof,
                "source": self.repo_id,
            }

        def __iter__(self) -> Iterator[Dict]:
            try:
                from datasets import load_dataset
            except ImportError:
                warnings.warn("pip install datasets — HF streaming disabled")
                return

            try:
                ds = load_dataset(
                    self.repo_id,
                    split=self.split,
                    streaming=True,
                )
            except Exception as e:
                warnings.warn(f"Could not load {self.repo_id}: {e}")
                return

            count = 0
            for sample in ds:
                if count >= self.max_samples:
                    break
                count += 1

                if "steps" in sample or "episode" in str(type(sample)):
                    steps = sample.get("steps", [sample])
                    if hasattr(steps, "__iter__") and not isinstance(steps, (str, bytes)):
                        for step in steps:
                            img = _extract_image(step if isinstance(step, dict) else sample, self.img_size)
                            act = _extract_action(step if isinstance(step, dict) else sample, self.n_dof)
                            self._buffer_frames.append(img)
                            self._buffer_actions.append(act)
                            cmd = _extract_language(step if isinstance(step, dict) else sample)
                            if cmd:
                                self._command = cmd
                            if len(self._buffer_frames) >= self.clip_len:
                                batch = self._flush_clip()
                                if batch:
                                    yield batch
                    continue

                img = _extract_image(sample, self.img_size)
                act = _extract_action(sample, self.n_dof)
                cmd = _extract_language(sample)
                if cmd:
                    self._command = cmd
                self._buffer_frames.append(img)
                self._buffer_actions.append(act)
                if len(self._buffer_frames) >= self.clip_len:
                    batch = self._flush_clip()
                    if batch:
                        yield batch

            batch = self._flush_clip()
            if batch:
                yield batch


    class ChampionMegaDataset(Dataset):
        """
        Mix HF streams + large synthetic corpus for champion training.
        Index-based wrapper over pre-buffered samples.
        """

        def __init__(
            self,
            clip_len: int = 8,
            img_size: int = 224,
            n_episodes: int = 50_000,
            hf_sources: Optional[List[tuple]] = None,
            max_per_hf: int = 5_000,
            synthetic_ratio: float = 0.4,
            domain_rand: bool = True,
        ):
            from data.openx_loader import SyntheticDataset

            self.clip_len = clip_len
            self.img_size = img_size
            self.samples: List[Dict] = []

            n_synth = int(n_episodes * synthetic_ratio)
            n_hf = n_episodes - n_synth

            print(f"[ChampionMega] Building {n_synth} synthetic + up to {n_hf} HF samples …")
            synth = SyntheticDataset(
                n_episodes=n_synth,
                clip_len=clip_len,
                img_size=img_size,
                domain_rand=domain_rand,
            )
            for i in range(len(synth)):
                self.samples.append(synth[i])

            sources = hf_sources or CHAMPION_HF_SOURCES
            per_source = max(1, n_hf // max(1, len(sources)))

            for repo_id, weight in sources:
                cap = int(per_source * weight)
                stream = HFStreamEpisodeDataset(
                    repo_id, clip_len=clip_len, img_size=img_size,
                    max_samples=min(max_per_hf, cap),
                )
                got = 0
                for item in stream:
                    self.samples.append(item)
                    got += 1
                    if got >= cap:
                        break
                print(f"  {repo_id}: {got} clips")

            if not self.samples:
                self.samples.append(synth[0])

            print(f"[ChampionMega] Total samples: {len(self.samples)}")

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> Dict:
            return self.samples[idx % len(self.samples)]


    def build_champion_dataloader(
        batch_size: int = 8,
        num_workers: int = 0,
        clip_len: int = 8,
        img_size: int = 224,
        n_episodes: int = 20_000,
        max_per_hf: int = 3_000,
        synthetic_ratio: float = 0.35,
        shuffle: bool = True,
        **kwargs,
    ) -> DataLoader:
        from data.openx_loader import _collate_variable_dof

        ds = ChampionMegaDataset(
            clip_len=clip_len,
            img_size=img_size,
            n_episodes=n_episodes,
            max_per_hf=max_per_hf,
            synthetic_ratio=synthetic_ratio,
        )
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
            collate_fn=_collate_variable_dof,
        )
