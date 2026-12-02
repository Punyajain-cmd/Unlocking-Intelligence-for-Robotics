"""
models/openpi_loader.py
───────────────────────
Load Physical Intelligence π₀ / openpi checkpoints into EdgeRuntime.

Supports (in order):
  1. Native openpi package  — policy_config.create_trained_policy(checkpoint_dir)
  2. Hugging Face Hub       — hf download Physical-Intelligence checkpoints
  3. Local PyTorch / safetensors — map into EmbodiedWAMVLA where keys align
  4. Embodied champion .pt  — fallback

Install openpi (optional, GPU 8GB+):
  git clone https://github.com/Physical-Intelligence/openpi
  cd openpi && pip install -e .

Usage in EdgeRuntime:
  runtime = EdgeRuntime.for_robot("ur5", model_type="openpi",
                                  openpi_checkpoint="./checkpoints/pi0_base")
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    _TORCH = True
except ImportError:
    _TORCH = False


class OpenPIPolicyWrapper:
    """
    Unified policy interface: predict(action, gripper) from images + text.
    """

    def __init__(self, backend: str, predict_fn: Callable, n_dof: int = 7):
        self.backend = backend
        self._predict_fn = predict_fn
        self.n_dof = n_dof
        self._chunk_cache = None
        self._chunk_idx = 0

    def reset_chunk_cache(self):
        self._chunk_cache = None
        self._chunk_idx = 0

    def predict(
        self,
        clip,
        input_ids,
        attention_mask,
        joint_feats,
        n_dof: int,
        flow=None,
        sensors=None,
        use_chunk_cache: bool = True,
    ) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
        del input_ids, attention_mask, joint_feats, flow
        frames = clip[0].permute(0, 2, 3, 1).cpu().numpy()
        frames_u8 = (frames * 255).clip(0, 255).astype(np.uint8)
        command = _decode_command_ids(input_ids)
        if _TORCH:
            import torch
            with torch.no_grad():
                return self._predict_impl(
                    frames_u8, command, sensors, n_dof, use_chunk_cache,
                )
        return self._predict_impl(frames_u8, command, sensors, n_dof, use_chunk_cache)

    def _predict_impl(self, frames_u8, command, sensors, n_dof, use_chunk_cache):
        if use_chunk_cache and self._chunk_cache is not None:
            if self._chunk_idx < len(self._chunk_cache):
                a = self._chunk_cache[self._chunk_idx, :n_dof]
                self._chunk_idx += 1
                g = 0.5
                return a, g, self._chunk_cache

        action, gripper, chunk = self._predict_fn(frames_u8, command, sensors, n_dof)
        if chunk is not None:
            self._chunk_cache = chunk
            self._chunk_idx = 1
        return np.asarray(action[:n_dof], dtype=np.float32), float(gripper), chunk

    def eval(self):
        pass

    def to(self, device):
        return self

    def parameters(self):
        if False:
            yield
        return iter([])


def _decode_command_ids(input_ids) -> str:
    if input_ids is None:
        return ""
    ids = input_ids[0].cpu().tolist() if _TORCH and hasattr(input_ids, "cpu") else list(input_ids[0])
    chars = [chr(i - 1) for i in ids if i > 0]
    return "".join(c for c in chars if 32 <= ord(c) < 127) or "execute task"


def _try_openpi_native(checkpoint_dir: str, n_dof: int) -> Optional[OpenPIPolicyWrapper]:
    try:
        from openpi.training import config as openpi_config
        from openpi.policies import policy_config
    except ImportError:
        return None

    ckpt = Path(checkpoint_dir)
    if not ckpt.exists():
        return None

    try:
        cfg = openpi_config.get_config("pi0_aloha_sim")
        policy = policy_config.create_trained_policy(cfg, str(ckpt))
    except Exception as e:
        warnings.warn(f"openpi native load failed: {e}")
        return None

    def predict_fn(frames, command, sensors, dof):
        obs = {
            "observation/image": frames[-1],
            "prompt": command,
        }
        if sensors and sensors.get("proprio") is not None:
            obs["observation/state"] = sensors["proprio"].cpu().numpy().flatten()[:dof]
        out = policy.infer(obs)
        action = np.asarray(out.get("actions", out.get("action", np.zeros(dof))), dtype=np.float32)
        action = np.clip(action.flatten()[:dof], -1, 1)
        grip = float(np.clip(action[-1] if len(action) > dof else 0.5, 0, 1))
        return action[:dof], grip, None

    return OpenPIPolicyWrapper("openpi_native", predict_fn, n_dof)


def _load_safetensors_into_embodied(path: Path, device: str):
    from models.embodied_wam_vla import EmbodiedWAMVLA, load_embodied_checkpoint

    model = EmbodiedWAMVLA(
        hidden_dim=512, num_bins=256, max_dof=32,
        num_heads=8, num_layers=6, use_bert=False,
    ).to(device).eval()

    try:
        from safetensors.torch import load_file
        state = load_file(str(path))
    except ImportError:
        state = torch.load(path, map_location=device)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]

    dst = model.state_dict()
    mapped = 0
    for k, v in state.items():
        k2 = k.replace("module.", "")
        if k2 in dst and dst[k2].shape == v.shape:
            dst[k2] = v
            mapped += 1
        else:
            for dk in dst:
                if dk.endswith(k2.split(".")[-1]) and dst[dk].shape == v.shape:
                    dst[dk] = v
                    mapped += 1
                    break
    model.load_state_dict(dst, strict=False)
    warnings.warn(f"openpi safetensors: mapped {mapped} tensors into EmbodiedWAMVLA")
    return model


def load_openpi_policy(
    checkpoint: Optional[str] = None,
    hf_repo: Optional[str] = None,
    device: str = "cpu",
    n_dof: int = 7,
    fallback_embodied_pt: Optional[str] = None,
) -> Any:
    """
    Load best available openpi / embodied policy.

    Parameters
    ──────────
    checkpoint : local directory (openpi native) or .pt / .safetensors file
    hf_repo    : e.g. "lerobot/pi0" or Physical Intelligence hub path
    """
    if checkpoint:
        ckpt_path = Path(checkpoint)
        if ckpt_path.is_dir():
            native = _try_openpi_native(str(ckpt_path), n_dof)
            if native is not None:
                print(f"Loaded openpi native policy from {ckpt_path}")
                return native
        for ext in (".safetensors", ".pt", ".pth", ".bin"):
            f = ckpt_path if ckpt_path.suffix == ext else ckpt_path.with_suffix(ext)
            if f.exists():
                print(f"Loading weights from {f} into EmbodiedWAMVLA …")
                return _load_safetensors_into_embodied(f, device)

    if hf_repo:
        try:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo_id=hf_repo, filename="model.safetensors")
            return _load_safetensors_into_embodied(Path(path), device)
        except Exception as e:
            warnings.warn(f"HF openpi download failed: {e}")

    if fallback_embodied_pt and Path(fallback_embodied_pt).exists():
        from models.embodied_wam_vla import EmbodiedWAMVLA, load_embodied_checkpoint
        model = EmbodiedWAMVLA(
            hidden_dim=256, num_bins=128, max_dof=32,
            num_heads=4, num_layers=2, use_bert=False,
        ).to(device).eval()
        load_embodied_checkpoint(model, fallback_embodied_pt)
        print(f"openpi fallback: EmbodiedWAMVLA from {fallback_embodied_pt}")
        return model

    warnings.warn("No openpi checkpoint found — building untrained EmbodiedWAMVLA")
    from models.embodied_wam_vla import EmbodiedWAMVLA
    return EmbodiedWAMVLA(hidden_dim=256, num_bins=128, max_dof=32, num_heads=4, num_layers=2).to(device).eval()
