"""
models/multimodal_encoder.py
────────────────────────────
Parallel multimodal encoders for zero-latency edge fusion.

Inspired by:
  • Gemini Robotics — multi-modal inputs (vision, audio, depth)
  • π₀ (Physical Intelligence) — multi-camera + proprioception fusion
  • OA-WAM — object-addressable slots for robust manipulation

All encoders run on lightweight CNNs / MLPs suitable for on-robot CPUs/GPUs.
Outputs are fused into a single token sequence for the policy backbone.
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH = True
except ImportError:
    _TORCH = False
    warnings.warn("torch not available – MultimodalEncoder unavailable.")


if _TORCH:

  class LidarEncoder(nn.Module):
      """Encode a 2D range scan or projected lidar BEV (B, 1, H, W)."""

      def __init__(self, out_dim: int = 128):
          super().__init__()
          self.net = nn.Sequential(
              nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
              nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
              nn.AdaptiveAvgPool2d((4, 4)),
              nn.Flatten(),
              nn.Linear(32 * 16, out_dim),
              nn.LayerNorm(out_dim),
          )
          self.out_dim = out_dim

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          return self.net(x)


  class TactileEncoder(nn.Module):
      """Encode tactile / force-torque vectors (B, C) or patch grid (B, C, H, W)."""

      def __init__(self, in_ch: int = 16, out_dim: int = 64):
          super().__init__()
          self.mlp = nn.Sequential(
              nn.Linear(in_ch, 128), nn.ReLU(),
              nn.Linear(128, out_dim), nn.LayerNorm(out_dim),
          )
          self.cnn = nn.Sequential(
              nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(),
              nn.AdaptiveAvgPool2d((2, 2)),
              nn.Flatten(),
              nn.Linear(32 * 4, out_dim), nn.LayerNorm(out_dim),
          )
          self.out_dim = out_dim

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          if x.dim() == 2:
              return self.mlp(x)
          return self.cnn(x)


  class ThermalEncoder(nn.Module):
      """Encode thermal / IR images (B, 1, H, W)."""

      def __init__(self, out_dim: int = 64):
          super().__init__()
          self.net = nn.Sequential(
              nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
              nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
              nn.AdaptiveAvgPool2d((4, 4)),
              nn.Flatten(),
              nn.Linear(32 * 16, out_dim),
              nn.LayerNorm(out_dim),
          )
          self.out_dim = out_dim

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          return self.net(x)


  class ProprioEncoder(nn.Module):
      """Joint positions, velocities, efforts (B, state_dim)."""

      def __init__(self, state_dim: int = 32, out_dim: int = 128):
          super().__init__()
          self.net = nn.Sequential(
              nn.Linear(state_dim, 256), nn.ReLU(),
              nn.Linear(256, out_dim), nn.LayerNorm(out_dim),
          )
          self.out_dim = out_dim

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          return self.net(x)


  class ObjectSlotAttention(nn.Module):
      """
      Object-addressable slots (OA-WAM style).
      Decomposes fused features into K object slots for robust manipulation.
      """

      def __init__(self, dim: int = 256, num_slots: int = 8, iters: int = 3):
          super().__init__()
          self.num_slots = num_slots
          self.iters     = iters
          self.slots_mu  = nn.Parameter(torch.randn(1, num_slots, dim))
          self.slots_log = nn.Parameter(torch.zeros(1, num_slots, dim))
          self.norm_in   = nn.LayerNorm(dim)
          self.norm_slots = nn.LayerNorm(dim)
          self.norm_mlp  = nn.LayerNorm(dim)
          self.to_q = nn.Linear(dim, dim, bias=False)
          self.to_k = nn.Linear(dim, dim, bias=False)
          self.to_v = nn.Linear(dim, dim, bias=False)
          self.gru  = nn.GRUCell(dim, dim)
          self.mlp  = nn.Sequential(
              nn.Linear(dim, dim * 2), nn.ReLU(), nn.Linear(dim * 2, dim),
          )

      def forward(self, inputs: torch.Tensor) -> torch.Tensor:
          """
          inputs: (B, N, D) — per-frame or per-patch tokens
          Returns: (B, num_slots, D)
          """
          B, N, D = inputs.shape
          mu  = self.slots_mu.expand(B, -1, -1)
          sigma = self.slots_log.exp().expand(B, -1, -1)
          slots = mu + sigma * torch.randn_like(mu)

          inputs = self.norm_in(inputs)
          k = self.to_k(inputs)
          v = self.to_v(inputs)

          for _ in range(self.iters):
              slots_prev = slots
              slots_n = self.norm_slots(slots)
              q = self.to_q(slots_n)
              attn = torch.softmax(
                  torch.einsum("bnd,bmd->bnm", k, q) / (D ** 0.5), dim=1
              )
              updates = torch.einsum("bnm,bnd->bmd", attn, v)
              slots = self.gru(
                  updates.reshape(-1, D),
                  slots_prev.reshape(-1, D),
              ).reshape(B, self.num_slots, D)
              slots = slots + self.mlp(self.norm_mlp(slots))

          return slots


  class MultimodalFusion(nn.Module):
      """
      Fuse camera, lidar, tactile, thermal, proprio into one context tensor.

      Uses learned gating (π₀-style) so missing sensors are ignored gracefully.
      """

      SENSOR_KEYS = ("camera", "lidar", "tactile", "thermal", "proprio")

      def __init__(
          self,
          hidden_dim: int = 256,
          num_slots:  int  = 8,
          lidar_dim:  int  = 128,
          tactile_dim: int = 64,
          thermal_dim: int = 64,
          proprio_dim: int = 128,
      ):
          super().__init__()
          D = hidden_dim
          self.lidar   = LidarEncoder(lidar_dim)
          self.tactile = TactileEncoder(out_dim=tactile_dim)
          self.thermal = ThermalEncoder(thermal_dim)
          self.proprio = ProprioEncoder(out_dim=proprio_dim)

          fuse_in = D + lidar_dim + tactile_dim + thermal_dim + proprio_dim
          self._n_extra = 4   # lidar, tactile, thermal, proprio (camera always in vis)
          self.gate = nn.Sequential(nn.Linear(fuse_in, self._n_extra), nn.Sigmoid())
          self.proj = nn.Sequential(
              nn.Linear(fuse_in, D), nn.LayerNorm(D), nn.GELU(),
          )
          self.slots = ObjectSlotAttention(dim=D, num_slots=num_slots)
          self.D = D

      def forward(
          self,
          camera_tokens: torch.Tensor,          # (B, T, D) or (B, D)
          sensor_dict:   Optional[Dict[str, torch.Tensor]] = None,
      ) -> Tuple[torch.Tensor, torch.Tensor]:
          """
          Returns
          ───────
          fused_vec   : (B, D)
          slot_tokens : (B, num_slots, D)
          """
          B = camera_tokens.size(0)
          if camera_tokens.dim() == 3:
              vis = camera_tokens.mean(dim=1)
          else:
              vis = camera_tokens

          parts = [vis]
          masks = []
          sd = sensor_dict or {}

          lidar = sd.get("lidar")
          if lidar is not None:
              parts.append(self.lidar(lidar))
              masks.append(1.0)
          else:
              parts.append(torch.zeros(B, self.lidar.out_dim, device=vis.device))
              masks.append(0.0)

          tactile = sd.get("tactile")
          if tactile is not None:
              parts.append(self.tactile(tactile))
              masks.append(1.0)
          else:
              parts.append(torch.zeros(B, self.tactile.out_dim, device=vis.device))
              masks.append(0.0)

          thermal = sd.get("thermal")
          if thermal is not None:
              parts.append(self.thermal(thermal))
              masks.append(1.0)
          else:
              parts.append(torch.zeros(B, self.thermal.out_dim, device=vis.device))
              masks.append(0.0)

          proprio = sd.get("proprio")
          if proprio is not None:
              p = proprio
              if p.dim() == 2 and p.size(-1) < self.proprio.net[0].in_features:
                  pad = self.proprio.net[0].in_features - p.size(-1)
                  p = torch.nn.functional.pad(p, (0, pad))
              parts.append(self.proprio(p))
              masks.append(1.0)
          else:
              parts.append(torch.zeros(B, self.proprio.out_dim, device=vis.device))
              masks.append(0.0)

          cat = torch.cat(parts, dim=-1)
          mask_t = torch.tensor(masks, device=vis.device, dtype=cat.dtype).view(1, -1)
          gates = self.gate(cat) * mask_t
          fused = self.proj(cat) * (0.5 + 0.5 * gates.mean(dim=-1, keepdim=True))

          slot_in = fused.unsqueeze(1)
          slots = self.slots(slot_in)
          return fused, slots
