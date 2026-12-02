"""
models/world_action.py
──────────────────────
World-Action Model (WAM) components.

A WAM jointly models p(o', a | o, l) — future observations and actions together.
References:
  • MotuBrain — joint visual dynamics + action (no two-stage VGM+IDM)
  • GigaWorld-Policy — action-centered prediction for speed
  • OA-WAM — object-addressable world slots
  • Action-regularized WAM — inverse-dynamics auxiliary loss

Also includes:
  • FlowActionHead — π₀-style flow matching for continuous actions at 50 Hz
  • ThinkingReasoningHead — Gemini Robotics "think before act" plan tokens
  • MotionTransferModule — cross-embodiment skill transfer
"""

from __future__ import annotations

import math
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
    warnings.warn("torch not available – WorldAction modules unavailable.")


if _TORCH:

  class FlowActionHead(nn.Module):
      """
      Flow-matching action head (π₀ inspired).

      Predicts a velocity field v(a_t, t | context) and integrates over
      `flow_steps` Euler steps to produce continuous actions in [-1, 1].
      Supports action chunking: outputs (B, horizon, max_dof).
      """

      def __init__(
          self,
          context_dim: int = 512,
          max_dof:     int = 32,
          horizon:     int = 8,
          flow_steps:  int = 4,
          hidden:      int = 256,
      ):
          super().__init__()
          self.max_dof    = max_dof
          self.horizon    = horizon
          self.flow_steps = flow_steps

          flat_a = max_dof * horizon
          self._flat_a = flat_a
          in_dim = context_dim + flat_a + 16   # context + action state + time feat
          self.net = nn.Sequential(
              nn.Linear(in_dim, hidden), nn.SiLU(),
              nn.Linear(hidden, hidden), nn.SiLU(),
              nn.Linear(hidden, flat_a),
          )
          self.time_emb = nn.Embedding(flow_steps + 1, 16)

      def forward(
          self,
          context: torch.Tensor,              # (B, D)
          noise:   Optional[torch.Tensor] = None,
      ) -> torch.Tensor:
          """
          Sample actions via flow integration.
          Returns (B, horizon, max_dof) in [-1, 1].
          """
          B = context.size(0)
          device = context.device
          a = noise if noise is not None else torch.randn(
              B, self.horizon, self.max_dof, device=device
          )
          for t in range(self.flow_steps):
              t_idx = torch.full((B,), t, dtype=torch.long, device=device)
              t_emb = self.time_emb(t_idx)
              a_flat = a.reshape(B, -1)
              inp = torch.cat([context, a_flat, t_emb], dim=-1)
              v = self.net(inp).view(B, self.horizon, self.max_dof)
              a = a + v / self.flow_steps
          return torch.tanh(a)

      @torch.no_grad()
      def sample(self, context: torch.Tensor) -> torch.Tensor:
          return self.forward(context)


  class ThinkingReasoningHead(nn.Module):
      """
      Gemini Robotics "Thinking VLA" — brief plan before action.

      Produces K reasoning tokens that condition the action head.
      """

      def __init__(self, dim: int = 512, plan_tokens: int = 4, vocab: int = 512):
          super().__init__()
          self.plan_tokens = plan_tokens
          self.queries = nn.Parameter(torch.randn(1, plan_tokens, dim) * 0.02)
          self.cross = nn.TransformerDecoderLayer(
              d_model=dim, nhead=8, dim_feedforward=dim * 2,
              batch_first=True, norm_first=True,
          )
          self.out_proj = nn.Linear(dim, dim)

      def forward(self, context: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
          """
          context: (B, D) fused state
          memory:  (B, N, D) visual / slot tokens
          Returns: (B, plan_tokens, D) reasoning tokens
          """
          B = context.size(0)
          q = self.queries.expand(B, -1, -1)
          mem = memory if memory.dim() == 3 else context.unsqueeze(1)
          ctx = self.cross(q, mem)
          return self.out_proj(ctx)


  class MotionTransferModule(nn.Module):
      """
      Gemini Robotics motion transfer — map actions between embodiments.

      Learns a residual in a shared "skill space" then projects to target DOF.
      """

      def __init__(self, skill_dim: int = 128, max_dof: int = 32):
          super().__init__()
          self.encoder = nn.Sequential(
              nn.Linear(max_dof, skill_dim), nn.ReLU(),
              nn.Linear(skill_dim, skill_dim),
          )
          self.decoder = nn.Sequential(
              nn.Linear(skill_dim, skill_dim), nn.ReLU(),
              nn.Linear(skill_dim, max_dof),
          )
          self.skill_dim = skill_dim

      def encode(self, action: torch.Tensor) -> torch.Tensor:
          return self.encoder(action)

      def decode(self, skill: torch.Tensor, target_dof: int) -> torch.Tensor:
          return self.decoder(skill)[:, :target_dof]

      def transfer(
          self,
          source_action: torch.Tensor,
          source_dof:    int,
          target_dof:    int,
      ) -> torch.Tensor:
          skill = self.encode(
              F.pad(source_action, (0, self.encoder[0].in_features - source_dof))
          )
          return self.decode(skill, target_dof)


  class WorldActionHead(nn.Module):
      """
      Joint world-state + action prediction: p(o', a | o, l).

      Predicts:
        • next_latent — predicted future visual latent (B, D)
        • action      — immediate action (B, max_dof)
        • action_chunk — short horizon (B, H, max_dof) when using flow
      """

      def __init__(
          self,
          dim:       int = 512,
          max_dof:   int = 32,
          horizon:   int = 8,
          use_flow:  bool = True,
      ):
          super().__init__()
          self.max_dof = max_dof
          self.horizon = horizon

          self.world_pred = nn.Sequential(
              nn.Linear(dim, dim), nn.GELU(),
              nn.Linear(dim, dim),
          )
          self.action_pred = nn.Linear(dim, max_dof)

          self.use_flow = use_flow
          if use_flow:
              self.flow = FlowActionHead(context_dim=dim, max_dof=max_dof, horizon=horizon)
          else:
              self.flow = None

          self.idm = nn.Sequential(
              nn.Linear(dim + max_dof, dim), nn.ReLU(),
              nn.Linear(dim, dim),
          )

      def forward(
          self,
          context: torch.Tensor,
      ) -> Dict[str, torch.Tensor]:
          next_latent = self.world_pred(context)
          action      = torch.tanh(self.action_pred(context))

          out = {"next_latent": next_latent, "action": action}

          if self.flow is not None:
              chunk = self.flow.sample(context)
              out["action_chunk"] = chunk

          idm_in = torch.cat([context, action], dim=-1)
          out["idm_latent"] = self.idm(idm_in)

          return out

      def compute_loss(
          self,
          outputs:       Dict[str, torch.Tensor],
          action_target: torch.Tensor,
          latent_target: Optional[torch.Tensor] = None,
      ) -> Dict[str, torch.Tensor]:
          act_loss = F.mse_loss(outputs["action"], action_target)
          losses = {"action": act_loss}

          if latent_target is not None and "next_latent" in outputs:
              losses["world"] = F.mse_loss(outputs["next_latent"], latent_target)
          else:
              losses["world"] = torch.tensor(0.0, device=act_loss.device)

          if "action_chunk" in outputs and action_target.dim() == 2:
              tgt = action_target.unsqueeze(1).expand(-1, outputs["action_chunk"].size(1), -1)
              losses["chunk"] = F.mse_loss(outputs["action_chunk"][..., :action_target.size(-1)], tgt)
          else:
              losses["chunk"] = torch.tensor(0.0, device=act_loss.device)

          losses["total"] = losses["action"] + 0.3 * losses["world"] + 0.2 * losses["chunk"]
          return losses
