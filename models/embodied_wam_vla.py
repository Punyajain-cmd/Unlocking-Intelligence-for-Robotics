"""
models/embodied_wam_vla.py
──────────────────────────
Embodied World-Action VLA — unified on-robot foundation model.

Integrates best practices from open-source and research systems:

  Gemini Robotics (DeepMind)
    • Multi-embodiment conditioning + motion transfer
    • Thinking VLA — reason before act
    • Strong generalisation via large-scale pretraining hooks

  π₀ / openpi (Physical Intelligence)
    • Flow-matching continuous actions at 50 Hz
    • Action chunking for smooth real-time control
    • Robot-agnostic normalised action space

  World-Action Models (WAM survey)
    • Joint p(o', a | o, l) — predict world + act together
    • Object-addressable slots (OA-WAM)
    • Action-regularised inverse dynamics

  RT-2-X / OpenVLA lineage
    • Discrete action bins as fallback (compatible with existing checkpoints)
    • Cross-attention fusion of language + vision

Designed for:
  • Full local inference on the robot (CPU/GPU/NPU)
  • Zero-sub latency via action chunking + speculative execution
  • Any sensor mix: camera, lidar, tactile, thermal, proprio
  • Any robot via RobotMorphologyEmbedding + MotionTransfer
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH = True
except ImportError:
    _TORCH = False
    warnings.warn("torch not available – EmbodiedWAMVLA unavailable.")

if _TORCH:
    from models.universal_vla import (
        UniversalVLAModel,
        RobotMorphologyEmbedding,
        UniversalLanguageEncoder,
        UniversalActionTokeniser,
        AdaptiveLayerNorm,
        save_universal_checkpoint,
        load_universal_checkpoint,
    )
    from models.multimodal_encoder import MultimodalFusion
    from models.world_action import (
        WorldActionHead,
        ThinkingReasoningHead,
        MotionTransferModule,
        FlowActionHead,
    )
    from models.temporal_backbone import TemporalBackbone


if _TORCH:

    class EmbodiedWAMVLA(nn.Module):
        """
        Production embodied policy for universal robot deployment.

        Modes
        ─────
        use_flow=True   — continuous flow-matching actions (π₀ style, default)
        use_flow=False  — discrete bin classification (legacy checkpoint compat)
        use_wam=True    — joint world-action prediction head
        use_thinking=True — plan tokens before action (Gemini style)
        """

        def __init__(
            self,
            hidden_dim:    int   = 512,
            num_bins:      int   = 256,
            max_dof:       int   = 32,
            num_heads:     int   = 8,
            num_layers:    int   = 4,
            dropout:       float = 0.1,
            use_flow:      bool  = True,
            use_wam:       bool  = True,
            use_thinking:  bool  = True,
            use_temporal:  bool  = True,
            use_bert:      bool  = False,
            action_horizon: int  = 8,
            num_object_slots: int = 8,
            lang_dim:      int   = 512,
            robot_dim:     int   = 256,
        ):
            super().__init__()
            D = hidden_dim
            self.D = D
            self.max_dof = max_dof
            self.num_bins = num_bins
            self.use_flow = use_flow
            self.use_wam = use_wam
            self.action_horizon = action_horizon

            if use_temporal:
                self.visual_backbone = TemporalBackbone(
                    hidden_dim=D, use_flow=True,
                    num_heads=num_heads, num_layers=min(num_layers, 4),
                )
            else:
                from models.temporal_backbone import StaticVisualBackbone
                self.visual_backbone = StaticVisualBackbone(out_dim=D)

            self.lang_encoder = UniversalLanguageEncoder(out_dim=lang_dim, use_bert=use_bert)
            self.robot_embed  = RobotMorphologyEmbedding(out_dim=robot_dim)
            self.multimodal   = MultimodalFusion(hidden_dim=D, num_slots=num_object_slots)

            fused_in = D + lang_dim + robot_dim
            self.fusion_proj = nn.Sequential(
                nn.Linear(fused_in, D),
                AdaptiveLayerNorm(D),
                nn.GELU(),
            )

            cross_layer = nn.TransformerDecoderLayer(
                d_model=D, nhead=num_heads,
                dim_feedforward=D * 4, dropout=dropout,
                batch_first=True, norm_first=True,
            )
            self.cross_transformer = nn.TransformerDecoder(cross_layer, num_layers=num_layers)

            self.thinking = ThinkingReasoningHead(dim=D) if use_thinking else None
            self.motion_transfer = MotionTransferModule(skill_dim=128, max_dof=max_dof)
            self.wam_head = WorldActionHead(
                dim=D, max_dof=max_dof, horizon=action_horizon, use_flow=use_flow,
            ) if use_wam else None

            self.shared_head = nn.Sequential(
                nn.Linear(D, D), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(D, D // 2), nn.GELU(),
            )
            self.action_heads = nn.ModuleList([
                nn.Linear(D // 2, num_bins) for _ in range(max_dof)
            ])
            self.gripper_head = nn.Linear(D // 2, num_bins)

            self.tokeniser = UniversalActionTokeniser(num_bins, max_dof)
            self._action_chunk_cache: Optional[np.ndarray] = None
            self._chunk_idx = 0

        def _encode_context(
            self,
            clip:           torch.Tensor,
            input_ids:      torch.Tensor,
            attention_mask: torch.Tensor,
            joint_feats:    torch.Tensor,
            flow:           Optional[torch.Tensor],
            sensors:        Optional[Dict[str, torch.Tensor]],
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            per_frame, clip_embed = self.visual_backbone(clip, flow)
            lang_vec = self.lang_encoder(input_ids, attention_mask)
            robot_vec = self.robot_embed(joint_feats)

            fused_base = self.fusion_proj(
                torch.cat([clip_embed, lang_vec, robot_vec], dim=-1)
            )
            fused_mm, slots = self.multimodal(per_frame.mean(dim=1), sensors)
            fused = fused_base + fused_mm

            memory = torch.cat([per_frame, slots], dim=1)
            query = fused.unsqueeze(1)
            ctx = self.cross_transformer(query, memory).squeeze(1)

            if self.thinking is not None:
                plan = self.thinking(ctx, memory)
                ctx = ctx + plan.mean(dim=1)

            return ctx, memory

        def forward(
            self,
            clip:           torch.Tensor,
            input_ids:      torch.Tensor,
            attention_mask: torch.Tensor,
            joint_feats:    torch.Tensor,
            n_dof:          int,
            flow:           Optional[torch.Tensor] = None,
            sensors:        Optional[Dict[str, torch.Tensor]] = None,
            action_history: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            ctx, _ = self._encode_context(
                clip, input_ids, attention_mask, joint_feats, flow, sensors,
            )

            out: Dict[str, torch.Tensor] = {"context": ctx}

            if self.wam_head is not None:
                wam_out = self.wam_head(ctx)
                out.update(wam_out)

            h = self.shared_head(ctx)
            logits = torch.stack([self.action_heads[i](h) for i in range(n_dof)], dim=1)
            out["action_logits"] = logits
            out["gripper_logits"] = self.gripper_head(h)
            return out

        @torch.no_grad()
        def predict(
            self,
            clip:           torch.Tensor,
            input_ids:      torch.Tensor,
            attention_mask: torch.Tensor,
            joint_feats:    torch.Tensor,
            n_dof:          int,
            flow:           Optional[torch.Tensor] = None,
            sensors:        Optional[Dict[str, torch.Tensor]] = None,
            use_chunk_cache: bool = True,
        ) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
            """
            Real-time inference with optional action-chunk cache.

            Returns
            ───────
            action      : (n_dof,) normalised [-1, 1]
            gripper     : float [0, 1]
            action_chunk: (horizon, n_dof) or None
            """
            self.eval()

            if use_chunk_cache and self._action_chunk_cache is not None:
                if self._chunk_idx < len(self._action_chunk_cache):
                    a = self._action_chunk_cache[self._chunk_idx, :n_dof]
                    self._chunk_idx += 1
                    g = float(self._action_chunk_cache[min(self._chunk_idx, len(self._action_chunk_cache)-1), -1]) if self._action_chunk_cache.shape[1] > n_dof else 0.5
                    return a, g, self._action_chunk_cache

            out = self.forward(
                clip, input_ids, attention_mask, joint_feats, n_dof, flow, sensors,
            )

            if self.use_flow and "action_chunk" in out:
                chunk = out["action_chunk"][0, :, :n_dof].cpu().numpy()
                grip = 0.5
                if "gripper_logits" in out:
                    g_tok = int(out["gripper_logits"].argmax(dim=-1)[0])
                    grip = g_tok / (self.num_bins - 1)
                self._action_chunk_cache = chunk
                self._chunk_idx = 1
                return chunk[0], grip, chunk

            if "action" in out and self.use_flow:
                action = out["action"][0, :n_dof].cpu().numpy()
                grip = 0.5
                if "gripper_logits" in out:
                    g_tok = int(out["gripper_logits"].argmax(dim=-1)[0])
                    grip = g_tok / (self.num_bins - 1)
                return action, grip, None

            a_logits = out["action_logits"]
            g_logits = out["gripper_logits"]
            a_tokens = a_logits.argmax(dim=-1)[0].cpu().tolist()
            g_token  = int(g_logits.argmax(dim=-1)[0])
            action   = self.tokeniser.decode(a_tokens[:n_dof])
            gripper  = g_token / (self.num_bins - 1)
            return action, gripper, None

        def reset_chunk_cache(self):
            self._action_chunk_cache = None
            self._chunk_idx = 0

        def transfer_action(
            self,
            action:      np.ndarray,
            source_dof:  int,
            target_dof:  int,
        ) -> np.ndarray:
            """Cross-robot motion transfer (Gemini Robotics style)."""
            t = torch.tensor(action, dtype=torch.float32).unsqueeze(0)
            out = self.motion_transfer.transfer(t, source_dof, target_dof)
            return out[0].cpu().numpy()

        def compute_loss(
            self,
            outputs:        Dict[str, torch.Tensor],
            action_targets: torch.Tensor,
            gripper_target: torch.Tensor,
            n_dof:          int,
            latent_target:  Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            B, bins = outputs["action_logits"].shape[0], self.num_bins
            act_loss = F.cross_entropy(
                outputs["action_logits"].reshape(B * n_dof, bins),
                action_targets.reshape(B * n_dof),
            )
            g_loss = F.cross_entropy(outputs["gripper_logits"], gripper_target)
            losses = {"discrete_action": act_loss, "gripper": g_loss}

            if self.wam_head is not None and "action" in outputs:
                wam_losses = self.wam_head.compute_loss(
                    outputs, action_targets.float(), latent_target,
                )
                losses.update({f"wam_{k}": v for k, v in wam_losses.items()})

            losses["total"] = (
                losses["discrete_action"]
                + 0.5 * losses["gripper"]
                + losses.get("wam_total", torch.tensor(0.0, device=act_loss.device))
            )
            return losses

        @property
        def num_params(self) -> int:
            return sum(p.numel() for p in self.parameters())

        @classmethod
        def from_universal_checkpoint(
            cls,
            universal: UniversalVLAModel,
            **kwargs,
        ) -> "EmbodiedWAMVLA":
            """Bootstrap EmbodiedWAMVLA weights from an existing UniversalVLAModel."""
            model = cls(
                hidden_dim=universal.D,
                num_bins=universal.num_bins,
                max_dof=universal.max_dof,
                use_bert=getattr(universal.lang_encoder, "_use_bert", False),
                **kwargs,
            )
            src = universal.state_dict()
            dst = model.state_dict()
            for k, v in src.items():
                if k in dst and dst[k].shape == v.shape:
                    dst[k] = v
            model.load_state_dict(dst, strict=False)
            return model


    def save_embodied_checkpoint(model, path, epoch=0, metrics=None, cfg=None):
        save_universal_checkpoint(model, path, epoch, metrics or {}, cfg)


    def load_embodied_checkpoint(model, path):
        return load_universal_checkpoint(model, path)
