"""
training/embodied_losses.py
───────────────────────────
Loss functions for EmbodiedWAMVLA champion training.

Combines:
  • Discrete action CE (OpenVLA / RT-2 lineage)
  • Flow-matching MSE (π₀)
  • World latent prediction (WAM)
  • Inverse dynamics auxiliary (action-regularized WAM)
  • RL preference weighting (offline AWBC)
"""

from __future__ import annotations

from typing import Dict, Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH = True
except ImportError:
    _TORCH = False


if _TORCH:

    class EmbodiedChampionLoss(nn.Module):
        def __init__(
            self,
            num_bins: int = 128,
            label_smooth: float = 0.05,
            w_discrete: float = 1.0,
            w_flow: float = 0.5,
            w_world: float = 0.3,
            w_gripper: float = 0.5,
        ):
            super().__init__()
            self.num_bins = num_bins
            self.w_discrete = w_discrete
            self.w_flow = w_flow
            self.w_world = w_world
            self.w_gripper = w_gripper
            self.ce = nn.CrossEntropyLoss(label_smoothing=label_smooth)

        def actions_to_bins(self, actions: torch.Tensor) -> torch.Tensor:
            clipped = actions.clamp(-1.0, 1.0)
            return ((clipped + 1.0) / 2.0 * (self.num_bins - 1)).long().clamp(
                0, self.num_bins - 1
            )

        def forward(
            self,
            model,
            outputs: Dict[str, torch.Tensor],
            act_target: torch.Tensor,
            gri_target: torch.Tensor,
            n_dof: int,
            reward_weight: Optional[torch.Tensor] = None,
            prev_latent: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            act_bins = self.actions_to_bins(act_target[:, :n_dof])
            gri_bins = self.actions_to_bins(gri_target.unsqueeze(-1)).squeeze(-1)

            act_loss = self.ce(
                outputs["action_logits"].reshape(-1, self.num_bins),
                act_bins.reshape(-1),
            )
            gri_loss = self.ce(outputs["gripper_logits"], gri_bins.long())

            losses = {
                "loss/discrete": act_loss,
                "loss/gripper": gri_loss,
            }

            if "action" in outputs:
                flow_loss = F.mse_loss(
                    outputs["action"][:, :n_dof], act_target[:, :n_dof]
                )
                losses["loss/flow"] = flow_loss
            else:
                losses["loss/flow"] = torch.tensor(0.0, device=act_target.device)

            if "next_latent" in outputs and prev_latent is not None:
                losses["loss/world"] = F.mse_loss(outputs["next_latent"], prev_latent.detach())
            elif "next_latent" in outputs:
                losses["loss/world"] = outputs["next_latent"].pow(2).mean() * 0.01
            else:
                losses["loss/world"] = torch.tensor(0.0, device=act_target.device)

            if "action_chunk" in outputs:
                chunk = outputs["action_chunk"][..., :n_dof]
                tgt = act_target[:, :n_dof].unsqueeze(1).expand_as(chunk)
                losses["loss/chunk"] = F.mse_loss(chunk, tgt)
            else:
                losses["loss/chunk"] = torch.tensor(0.0, device=act_target.device)

            total = (
                self.w_discrete * losses["loss/discrete"]
                + self.w_gripper * losses["loss/gripper"]
                + self.w_flow * losses["loss/flow"]
                + self.w_world * losses["loss/world"]
                + 0.2 * losses["loss/chunk"]
            )

            if reward_weight is not None:
                w = reward_weight.mean().clamp(0.1, 2.0).detach()
                total = total * w

            losses["loss/total"] = total
            return losses
