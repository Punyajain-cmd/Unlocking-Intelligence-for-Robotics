"""
training/rl_finetune.py
───────────────────────
Offline RL fine-tuning for EmbodiedWAMVLA.

Uses Advantage-Weighted Behavior Cloning (AWBC) on demonstration quality
proxies — no online environment required during laptop training.

References: AWBC, IQL, RT-2 offline RL components.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    _TORCH = True
except ImportError:
    _TORCH = False


if _TORCH:

    def compute_demo_advantages(
        actions: torch.Tensor,
        predicted: torch.Tensor,
        success_hint: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Proxy advantage from action prediction error + optional success flag.
        Lower error → higher weight (better demonstration).
        """
        err = (actions - predicted).pow(2).mean(dim=-1)
        adv = torch.exp(-err / temperature)
        if success_hint is not None:
            adv = adv * (0.5 + 0.5 * success_hint.float())
        return adv.clamp(0.1, 2.0)

    def rl_finetune_step(
        model,
        batch: Dict,
        loss_fn,
        optimizer,
        scaler,
        cfg,
        device: str,
    ) -> Dict[str, float]:
        """One AWBC-weighted gradient step."""
        from training.training_recipe import tokenise_commands
        from torch.cuda.amp import autocast

        clip = batch["clip"].to(device)
        actions = batch["actions"].to(device)
        grippers = batch["grippers"].to(device)
        n_dof = max(batch["n_dofs"])
        B = clip.size(0)

        ids, mask = tokenise_commands(batch["commands"])
        ids, mask = ids.to(device), mask.to(device)

        jfeats = torch.zeros(B, n_dof, 9, device=device)
        flow = torch.zeros(B, clip.size(1), 2, clip.size(3), clip.size(4), device=device)

        act_last = actions[:, -1, :n_dof]
        gri_last = grippers[:, -1]

        model.train()
        use_amp = cfg.amp and torch.cuda.is_available()
        with autocast(enabled=use_amp):
            if hasattr(model, "forward") and "Embodied" in type(model).__name__:
                outputs = model(
                    clip[:, -cfg.clip_len:], ids, mask, jfeats, n_dof, flow, None,
                )
                pred_act = outputs.get("action", act_last)[:, :n_dof].detach()
                adv = compute_demo_advantages(act_last.detach(), pred_act)
                losses = loss_fn(
                    model, outputs, act_last, gri_last, n_dof,
                    reward_weight=adv.detach(),
                )
            else:
                a_logits, g_logits = model(
                    clip[:, -cfg.clip_len:], ids, mask, jfeats, n_dof, flow,
                )
                from training.training_recipe import actions_to_bins, SmoothedActionLoss
                act_bins = actions_to_bins(act_last.unsqueeze(1), cfg.num_bins).squeeze(1)
                gri_bins = actions_to_bins(gri_last.unsqueeze(1).unsqueeze(2), cfg.num_bins).squeeze(1).squeeze(1)
                sl = SmoothedActionLoss(cfg.num_bins, cfg.label_smooth)
                act_loss = sl(a_logits, act_bins)
                gri_loss = F.cross_entropy(g_logits, gri_bins.long())
                losses = {"loss/total": act_loss + 0.5 * gri_loss}

            total = losses["loss/total"]

        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        return {k: float(v.item()) if hasattr(v, "item") else float(v) for k, v in losses.items()}
