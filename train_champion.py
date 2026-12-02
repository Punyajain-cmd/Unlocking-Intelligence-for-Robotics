"""
train_champion.py
─────────────────
Train EmbodiedWAMVLA to state-of-the-art quality on the largest available data.

Pipeline
────────
  Phase 1 — Imitation learning on HF mega-mix + synthetic (Open X / LeRobot / Bridge)
  Phase 2 — Offline RL fine-tune (AWBC advantage weighting)
  Phase 3 — Export best checkpoint for on-robot EdgeRuntime

Uses your laptop GPU automatically when CUDA is available.

Quick start
───────────
  # Smoke test (2 min, CPU/GPU)
  python train_champion.py --smoke-test

  # Full champion run (GPU recommended)
  python train_champion.py --amp --pretrained --epochs 30 --batch 16 \\
      --dataset champion --n-episodes 50000 --rl-epochs 5

  # HF-only streaming (less RAM)
  python train_champion.py --dataset hf_stream --max-per-hf 2000 --epochs 10 --amp
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import torch
    _TORCH = True
except ImportError:
    print("Install torch: pip install torch")
    sys.exit(1)


def _maybe_trackio():
    try:
        import trackio
        return trackio
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser(description="Champion Embodied WAM VLA Training")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--rl-epochs", type=int, default=5, help="Offline RL fine-tune epochs")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--num-layers", type=int, default=6)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--num-bins", type=int, default=256)
    ap.add_argument("--clip-len", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--dataset", default="champion",
                    choices=["champion", "hf_stream", "synthetic", "mixed", "openx"])
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-episodes", type=int, default=30_000)
    ap.add_argument("--max-per-hf", type=int, default=3_000)
    ap.add_argument("--synthetic-ratio", type=float, default=0.35)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--ckpt-dir", default="checkpoints/champion")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--laptop", action="store_true", help="CPU-friendly mid run (bigger than smoke, smaller than full)")
    ap.add_argument("--generalize", action="store_true",
                    help="Anti-overfit: HF-heavy open mix, low synthetic, higher dropout/WD")
    ap.add_argument("--trackio", action="store_true", help="Log to Trackio dashboard")
    ap.add_argument("--project", default="embodied-wam-champion")
    args = ap.parse_args()

    if args.smoke_test:
        args.epochs = 2
        args.rl_epochs = 1
        args.batch = 4
        args.n_episodes = 40
        args.hidden_dim = 128
        args.num_layers = 2
        args.num_heads = 2
        args.num_bins = 64
        args.img_size = 64
        args.clip_len = 4
        args.max_per_hf = 20
        args.pretrained = False

    if getattr(args, 'laptop', False) and not args.smoke_test:
        # Longer than smoke, still practical on a Windows CPU laptop.
        args.epochs = 5
        args.rl_epochs = 2
        args.batch = 4
        args.n_episodes = 240
        args.hidden_dim = 128
        args.num_layers = 2
        args.num_heads = 2
        args.num_bins = 64
        args.img_size = 96
        args.clip_len = 4
        args.max_per_hf = 40
        args.pretrained = False
        args.dataset = 'synthetic'
        print('Laptop preset: synthetic-heavy, hidden=128, episodes=240, epochs=5+2RL')

    if getattr(args, "generalize", False) and not args.smoke_test:
        if args.dataset in ("synthetic", "mixed"):
            args.dataset = "hf_stream"
        args.synthetic_ratio = min(float(args.synthetic_ratio), 0.12)
        if args.synthetic_ratio < 0.05:
            args.synthetic_ratio = 0.10
        print(
            f"Generalize preset: dataset={args.dataset}, "
            f"synthetic_ratio={args.synthetic_ratio}, max_per_hf={args.max_per_hf}"
        )

    from training.training_recipe import TrainingConfig, Trainer, build_model

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        vram = getattr(props, "total_memory", 0) / 1e9
        print(f"VRAM: {vram:.1f} GB")
        if vram < 4 and args.batch > 8:
            print("Low VRAM — reducing batch to 4")
            args.batch = 4
    else:
        print("Training on CPU — use --smoke-test first; full runs are slow without GPU.")
        if args.batch > 4:
            args.batch = min(args.batch, 4)

    cfg = TrainingConfig(
        model_type="embodied_wam",
        hidden_dim=args.hidden_dim,
        num_bins=args.num_bins,
        max_dof=32,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        use_flow=True,
        use_wam=True,
        use_thinking=True,
        action_horizon=8,
        use_temporal=True,
        use_bert=False,
        pretrained=args.pretrained,
        backbone=args.backbone,
        dataset_type=args.dataset,
        data_dir=args.data_dir,
        n_episodes=args.n_episodes,
        clip_len=args.clip_len,
        img_size=args.img_size,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch,
        amp=args.amp and device == "cuda",
        ckpt_dir=args.ckpt_dir,
        num_workers=args.workers,
        device=device,
        save_every=max(1, args.epochs // 10),
        log_every=20 if not args.smoke_test else 5,
    )
    cfg.max_per_hf = args.max_per_hf
    cfg.synthetic_ratio = args.synthetic_ratio
    if getattr(args, "generalize", False):
        cfg.dropout = max(getattr(cfg, "dropout", 0.1), 0.15)
        cfg.weight_decay = max(getattr(cfg, "weight_decay", 1e-4), 2e-4)
        if hasattr(cfg, "label_smoothing"):
            cfg.label_smoothing = max(getattr(cfg, "label_smoothing", 0.0), 0.08)
        cfg.domain_rand = True
        try:
            import data.hf_mega_dataset as _hf
            if hasattr(_hf, "GENERALIZE_HF_SOURCES"):
                _hf.CHAMPION_HF_SOURCES = list(_hf.GENERALIZE_HF_SOURCES)
                print(f"Using {len(_hf.CHAMPION_HF_SOURCES)} HF sources for generalize mix")
        except Exception as e:
            print(f"Generalize source expand skipped: {e}")

    Path(cfg.ckpt_dir).mkdir(parents=True, exist_ok=True)

    model = build_model(cfg)
    if args.resume and Path(args.resume).exists():
        from models.embodied_wam_vla import load_embodied_checkpoint
        load_embodied_checkpoint(model, args.resume)
        print(f"Resumed from {args.resume}")

    trackio = _maybe_trackio() if args.trackio else None
    if trackio:
        trackio.init(project=args.project, config=cfg.to_dict())

    print("\n" + "=" * 60)
    print("  PHASE 1 — Imitation Learning (Champion Dataset)")
    print("=" * 60)
    trainer = ChampionTrainer(cfg)
    model = trainer.train(model=model)

    if args.rl_epochs > 0:
        print("\n" + "=" * 60)
        print("  PHASE 2 — Offline RL Fine-tune (AWBC)")
        print("=" * 60)
        cfg.epochs = args.rl_epochs
        cfg.lr = args.lr * 0.25
        trainer = ChampionTrainer(cfg, rl_mode=True)
        model = trainer.train(model=model)

    out_path = Path(cfg.ckpt_dir) / "embodied_champion_best.pt"
    from models.embodied_wam_vla import save_embodied_checkpoint
    save_embodied_checkpoint(model, str(out_path), epoch=cfg.epochs, metrics={"phase": "complete"})
    print(f"\nChampion model saved: {out_path}")
    print("Deploy with: python inference.py --edge --model-path", out_path)


class ChampionTrainer:
    """Trainer with champion dataloader + embodied losses."""

    def __init__(self, cfg, rl_mode: bool = False):
        from training.training_recipe import Trainer
        self._base = Trainer(cfg)
        self.cfg = cfg
        self.rl_mode = rl_mode

    def build_dataloader(self):
        c = self.cfg
        if c.dataset_type in ("champion", "hf_stream"):
            from data.hf_mega_dataset import build_champion_dataloader, ChampionMegaDataset
            if c.dataset_type == "hf_stream":
                from torch.utils.data import DataLoader
                from data.openx_loader import _collate_variable_dof
                from data.hf_mega_dataset import HFStreamEpisodeDataset, CHAMPION_HF_SOURCES
                from torch.utils.data import IterableDataset

                class _MultiStream(IterableDataset):
                    def __iter__(self):
                        for repo, w in CHAMPION_HF_SOURCES[:8]:
                            cap = int(getattr(c, "max_per_hf", 2000) * w)
                            s = HFStreamEpisodeDataset(
                                repo, clip_len=c.clip_len, img_size=c.img_size, max_samples=cap,
                            )
                            for x in s:
                                yield x

                return DataLoader(
                    _MultiStream(), batch_size=c.batch_size, num_workers=0,
                    collate_fn=_collate_variable_dof,
                )
            return build_champion_dataloader(
                batch_size=c.batch_size,
                num_workers=c.num_workers,
                clip_len=c.clip_len,
                img_size=c.img_size,
                n_episodes=c.n_episodes,
                max_per_hf=getattr(c, "max_per_hf", 3000),
                synthetic_ratio=getattr(c, "synthetic_ratio", 0.35),
            )
        return self._base.build_dataloader()

    def train(self, model=None):
        from training.training_recipe import (
            build_model, WarmupCosineScheduler, MetricsTracker,
        )
        from training.embodied_losses import EmbodiedChampionLoss
        from torch.cuda.amp import GradScaler, autocast
        from torch import optim
        import torch.nn as nn

        cfg = self.cfg
        device = cfg.device
        if model is None:
            model = build_model(cfg)
        model = model.to(device)

        loader = self.build_dataloader()
        is_embodied = "Embodied" in type(model).__name__

        optimizer = self._base.build_optimizer(model)
        try:
            n_steps = max(1, len(loader))
        except (TypeError, NotImplementedError):
            n_steps = max(1, int(cfg.n_episodes) // max(int(cfg.batch_size), 1))
        n_steps *= cfg.epochs
        scheduler = WarmupCosineScheduler(
            optimizer, warmup_steps=min(cfg.warmup_steps, n_steps // 10), total_steps=n_steps,
        )
        scaler = GradScaler() if cfg.amp else None
        loss_fn = EmbodiedChampionLoss(num_bins=cfg.num_bins, label_smooth=cfg.label_smooth)

        ema = {n: p.clone().detach() for n, p in model.named_parameters()}
        metrics = MetricsTracker()
        best = float("inf")

        for epoch in range(cfg.epochs):
            t0 = time.time()
            metrics.reset()
            for batch in loader:
                if self.rl_mode:
                    from training.rl_finetune import rl_finetune_step
                    step_m = rl_finetune_step(
                        model, batch, loss_fn, optimizer, scaler, cfg, device,
                    )
                else:
                    step_m = _embodied_train_step(
                        model, batch, loss_fn, optimizer, scheduler, scaler, cfg, ema, is_embodied,
                    )
                metrics.update(step_m)
                n_steps = metrics._counts.get("loss/total", 0)
                if n_steps > 0 and n_steps % cfg.log_every == 0:
                    m = metrics.summary()
                    print(f"  loss={m.get('loss/total', 0):.4f}  lr={m.get('lr', 0):.2e}")

            eloss = metrics.summary().get("loss/total", 0)
            print(f"Epoch {epoch+1}/{cfg.epochs}  loss={eloss:.4f}  time={time.time()-t0:.0f}s")
            if eloss < best:
                best = eloss
                self._base._save_checkpoint(model, epoch, metrics.summary(), ema, "best_model.pt")

        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in ema:
                    p.data.copy_(ema[n])
        return model


def _embodied_train_step(model, batch, loss_fn, optimizer, scheduler, scaler, cfg, ema, is_embodied):
    from training.training_recipe import tokenise_commands
    from torch.cuda.amp import autocast

    device = cfg.device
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

    use_amp = cfg.amp and torch.cuda.is_available()
    model.train()
    with autocast(enabled=use_amp):
        if is_embodied:
            outputs = model(clip[:, -cfg.clip_len:], ids, mask, jfeats, n_dof, flow, None)
            losses = loss_fn(model, outputs, act_last, gri_last, n_dof)
        else:
            a_logits, g_logits = model(clip[:, -cfg.clip_len:], ids, mask, jfeats, n_dof, flow)
            outputs = {"action_logits": a_logits, "gripper_logits": g_logits}
            losses = loss_fn(model, outputs, act_last, gri_last, n_dof)
        total = losses["loss/total"]

    optimizer.zero_grad()
    if scaler:
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
    scheduler.step()

    if ema:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in ema:
                    ema[n].mul_(cfg.ema_decay).add_(p.data, alpha=1 - cfg.ema_decay)

    out = {k: float(v.item()) for k, v in losses.items()}
    out["lr"] = scheduler.current_lr
    return out


if __name__ == "__main__":
    main()
