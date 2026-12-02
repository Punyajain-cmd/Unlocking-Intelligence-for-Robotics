"""
Generalize v2: real-image open LeRobot mix (13 train repos / 9 embodiments) + synthetic multi-robot,
balanced per-embodiment sampling, language paraphrase + image aug + domain randomization,
held-out episode (ID) and held-out embodiment/task (OOD) eval, early stopping.
Arch kept at hidden=128 / bins=64 / layers=2 / heads=2 so universal_pipeline auto-arch-match loads it.
"""
import argparse, glob, json, math, os, random, re, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from training.training_recipe import TrainingConfig, build_model, tokenise_commands
from training.embodied_losses import EmbodiedChampionLoss
from data.openx_loader import SyntheticDataset, _collate_variable_dof
from models.embodied_wam_vla import load_embodied_checkpoint, save_embodied_checkpoint

HELDOUT_REPOS = {"lerobot/xarm_lift_medium", "lerobot/jaco_play", "lerobot/toto"}
SYN = {"pick up": ["grab", "lift", "take", "pick"], "put": ["place", "set", "drop"], "place": ["put", "set"],
       "move": ["shift", "slide", "bring"], "push": ["shove", "nudge", "slide"], "open": ["pull open"],
       "insert": ["slot", "put"], "the": ["the", "that"], "block": ["cube", "block"], "object": ["item", "thing"]}
TEMPL = ["{c}", "please {c}", "robot, {c}", "{c} now", "can you {c}?", "task: {c}", "I need you to {c}", "{c}, carefully"]

def paraphrase(c, rng):
    c = re.sub(r"\s+", " ", c.replace("\\n", " ")).strip().rstrip(".") or "do the task"
    c = c[0].lower() + c[1:]
    for k, v in SYN.items():
        if k in c and rng.random() < 0.35: c = c.replace(k, rng.choice(v), 1)
    w = c.split()
    if len(w) > 4 and rng.random() < 0.15: del w[rng.randrange(len(w))]
    c = rng.choice(TEMPL).format(c=" ".join(w))
    if rng.random() < 0.3: c = c.capitalize()
    return c

def img_aug(x, rng):  # x (T,3,H,W) in [0,1]; same aug across clip
    T, C, H, W = x.shape
    if rng.random() < 0.8:
        s = rng.uniform(0.75, 1.0); h, w = int(H * s), int(W * s)
        i, j = rng.randint(0, H - h), rng.randint(0, W - w)
        x = F.interpolate(x[:, :, i:i + h, j:j + w], size=(H, W), mode="bilinear", align_corners=False)
    b = rng.uniform(-0.15, 0.15); cst = rng.uniform(0.75, 1.25); sat = rng.uniform(0.6, 1.4)
    g = x.mean(1, keepdim=True); x = g + (x - g) * sat
    x = (x - x.mean()) * cst + x.mean() + b
    x = x * torch.tensor([rng.uniform(0.85, 1.15) for _ in range(3)]).view(1, 3, 1, 1)
    if rng.random() < 0.1: x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1).clone()
    if rng.random() < 0.3: x = x + torch.randn_like(x) * rng.uniform(0.01, 0.05)
    if rng.random() < 0.2:
        ch, cw = rng.randint(8, H // 3), rng.randint(8, W // 3); i, j = rng.randint(0, H - ch), rng.randint(0, W - cw)
        x[:, :, i:i + ch, j:j + cw] = rng.random()
    return x.clamp(0, 1)

class CacheDS(Dataset):
    def __init__(self, items, aug): self.items, self.aug = items, aug; self.rng = random.Random()
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]
        clip = torch.from_numpy(it["clip"]).float().permute(0, 3, 1, 2) / 255.0
        cmd = it["cmd"] or "complete the task"
        if self.aug: clip = img_aug(clip, self.rng); cmd = paraphrase(cmd, self.rng)
        return {"clip": clip, "actions": torch.from_numpy(it["acts"]), "grippers": torch.from_numpy(it["grs"]),
                "command": cmd, "robot_name": it["emb"], "n_dof": it["n_dof"], "source": it["repo"]}

class SynWrap(Dataset):
    def __init__(self, n, img, T):
        self.d = SyntheticDataset(n_episodes=n, clip_len=T, img_size=img, domain_rand=True,
                                  robot_names=["simple_2dof", "kuka_iiwa7", "ur5", "franka_panda", "shadow_hand"])
        self.rng = random.Random(1)
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        x = self.d[i]; x["command"] = paraphrase(x["command"], self.rng); x["clip"] = img_aug(x["clip"], self.rng)
        x["actions"] = x["actions"][:, :14]; x["n_dof"] = min(x["n_dof"], 14); return x

def load_cache(cache_dir, val_frac):
    tr, vid, vood = [], [], []
    for f in sorted(glob.glob(f"{cache_dir}/*.npz")):
        z = dict(np.load(f)); repo = str(z["repo"]); eps = z["eps"]; ue = sorted(set(eps.tolist()))
        nv = max(1, int(round(len(ue) * val_frac))); vset = set(ue[-nv:])
        for k in range(len(eps)):
            it = dict(clip=np.ascontiguousarray(z["clips"][k]), acts=z["acts"][k].astype(np.float32), grs=z["grs"][k].astype(np.float32),
                      cmd=str(z["cmds"][k]), emb=str(z["embodiment"]), n_dof=int(z["n_dof"]), repo=repo)
            if repo in HELDOUT_REPOS: vood.append(it)
            elif int(eps[k]) in vset and len(ue) > 1: vid.append(it)
            else: tr.append(it)
    rng = random.Random(123)
    def cap(items, k):
        by = {}
        for it in items: by.setdefault(it["repo"], []).append(it)
        out = []
        for r, v in sorted(by.items()): rng.shuffle(v); out += v[:k]
        return out
    return tr, cap(vid, 20), cap(vood, 60)

def step_forward(model, batch, loss_fn, cfg):
    clip = batch["clip"]; actions = batch["actions"]; grippers = batch["grippers"]
    n_dof = max(batch["n_dofs"]); B = clip.size(0)
    ids, mask = tokenise_commands(batch["commands"])
    jf = torch.zeros(B, n_dof, 9); flow = torch.zeros(B, clip.size(1), 2, clip.size(3), clip.size(4))
    out = model(clip[:, -cfg.clip_len:], ids, mask, jf, n_dof, flow, None)
    act, gri = actions[:, -1, :n_dof], grippers[:, -1]
    return out, loss_fn(model, out, act, gri, n_dof), act, gri, n_dof

@torch.no_grad()
def evaluate(model, loader, loss_fn, cfg):
    model.eval(); tot = {"loss": 0., "bin_acc": 0., "mae": 0., "grip_acc": 0.}; n = 0; per = {}
    for batch in loader:
        out, L, act, gri, nd = step_forward(model, batch, loss_fn, cfg)
        B = act.size(0); nb = cfg.num_bins
        logits = out["action_logits"].reshape(B, -1, nb)[:, :nd]
        tb = ((act.clamp(-1, 1) + 1) / 2 * (nb - 1)).round().long()
        pb = logits.argmax(-1); pred = pb.float() / (nb - 1) * 2 - 1
        mask = torch.zeros(B, nd)
        for i, k in enumerate(batch["n_dofs"]): mask[i, :k] = 1
        acc = (((pb - tb).abs() <= 1).float() * mask).sum(1) / mask.sum(1)
        mae = ((pred - act).abs() * mask).sum(1) / mask.sum(1)
        gb = ((gri.clamp(0, 1)) * (nb - 1)).round().long()
        ga = ((out["gripper_logits"].argmax(-1) - gb).abs() <= 2).float()
        tot["loss"] += float(L["loss/total"]) * B
        tot["bin_acc"] += float(acc.sum()); tot["mae"] += float(mae.sum()); tot["grip_acc"] += float(ga.sum()); n += B
        for i, s in enumerate(batch["sources"]):
            p = per.setdefault(s.split("/")[-1], [0., 0]); p[0] += float(mae[i]); p[1] += 1
    r = {k: round(v / max(n, 1), 4) for k, v in tot.items()}
    r["per_source_mae"] = {k: round(a / b, 4) for k, (a, b) in per.items()}
    return r

def make_cfg(a):
    c = TrainingConfig(model_type="embodied_wam", hidden_dim=128, num_bins=64, max_dof=32, num_heads=2, num_layers=2,
                       use_flow=True, use_wam=True, use_thinking=True, action_horizon=8, use_temporal=True, use_bert=False,
                       pretrained=False, clip_len=4, img_size=96, lr=a.lr, epochs=a.epochs, batch_size=a.batch, device="cpu")
    c.dropout = a.dropout; c.weight_decay = a.wd; c.label_smooth = 0.08; c.domain_rand = True
    return c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/workspace/rl_train/cache"); ap.add_argument("--out", default="checkpoints/champion_general_v2")
    ap.add_argument("--init", default="checkpoints/champion_general/embodied_champion_best.pt")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--steps-per-epoch", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.2); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--syn-frac", type=float, default=0.15); ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--max-hours", type=float, default=2.3); ap.add_argument("--eval-only", nargs="*")
    a = ap.parse_args(); torch.manual_seed(0); random.seed(0)
    cfg = make_cfg(a); loss_fn = EmbodiedChampionLoss(num_bins=64, label_smooth=0.08)
    tr, vid, vood = load_cache(a.cache, 0.15)
    print(f"train={len(tr)} val_id={len(vid)} val_ood={len(vood)}", flush=True)
    mk = lambda items: DataLoader(CacheDS(items, False), batch_size=8, collate_fn=_collate_variable_dof)
    lid, lood = mk(vid), mk(vood)
    if a.eval_only is not None:
        res = {}
        for p in a.eval_only:
            torch.manual_seed(0); m = build_model(cfg); load_embodied_checkpoint(m, p)
            res[p] = {"val_id": evaluate(m, lid, loss_fn, cfg), "val_ood": evaluate(m, lood, loss_fn, cfg)}
            print(p, json.dumps(res[p]), flush=True)
        Path(a.out).mkdir(parents=True, exist_ok=True); json.dump(res, open(f"{a.out}/baseline_eval.json", "w"), indent=1); return
    cds = CacheDS(tr, True); n_syn = max(200, int(len(tr) * a.syn_frac)); sds = SynWrap(n_syn, 96, 4)
    full = torch.utils.data.ConcatDataset([cds, sds])
    embs = [it["emb"] for it in tr]; cnt = {e: embs.count(e) for e in set(embs)}
    w = [(1 - a.syn_frac) / len(cnt) / cnt[e] for e in embs] + [a.syn_frac / n_syn] * n_syn
    print("embodiment counts:", cnt, flush=True)
    sampler = WeightedRandomSampler(w, num_samples=a.steps_per_epoch * a.batch, replacement=True)
    loader = DataLoader(full, batch_size=a.batch, sampler=sampler, collate_fn=_collate_variable_dof, num_workers=2,
                        persistent_workers=True)
    model = build_model(cfg)
    if a.init and Path(a.init).exists(): load_embodied_checkpoint(model, a.init); print("warm-start", a.init)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * a.steps_per_epoch; warm = 80
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    ema = {n: p.detach().clone() for n, p in model.named_parameters()}
    Path(a.out).mkdir(parents=True, exist_ok=True); hist = []; best = 1e9; bad = 0; t_start = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tl = 0.; nb = 0
        for batch in loader:
            _, L, *_ = step_forward(model, batch, loss_fn, cfg)
            opt.zero_grad(); L["loss/total"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            with torch.no_grad():
                for n, p in model.named_parameters(): ema[n].mul_(0.995).add_(p.detach(), alpha=0.005)
            tl += float(L["loss/total"]); nb += 1
        live = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for n, p in model.named_parameters(): p.copy_(ema[n])
        rid, rood = evaluate(model, lid, loss_fn, cfg), evaluate(model, lood, loss_fn, cfg)
        score = 0.5 * (rid["loss"] + rood["loss"])
        rec = {"epoch": ep, "train_loss": round(tl / nb, 4), "val_id": rid, "val_ood": rood, "score": round(score, 4),
               "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0)}
        hist.append(rec); json.dump(hist, open(f"{a.out}/history.json", "w"), indent=1)
        print(f"ep {ep} train={rec['train_loss']} id_loss={rid['loss']} id_mae={rid['mae']} id_acc={rid['bin_acc']} "
              f"ood_loss={rood['loss']} ood_mae={rood['mae']} ood_acc={rood['bin_acc']} {rec['sec']}s", flush=True)
        if score < best - 1e-4:
            best = score; bad = 0
            save_embodied_checkpoint(model, f"{a.out}/embodied_champion_best.pt", epoch=ep,
                metrics={"val_id": rid, "val_ood": rood, "score": score},
                cfg={"hidden_dim": 128, "num_bins": 64, "num_heads": 2, "num_layers": 2, "max_dof": 32, "clip_len": 4,
                     "img_size": 96, "use_flow": True, "use_wam": True, "use_thinking": True, "use_temporal": True,
                     "use_bert": False, "action_horizon": 8, "model_type": "embodied_wam"})
        else: bad += 1
        with torch.no_grad():
            for n, p in model.named_parameters(): p.copy_(live[n])
        if bad >= a.patience: print("early stop"); break
        if (time.time() - t_start) / 3600 > a.max_hours: print("time budget hit"); break
    print("DONE best_score", best, flush=True)

if __name__ == "__main__": main()
