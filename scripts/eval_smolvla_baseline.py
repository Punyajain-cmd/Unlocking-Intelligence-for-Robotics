"""
Baseline eval: public SmolVLA (lerobot/smolvla_base, zero-shot) vs RoboLang generalist v2 on the SAME held-out
samples as scripts/train_general_v2.py (val_id: held-out episodes of the 13 train repos, cap 20/repo;
val_ood: held-out embodiments xarm_lift_medium / jaco_play / toto, cap 60/repo).

Stage 1 (build): reproduce every eval clip from the source LeRobot dataset via data/lerobot_adapter.py
  (verifies normalised actions == cached clip bit-for-bit) and collect native-resolution last frame, raw joint
  state, raw action target, dataset mean/std (meta/stats.json) and the RoboLang percentile norm (p1/p99).
Stage 2 (eval): per-sample predictions for v2 / SmolVLA (native frame + 96px cache frame ablation) / trivial
  baselines, all scored in RoboLang normalised action space [-1, 1] (target = action at the clip's last frame).

Usage: python scripts/eval_smolvla_baseline.py [--per-repo-id 20 --per-repo-ood 60] [--threads 4]
"""
import argparse, json, os, sys, time, random
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from data.lerobot_adapter import LeRobotReader, robolang_normalize, percentile_norm_stats  # noqa: E402

HELDOUT = {"lerobot/xarm_lift_medium", "lerobot/jaco_play", "lerobot/toto"}
NB = 64


def split_indices(cache_dir, val_frac=0.15, cap_id=20, cap_ood=60):
    """Exact replica of train_general_v2.load_cache + cap() but returning (repo, k) indices."""
    import glob
    vid, vood = [], []
    for f in sorted(glob.glob(f"{cache_dir}/*.npz")):
        z = np.load(f); repo = str(z["repo"]); eps = z["eps"]; ue = sorted(set(eps.tolist()))
        nv = max(1, int(round(len(ue) * val_frac))); vset = set(ue[-nv:])
        for k in range(len(eps)):
            if repo in HELDOUT: vood.append((repo, k))
            elif int(eps[k]) in vset and len(ue) > 1: vid.append((repo, k))
    rng = random.Random(123)
    def cap(items, kk):
        by = {}
        for it in items: by.setdefault(it[0], []).append(it)
        out = []
        for r, v in sorted(by.items()): rng.shuffle(v); out += v[:kk]
        return out
    return cap(vid, cap_id), cap(vood, cap_ood)


def _fit256(img):
    """Downscale so the long side is <=256 px (SmolVLA pretrain inputs are 256x256); never upscales."""
    import cv2
    h, w = img.shape[:2]; s = 256.0 / max(h, w)
    return img if s >= 1 else cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def build_one(a, repo, sel):
    """Build eval records for one repo (run in a subprocess to bound memory)."""
    import gc
    t0 = time.time(); zf = np.load(f"{a.cache}/{repo.replace('/', '__')}.npz")
    z = {k: zf[k] for k in ("acts", "clips", "grs", "cmds", "embodiment", "n_dof")}
    r = LeRobotReader(repo); df = r.read_data_file(0).iloc[:4000].reset_index(drop=True)
    keep = [c for c in df.columns if c in (r.action_key, r.state_key, "episode_index", "index", "timestamp", "task_index")]
    df = df[keep].copy(); gc.collect()
    ss = list(r.iter_samples(df=df, decode_frames=False))
    assert len(ss) == len(z["acts"]), (repo, len(ss), len(z["acts"]))
    dmax = float(np.abs(np.stack([s.action_norm for s in ss]) - z["acts"]).max())
    assert dmax < 1e-6, (repo, dmax)
    A = np.stack(df[r.action_key].map(lambda v: np.asarray(v, np.float32)).values); lo, hi = percentile_norm_stats(A)
    st = r.stats()
    am = np.asarray(st.get("action", {}).get("mean", A.mean(0)), np.float32); asd = np.asarray(st.get("action", {}).get("std", A.std(0)), np.float32)
    sm = ssd = None
    if r.state_key:
        S = np.stack(df[r.state_key].map(lambda v: np.asarray(v, np.float32)).values)
        sm = np.asarray(st.get(r.state_key, {}).get("mean", S.mean(0)), np.float32); ssd = np.asarray(st.get(r.state_key, {}).get("std", S.std(0)), np.float32)
    pos = {int(g): i for i, g in enumerate(df["index"].values)} if "index" in df else None
    rows_pos = [pos[ss[k].rows[-1]] if pos else ss[k].rows[-1] for _, k in sel]
    recs = []
    for i0 in range(0, len(rows_pos), 10):  # decode in small groups to bound memory
        frames = [_fit256(f) for f in r.frames_for_rows(df, rows_pos[i0:i0 + 10], size=None)]
        for (split, k), fr, rp in zip(sel[i0:i0 + 10], frames, rows_pos[i0:i0 + 10]):
            s = ss[k]
            recs.append(dict(split=split, repo=repo, k=k, emb=str(z["embodiment"]), n_dof=int(z["n_dof"]), raw_dim=int(A.shape[1]),
                             cmd=str(z["cmds"][k]), clip96=z["clips"][k].copy(), frame_native=fr, target_norm=z["acts"][k][-1].copy(),
                             target_raw=s.action[-1], grip=float(z["grs"][k][-1]), state=s.state[-1] if s.state is not None else None,
                             a_lo=lo, a_hi=hi, a_mean=am, a_std=asd, s_mean=sm, s_std=ssd, row=int(rp)))
        gc.collect()
    print(f"[build] {repo}: {len(sel)} samples, act check max|d|={dmax:.1e}, frame {recs[0]['frame_native'].shape}, "
          f"raw_dim={A.shape[1]} state_dim={None if sm is None else len(sm)}, {time.time()-t0:.0f}s", flush=True)
    return recs


def build(a):
    import pickle, subprocess
    wd = Path(a.work) / "evalset"; wd.mkdir(parents=True, exist_ok=True)
    vid, vood = split_indices(a.cache)
    want = {}
    for split, items in (("id", vid), ("ood", vood)):
        for repo, k in items: want.setdefault(repo, []).append((split, k))
    recs = []
    for repo in sorted(want):
        f = wd / (repo.replace("/", "__") + ".pkl")
        if not f.exists() or a.rebuild:
            subprocess.run([sys.executable, __file__, "--build-one", repo, "--cache", a.cache, "--work", a.work], check=True)
        recs += pickle.load(open(f, "rb"))
    return recs


# ------------------------------------------------------------------ predictors (return pred_norm (nd,), grip [0,1] or None)
def run_v2(recs, ckpt):
    from scripts.train_general_v2 import make_cfg
    from training.training_recipe import build_model, tokenise_commands
    from models.embodied_wam_vla import load_embodied_checkpoint
    ns = argparse.Namespace(lr=3e-4, epochs=1, batch=8, dropout=0.2, wd=0.05)
    cfg = make_cfg(ns); torch.manual_seed(0); m = build_model(cfg); load_embodied_checkpoint(m, ckpt); m.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(recs), 8):
            chunk = recs[i:i + 8]; nd = max(r["n_dof"] for r in chunk); B = len(chunk)
            clip = torch.stack([torch.from_numpy(r["clip96"]).float().permute(0, 3, 1, 2) / 255.0 for r in chunk])
            ids, mask = tokenise_commands([r["cmd"] or "complete the task" for r in chunk])
            out = m(clip[:, -cfg.clip_len:], ids, mask, torch.zeros(B, nd, 9), nd, torch.zeros(B, clip.size(1), 2, 96, 96), None)
            pb = out["action_logits"].reshape(B, -1, NB)[:, :nd].argmax(-1).float() / (NB - 1) * 2 - 1
            gb = out["gripper_logits"].argmax(-1).float() / (NB - 1)
            for j, r in enumerate(chunk): preds.append((pb[j, :r["n_dof"]].numpy(), float(gb[j])))
    return preds


def run_smolvla(recs, image_mode, threads, seed=0):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer
    torch.set_num_threads(threads)
    p = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base"); p.eval()
    tok = AutoTokenizer.from_pretrained(p.config.vlm_model_name)
    preds = []; t0 = time.time()
    with torch.no_grad():
        for i, r in enumerate(recs):
            img = r["frame_native"] if image_mode == "native" else r["clip96"][-1]
            img = torch.from_numpy(np.ascontiguousarray(img)).float().permute(2, 0, 1)[None] / 255.0
            if r["state"] is not None:
                s = (r["state"] - r["s_mean"]) / np.maximum(r["s_std"], 1e-6)
                s = torch.from_numpy(s[:p.config.max_state_dim].astype(np.float32))[None]
            else:
                s = torch.zeros(1, 1)
            enc = tok([(r["cmd"] or "complete the task").strip() + "\n"], padding="max_length",
                      max_length=p.config.tokenizer_max_length, truncation=True, return_tensors="pt", padding_side="right")
            batch = {"observation.images.camera1": img, "observation.state": s}
            images, img_masks = p.prepare_images(batch); state = p.prepare_state(batch)
            g = torch.Generator().manual_seed(seed + i)
            noise = torch.randn(1, p.config.chunk_size, p.config.max_action_dim, generator=g)
            act = p.model.sample_actions(images, img_masks, enc.input_ids, enc.attention_mask.bool(), state, noise=noise)
            a_ms = act[0, 0].numpy()                      # first step of 50-step chunk, MEAN_STD-normalised, 32-d padded
            D = r["raw_dim"]; Dp = min(D, a_ms.shape[0])   # unitree_h1 has 40-D actions > 32 padded dims
            raw = a_ms[:Dp] * r["a_std"][:Dp] + r["a_mean"][:Dp]  # zero-shot "deploy with target dataset stats"
            pn = robolang_normalize(raw[None], r["a_lo"][:Dp], r["a_hi"][:Dp])[0]
            grip = float((pn[D - 1] + 1) / 2) if 2 < D <= Dp else None
            preds.append((pn[:r["n_dof"]], grip))
            if i % 50 == 0: print(f"[smolvla/{image_mode}] {i}/{len(recs)} {time.time()-t0:.0f}s", flush=True)
    return preds


def run_zero(recs): return [(np.zeros(r["n_dof"], np.float32), 0.5) for r in recs]


def run_mean_oracle(recs, cache):
    """Per-repo mean normalised action over that repo's *whole cached file* (oracle: peeks at eval repo stats)."""
    m = {}
    for r in recs:
        if r["repo"] not in m:
            z = np.load(f"{cache}/{r['repo'].replace('/', '__')}.npz"); m[r["repo"]] = (z["acts"][:, -1].mean(0), float(z["grs"][:, -1].mean()))
    return [(m[r["repo"]][0], m[r["repo"]][1]) for r in recs]


# ------------------------------------------------------------------ scoring
def score(recs, preds):
    rows = []
    for r, (pn, g) in zip(recs, preds):
        t = r["target_norm"][:r["n_dof"]]; e = np.abs(np.asarray(pn) - t); k6 = min(6, r["n_dof"])
        tb = np.round((np.clip(t, -1, 1) + 1) / 2 * (NB - 1)); pb = np.round((np.clip(pn, -1, 1) + 1) / 2 * (NB - 1))
        gdef = 2 < r["raw_dim"] <= 32  # same sample set for every model (SmolVLA can't emit dim>32, e.g. unitree_h1 40-D)
        row = dict(split=r["split"], repo=r["repo"].split("/")[-1], mae=float(e.mean()), mae6=float(e[:k6].mean()),
                   bin_acc=float((np.abs(pb - tb) <= 1).mean()), gdef=gdef)
        if g is not None:
            row["grip_acc"] = float(abs(round(min(max(g, 0), 1) * (NB - 1)) - round(min(max(r["grip"], 0), 1) * (NB - 1))) <= 2)
            if gdef: row["grip_bin"] = float((g > 0.5) == (r["grip"] > 0.5))
        rows.append(row)
    def agg(sel):
        o = {"n": len(sel)}
        for k in ("mae", "mae6", "bin_acc"): o[k] = round(float(np.mean([x[k] for x in sel])), 4)
        ga = [x["grip_acc"] for x in sel if "grip_acc" in x and x["gdef"]]; gb = [x["grip_bin"] for x in sel if "grip_bin" in x]
        o["grip_acc_v2style"] = round(float(np.mean(ga)), 4) if ga else None
        o["grip_open_closed_acc"] = round(float(np.mean(gb)), 4) if gb else None
        return o
    res = {}
    for sp in ("id", "ood"):
        sel = [x for x in rows if x["split"] == sp]; res[f"val_{sp}"] = agg(sel)
        res[f"val_{sp}"]["per_repo_mae"] = {rp: round(float(np.mean([x["mae"] for x in sel if x["repo"] == rp])), 4)
                                            for rp in sorted({x["repo"] for x in sel})}
    return res, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/workspace/rl_train/cache")
    ap.add_argument("--work", default="/workspace/rl_train/smolvla_work")
    ap.add_argument("--v2", default=str(ROOT / "checkpoints/champion_general_v2/embodied_champion_best.pt"))
    ap.add_argument("--out", default=str(ROOT / "evaluation/baseline_smolvla.json"))
    ap.add_argument("--per-repo-id", type=int, default=20); ap.add_argument("--per-repo-ood", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--skip-smolvla-96", action="store_true"); ap.add_argument("--build-one")
    a = ap.parse_args(); T0 = time.time()
    if a.build_one:
        import pickle
        vid, vood = split_indices(a.cache)
        sel = [("id", k) for r, k in vid if r == a.build_one] + [("ood", k) for r, k in vood if r == a.build_one]
        recs = build_one(a, a.build_one, sel)
        pickle.dump(recs, open(Path(a.work) / "evalset" / (a.build_one.replace("/", "__") + ".pkl"), "wb")); return
    recs = build(a)
    cnt = {}
    sub = []
    for r in recs:  # optional subsample: first-N in the (already rng-shuffled) split order
        key = (r["split"], r["repo"]); cnt[key] = cnt.get(key, 0) + 1
        if cnt[key] <= (a.per_repo_id if r["split"] == "id" else a.per_repo_ood): sub.append(r)
    recs = sub
    print(f"eval samples: id={sum(r['split']=='id' for r in recs)} ood={sum(r['split']=='ood' for r in recs)}", flush=True)
    models = {"robolang_v2": lambda: run_v2(recs, a.v2),
              "smolvla_base_zeroshot_native": lambda: run_smolvla(recs, "native", a.threads),
              "zero_action": lambda: run_zero(recs),
              "per_repo_mean_oracle": lambda: run_mean_oracle(recs, a.cache)}
    if not a.skip_smolvla_96: models["smolvla_base_zeroshot_96px"] = lambda: run_smolvla(recs, "96", a.threads)
    results, per_sample = {}, {}
    for name, fn in models.items():
        t = time.time(); res, rows = score(recs, fn()); res["sec"] = round(time.time() - t, 1)
        results[name] = res; per_sample[name] = rows
        print(name, json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_repo_mae"} if isinstance(v, dict) else v for k, v in res.items()}), flush=True)
    meta = {
        "date": time.strftime("%Y-%m-%d"), "runtime_sec": round(time.time() - T0),
        "splits": "train_general_v2.load_cache: val_id = last 15% episodes of each of 13 train repos (cap 20/repo, rng 123); "
                  "val_ood = all clips of held-out repos xarm_lift_medium/jaco_play/toto (cap 60/repo)",
        "n_samples": {"id": sum(r['split'] == 'id' for r in recs), "ood": sum(r['split'] == 'ood' for r in recs)},
        "target": "action at the clip's last frame, RoboLang normalised: clip(2*(a-p1)/(p99-p1)-1,-1,1) per dim (p1/p99 over the first 4000 rows of data file-000)",
        "metrics": {"mae": "mean |pred-target| over the sample's n_dof dims (<=14) in [-1,1] space",
                    "mae6": "same, first min(6,n_dof) dims only (SmolVLA pretrain action space is 6-D SO-100)",
                    "bin_acc": "fraction of dims within +-1 of 64 uniform bins (v2 training metric)",
                    "grip_acc_v2style": "|bin(pred_grip)-bin(target_grip)|<=2 of 64 bins, repos with 2<action_dim<=32",
                    "grip_open_closed_acc": "(pred_grip>0.5)==(target_grip>0.5), repos with 2<action_dim<=32 (excludes pusht 2-D and unitree_h1 40-D); gripper = last raw action dim"},
        "smolvla_protocol": "lerobot/smolvla_base (450M) zero-shot, lerobot==0.7.0, CPU fp32, 10 flow steps, fixed noise seed per sample. "
                            "Inputs: primary RGB camera as observation.images.camera1 (other 2 camera slots dropped, empty_cameras=0), "
                            "observation.state MEAN_STD-normalised with the target dataset's meta/stats.json and zero-padded to 32, "
                            "task string + newline. Output: first step of the 50-step chunk; first raw_dim of 32 padded dims "
                            "unnormalised with target dataset action mean/std, then mapped to RoboLang [-1,1] space. No fine-tuning.",
        "v2_protocol": "checkpoints/champion_general_v2/embodied_champion_best.pt, 4x96px clip + char tokenised instruction, no joint state "
                       "(joint features zeros, as in training); argmax of 64-bin action logits.",
        "caveats": [
            "SmolVLA base was pretrained only on SO-100 community data (6-D joint-position actions, 3 cameras); none of the 16 eval datasets/embodiments; zero-shot here is OOD for SmolVLA on BOTH splits.",
            "v2 has seen the 13 ID repos (other episodes) during training; ID is in-distribution only for v2.",
            "Action spaces differ per dataset (EEF deltas, joint targets, 2-D pusht, 14-D bimanual). SmolVLA dims beyond 6 were never supervised in pretraining (padding).",
            "Normalisation transfer: SmolVLA output is de-normalised with each target dataset's mean/std, i.e. assumes the policy's normalised action space is semantically aligned, which it is not across embodiments.",
            "v2 sees 96px frames; SmolVLA gets the native-resolution frame of the same timestep downscaled to <=256px long side (its pretrain input res; SmolVLA then pads/resizes to 512) plus a 96px-cache-frame ablation.",
            "Single sample of flow-matching noise; one primary camera; gripper defined as last raw action dim (dataset dependent semantics).",
        ],
    }
    out = {"meta": meta, "results": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
    json.dump(per_sample, open(Path(a.work) / "per_sample.json", "w"))
    print("wrote", a.out, f"{time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
