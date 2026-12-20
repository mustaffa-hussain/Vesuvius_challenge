"""Inference + validation/post-processing tuning for the Vesuvius surface-detection models.

Test / submission (Kaggle notebook):
    python infer.py --mode test --test-dir /kaggle/input/vesuvius-challenge-surface-detection/test_images \
        --ckpt runs/r128/best.pt:0.3 runs/r192/best.pt:0.7 --pp-config runs/best_pp.json --submission submission.zip
    # two GPUs: run twice with --num-shards 2 --shard-id 0/1 --no-zip, then once with --zip-only

Validation (choose threshold / post-processing on held-out volumes, official metric):
    python infer.py --mode val --cache-dir ./cache --split splits/legacy_f0.json --ckpt runs/r128/best.pt \
        --prob-dir runs/val_probs/r128 --save-pp runs/best_pp.json --results runs/val_r128.json
Probability maps are cached in --prob-dir, so re-running with another --grid skips the GPU part.
"""
import argparse
import itertools
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch

from evaljobs import pp_eval_job
from metrics import get_pool, mean_metrics
from network import build_net
from postprocess import DEFAULT_PP, postprocess
from sliding import predict_volume

DEFAULT_GRID = dict(thr=[0.4, 0.5, 0.6], min_size=[5000, 20000], separate=[False, True])
METRIC_KEYS = ["score", "topo", "surface_dice", "voi_score", "voi_split", "voi_merge", "fg_vox"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["test", "val"], default="test")
    p.add_argument("--ckpt", nargs="+", required=False, help="checkpoint[:weight] ...")
    p.add_argument("--use", choices=["ema", "model"], default="ema")
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--tta", choices=["none", "flip4", "flip8"], default="flip4")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--pp-config", type=Path, default=None, help="json with post-processing params")
    # test mode
    p.add_argument("--test-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("preds"))
    p.add_argument("--submission", type=Path, default=Path("submission.zip"))
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--no-zip", action="store_true")
    p.add_argument("--zip-only", action="store_true")
    # val mode
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--split", type=Path, default=None, help="splits/<name>.json (preferred over --val-fold)")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--val-max", type=int, default=40)
    p.add_argument("--prob-dir", type=Path, default=None, help="cache of validation probability maps (float16 .npy)")
    p.add_argument("--workers", type=int, default=16, help="CPU processes for post-processing + official scoring")
    p.add_argument("--results", type=Path, default=None, help="write every grid result (json)")
    p.add_argument("--grid", type=Path, default=None, help="json {param: [values]} for the post-processing grid")
    p.add_argument("--save-pp", type=Path, default=None)
    return p.parse_args()


def load_models(specs, device, which):
    models = []
    for s in specs:
        path, w = s, 1.0
        if ":" in s:
            head, tail = s.rsplit(":", 1)
            try:
                path, w = head, float(tail)
            except ValueError:
                pass
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = build_net(ck["cfg"])
        net.load_state_dict(ck[which])
        net.to(device).eval()
        models.append((net, int(ck["patch"]), w))
        print(f"loaded {path} (patch {ck['patch']}, iter {ck.get('iter')}, weight {w})")
    tot = sum(w for _, _, w in models)
    return [(n, p, w / tot) for n, p, w in models]


def ensemble_prob(models, vol, mean, std, a, device):
    acc = None
    for net, patch, w in models:
        pr = predict_volume(net, vol, (patch,) * 3, mean=mean, std=std, overlap=a.overlap, tta=a.tta,
                            batch_size=a.batch_size, device=device, amp=not a.no_amp)
        acc = pr * w if acc is None else acc + pr * w
    return acc


def zip_dir(pred_dir: Path, out: Path):
    files = sorted(pred_dir.glob("*.tif"))
    print(f"zipping {len(files)} masks -> {out}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, arcname=f.name)


def run_test(a, device):
    if a.zip_only:
        zip_dir(a.out_dir, a.submission)
        return
    pp = dict(DEFAULT_PP)
    if a.pp_config:
        pp.update(json.loads(a.pp_config.read_text()))
    print("post-processing:", pp)
    models = load_models(a.ckpt, device, a.use)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(a.test_dir.glob("*.tif"))[a.shard_id::a.num_shards]
    for k, f in enumerate(files):
        vol = tifffile.imread(f)
        prob = ensemble_prob(models, vol, None, None, a, device)   # per-volume z-score (same as training)
        mask = postprocess(prob, **pp)
        tifffile.imwrite(a.out_dir / f"{f.stem}.tif", mask.astype(np.uint8))
        print(f"[{k + 1}/{len(files)}] {f.stem}: fg voxels {int(mask.sum())}")
    if a.num_shards == 1 and not a.no_zip:
        zip_dir(a.out_dir, a.submission)


def run_val(a, device):
    man = pd.read_csv(a.cache_dir / "manifest.csv", dtype={"id": str}).set_index("id")
    if a.split:
        ids = json.loads(a.split.read_text())["val"][: a.val_max]
    else:
        ids = man[man.fold == a.val_fold].index.tolist()[: a.val_max]
    prob_dir = a.prob_dir or Path("val_probs") / "tmp"
    prob_dir.mkdir(parents=True, exist_ok=True)

    todo = [i for i in ids if not (prob_dir / f"{i}.npy").exists()]
    if todo:
        assert a.ckpt, "--ckpt is required unless every probability map is already cached in --prob-dir"
        models = load_models(a.ckpt, device, a.use)
        (prob_dir / "models.json").write_text(json.dumps(dict(ckpt=a.ckpt, tta=a.tta, overlap=a.overlap)))
        for k, i in enumerate(todo):
            img = np.load(a.cache_dir / "images" / f"{i}.npy")
            pr = ensemble_prob(models, img, float(man.loc[i, "mean"]), float(man.loc[i, "std"]), a, device)
            np.save(prob_dir / f"{i}.npy", pr.astype(np.float16))
            print(f"[{k + 1}/{len(todo)}] predicted {i}", flush=True)
        del models
        torch.cuda.empty_cache()
    else:
        print(f"all {len(ids)} probability maps cached in {prob_dir}")

    grid = json.loads(a.grid.read_text()) if a.grid else DEFAULT_GRID
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]
    if a.pp_config:                                   # always also score the current production config
        cur = json.loads(a.pp_config.read_text())
        combos = [cur] + [c for c in combos if c != cur]
    pool = get_pool(a.workers)
    jobs = [(str(prob_dir / f"{i}.npy"), str(a.cache_dir / "labels" / f"{i}.npy"), c) for c in combos for i in ids]
    pending = pool.map_async(pp_eval_job, jobs, chunksize=1)
    rows = pending.get()

    results = []
    for n, c in enumerate(combos):
        per_vol = rows[n * len(ids):(n + 1) * len(ids)]
        agg = mean_metrics(per_vol)
        results.append(dict(pp=c, mean=agg, per_volume=dict(zip(ids, per_vol))))
        print(f"{c} -> score {agg['score']:.4f} | topo {agg['topo']:.3f} SD {agg['surface_dice']:.3f} "
              f"VOI {agg['voi_score']:.3f} (split {agg['voi_split']:.2f} merge {agg['voi_merge']:.2f})", flush=True)
    results.sort(key=lambda r: -r["mean"]["score"])
    best = dict(DEFAULT_PP)
    best.update(results[0]["pp"])
    print(f"\nBEST: {results[0]['pp']} score {results[0]['mean']['score']:.4f}  ({len(ids)} volumes, official metric)")
    if a.results:
        a.results.parent.mkdir(parents=True, exist_ok=True)
        a.results.write_text(json.dumps(dict(ids=ids, prob_dir=str(prob_dir), results=results), indent=1))
    if a.save_pp:
        a.save_pp.parent.mkdir(parents=True, exist_ok=True)
        a.save_pp.write_text(json.dumps(best, indent=2))
        print(f"saved {a.save_pp}")


def main():
    a = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.mode == "test":
        assert a.zip_only or (a.ckpt and a.test_dir), "--ckpt and --test-dir are required in test mode"
        run_test(a, device)
    else:
        assert a.cache_dir, "--cache-dir is required in val mode"
        run_val(a, device)


if __name__ == "__main__":
    main()
