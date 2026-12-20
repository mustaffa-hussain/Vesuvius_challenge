"""Train a 3D surface-segmentation model for the Vesuvius Challenge (native-resolution patches).

    python prepare_data.py --data-dir <comp dir> --cache-dir ./cache
    python train.py --cache-dir ./cache --out-dir ./runs/r128 --patch 128 --iters 60000

Fine-tune the same net at a larger patch (the 1st-place recipe: 128 -> 192/256):
    python train.py --cache-dir ./cache --out-dir ./runs/r192 --patch 192 --batch 1 --iters 6000 \
                    --init-from ./runs/r128/best.pt --lr 0.002
Train on every volume (no validation) once the recipe is settled:  --split splits/all.json --val-every 0
Fixed train/val volumes come from make_splits.py (--split); --val-fold is the legacy manifest-fold split.
Validation uses the official metric in a CPU process pool, asynchronously: training continues while the
volumes are scored and best.pt is written from the EMA weights of the validated iteration.
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from augment import GPUAugment
from data import PatchDataset
from losses import SurfaceLoss
from evaljobs import pp_eval_job
from metrics import get_pool, mean_metrics
from network import build_net
from sliding import predict_volume

VAL_PP = dict(thr=0.5, min_size=5000)     # fixed post-processing for checkpoint selection


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--split", type=Path, default=None, help="splits/<name>.json from make_splits.py (overrides --val-fold)")
    p.add_argument("--val-fold", type=int, default=0, help="legacy: -1 = train on everything, no validation")
    p.add_argument("--patch", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--iters", type=int, default=60000)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--fg-prob", type=float, default=0.5, help="prob. that a patch must contain surface voxels")
    # optimisation
    p.add_argument("--optim", choices=["sgd", "adamw"], default="sgd")
    p.add_argument("--lr", type=float, default=None, help="default: 0.01 (sgd) / 3e-4 (adamw)")
    p.add_argument("--wd", type=float, default=None, help="default: 3e-5 (sgd) / 1e-2 (adamw)")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--clip", type=float, default=12.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--amp", choices=["fp16", "bf16", "off"], default="bf16")
    # loss
    p.add_argument("--w-bce", type=float, default=1.0)
    p.add_argument("--w-dice", type=float, default=1.0)
    p.add_argument("--w-skel", type=float, default=0.5, help="skeleton-recall weight (0 = off)")
    p.add_argument("--w-fp", type=float, default=0.2, help="far-false-positive weight (0 = off)")
    p.add_argument("--w-tversky", type=float, default=0.0)
    p.add_argument("--skel-mode", choices=["medial", "soft"], default="medial",
                   help="medial: precise per-slice medial surface computed in the data loader; soft: old soft skeleton")
    p.add_argument("--ds-mode", choices=["maxpool", "stride"], default="maxpool",
                   help="how deep-supervision targets are downsampled (stride = old behaviour)")
    # augmentation / model
    p.add_argument("--aug", type=float, default=1.0, help="augmentation strength multiplier (0 = off)")
    p.add_argument("--occlusion", type=float, default=0.0, help="occlusion-box probability (old default 0.2)")
    p.add_argument("--features", type=int, nargs="+", default=[32, 64, 128, 256, 320, 320])
    p.add_argument("--blocks", type=int, nargs="+", default=[1, 3, 4, 6, 6, 6])
    # validation / io
    p.add_argument("--val-every", type=int, default=5000, help="0 = only at the end")
    p.add_argument("--val-max", type=int, default=40, help="max validation volumes per evaluation")
    p.add_argument("--val-workers", type=int, default=12, help="CPU processes for official scoring")
    p.add_argument("--val-overlap", type=float, default=0.5)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--init-from", type=Path, default=None, help="load weights only (e.g. for larger-patch fine-tuning)")
    p.add_argument("--resume", type=Path, default=None, help="resume full training state")
    p.add_argument("--seed", type=int, default=0)
    # speed
    p.add_argument("--channels-last", action="store_true", help="NDHWC memory layout (faster cuDNN 3D convs in bf16)")
    p.add_argument("--compile", action="store_true", help="torch.compile the training forward pass")
    return p.parse_args()


@torch.no_grad()
def ema_update(ema_params, model_params, decay):
    """Fused multi-tensor EMA (one kernel per group instead of 2 per parameter). The net has no buffers
    (InstanceNorm without running stats), so parameters are all there is."""
    torch._foreach_mul_(ema_params, decay)
    torch._foreach_add_(ema_params, model_params, alpha=1 - decay)


@torch.no_grad()
def predict_val(net, val_df, cache_dir, patch, device, amp, overlap, tmp_dir):
    """GPU part of validation: write probability maps to tmp_dir, return pool jobs for the CPU part."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for _, r in val_df.iterrows():
        img = np.load(Path(cache_dir) / "images" / f"{r['id']}.npy")
        prob = predict_volume(net, img, (patch,) * 3, mean=float(r["mean"]), std=float(r["std"]),
                              overlap=overlap, tta="none", batch_size=4, device=device, amp=amp)
        np.save(tmp_dir / f"{r['id']}.npy", prob.astype(np.float16))
        jobs.append((str(tmp_dir / f"{r['id']}.npy"), str(Path(cache_dir) / "labels" / f"{r['id']}.npy"), VAL_PP))
    torch.cuda.empty_cache()
    return jobs


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.out_dir.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(a.cache_dir / "manifest.csv", dtype={"id": str})
    if a.split is not None:
        sp = json.loads(a.split.read_text())
        train_df = man[man.id.isin(set(sp["train"]))]
        val_df = man.set_index("id").loc[sp["val"][: a.val_max]].reset_index()
        if sp.get("leaky_val"):
            print("[note] validation volumes are also training volumes in this split (sanity check only)")
    elif a.val_fold >= 0:
        train_df = man[man.fold != a.val_fold]
        val_df = man[man.fold == a.val_fold].sample(n=min(a.val_max, (man.fold == a.val_fold).sum()), random_state=0)
    else:
        train_df, val_df = man, man.iloc[:0]
    print(f"train volumes: {len(train_df)}  val volumes: {len(val_df)}  device: {device}")

    net_cfg = dict(features=tuple(a.features), blocks=tuple(a.blocks), deep_supervision=True)
    model = build_net(net_cfg).to(device)
    if a.channels_last:
        model = model.to(memory_format=torch.channels_last_3d)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    assert not list(model.buffers()), "ema_update assumes a net without buffers"

    lr = a.lr if a.lr is not None else (0.01 if a.optim == "sgd" else 3e-4)
    wd = a.wd if a.wd is not None else (3e-5 if a.optim == "sgd" else 1e-2)
    if a.optim == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.99, nesterov=True, weight_decay=wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    start = 0
    best = -1.0
    if a.init_from is not None:
        ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        print(f"initialised from {a.init_from}")
    if a.resume is not None:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        start, best = ck["iter"], ck.get("best", -1.0)
        print(f"resumed from {a.resume} at iter {start}")

    def lr_at(it):  # linear warm-up then nnU-Net polynomial decay
        w = min(1.0, (it + 1) / max(1, a.warmup))
        return lr * w * (1 - it / a.iters) ** 0.9

    aug = GPUAugment(a.aug, occlusion_p=a.occlusion)
    crit = SurfaceLoss(a.w_bce, a.w_dice, a.w_skel, a.w_fp, a.w_tversky, ds_mode=a.ds_mode)
    ds = PatchDataset(a.cache_dir, train_df, (a.patch,) * 3, (a.iters - start) * a.batch, fg_prob=a.fg_prob,
                      with_skeleton=a.w_skel > 0 and a.skel_mode == "medial")
    dl = DataLoader(ds, batch_size=a.batch, num_workers=a.num_workers, pin_memory=device == "cuda",
                    persistent_workers=a.num_workers > 0, drop_last=True, prefetch_factor=4 if a.num_workers else None)

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "off": None}[a.amp]
    use_amp = amp_dtype is not None and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and a.amp == "fp16")

    (a.out_dir / "args.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                     for k, v in vars(a).items()}, indent=2))
    log_f = open(a.out_dir / "log.csv", "a", newline="")
    log = csv.writer(log_f)
    if start == 0:
        log.writerow(["iter", "loss", "bce", "dice", "skel", "fp", "lr",
                      "val_score", "val_topo", "val_sd", "val_voi", "val_split", "val_merge"])

    def save(path, it, val=None, ema_state=None, with_opt=True):
        torch.save(dict(cfg=net_cfg, model=model.state_dict(), ema=ema_state or ema.state_dict(),
                        opt=opt.state_dict() if with_opt else None,
                        iter=it, best=best, patch=a.patch, val=val or {}), path)

    pending = None      # (iter, AsyncResult, EMA weights on CPU) of the validation being scored

    def collect(block):
        nonlocal pending, best
        if pending is None or not (block or pending[1].ready()):
            return
        it_v, res, state = pending
        pending = None
        v = mean_metrics(res.get())
        print(f"  [val @ {it_v}] score {v['score']:.4f} topo {v['topo']:.3f} SD {v['surface_dice']:.3f} "
              f"VOI {v['voi_score']:.3f} (split {v['voi_split']:.2f} merge {v['voi_merge']:.2f})", flush=True)
        log.writerow([it_v, "", "", "", "", "", "", v["score"], v["topo"], v["surface_dice"], v["voi_score"],
                      v["voi_split"], v["voi_merge"]])
        log_f.flush()
        if v["score"] > best:
            best = v["score"]
            save(a.out_dir / "best.pt", it_v, v, ema_state=state, with_opt=False)
            print(f"  new best score {best:.4f} (iter {it_v})", flush=True)

    def launch_val(it):
        nonlocal pending
        collect(block=True)
        jobs = predict_val(ema, val_df, a.cache_dir, a.patch, device, use_amp, a.val_overlap, a.out_dir / "val_tmp")
        model.train()
        state = {k: t.detach().cpu().clone() for k, t in ema.state_dict().items()}
        pending = (it, get_pool(a.val_workers).map_async(pp_eval_job, jobs, chunksize=1), state)

    model.train()
    fwd = torch.compile(model) if a.compile else model
    ema_params, model_params = list(ema.parameters()), list(model.parameters())
    t0, run, n_skipped = time.time(), {}, torch.zeros((), device=device)
    for it, b in enumerate(dl, start=start + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(it - 1)
        x = b["x"].to(device, non_blocking=True).float()
        y = b["y"].to(device, non_blocking=True)
        m = b["mean"].to(device).view(-1, 1, 1, 1, 1)
        s = b["std"].to(device).view(-1, 1, 1, 1, 1)
        x, y = aug((x - m) / s, y)
        if a.channels_last:
            x = x.contiguous(memory_format=torch.channels_last_3d)

        with torch.autocast(device_type="cuda", dtype=amp_dtype or torch.float16, enabled=use_amp):
            out = fwd(x)
        loss, parts = crit(out, y)           # loss in fp32
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        if not scaler.is_enabled():
            # no host sync: a non-finite step becomes a zero-gradient step (fp16 GradScaler skips it itself)
            ok = torch.isfinite(gnorm)
            torch._foreach_mul_([q.grad for q in model_params if q.grad is not None], ok.float())
            n_skipped += (~ok).float()
        scaler.step(opt)
        scaler.update()
        ema_update(ema_params, model_params, min(a.ema, (1 + it) / (10 + it)))

        for k, v in dict(loss=loss.detach(), **parts).items():
            run[k] = run[k] + v if k in run else v.clone()
        if it % 100 == 0:
            avg = {k: float(v) / 100 for k, v in run.items()}
            run = {}
            if float(n_skipped):
                print(f"[warn] {int(float(n_skipped))} non-finite steps zeroed so far")
            print(f"it {it}/{a.iters} loss {avg['loss']:.4f} dice {avg['dice']:.3f} skel {avg.get('skel', 0):.3f} "
                  f"fp {avg.get('fp', 0):.3f} lr {opt.param_groups[0]['lr']:.5f} {(time.time() - t0) / 100:.2f}s/it")
            t0 = time.time()
            log.writerow([it, avg["loss"], avg["bce"], avg["dice"], avg.get("skel", ""), avg.get("fp", ""),
                          opt.param_groups[0]["lr"], "", "", "", ""])
            log_f.flush()
        if it % a.save_every == 0:
            save(a.out_dir / "last.pt", it)
        if it % 100 == 0:
            collect(block=False)
        if len(val_df) and ((a.val_every and it % a.val_every == 0) or it == a.iters):
            launch_val(it)
        if it >= a.iters:
            break

    save(a.out_dir / "last.pt", a.iters)
    collect(block=True)
    log_f.close()
    if not len(val_df):
        save(a.out_dir / "best.pt", a.iters)   # no validation: "best" == final EMA
    print("done.")


if __name__ == "__main__":
    main()
