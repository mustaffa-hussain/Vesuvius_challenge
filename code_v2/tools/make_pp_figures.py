"""Snapshots documenting the thinning post-processing experiment.
    python tools/make_pp_figures.py --id <volume id> --out-dir docs/postprocessing_thinning
Rows: three orthogonal mid-slices. Columns: CT image | ground truth | baseline prediction | thin=1 (EDT ridge) | thin=2 (normal NMS).
Overlays: green = agree with label surface, red = predicted but not labeled surface, blue = labeled surface missed,
hatched grey = unlabeled (label 2, ignored by the metric)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from postprocess import postprocess

ap = argparse.ArgumentParser()
ap.add_argument("--id", required=True)
ap.add_argument("--cache-dir", type=Path, default=Path("/root/Vesuvius/to_delete"))
ap.add_argument("--prob-dir", type=Path, default=Path("/root/Vesuvius/output/pp_tune/probs_e1new"))
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--thr", type=float, default=0.35)
ap.add_argument("--dil", type=int, default=2)
ap.add_argument("--crop", type=int, default=110, help="zoom crop size for the second figure")
a = ap.parse_args()
a.out_dir.mkdir(parents=True, exist_ok=True)

img = np.load(a.cache_dir / "images" / f"{a.id}.npy")
lab = np.load(a.cache_dir / "labels" / f"{a.id}.npy")
prob = np.load(a.prob_dir / f"{a.id}.npy").astype(np.float32)
gt, ign = lab == 1, lab == 2
variants = {
    "baseline (thr 0.35)": postprocess(prob, thr=a.thr, min_size=20000).astype(bool),
    f"thin=1 EDT ridge, dil {a.dil}": postprocess(prob, thr=a.thr, min_size=20000, thin=1, thin_dil=a.dil).astype(bool),
    f"thin=2 normal NMS, dil {a.dil}": postprocess(prob, thr=a.thr, min_size=20000, thin=2, thin_dil=a.dil).astype(bool),
}
np.savez_compressed(a.out_dir / f"{a.id}_masks.npz", gt=gt, ignore=ign, **{k.split(" ")[0] + f"_{i}": v for i, (k, v) in enumerate(variants.items())})

def overlay(pred, gt, ign, base):
    rgb = np.stack([base] * 3, -1).astype(np.float32) / 255.0
    rgb = 0.55 * rgb
    ok, fp, fn = pred & gt, pred & ~gt & ~ign, gt & ~pred
    rgb[ok] = [0.1, 0.9, 0.2]; rgb[fp] = [0.95, 0.15, 0.15]; rgb[fn] = [0.2, 0.4, 1.0]
    rgb[ign & ~pred] = rgb[ign & ~pred] * 0.6 + 0.2
    return rgb

def sl(v, axis, i, box=None):
    s = np.take(v, i, axis=axis)
    return s if box is None else s[box]

def make(fname, box, title):
    fig, axs = plt.subplots(3, 5, figsize=(21, 12.8))
    for r, axis in enumerate((0, 1, 2)):
        i = img.shape[axis] // 2
        best = max(range(60, img.shape[axis] - 60, 8), key=lambda k: int(np.take(gt, k, axis=axis).sum()))
        i = best
        bx = None if box is None else (slice(box[0], box[0] + a.crop), slice(box[1], box[1] + a.crop))
        im, g, ig = sl(img, axis, i, bx), sl(gt, axis, i, bx), sl(ign, axis, i, bx)
        cols = [("CT image", np.stack([im] * 3, -1) / 255.0)]
        cols.append(("ground truth (white) / unlabeled (grey)", np.where(ig[..., None], 0.35, g[..., None] * 1.0) * np.ones((1, 1, 3))))
        for name, m in variants.items():
            cols.append((name, overlay(sl(m, axis, i, bx), g, ig, im)))
        for c, (t, x) in enumerate(cols):
            axs[r, c].imshow(np.clip(x, 0, 1), interpolation="nearest")
            axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
            if r == 0: axs[r, c].set_title(t, fontsize=11)
        axs[r, 0].set_ylabel(f"slice axis {axis} @ {i}", fontsize=11)
    fig.suptitle(f"{title} - volume {a.id}.  green = correct, red = predicted not labeled, blue = labeled but missed", fontsize=13)
    plt.tight_layout(); fig.savefig(a.out_dir / fname, dpi=110); plt.close(fig)

make(f"{a.id}_overview.png", None, "Full slices")
# zoomed crop around the densest labeled region of the axis-0 slice
i0 = max(range(60, img.shape[0] - 60, 8), key=lambda k: int(gt[k].sum()))
dens = gt[i0].astype(np.float32)
from scipy import ndimage as ndi
ii = ndi.uniform_filter(dens, a.crop)
cy, cx = np.unravel_index(int(np.argmax(ii)), ii.shape)
box = (int(np.clip(cy - a.crop // 2, 0, img.shape[1] - a.crop)), int(np.clip(cx - a.crop // 2, 0, img.shape[2] - a.crop)))
make(f"{a.id}_zoom.png", box, f"Zoomed {a.crop}x{a.crop} crop")

# thickness profile across a sheet: probability vs GT along a line through the densest GT region (axis-0 slice)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
row = int(np.argmax(gt[i0].sum(1)))          # row of the axis-0 slice with the most labeled surface
seg = slice(0, img.shape[2])
ax[0].plot(prob[i0, row, seg], label="predicted probability"); ax[0].plot(gt[i0, row, seg] * 1.0, label="label (surface=1)")
ax[0].plot(ign[i0, row, seg] * 0.15, label="unlabeled (0.15)", alpha=.6); ax[0].axhline(a.thr, ls="--", c="k", lw=.8)
ax[0].set_title(f"probability profile along one row (slice {i0}, row {row})"); ax[0].legend(); ax[0].set_xlabel("voxel")
names = list(variants); fg = [m[~ign].mean() for m in variants.values()]
ax[1].bar(["label"] + [n.split(" (")[0].split(",")[0] for n in names], [gt[~ign].mean()] + fg, color=["#444", "#c44", "#48c", "#4a8"])
ax[1].set_title("foreground fraction of the labeled region"); ax[1].tick_params(axis="x", labelrotation=15)
plt.tight_layout(); fig.savefig(a.out_dir / f"{a.id}_profile.png", dpi=110)
print("wrote figures to", a.out_dir)
