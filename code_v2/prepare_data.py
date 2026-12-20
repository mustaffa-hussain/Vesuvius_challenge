"""Decode the competition TIFFs once into .npy (fast memory-mapped random crops) and build a manifest.

    python prepare_data.py --data-dir <competition dir> --cache-dir ./cache

Writes
    cache/images/<id>.npy      uint8 (D,H,W)
    cache/labels/<id>.npy      uint8 (D,H,W)   0=background 1=surface 2=unlabeled
    cache/manifest.csv         id, scroll_id, shape, mean, std, fg_frac, ignore_frac, fold

Folds are grouped by scroll_id (train.csv) so a validation fold contains scrolls the model did
not see in training (the volumes only cover a small part of each scroll, so a random split leaks).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi


def fill_small_label_holes(lab: np.ndarray, max_area: int) -> np.ndarray:
    """Experimental: fill tiny enclosed background holes (<= max_area px) inside label==1, per 2D slice
    along all three axes. Unlabeled (2) voxels are never touched."""
    fg = lab == 1
    out = fg.copy()
    s4 = ndi.generate_binary_structure(2, 1)
    for axis in range(3):
        for i in range(lab.shape[axis]):
            sl = [slice(None)] * 3
            sl[axis] = i
            sl = tuple(sl)
            inv = ~out[sl]
            cc, n = ndi.label(inv, s4)
            if n == 0:
                continue
            sizes = np.bincount(cc.ravel())
            border = np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]]))
            small = sizes <= max_area
            small[0] = False
            small[border] = False
            out[sl] |= small[cc]
    new = lab.copy()
    new[(out) & (lab == 0)] = 1
    return new


def assign_folds(df: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """Greedy balanced group split by scroll_id (falls back to a random split without scroll ids)."""
    rng = np.random.default_rng(seed)
    if "scroll_id" not in df or df["scroll_id"].isna().all():
        f = np.arange(len(df)) % n_folds
        rng.shuffle(f)
        return f
    sizes = df.groupby("scroll_id").size().sort_values(ascending=False)
    load = np.zeros(n_folds)
    fold_of = {}
    for sid, cnt in sizes.items():
        k = int(np.argmin(load))
        fold_of[sid] = k
        load[k] += cnt
    return df["scroll_id"].map(fold_of).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fill-label-holes", type=int, default=0,
                    help="experimental: fill enclosed label holes up to this 2D area (0 = off)")
    ap.add_argument("--limit", type=int, default=0, help="debug: only process N volumes")
    args = ap.parse_args()

    img_dir, lab_dir = args.data_dir / "train_images", args.data_dir / "train_labels"
    (args.cache_dir / "images").mkdir(parents=True, exist_ok=True)
    (args.cache_dir / "labels").mkdir(parents=True, exist_ok=True)

    ids = sorted(p.stem for p in img_dir.glob("*.tif"))
    if args.limit:
        ids = ids[: args.limit]
    meta = None
    csv = args.data_dir / "train.csv"
    if csv.exists():
        meta = pd.read_csv(csv, dtype={"id": str}).set_index("id")

    rows = []
    for k, vid in enumerate(ids):
        lp = lab_dir / f"{vid}.tif"
        if not lp.exists():
            print(f"[skip] no label for {vid}")
            continue
        img = tifffile.imread(img_dir / f"{vid}.tif")
        lab = tifffile.imread(lp).astype(np.uint8)
        if img.shape != lab.shape:
            print(f"[skip] shape mismatch {vid}: {img.shape} vs {lab.shape}")
            continue
        if img.dtype != np.uint8:
            print(f"[warn] {vid}: image dtype {img.dtype}, casting to uint8 after min/max scaling")
            f = img.astype(np.float32)
            img = ((f - f.min()) / max(f.max() - f.min(), 1e-6) * 255).astype(np.uint8)
        if args.fill_label_holes > 0:
            lab = fill_small_label_holes(lab, args.fill_label_holes)
        np.save(args.cache_dir / "images" / f"{vid}.npy", img)
        np.save(args.cache_dir / "labels" / f"{vid}.npy", lab)
        rows.append(dict(
            id=vid,
            scroll_id=(meta.loc[vid, "scroll_id"] if meta is not None and vid in meta.index else np.nan),
            d=img.shape[0], h=img.shape[1], w=img.shape[2],
            mean=float(img.mean()), std=float(img.std() + 1e-6),
            fg_frac=float((lab == 1).mean()), ignore_frac=float((lab == 2).mean()),
        ))
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(ids)} volumes")

    df = pd.DataFrame(rows)
    df["fold"] = assign_folds(df, args.n_folds, args.seed)
    df.to_csv(args.cache_dir / "manifest.csv", index=False)
    print(df.groupby("fold").agg(n=("id", "size"), fg=("fg_frac", "mean"), ign=("ignore_frac", "mean")))
    print(f"wrote {len(df)} volumes to {args.cache_dir}")


if __name__ == "__main__":
    main()
