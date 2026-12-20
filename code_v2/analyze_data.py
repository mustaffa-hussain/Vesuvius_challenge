"""Summarise the training set from cache/manifest.csv (run prepare_data.py first).

Prints per-scroll volume counts, surface density, unlabeled fraction and brightness/contrast statistics, and flags
volumes that look like outliers (very little labeled data, unusually low contrast = likely blurry scans).
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=Path, required=True)
    a = p.parse_args()
    df = pd.read_csv(a.cache_dir / "manifest.csv", dtype={"id": str})
    df["vox"] = df.d * df.h * df.w
    df["labeled_frac"] = 1 - df.ignore_frac
    df["surface_in_labeled"] = df.fg_frac / df.labeled_frac.clip(lower=1e-6)
    print(f"{len(df)} volumes, shapes: {df[['d','h','w']].drop_duplicates().values.tolist()[:5]} ...")
    print(f"surface voxels / all voxels      : mean {df.fg_frac.mean():.4f}  (class imbalance ~1:{1/df.fg_frac.mean():.0f})")
    print(f"surface voxels / labeled voxels  : mean {df.surface_in_labeled.mean():.4f}")
    print(f"unlabeled (label 2) fraction     : mean {df.ignore_frac.mean():.3f}  max {df.ignore_frac.max():.3f}")
    if "scroll_id" in df and df.scroll_id.notna().any():
        g = df.groupby("scroll_id").agg(n=("id", "size"), fg=("fg_frac", "mean"), ign=("ignore_frac", "mean"),
                                        mean_int=("mean", "mean"), contrast=("std", "mean"))
        print("\nper scroll:\n", g.round(4).to_string())
    low = df[df["std"] < df["std"].quantile(0.05)]
    print(f"\nlowest-contrast 5% (possible blurry/low-quality scans): {low.id.tolist()[:15]}")
    sparse = df[df.labeled_frac < 0.2]
    print(f"volumes with <20% labeled voxels: {len(sparse)}")
    print("folds:\n", df.groupby("fold").size().to_string())


if __name__ == "__main__":
    main()
