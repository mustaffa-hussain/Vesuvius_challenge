"""Write train/val id lists so every run validates on the same, fixed volumes.

    python make_splits.py --cache-dir /root/Vesuvius/to_delete --out-dir splits

Splits
  legacy_f0.json   train = folds 1-4 (what V2_run1_* were trained on), val = 40 seeded-random volumes of scroll 34117.
                   Use only to rescore the old checkpoints.
  s26002.json      train = every scroll except 26002 (704 volumes, 90%), val = 40 seeded-random volumes of 26002.
                   Default for new experiments: honest held-out-scroll estimate, little training data lost.
  all.json         train = all 786 volumes, val = s26002's val ids (leaky: sanity check only, not for selection).
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "splits")
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    man = pd.read_csv(a.cache_dir / "manifest.csv", dtype={"id": str})
    a.out_dir.mkdir(parents=True, exist_ok=True)

    def sample(df):
        return df.sample(n=min(a.n_val, len(df)), random_state=a.seed)["id"].tolist()

    splits = {
        "legacy_f0": dict(train=man[man.fold != 0]["id"].tolist(), val=sample(man[man.fold == 0])),
        "s26002": dict(train=man[man.scroll_id != 26002]["id"].tolist(), val=sample(man[man.scroll_id == 26002])),
    }
    splits["all"] = dict(train=man["id"].tolist(), val=splits["s26002"]["val"], leaky_val=True)
    for name, sp in splits.items():
        (a.out_dir / f"{name}.json").write_text(json.dumps(sp, indent=1))
        print(f"{name}: train {len(sp['train'])}  val {len(sp['val'])}")


if __name__ == "__main__":
    main()
