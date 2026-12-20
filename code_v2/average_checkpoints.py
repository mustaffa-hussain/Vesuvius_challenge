"""Average the EMA weights of several checkpoints (same architecture) or interpolate two of them.

    python average_checkpoints.py out.pt a.pt b.pt c.pt            # uniform mean (snapshot averaging)
    python average_checkpoints.py out.pt pre.pt ft.pt --weights 0.5 0.5   # weight-space interpolation
"""
import argparse

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--weights", type=float, nargs="+", default=None)
    p.add_argument("--use", default="ema", choices=["ema", "model"])
    a = p.parse_args()
    w = a.weights or [1.0 / len(a.ckpts)] * len(a.ckpts)
    assert len(w) == len(a.ckpts)
    cks = [torch.load(c, map_location="cpu", weights_only=False) for c in a.ckpts]
    avg = {k: sum(wi * c[a.use][k].float() for wi, c in zip(w, cks)) for k in cks[0][a.use]}
    base = dict(cks[-1])
    base["ema"] = avg
    base["model"] = avg
    base.pop("opt", None)
    torch.save(base, a.out)
    print(f"saved {a.out} (patch {base['patch']})")


if __name__ == "__main__":
    main()
