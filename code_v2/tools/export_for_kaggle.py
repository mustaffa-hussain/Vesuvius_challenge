"""Strip a training checkpoint to what the Kaggle notebook needs (cfg, ema/model weights, patch, iter, val).
    python tools/export_for_kaggle.py runs/final/last.pt kaggle_upload/final_r192.pt
~430 MB instead of ~1.3 GB (no optimizer state, no second copy of the weights)."""
import sys
import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
ema = {k: v.contiguous() for k, v in ck["ema"].items()}       # drop channels-last strides
out = dict(cfg=ck["cfg"], ema=ema, model=ema, patch=ck["patch"], iter=ck.get("iter"), val=ck.get("val", {}))
torch.save(out, dst)
print(f"{src} -> {dst}  (iter {out['iter']}, patch {out['patch']})")
