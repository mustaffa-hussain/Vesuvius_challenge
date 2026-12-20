"""Pool jobs: post-process a cached probability map and score it with the official metric (CPU only)."""
import numpy as np

from metrics import evaluate
from postprocess import DEFAULT_PP, postprocess


def pp_eval_job(args):
    """args = (prob .npy path or array, label .npy path or array, pp dict) -> metrics dict (+ fg voxel count)."""
    prob, label, pp = args
    prob = np.load(prob) if isinstance(prob, str) else prob
    label = np.load(label) if isinstance(label, str) else label
    cfg = dict(DEFAULT_PP)
    cfg.update(pp)
    mask = postprocess(prob.astype(np.float32), **cfg)
    out = evaluate(mask, label)
    out["fg_vox"] = float(mask.sum())
    return out
