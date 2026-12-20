"""Competition metric: score = 0.30*TopoScore + 0.35*SurfaceDice@2 + 0.35*VOI_score.

`evaluate` uses the official `topometrics` scorer (Kaggle dataset sohier/vesuvius-metric-resources, built into
/root/Vesuvius/metric) with the exact settings of vesuvius-2025-metric-demo.ipynb. It is ~1 min per 320^3 volume
on one core, so use `evaluate_many` (process pool). `evaluate_proxy` is the old numpy-only stand-in (component-count
ratio instead of Betti matching); it is only used if topometrics cannot be imported.

Convention from the competition: voxels labelled 2 (unlabeled) count as background in both prediction and label.
"""
import numpy as np
from scipy import ndimage as ndi

STRUCT26 = np.ones((3, 3, 3), dtype=bool)
STRUCT6 = ndi.generate_binary_structure(3, 1)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndi.binary_erosion(mask, STRUCT6, border_value=0)


def surface_dice(pred: np.ndarray, gt: np.ndarray, tau: float = 2.0) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() and not gt.any():
        return 1.0
    if not pred.any() or not gt.any():
        return 0.0
    ps, gs = _surface(pred), _surface(gt)
    d_to_g = ndi.distance_transform_edt(~gs)
    d_to_p = ndi.distance_transform_edt(~ps)
    hit = (d_to_g[ps] <= tau).sum() + (d_to_p[gs] <= tau).sum()
    return float(hit / (ps.sum() + gs.sum()))


def _entropy_from_counts(c: np.ndarray, n: float) -> float:
    p = c[c > 0] / n
    return float(-(p * np.log2(p)).sum())


def voi(pred: np.ndarray, gt: np.ndarray):
    """Variation of information (bits) between the 26-connected-component labelings of pred and gt, computed over
    the voxels that are foreground in either mask (the huge background-background cell would otherwise swamp it).
    Returns (voi, split, merge). Perfect agreement -> 0."""
    lp, npred = ndi.label(pred, STRUCT26)
    lg, ngt = ndi.label(gt, STRUCT26)
    union = (lp > 0) | (lg > 0)
    n = float(union.sum())
    if n == 0:
        return 0.0, 0.0, 0.0
    code = lp[union].astype(np.int64) * (ngt + 1) + lg[union].astype(np.int64)
    codes_u, joint_c = np.unique(code, return_counts=True)
    joint_c = joint_c.astype(np.float64)
    p_ids, g_ids = codes_u // (ngt + 1), codes_u % (ngt + 1)
    p_marg = np.bincount(p_ids, weights=joint_c, minlength=npred + 1)
    g_marg = np.bincount(g_ids, weights=joint_c, minlength=ngt + 1)
    h_j = _entropy_from_counts(joint_c, n)
    h_p = _entropy_from_counts(p_marg, n)
    h_g = _entropy_from_counts(g_marg, n)
    split = h_j - h_p   # H(G|P): a gt sheet cut into several predicted pieces
    merge = h_j - h_g   # H(P|G): several gt sheets fused into one predicted piece
    return split + merge, split, merge


def voi_score(pred, gt) -> float:
    return float(1.0 / (1.0 + 0.3 * voi(pred, gt)[0]))


def n_components(mask: np.ndarray) -> int:
    return int(ndi.label(mask, STRUCT26)[1])


def component_agreement(pred, gt) -> float:
    """Crude stand-in for TopoScore: ratio of #components (1 = same count)."""
    a, b = n_components(pred), n_components(gt)
    if a == 0 and b == 0:
        return 1.0
    return float(min(a, b) / max(a, b))


def evaluate_proxy(pred: np.ndarray, label: np.ndarray, tau: float = 2.0) -> dict:
    """pred: binary (D,H,W); label: uint8 with 0/1/2."""
    gt = label == 1
    pred = pred.astype(bool) & (label != 2)   # unlabeled counts as background on both sides
    sd = surface_dice(pred, gt, tau)
    vs = voi_score(pred, gt)
    ca = component_agreement(pred, gt)
    return dict(score=0.30 * ca + 0.35 * sd + 0.35 * vs, topo=ca, surface_dice=sd, voi_score=vs,
                voi_split=float("nan"), voi_merge=float("nan"))


# ----------------------------------------------------------------------------- official scorer
try:
    from topometrics.leaderboard import compute_leaderboard_score
    HAVE_OFFICIAL = True
except Exception:  # pragma: no cover
    HAVE_OFFICIAL = False


def evaluate_official(pred: np.ndarray, label: np.ndarray, tau: float = 2.0) -> dict:
    """Exactly the Kaggle scorer settings (vesuvius-2025-metric-demo.ipynb)."""
    r = compute_leaderboard_score(
        predictions=np.asarray(pred).astype(np.uint8), labels=label, dims=(0, 1, 2), spacing=(1.0, 1.0, 1.0),
        surface_tolerance=tau, voi_connectivity=26, voi_transform="one_over_one_plus", voi_alpha=0.3,
        combine_weights=(0.3, 0.35, 0.35), fg_threshold=None, ignore_label=2, ignore_mask=None)
    return dict(score=float(np.clip(r.score, 0, 1)), topo=float(r.topo.toposcore),
                surface_dice=float(r.surface_dice), voi_score=float(r.voi.voi_score),
                voi_split=float(r.voi.voi_split), voi_merge=float(r.voi.voi_merge))


def evaluate(pred: np.ndarray, label: np.ndarray, tau: float = 2.0, official: bool = True) -> dict:
    """Keys: score, topo, surface_dice, voi_score, voi_split, voi_merge."""
    if official and HAVE_OFFICIAL:
        return evaluate_official(pred, label, tau)
    return evaluate_proxy(pred, label, tau)


def _eval_job(args):
    pred, label = args
    if isinstance(label, (str, bytes)) or hasattr(label, "__fspath__"):
        label = np.load(label)
    return evaluate(pred, label)


_POOL = None


def get_pool(workers: int):
    """A spawn-context pool (safe next to CUDA and DataLoader workers). Reused across calls."""
    global _POOL
    if _POOL is None:
        import multiprocessing as mp
        _POOL = mp.get_context("spawn").Pool(workers, maxtasksperchild=8)
    return _POOL


def evaluate_many(preds, labels, workers: int = 12, async_: bool = False):
    """Score many volumes in parallel (the official scorer is ~1 min/volume single-threaded).
    `labels` may be arrays or .npy paths. Returns a list of dicts (or an AsyncResult if async_)."""
    jobs = list(zip(preds, labels))
    if workers <= 1:
        return [_eval_job(j) for j in jobs]
    pool = get_pool(workers)
    return pool.map_async(_eval_job, jobs, chunksize=1) if async_ else pool.map(_eval_job, jobs, chunksize=1)


def mean_metrics(rows):
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]} if rows else {}
