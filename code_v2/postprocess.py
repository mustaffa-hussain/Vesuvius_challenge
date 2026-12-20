"""Surgical post-processing for surface predictions (numpy / scipy / skimage only).

Order: threshold (optional hysteresis) -> optional watershed split of merged sheets -> drop small components
-> plug tiny 2D holes -> optional binary closing -> optional 3D hole fill.
Every step is optional and tuned on validation volumes (see `infer.py --mode val`).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

STRUCT26 = np.ones((3, 3, 3), dtype=bool)
STRUCT6 = ndi.generate_binary_structure(3, 1)

DEFAULT_PP = dict(thr=0.5, hyst_high=None, min_size=20000, separate=False,
                  sep_high=0.55, sep_seed_min=500, hole_area=0, closing=0, fill_holes=False,
                  thin=0, thin_r=3, thin_sigma=1.5, thin_dil=1)


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 0 or not mask.any():
        return mask
    lab, n = ndi.label(mask, STRUCT26)
    keep = np.bincount(lab.ravel()) >= min_size
    keep[0] = False
    return keep[lab]


def hysteresis(prob: np.ndarray, low: float, high: float) -> np.ndarray:
    """Keep 26-connected components of prob>=low that contain at least one voxel with prob>=high."""
    lab, n = ndi.label(prob >= low, STRUCT26)
    if n == 0:
        return np.zeros(prob.shape, bool)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[prob >= high])] = True
    keep[0] = False
    return keep[lab]


def split_merged_sheets(prob: np.ndarray, mask: np.ndarray, high: float, seed_min: int) -> np.ndarray:
    """Seeded watershed: confident cores (prob>=high) of distinct sheets become markers and the flood is limited to
    `mask`. Voxels that touch (26-neighbourhood) a *different* basin are then removed on both sides, which leaves a
    gap that really disconnects the two sheets under 26-connectivity (a 1-voxel watershed line does not).
    Sheets whose cores are already fused stay fused: this only cuts weak bridges."""
    cores, n = ndi.label((prob >= high) & mask, STRUCT26)
    if n == 0:
        return mask
    keep = np.bincount(cores.ravel()) >= seed_min
    keep[0] = False
    markers = np.where(keep[cores], cores, 0).astype(np.int32)
    if markers.max() == 0:
        return mask
    ws = watershed(-prob, markers=markers, mask=mask)
    big = int(ws.max()) + 1
    mx = ndi.maximum_filter(ws, size=3)
    mn = ndi.minimum_filter(np.where(ws > 0, ws, big), size=3)
    boundary = (ws > 0) & ((mx != ws) | (mn != ws))
    return (ws > 0) & ~boundary


def plug_small_holes_2d(mask: np.ndarray, max_area: int) -> np.ndarray:
    """Fill enclosed background holes of at most `max_area` pixels in every 2D slice along all 3 axes."""
    if max_area <= 0:
        return mask
    out = mask.copy()
    s4 = ndi.generate_binary_structure(2, 1)
    for axis in range(3):
        for i in range(mask.shape[axis]):
            sl = [slice(None)] * 3
            sl[axis] = i
            sl = tuple(sl)
            cc, n = ndi.label(~out[sl], s4)
            if n == 0:
                continue
            sizes = np.bincount(cc.ravel())
            border = np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]]))
            small = sizes <= max_area
            small[0] = False
            small[border] = False
            if small.any():
                out[sl] |= small[cc]
    return out


def thin_mask(prob: np.ndarray, mask: np.ndarray, mode: int, r: int = 3, sigma: float = 1.5, dil: int = 1) -> np.ndarray:
    """Thin over-thick predicted sheets, then re-thicken by `dil` voxels *inside the original mask*.
    mode 1: ridge of the Euclidean distance transform of the mask (medial surface).
    mode 2: 3D non-maximum suppression of the smoothed probability along the local sheet normal (Canny-style)."""
    if mode == 0 or not mask.any():
        return mask
    if mode == 1:
        d = ndi.distance_transform_edt(mask)
        keep = mask & (d >= ndi.maximum_filter(d, size=3))
    else:
        ps = ndi.gaussian_filter(prob.astype(np.float32), sigma)
        g = np.stack(np.gradient(ps), 0)
        idx = np.argwhere(mask)
        gv = g[:, idx[:, 0], idx[:, 1], idx[:, 2]]
        nrm = np.linalg.norm(gv, axis=0)
        n = gv / np.maximum(nrm, 1e-8)
        c = ps[idx[:, 0], idx[:, 1], idx[:, 2]]
        ok = np.ones(len(idx), bool)
        for t in range(1, r + 1):
            for sgn in (1, -1):
                q = (idx.T + sgn * t * n).astype(np.float32)
                ok &= c >= ndi.map_coordinates(ps, q, order=1, mode="nearest") - 1e-6
        ok |= nrm < 1e-6
        keep = np.zeros(mask.shape, bool)
        keep[idx[ok, 0], idx[ok, 1], idx[ok, 2]] = True
    if dil > 0:
        keep = ndi.binary_dilation(keep, STRUCT6, iterations=int(dil)) & mask
    return keep


def postprocess(prob: np.ndarray, thr=0.5, hyst_high=None, min_size=20000, separate=False,
                sep_high=0.55, sep_seed_min=500, hole_area=0, closing=0, fill_holes=False,
                thin=0, thin_r=3, thin_sigma=1.5, thin_dil=1, **_) -> np.ndarray:
    mask = hysteresis(prob, thr, hyst_high) if hyst_high is not None else prob >= thr
    mask = thin_mask(prob, mask, thin, thin_r, thin_sigma, thin_dil)
    if separate:
        mask = split_merged_sheets(prob, mask, sep_high, sep_seed_min)
    mask = remove_small_components(mask, min_size)
    mask = plug_small_holes_2d(mask, hole_area)
    if closing > 0:
        mask = ndi.binary_closing(mask, STRUCT6, iterations=int(closing))
    if fill_holes:
        mask = ndi.binary_fill_holes(mask)
    return mask.astype(np.uint8)
