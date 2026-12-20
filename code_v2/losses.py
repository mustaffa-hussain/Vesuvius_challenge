"""Losses for thin-surface segmentation with an *ignore* label (class 2 = unlabeled).

total = w_bce*BCE + w_dice*SoftDice  (+ w_tversky*Tversky)
        + w_skel*SkeletonRecall      (full-res head only)
        + w_fp*FarFalsePositive      (full-res head only)
Deep-supervision heads get BCE+Dice only. Every term is computed on labeled voxels only (mask `valid`),
including the Dice/Tversky denominators (the baseline let predictions on ignored voxels leak into them).

Labels: 0 background, 1 surface, 2 unlabeled (ignored), 3 surface on the precomputed medial surface (data.py).
If no label 3 is present the skeleton falls back to the soft (clDice-style) skeleton.
Deep-supervision targets (ds_mode="maxpool"): a low-res voxel is surface if any voxel of its block is surface,
background if the whole block is labeled background, ignored otherwise. Strided sub-sampling (ds_mode="stride",
the old behaviour) breaks 2-voxel sheets into dotted fragments at 1/4 and 1/8 resolution.
"""
from typing import Dict, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- soft morphology
def soft_erode(x):
    p1 = -F.max_pool3d(-x, (3, 1, 1), 1, (1, 0, 0))
    p2 = -F.max_pool3d(-x, (1, 3, 1), 1, (0, 1, 0))
    p3 = -F.max_pool3d(-x, (1, 1, 3), 1, (0, 0, 1))
    return torch.min(torch.min(p1, p2), p3)


def soft_dilate(x, k=3):
    return F.max_pool3d(x, k, 1, k // 2)


def soft_skeleton(x, iters=2):
    """clDice-style iterative soft skeleton (3D). For 1.5-2 voxel thick sheets this keeps (almost) the whole sheet
    and only thins the thicker parts, i.e. it is an approximation of the hosts' medial-surface transform."""
    x1 = soft_dilate(soft_erode(x))
    skel = F.relu(x - x1)
    for _ in range(iters):
        x = soft_erode(x)
        x1 = soft_dilate(soft_erode(x))
        delta = F.relu(x - x1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


# ----------------------------------------------------------------------------- masked terms
def masked_bce(logits, t, valid):
    l = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    return (l * valid).sum() / valid.sum().clamp(min=1.0)


def masked_dice(p, t, valid, smooth=1.0):
    inter = (p * t * valid).sum()
    den = (p * valid).sum() + (t * valid).sum()
    return 1.0 - (2 * inter + smooth) / (den + smooth)


def masked_tversky(p, t, valid, alpha=0.7, beta=0.3, smooth=1.0):
    tp = (p * t * valid).sum()
    fn = ((1 - p) * t * valid).sum()
    fp = (p * (1 - t) * valid).sum()
    return 1.0 - (tp + smooth) / (tp + alpha * fn + beta * fp + smooth)


def skeleton_recall(p, skel, valid, smooth=1.0):
    """1 - (sum p on GT skeleton / sum GT skeleton): punishes eroding/missing the thin surface."""
    return 1.0 - ((p * skel * valid).sum() + smooth) / ((skel * valid).sum() + smooth)


def far_fp(p, t, valid, dilate=2):
    """Fraction of predicted mass lying farther than `dilate` voxels from any labeled surface voxel (inside the
    labeled region). Penalises hallucinated sheets and bridges without punishing boundary jitter."""
    near = F.max_pool3d(t, 2 * dilate + 1, 1, dilate)
    far = valid * (1.0 - near)
    return (p * far).sum() / ((p * valid).sum() + 1.0)


def downsample_targets(y: torch.Tensor, f: int, mode: str):
    """y: (B,1,D,H,W) labels -> (t, valid) float tensors at 1/f resolution."""
    if f == 1:
        return (y == 1) | (y == 3), y != 2
    if mode == "stride":
        yi = y[:, :, ::f, ::f, ::f]
        return (yi == 1) | (yi == 3), yi != 2
    fg = ((y == 1) | (y == 3)).float()
    bg = (y == 0).float()
    t = F.max_pool3d(fg, f, f) > 0
    all_bg = -F.max_pool3d(-bg, f, f) > 0
    return t, t | all_bg


# ----------------------------------------------------------------------------- combined loss
class SurfaceLoss:
    def __init__(self, w_bce=1.0, w_dice=1.0, w_skel=0.5, w_fp=0.2, w_tversky=0.0, tversky_alpha=0.7,
                 skel_iters=2, fp_dilate=2, ds_mode="maxpool"):
        self.w_bce, self.w_dice, self.w_skel, self.w_fp, self.w_tversky = w_bce, w_dice, w_skel, w_fp, w_tversky
        self.ds_mode = ds_mode
        self.tversky_alpha, self.skel_iters, self.fp_dilate = tversky_alpha, skel_iters, fp_dilate

    def __call__(self, outputs: Union[torch.Tensor, Sequence[torch.Tensor]], y: torch.Tensor
                 ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """logs are detached 0-d tensors (no GPU sync); convert with float() only when printing."""
        outs = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
        ds_w = [1.0 / (2 ** i) for i in range(len(outs))]
        total, logs = 0.0, {}
        for i, o in enumerate(outs):
            o = o.float()
            f = y.shape[-1] // o.shape[-1]
            t, valid = downsample_targets(y, f, self.ds_mode)
            t, valid = t.float(), valid.float()
            p = torch.sigmoid(o)
            l = self.w_bce * masked_bce(o, t, valid) + self.w_dice * masked_dice(p, t, valid)
            if self.w_tversky > 0:
                l = l + self.w_tversky * masked_tversky(p, t, valid, self.tversky_alpha, 1 - self.tversky_alpha)
            if i == 0:
                logs["bce"] = masked_bce(o, t, valid).detach()
                logs["dice"] = masked_dice(p, t, valid).detach()
                if self.w_skel > 0:
                    with torch.no_grad():
                        if (y == 3).any():
                            skel = (y == 3).float()
                        else:
                            skel = soft_skeleton(t, self.skel_iters) * t
                    ls = skeleton_recall(p, skel, valid)
                    l = l + self.w_skel * ls
                    logs["skel"] = ls.detach()
                if self.w_fp > 0:
                    lf = far_fp(p, t, valid, self.fp_dilate)
                    l = l + self.w_fp * lf
                    logs["fp"] = lf.detach()
            total = total + ds_w[i] * l
        return total / sum(ds_w), logs
