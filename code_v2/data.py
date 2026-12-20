"""Random-patch training dataset over the .npy cache written by prepare_data.py."""
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from skimage.morphology import skeletonize
from torch.utils.data import Dataset

SKEL_LABEL = 3   # label value for "surface voxel that lies on the medial surface" (still counts as surface)


def medial_surface(fg: np.ndarray) -> np.ndarray:
    """Approximate medial surface of thin sheets: union of 2D skeletons of every slice along all three axes.
    (3D skeletonize returns curve skeletons, ~2% of a sheet; this keeps ~40%, i.e. the sheet's mid-plane.)"""
    sk = np.zeros_like(fg, dtype=bool)
    for ax in range(3):
        f, s = np.moveaxis(fg, ax, 0), np.moveaxis(sk, ax, 0)
        for i in np.flatnonzero(f.reshape(f.shape[0], -1).any(1)):
            s[i] |= skeletonize(f[i])
    return sk


class PatchDataset(Dataset):
    """Samples random native-resolution patches (no down-scaling: the sheets are only ~2 voxels thick).

    * patches with more than `max_ignore` unlabeled voxels are re-drawn
    * with probability `fg_prob` a patch must contain surface voxels (nnU-Net-style foreground oversampling)
    * patches are returned as uint8 (image, label) + the volume's mean/std; z-scoring / augmentation happen on GPU
    * with_skeleton: surface voxels on the medial surface get label 3 (SKEL_LABEL) for the skeleton-recall loss
    """

    def __init__(self, cache_dir, manifest: pd.DataFrame, patch: Sequence[int], length: int,
                 fg_prob=0.5, max_ignore=0.5, tries=20, with_skeleton=False):
        self.cache = Path(cache_dir)
        self.rows = manifest.reset_index(drop=True)
        self.patch = tuple(int(p) for p in patch)
        self.length, self.fg_prob, self.max_ignore, self.tries = length, fg_prob, max_ignore, tries
        self.with_skeleton = with_skeleton
        self._mm, self._rng = {}, None

    def __len__(self):
        return self.length

    def _generator(self):
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
        return self._rng

    def _open(self, vid):
        if vid not in self._mm:
            self._mm[vid] = (np.load(self.cache / "images" / f"{vid}.npy", mmap_mode="r"),
                             np.load(self.cache / "labels" / f"{vid}.npy", mmap_mode="r"))
            if len(self._mm) > 64:                      # keep the number of open memmaps bounded
                self._mm.pop(next(iter(self._mm)))
        return self._mm[vid]

    def __getitem__(self, _):
        rng = self._generator()
        need_fg = rng.random() < self.fg_prob
        for _try in range(self.tries):
            row = self.rows.iloc[int(rng.integers(len(self.rows)))]
            img, lab = self._open(row["id"])
            sl = []
            for s, p in zip(img.shape, self.patch):
                st = int(rng.integers(0, max(s - p, 0) + 1))
                sl.append(slice(st, st + min(p, s)))
            sl = tuple(sl)
            l = np.asarray(lab[sl])
            if (l == 2).mean() > self.max_ignore:
                continue
            if need_fg and not (l == 1).any():
                continue
            break
        x = np.asarray(img[sl])
        pad = [(0, p - s) for p, s in zip(self.patch, x.shape)]
        if any(b for _, b in pad):                       # volume smaller than the patch
            x = np.pad(x, pad, constant_values=int(round(float(row["mean"]))))
            l = np.pad(l, pad, constant_values=2)
        if self.with_skeleton:
            l = l.copy()
            l[medial_surface(l == 1)] = SKEL_LABEL
        return dict(x=torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0),
                    y=torch.from_numpy(np.ascontiguousarray(l)).unsqueeze(0),
                    mean=torch.tensor(float(row["mean"]), dtype=torch.float32),
                    std=torch.tensor(float(row["std"]), dtype=torch.float32))
