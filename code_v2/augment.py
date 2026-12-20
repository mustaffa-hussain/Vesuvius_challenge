"""GPU augmentations for (image, label) patches. Everything runs on the batch already in VRAM.

x: (B,1,D,H,W) float, z-scored.  y: (B,1,D,H,W) integer labels {0,1,2,3}; padding / out-of-FOV voxels become 2 (ignore).

Defaults are deliberately *mild*: the 7th-place write-up reports that stronger augmentation consistently hurt.
`strength` scales every probability (0 = off, 1 = defaults, 2 = twice as often).
"""
import math

import torch
import torch.nn.functional as F


def gaussian_blur3d(x, sigma):
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (k / sigma) ** 2)
    k = k / k.sum()
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = -1
        pad = [0, 0, 0]
        pad[dim] = r
        x = F.conv3d(x, k.view(shape), padding=tuple(pad))
    return x


class GPUAugment:
    def __init__(self, strength=1.0, rot_deg=15.0, scale=(0.85, 1.15), occlusion_p=0.20):
        self.s, self.rot, self.scale, self.occ = float(strength), rot_deg, scale, occlusion_p

    def _p(self, base):
        return min(1.0, base * self.s)

    def _hit(self, base):
        return bool(torch.rand(1).item() < self._p(base))

    @staticmethod
    def _u(a, b):
        return float(torch.empty(1).uniform_(a, b).item())

    def __call__(self, x, y):
        if self.s <= 0:
            return x, y
        xs, ys = [], []
        for b in range(x.shape[0]):
            xi, yi = self._one(x[b:b + 1], y[b:b + 1])
            xs.append(xi)
            ys.append(yi)
        return torch.cat(xs), torch.cat(ys)

    @torch.no_grad()
    def _one(self, x, y):
        dtype_y = y.dtype
        # ---- spatial -------------------------------------------------------------------------------------
        for ax in (2, 3, 4):                                    # mirror
            if torch.rand(1).item() < 0.5 * min(1.0, self.s):
                x, y = torch.flip(x, [ax]), torch.flip(y, [ax])
        if x.shape[2] == x.shape[3] == x.shape[4] and self._hit(0.3):   # random axis permutation (cube patches)
            perm = torch.randperm(3).tolist()
            x = x.permute(0, 1, *[2 + i for i in perm]).contiguous()
            y = y.permute(0, 1, *[2 + i for i in perm]).contiguous()
        if self._hit(0.25):                                     # small rotation + isotropic scale
            a = [math.radians(self._u(-self.rot, self.rot)) for _ in range(3)]
            sc = self._u(*self.scale)
            cx, sx, cy, sy, cz, sz = math.cos(a[0]), math.sin(a[0]), math.cos(a[1]), math.sin(a[1]), math.cos(a[2]), math.sin(a[2])
            Rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
            Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
            Rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)
            A = (Rz @ Ry @ Rx) / sc
            theta = torch.cat([A, torch.zeros(3, 1)], dim=1).unsqueeze(0).to(x.device)
            grid = F.affine_grid(theta, list(x.shape), align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            yy = F.grid_sample(y.float() + 1.0, grid, mode="nearest", padding_mode="zeros", align_corners=False)
            y = (yy - 1.0).round()
            y[y < 0] = 2                                        # outside the original FOV -> ignore
            y = y.to(dtype_y)
        # ---- intensity (image only) ----------------------------------------------------------------------
        if self._hit(0.15):                                     # blur (simulates out-of-focus scans)
            x = gaussian_blur3d(x, self._u(0.5, 1.5))
        if self._hit(0.10):                                     # low-resolution simulation
            f = self._u(1.5, 2.5)
            size = [max(8, int(s / f)) for s in x.shape[2:]]
            x = F.interpolate(F.interpolate(x, size=size, mode="nearest"), size=x.shape[2:], mode="trilinear",
                              align_corners=False)
        if self._hit(0.30):                                     # gaussian noise
            x = x + torch.randn_like(x) * self._u(0.0, 0.1)
        if self._hit(0.15):                                     # brightness
            x = x * self._u(0.75, 1.25)
        if self._hit(0.15):                                     # contrast
            m = x.mean()
            x = (x - m) * self._u(0.75, 1.25) + m
        if self._hit(0.30):                                     # intensity shift
            x = x + self._u(-0.1, 0.1)
        if self._hit(0.15):                                     # gamma
            lo, hi = x.min(), x.max()
            r = (x - lo) / (hi - lo + 1e-6)
            x = r ** self._u(0.7, 1.5) * (hi - lo) + lo
        if self.occ > 0 and self._hit(self.occ):                # occlusion: 1-3 boxes, labels kept -> learn continuity
            for _ in range(int(torch.randint(1, 4, (1,)).item())):
                sz = [max(4, int(s * self._u(0.1, 0.3))) for s in x.shape[2:]]
                st = [int(torch.randint(0, max(1, s - z + 1), (1,)).item()) for s, z in zip(x.shape[2:], sz)]
                sl = (slice(None), slice(None), *[slice(a, a + z) for a, z in zip(st, sz)])
                x[sl] = torch.randn_like(x[sl]) * 0.1
        return x, y
