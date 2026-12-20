"""Sliding-window inference with Gaussian blending and mirror TTA (the nnU-Net recipe)."""
import numpy as np
import torch


def _gaussian(patch, sigma_scale=1.0 / 8):
    axes = []
    for p in patch:
        c = (np.arange(p) - (p - 1) / 2.0)
        axes.append(np.exp(-0.5 * (c / (p * sigma_scale)) ** 2))
    w = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    w = w / w.max()
    return np.maximum(w, 1e-4).astype(np.float32)


def _starts(size, p, step):
    if size <= p:
        return [0]
    n = int(np.ceil((size - p) / step)) + 1
    return sorted(set(int(round(v)) for v in np.linspace(0, size - p, n)))


TTA_SETS = {
    "none": [()],
    "flip4": [(), (2,), (3,), (4,)],
    "flip8": [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)],
}


@torch.no_grad()
def predict_volume(net, vol: np.ndarray, patch, mean=None, std=None, overlap=0.5, tta="flip4",
                   batch_size=2, device="cuda", amp=True) -> np.ndarray:
    """Return the foreground probability map (float32, same shape as `vol`)."""
    net.eval()
    mean = float(vol.mean()) if mean is None else mean
    std = float(vol.std() + 1e-6) if std is None else std
    x = (vol.astype(np.float32) - mean) / std
    orig = x.shape
    pad = [(0, max(p - s, 0)) for p, s in zip(patch, orig)]
    if any(b for _, b in pad):
        x = np.pad(x, pad, constant_values=0.0)
    X = torch.from_numpy(x).to(device)
    shape = X.shape
    step = [max(1, int(p * (1 - overlap))) for p in patch]
    coords = [(a, b, c) for a in _starts(shape[0], patch[0], step[0])
              for b in _starts(shape[1], patch[1], step[1])
              for c in _starts(shape[2], patch[2], step[2])]
    w = torch.from_numpy(_gaussian(patch)).to(device)
    acc = torch.zeros(shape, device=device, dtype=torch.float32)
    wsum = torch.zeros(shape, device=device, dtype=torch.float32)
    flips = TTA_SETS[tta]
    use_amp = amp and str(device).startswith("cuda")
    for i in range(0, len(coords), batch_size):
        cs = coords[i:i + batch_size]
        xb = torch.stack([X[a:a + patch[0], b:b + patch[1], c:c + patch[2]] for a, b, c in cs]).unsqueeze(1)
        pr = torch.zeros_like(xb)
        for dims in flips:
            xin = torch.flip(xb, list(dims)) if dims else xb
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                o = net(xin)
            o = torch.sigmoid(o.float())
            pr += torch.flip(o, list(dims)) if dims else o
        pr = (pr / len(flips)).squeeze(1)
        for (a, b, c), p in zip(cs, pr):
            acc[a:a + patch[0], b:b + patch[1], c:c + patch[2]] += p * w
            wsum[a:a + patch[0], b:b + patch[1], c:c + patch[2]] += w
    prob = (acc / wsum.clamp(min=1e-6))[:orig[0], :orig[1], :orig[2]]
    return prob.cpu().numpy()
