"""Throughput benchmark: model + loss + optimizer step on synthetic patches (no data loading).
    python tools/bench.py --configs 128x2 128x4 128x8 192x2 --channels-last 0 1 --compile 0 1
Prints samples/s and voxels/s (patch^3 * batch / step time) and peak memory."""
import argparse, itertools, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from losses import SurfaceLoss
from network import build_net

ap = argparse.ArgumentParser()
ap.add_argument("--configs", nargs="+", default=["128x2", "128x4", "128x8", "192x2", "192x4"])
ap.add_argument("--channels-last", type=int, nargs="+", default=[0, 1])
ap.add_argument("--compile", type=int, nargs="+", default=[0])
ap.add_argument("--steps", type=int, default=30)
a = ap.parse_args()
torch.backends.cudnn.benchmark = True
crit = SurfaceLoss()
for cfg, cl, comp in itertools.product(a.configs, a.channels_last, a.compile):
    p, b = map(int, cfg.split("x"))
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    net = build_net(dict(deep_supervision=True)).cuda().train()
    if cl:
        net = net.to(memory_format=torch.channels_last_3d)
    fwd = torch.compile(net) if comp else net
    opt = torch.optim.SGD(net.parameters(), lr=1e-3, momentum=0.99, nesterov=True)
    x = torch.randn(b, 1, p, p, p, device="cuda")
    y = (torch.rand(b, 1, p, p, p, device="cuda") < 0.05).to(torch.uint8)
    y[:, :, : p // 4] = 2
    if cl:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    try:
        for i in range(a.steps + 8):
            if i == 8:
                torch.cuda.synchronize(); t = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = fwd(x)
            loss, _ = crit(out, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize(); dt = (time.time() - t) / a.steps
        print(f"patch {p} batch {b} cl={cl} compile={comp}: {dt:.3f}s/step  {b/dt:6.2f} samples/s  "
              f"{b*p**3/dt/1e6:6.1f} Mvox/s  peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"patch {p} batch {b} cl={cl} compile={comp}: OOM", flush=True)
    del net, fwd, opt, x, y
