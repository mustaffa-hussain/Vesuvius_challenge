"""nnU-Net-style residual-encoder 3D U-Net in plain PyTorch (no MONAI / nnU-Net dependency).

InstanceNorm + LeakyReLU, residual blocks in the encoder, plain conv blocks in the decoder, transposed-conv
upsampling and deep-supervision heads. One output logit (sigmoid = P(surface)).
Patch sizes must be divisible by 2**(len(features)-1) = 32 for the default config (128/160/192/224/256 are fine).
"""
from typing import Dict, List, Sequence

import torch
import torch.nn as nn

DEFAULT_CFG = dict(in_ch=1, features=(32, 64, 128, 256, 320, 320), blocks=(1, 3, 4, 6, 6, 6),
                   deep_supervision=True, ds_levels=4)


def _norm(c):
    return nn.InstanceNorm3d(c, affine=True, eps=1e-5)


class ConvNormAct(nn.Sequential):
    def __init__(self, i, o, stride=1):
        super().__init__(nn.Conv3d(i, o, 3, stride, 1, bias=False), _norm(o), nn.LeakyReLU(0.01, inplace=True))


class ResBlock(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.c1 = ConvNormAct(i, o, stride)
        self.c2 = nn.Sequential(nn.Conv3d(o, o, 3, 1, 1, bias=False), _norm(o))
        self.skip = (nn.Identity() if (stride == 1 and i == o)
                     else nn.Sequential(nn.Conv3d(i, o, 1, stride, bias=False), _norm(o)))
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.c2(self.c1(x)) + self.skip(x))


class ResEncUNet3D(nn.Module):
    def __init__(self, in_ch=1, features: Sequence[int] = (32, 64, 128, 256, 320, 320),
                 blocks: Sequence[int] = (1, 3, 4, 6, 6, 6), deep_supervision=True, ds_levels=4):
        super().__init__()
        assert len(features) == len(blocks)
        self.features = list(features)
        self.deep_supervision = deep_supervision
        L = len(features)
        # encoder
        self.stem = ConvNormAct(in_ch, features[0])
        enc = []
        for s in range(L):
            layers = []
            for b in range(blocks[s]):
                if s == 0:
                    layers.append(ResBlock(features[0], features[0]))
                else:
                    layers.append(ResBlock(features[s - 1] if b == 0 else features[s], features[s],
                                           stride=2 if b == 0 else 1))
            enc.append(nn.Sequential(*layers))
        self.enc = nn.ModuleList(enc)
        # decoder (stage s -> s-1)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        self.heads = nn.ModuleList()
        for s in range(L - 1, 0, -1):
            self.up.append(nn.ConvTranspose3d(features[s], features[s - 1], 2, 2, bias=False))
            self.dec.append(nn.Sequential(ConvNormAct(2 * features[s - 1], features[s - 1]),
                                          ConvNormAct(features[s - 1], features[s - 1])))
            self.heads.append(nn.Conv3d(features[s - 1], 1, 1))
        self.n_heads_used = min(ds_levels, L - 1) if deep_supervision else 1
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        skips = []
        x = self.stem(x)
        for stage in self.enc:
            x = stage(x)
            skips.append(x)
        x = skips.pop()           # bottleneck
        outs: List[torch.Tensor] = []
        for up, dec, head in zip(self.up, self.dec, self.heads):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
            outs.append(head(x))
        outs = outs[::-1]         # full resolution first
        if self.training and self.deep_supervision:
            return outs[: self.n_heads_used]
        return outs[0]


def build_net(cfg: Dict = None) -> ResEncUNet3D:
    c = dict(DEFAULT_CFG)
    c.update(cfg or {})
    return ResEncUNet3D(**c)
