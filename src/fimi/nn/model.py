"""Fully convolutional U-Net predicting slopes, per-pixel log-variance and cause-of-contrast logits.

Output channels: 0-1 slope (dh/dx, dh/dy, true units), 2-3 log-variance of each slope component,
4.. cause logits (background, topography, composition, both) if n_cause > 0.
Optional auxiliary head (`n_aux` > 0, default 0 = absent, no parameters): a separate 1x1 conv on the
last decoder features, returned only by `forward(x, return_aux=True)` as (out, aux); the default
forward output is unchanged, so inference code never sees it.
Any input size works: `forward` reflect-pads to a multiple of 2**depth and crops back.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGVAR_MIN, LOGVAR_MAX = -14.0, 4.0


def _gn(c):
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)


class Block(nn.Module):
    def __init__(self, cin, cout, dilation=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = _gn(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=dilation, dilation=dilation)
        self.n2 = _gn(cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        y = F.silu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.silu(y + self.skip(x))


class UNet(nn.Module):
    def __init__(self, in_ch: int = 6, widths=(32, 64, 128, 256, 256), n_cause: int = 4, bottleneck_dilations=(1, 2, 4),
                 n_aux: int = 0):
        super().__init__()
        self.widths = tuple(widths); self.n_cause = n_cause; self.in_ch = in_ch; self.n_aux = int(n_aux)
        self.depth = len(widths) - 1
        self.stem = Block(in_ch, widths[0])
        self.down = nn.ModuleList([Block(widths[i], widths[i + 1]) for i in range(self.depth)])
        self.mid = nn.Sequential(*[Block(widths[-1], widths[-1], d) for d in bottleneck_dilations])
        self.up = nn.ModuleList([Block(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(self.depth))])
        self.head = nn.Conv2d(widths[0], 4 + n_cause, 1)
        with torch.no_grad():
            self.head.bias[2:4].fill_(-4.0)          # start with small predicted variance (sigma ~ 0.14)
        if self.n_aux > 0:                           # registered last: n_aux = 0 leaves the state_dict unchanged
            self.aux_head = nn.Conv2d(widths[0], self.n_aux, 1)

    def forward(self, x, return_aux: bool = False):
        H, W = x.shape[-2:]
        m = 2 ** self.depth
        ph, pw = (-H) % m, (-W) % m
        if ph or pw:
            mode = "reflect" if (ph < H and pw < W) else "replicate"
            x = F.pad(x, (0, pw, 0, ph), mode=mode)
        skips = []
        h = self.stem(x)
        for blk in self.down:
            skips.append(h)
            h = blk(F.max_pool2d(h, 2))
        h = self.mid(h)
        for blk in self.up:
            s = skips.pop()
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = blk(torch.cat([h, s], 1))
        out = self.head(h)[..., :H, :W]
        lv = out[:, 2:4].clamp(LOGVAR_MIN, LOGVAR_MAX)
        out = torch.cat([out[:, :2], lv, out[:, 4:]], 1)
        if return_aux:
            aux = self.aux_head(h)[..., :H, :W] if self.n_aux > 0 else None
            return out, aux
        return out


def build_model(cfg: dict) -> UNet:
    m = cfg.get("model", {})
    return UNet(in_ch=m.get("in_ch", 6), widths=tuple(m.get("widths", (32, 64, 128, 256, 256))),
                n_cause=m.get("n_cause", 4), bottleneck_dilations=tuple(m.get("bottleneck_dilations", (1, 2, 4))),
                n_aux=m.get("n_aux", 0))


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
