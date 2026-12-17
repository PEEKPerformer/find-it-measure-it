"""Inference: checkpoint loading, tiled full-frame prediction, variance-weighted integration to
height with sample-based uncertainty propagation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from fimi import bsd
from fimi.nn.model import build_model


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path: str | Path, device="cpu"):
    """-> (model in eval mode, config dict, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, ck["config"], ck


@torch.no_grad()
def predict(model, x: np.ndarray, device="cpu", tile: int = 512, overlap: int = 64) -> np.ndarray:
    """x: (C, H, W) float32 -> (n_out, H, W) float32. Tiles larger frames with linear blending."""
    device = torch.device(device)
    x = np.ascontiguousarray(x, dtype=np.float32)
    C, H, W = x.shape
    if H <= tile and W <= tile:
        return model(torch.from_numpy(x)[None].to(device)).float().cpu().numpy()[0]
    step = tile - overlap
    n_out = 4 + model.n_cause
    acc = np.zeros((n_out, H, W), np.float64); wsum = np.zeros((H, W))
    ramp = np.minimum(np.arange(tile) + 1, overlap) / overlap
    w1 = np.minimum(ramp, ramp[::-1])
    ys = list(range(0, max(H - tile, 0) + 1, step)); xs = list(range(0, max(W - tile, 0) + 1, step))
    if ys[-1] + tile < H: ys.append(H - tile)
    if xs[-1] + tile < W: xs.append(W - tile)
    for y0 in ys:
        for x0 in xs:
            sub = x[:, y0:y0 + tile, x0:x0 + tile]
            o = model(torch.from_numpy(np.ascontiguousarray(sub))[None].to(device)).float().cpu().numpy()[0]
            hh, ww = sub.shape[1:]
            wy = w1[:hh].copy(); wx = w1[:ww].copy()
            if y0 == 0: wy[:overlap] = 1
            if y0 + hh >= H: wy[-overlap:] = 1
            if x0 == 0: wx[:overlap] = 1
            if x0 + ww >= W: wx[-overlap:] = 1
            w = wy[:, None] * wx[None, :]
            acc[:, y0:y0 + hh, x0:x0 + ww] += o * w
            wsum[y0:y0 + hh, x0:x0 + ww] += w
    return (acc / wsum).astype(np.float32)


def split_output(out: np.ndarray) -> dict:
    mu = out[:2].astype(np.float64)
    sigma = np.exp(0.5 * out[2:4].astype(np.float64))
    d = {"slope_x": mu[0], "slope_y": mu[1], "sigma_x": sigma[0], "sigma_y": sigma[1]}
    if out.shape[0] > 4:
        z = out[4:].astype(np.float64)
        z = np.exp(z - z.max(0, keepdims=True))
        d["cause_prob"] = z / z.sum(0, keepdims=True)
    return d


def integration_weights(sigma_x, sigma_y, valid=None) -> np.ndarray:
    """Poisson pixel weights in [0, 1]: inverse predicted variance relative to the median."""
    var = 0.5 * (sigma_x ** 2 + sigma_y ** 2)
    w = np.clip(np.median(var) / var, 0, 1)
    if valid is not None:
        w = np.where(valid, w, 0.0)
    return w


def integrate(pred: dict, pixel_um: float, valid=None, n_samples: int = 16, inflate: float = 1.0, lam: float = 1e-6,
              rng=None, weighted: bool = True) -> dict:
    """Height (um) from predicted slopes with the weighted screened-Poisson integrator of fimi.bsd,
    and its 1-sigma uncertainty from `n_samples` slope fields drawn from the predicted per-pixel
    Gaussians (independent pixels), integrated with the same operator; `inflate` scales the
    result (a factor calibrated on synthetic validation data for the spatial correlation of the
    errors, which independent draws ignore)."""
    sx, sy = pred["slope_x"], pred["slope_y"]
    w = integration_weights(pred["sigma_x"], pred["sigma_y"], valid) if weighted else (
        np.ones_like(sx) if valid is None else valid.astype(float))
    h_fc = bsd.integrate_frankot_chellappa(sx, sy, pixel_um, pixel_um)
    h = bsd.integrate_poisson(sx, sy, w, pixel_um, pixel_um, lam=lam, x0=h_fc)
    out = {"height": h, "weights": w}
    if n_samples > 0:
        rng = rng or np.random.default_rng(0)
        hs = []
        for _ in range(n_samples):
            ex = rng.normal(size=sx.shape) * pred["sigma_x"]; ey = rng.normal(size=sy.shape) * pred["sigma_y"]
            hs.append(bsd.remove_plane(bsd.integrate_poisson(ex, ey, w, pixel_um, pixel_um, lam=lam, rtol=1e-5)))
        var = np.var(np.stack(hs), 0)
        out["height_sd"] = inflate * np.sqrt(ndi.gaussian_filter(var, 2.0))   # smooth the sampling noise of var
        out["n_samples"] = n_samples
    return out
