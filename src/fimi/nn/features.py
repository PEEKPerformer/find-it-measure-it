"""Gain- and offset-invariant network inputs from four quadrant images (shared by sim and real).

The network never sees raw quadrant levels. Each quadrant is offset-corrected with the nominal
dark offset and flat-fielded by its own median (as `fimi.bsd.quadrant_model` does), which removes
quadrant gains and the beam/detector scale. The fractional residuals r_i = n_i / mean(n) - 1 are
independent of composition to first order; the linear estimator M (2 x 4, from the detector
azimuths, `fimi.bsd.Geometry.M`) rotates them into image axes and 1/K_nom scales them to slope
units. The detector rotation is therefore absorbed before the network, which only has to learn
the nonlinear corrections (saturation, shadowing, leak, composition edges, noise).

Channels (float32, (C, H, W)):
    0 sx_lin   (M r)_x / K_nom      linear slope estimate, dh/dx
    1 sy_lin   (M r)_y / K_nom      dh/dy (y down)
    2 quad     quadrupole mode / K_nom (zero under the 4-quadrant model)
    3 logc     log of the common mode (composition-like brightness, 0 = field median)
    4 lognoise log10 of the expected per-pixel slope noise + 1.5 (from neighbor differences)
    5 valid    1 = all four quadrants finite, 0 = NaN (frame start); NaNs are filled with 1 (no signal)
"""
from __future__ import annotations

import numpy as np

from fimi import bsd

N_INPUT = 6
CHANNELS = ("sx_lin", "sy_lin", "quad", "logc", "lognoise", "valid")


def _robust_sigma(a):
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if a.size else float("nan")


def quadrant_noise(q: np.ndarray) -> np.ndarray:
    """Per-quadrant white-noise sigma (raw units) from vertical neighbor differences (rows are
    scan lines, so fast-axis noise correlation does not enter)."""
    out = []
    for a in q:
        d = a[1:] - a[:-1]
        out.append(_robust_sigma(d) / np.sqrt(2))
    return np.asarray(out)


def prepare_inputs(q: np.ndarray, M: np.ndarray, K_nom: float, offset: float = bsd.VENDOR_SIGNAL_OFFSET,
                   pairs=(("nw", "ne"), ("sw", "se")), medians: np.ndarray | None = None) -> np.ndarray:
    """(4, H, W) quadrants (raw signal, NaN allowed) -> (6, H, W) float32 network input.

    M: (2, 4) slope estimator for unit sensitivity (`bsd.geometry_from_azimuths(az).M` or a fitted
    `Geometry.M`), K_nom: nominal small-slope sensitivity (1/K = the vendor prior gain), offset:
    nominal dark offset. `medians` overrides the per-quadrant flat-field medians (default: the
    median over this array)."""
    q = np.asarray(q, np.float64)
    valid = np.isfinite(q).all(0)
    if medians is None:
        medians = np.array([np.median(a[valid]) for a in q]) if valid.any() else np.ones(4)
    den = np.maximum(medians - offset, 1e-6)
    norm = np.where(valid[None], (q - offset) / den[:, None, None], 1.0)
    m = norm.mean(0)
    msafe = np.where(m > 0.02, m, 0.02)
    r = norm / msafe[None] - 1.0
    s = np.tensordot(M, r, axes=1) / K_nom
    i = {n: k for k, n in enumerate(bsd.QUADRANTS)}
    (a1, a2), (b1, b2) = [(i[x], i[y]) for x, y in pairs]
    n = norm - 1.0
    quad = (n[a1] + n[a2] - n[b1] - n[b2]) / 2 / K_nom
    logc = np.log(msafe)
    sig = quadrant_noise(np.where(valid[None], q, np.nan)) / den          # fractional noise per quadrant
    sig_s = np.sqrt(np.mean(np.sum((M ** 2) * (sig ** 2)[None, :], 1))) / K_nom
    lognoise = np.log10(np.maximum(sig_s / msafe, 1e-4)) + 1.5
    x = np.stack([s[0], s[1], quad, logc, lognoise, valid.astype(float)])
    x[:5] = np.where(valid[None], x[:5], 0.0)
    x[:3] = np.clip(x[:3], -8, 8)
    return x.astype(np.float32)


def sim_inputs(sim_out: dict) -> np.ndarray:
    """Network input for one `fimi.sim.simulate` output, using only what a real user would know
    (nominal offset, nominal K, estimated azimuths)."""
    m = sim_out["meta"]
    M = bsd.geometry_from_azimuths(m["azimuth_deg_est"], "custom").M
    return prepare_inputs(sim_out["quadrants"], M, m["K_nom"], m["offset_nominal"])


def sim_targets(sim_out: dict) -> dict:
    """Training targets: slopes with their mean over valid pixels removed (a field-mean tilt is not
    observable once quadrant gains are unknown), validity mask, cause-of-contrast labels, height."""
    t = sim_out["truth"]
    valid = np.isfinite(sim_out["quadrants"]).all(0)
    sx = t["slope_x"].astype(np.float64); sy = t["slope_y"].astype(np.float64)
    sx = sx - sx[valid].mean(); sy = sy - sy[valid].mean()
    return {"slope": np.stack([sx, sy]).astype(np.float32), "valid": valid.astype(np.float32),
            "cause": t["cause"].astype(np.int64), "height": t["height"].astype(np.float32)}
