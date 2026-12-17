"""Confidence intervals for correlations and slopes between spatially smooth maps.

Pixels of smooth maps are not independent: a regression over 10^5 pixels of two maps that vary over
micrometers carries the information of far fewer samples. Intervals that treat pixels (or small
blocks) as independent are too narrow (docs/findings/verification.md, row 53: 3-4x on the brass
alpha/beta BSD-sum slope).

effective_n      Clifford, Richardson & Hemon (1989) / Dutilleul (1993): n_eff = n / sum_h rho_x(h) rho_y(h),
                 the sum over all 2-D lags h of the product of the two maps' normalized autocorrelations
                 (estimated by FFT over the mask). For white maps n_eff = n.
slope_ci_neff    OLS slope of y on x with a t-interval on n_eff - 2 degrees of freedom; the iid standard
                 error is inflated by sqrt(n / n_eff).
pearson_ci_neff  Fisher-z interval of r with n_eff - 3.
block_bootstrap  percentile interval of any statistic, resampling square spatial blocks with replacement.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def acf2(a: np.ndarray, mask: np.ndarray, max_lag: int | None = None, min_overlap: float = 0.25) -> np.ndarray:
    """Normalized 2-D autocorrelation of `a` over `mask` for lags |dy|, |dx| <= max_lag (center = lag 0).
    Lags whose overlap is < min_overlap x the mask size are set to 0 (too few pairs to estimate)."""
    m = mask & np.isfinite(a)
    z = np.where(m, a - a[m].mean(), 0.0)
    mm = m.astype(float)
    sh = (2 * a.shape[0], 2 * a.shape[1])
    F = np.fft.rfft2(z, s=sh)
    G = np.fft.rfft2(mm, s=sh)
    num = np.fft.irfft2(F * np.conj(F), s=sh)
    den = np.fft.irfft2(G * np.conj(G), s=sh)
    c = np.where(den > max(1.0, min_overlap * m.sum()), num / np.maximum(den, 1.0), 0.0)
    c = np.fft.fftshift(c)
    cy, cx = a.shape[0], a.shape[1]
    L = max_lag if max_lag is not None else min(a.shape) // 2
    c = c[cy - L:cy + L + 1, cx - L:cx + L + 1]
    return c / c[L, L] if c[L, L] > 0 else c


def effective_n(x: np.ndarray, y: np.ndarray, mask: np.ndarray, max_lag: int | None = None, stride: int = 1) -> float:
    """Clifford-Richardson-Hemon effective sample size for correlating maps x and y over mask.
    `stride` subsamples both maps first (cheaper; n_eff is a property of the field, not the sampling)."""
    m = mask & np.isfinite(x) & np.isfinite(y)
    if stride > 1:
        x, y, m = x[::stride, ::stride], y[::stride, ::stride], m[::stride, ::stride]
    n = int(m.sum())
    if n < 3:
        return float("nan")
    ax = acf2(x, m, max_lag)
    ay = acf2(y, m, max_lag)
    s = float(np.sum(ax * ay))
    return float(min(n, max(2.0, n / s))) if s > 0 else float(n)


def slope_ci_neff(x: np.ndarray, y: np.ndarray, n_eff: float, level: float = 0.95) -> dict:
    """OLS slope of y on x (1-D arrays) with a t-interval on n_eff - 2 dof (iid SE x sqrt(n / n_eff))."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = x.size
    A = np.c_[np.ones(n), x]
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ c
    s2 = res @ res / max(n - 2, 1)
    se = math.sqrt(s2 / np.sum((x - x.mean()) ** 2))
    se_eff = se * math.sqrt(n / max(n_eff, 2.0001))
    dof = max(n_eff - 2.0, 1.0)
    t = float(stats.t.ppf(0.5 + level / 2, dof))
    r = float(np.corrcoef(x, y)[0, 1])
    return {"slope": float(c[1]), "intercept": float(c[0]), "ci": [float(c[1] - t * se_eff), float(c[1] + t * se_eff)],
            "se_iid": se, "se_neff": se_eff, "n": int(n), "n_eff": float(n_eff), "r": r, "level": level,
            "method": "OLS, t-interval on Clifford effective n"}


def pearson_ci_neff(r: float, n_eff: float, level: float = 0.95) -> list:
    """Fisher-z interval for a correlation r with n_eff - 3 degrees of freedom."""
    if not np.isfinite(r) or n_eff <= 3:
        return [float("nan"), float("nan")]
    z = math.atanh(max(min(r, 0.999999), -0.999999))
    h = stats.norm.ppf(0.5 + level / 2) / math.sqrt(n_eff - 3)
    return [float(math.tanh(z - h)), float(math.tanh(z + h))]


def block_ids(rows: np.ndarray, cols: np.ndarray, block: int) -> np.ndarray:
    """Integer block id of each (row, col) for square blocks of `block` cells."""
    rows = np.asarray(rows, int) // max(block, 1)
    cols = np.asarray(cols, int) // max(block, 1)
    return rows * (int(cols.max()) + 1 if cols.size else 1) + cols


def block_bootstrap(stat, blocks: np.ndarray, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile interval of stat(index_array) resampling whole blocks (ids per sample) with replacement."""
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    groups = [np.flatnonzero(blocks == b) for b in ub]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ub), len(ub))
        idx = np.concatenate([groups[k] for k in pick])
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    a = (1 - level) / 2
    return {"ci": [float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))] if vals else [float("nan")] * 2,
            "n_blocks": int(len(ub)), "n_boot": int(len(vals))}
