"""Shared helpers for the independent EDS checks (no fimi.eds import).

Method: Gaussian peak templates with an energy-dependent width, fitted by linear least squares
(fixed shapes, free amplitudes) together with a low-order polynomial background inside a local
energy window. Shapes (centroid offset, width) are fitted once on the summed spectrum, then the
same fixed design matrix is applied to every pixel (so it is one linear estimator per window)."""
import numpy as np
from scipy.optimize import least_squares


def fwhm_ev(E_ev, noise_ev=60.0, fano=0.115):
    return np.sqrt(noise_ev ** 2 + 2.355 ** 2 * 3.71 * fano * E_ev)


def gauss_bins(e, center, fwhm):
    s = fwhm / 2.355
    return np.exp(-0.5 * ((e - center) / s) ** 2) / (s * np.sqrt(2 * np.pi)) * (e[1] - e[0])


def window(e, lo, hi):
    return (e >= lo) & (e <= hi)


def fit_sum(e, spec, lo, hi, lines, npoly=2, free_width=True):
    """Fit summed spectrum in [lo,hi] eV. lines: dict name -> list of (E_eV, rel) (fixed internal ratio
    within a family). A global energy offset and width scale are free. Returns params + templates fn."""
    m = window(e, lo, hi)
    ee, y = e[m], spec[m]
    names = list(lines)

    def design(off, wscale):
        cols = []
        for nm in names:
            t = np.zeros_like(ee)
            for E0, rel in lines[nm]:
                t += rel * gauss_bins(ee, E0 + off, fwhm_ev(E0) * wscale)
            cols.append(t)
        x = (ee - ee.mean()) / (hi - lo)
        for k in range(npoly + 1):
            cols.append(x ** k)
        return np.array(cols).T

    def resid(p):
        D = design(p[0], p[1])
        a, *_ = np.linalg.lstsq(D, y, rcond=None)
        return (D @ a - y) / np.sqrt(np.maximum(y, 1))

    r = least_squares(resid, [0.0, 1.0], bounds=([-40, 0.5], [40, 2.0]) if free_width else ([-40, 0.999], [40, 1.001]))
    D = design(*r.x)
    a, *_ = np.linalg.lstsq(D, y, rcond=None)
    chi2 = float(np.sum(((D @ a - y)) ** 2 / np.maximum(y, 1)) / (y.size - D.shape[1] - 2))
    return {"mask": m, "names": names, "D": D, "amp_sum": dict(zip(names, a[:len(names)])), "offset": r.x[0],
            "wscale": r.x[1], "chi2red": chi2}


def pixel_amplitudes(cube, fit):
    """Apply the fixed design matrix to every pixel: returns dict name -> (ny,nx) net counts (template unit area)
    and the per-pixel Poisson sigma from P diag(mu) P^T with mu = the pixel's fitted model (clipped)."""
    m, D = fit["mask"], fit["D"]
    Y = np.asarray(cube[:, :, m], float).reshape(-1, m.sum())
    P = np.linalg.pinv(D)            # (ncols, nE)
    A = Y @ P.T
    mu = np.clip(A @ D.T, 1e-3, None)
    var = mu @ (P.T ** 2)            # (npix, ncols)
    ny, nx = cube.shape[:2]
    out, sig = {}, {}
    for i, nm in enumerate(fit["names"]):
        out[nm] = A[:, i].reshape(ny, nx)
        sig[nm] = np.sqrt(var[:, i]).reshape(ny, nx)
    return out, sig, A, var, P


def morans_i(z):
    """Rook-neighbor Moran's I on a 2-D map."""
    x = z - z.mean()
    num = np.sum(x[:, 1:] * x[:, :-1]) + np.sum(x[1:, :] * x[:-1, :])
    W = x[:, 1:].size + x[1:, :].size
    return float((x.size / W) * num / np.sum(x ** 2))
