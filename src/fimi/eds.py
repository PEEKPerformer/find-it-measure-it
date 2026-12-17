"""EDS spectrum modeling, per-pixel net-intensity maps with Poisson uncertainty, and material
classification for the FusionScope hackathon samples (problem 1.22).

What is here
------------
* ``LINES``: X-ray line table (energy in eV, relative weight within a family). Energies and
  within-subshell weights are the Elam, Ravel & Sieber (2002) values as served by ``xraydb`` 4.6;
  ``tests/test_eds.py`` re-checks them against xraydb when it is installed
  (``uv run --with xraydb pytest tests/test_eds.py``). Cross-subshell weights for L and M
  families are approximate and are refined from the data where it matters.
* A Gaussian detector response with Fano-limited resolution, ``fwhm_eV(E) = sqrt(noise^2 +
  2.355^2 * 3.71 eV * F * E)``, and a two-parameter energy calibration ``E_true = offset + gain *
  E_nominal``, both fitted on sum spectra.
* ``fit_window``: weighted least-squares fit of a spectrum window to line families plus a
  polynomial continuum and optional absorption-edge steps (nonlinear calibration/resolution
  parameters by variable projection).
* ``net_maps``: the same linear model applied to every pixel of a cube. Because the model is
  linear in the amplitudes and the weights are shared, the estimator is a fixed matrix P and the
  Poisson covariance of the amplitudes is ``P diag(mu) P^T`` with ``mu`` the pixel's fitted model.
  Overlaps (Cu K-beta on Zn K-alpha) are handled by fitting both families with fixed line ratios.
* ``ratio_map``: Zn/(Cu+Zn)-type ratios with delta-method errors including the fit covariance.
* ``phase_probability``: 1-D Gaussian mixture with per-pixel measurement error ("extreme
  deconvolution"), giving class posteriors, intrinsic widths and BIC for 1..K components.
* ``outlier_probability``: contaminated-normal model for anomalous pixels (pits, inclusions).
* ``roi_spectrum``, ``compare_rois``: spectra of masks and per-line ROI-vs-reference ratios.
* ``classify(sample, field)``: label map + per-class probability maps + legend on the EDS grid,
  with the stage extent so ``fimi.io.resample`` can put it on any other grid
  (``Classification.to_channel``).

Units: energies in eV, counts are raw detector counts (the cubes are integer-valued).
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy import optimize, special

# --------------------------------------------------------------------------------------------
# Line table
# --------------------------------------------------------------------------------------------
# family -> list of (line label, energy eV, relative weight). K-family weights are the xraydb
# within-K intensities (Ka1, Ka2, Kb1+Kb3 combined). For L/M families the weights within one
# subshell are xraydb's; weights across subshells (e.g. L2/L3) are approximate.
LINES: dict[str, list[tuple[str, float, float]]] = {
    "C_K": [("Ka", 277.0, 1.0)],
    "N_K": [("Ka", 392.4, 1.0)],
    "O_K": [("Ka", 524.9, 1.0)],
    "Ne_K": [("Ka", 848.6, 1.0)],
    "Na_K": [("Ka", 1040.3, 1.0)],
    "Mg_K": [("Ka1", 1253.8, 0.5921), ("Ka2", 1253.4, 0.2972), ("Kb", 1302.0, 0.1105)],
    "Al_K": [("Ka1", 1486.5, 0.5914), ("Ka2", 1486.1, 0.2969), ("Kb", 1557.0, 0.1116)],
    "Si_K": [("Ka1", 1739.8, 0.5907), ("Ka2", 1739.2, 0.2965), ("Kb", 1837.0, 0.1126)],
    "P_K": [("Ka1", 2010.5, 0.5900), ("Ka2", 2009.5, 0.2962), ("Kb", 2139.5, 0.1137)],
    "S_K": [("Ka1", 2309.5, 0.5893), ("Ka2", 2308.4, 0.2958), ("Kb", 2465.0, 0.1148)],
    "Cl_K": [("Ka1", 2622.0, 0.5886), ("Ka2", 2620.0, 0.2955), ("Kb", 2812.0, 0.1158)],
    "K_K": [("Ka1", 3313.8, 0.5872), ("Ka2", 3311.1, 0.2948), ("Kb", 3590.1, 0.1179)],
    "Ca_K": [("Ka1", 3692.3, 0.5865), ("Ka2", 3688.8, 0.2944), ("Kb", 4013.1, 0.1189)],
    "Sc_K": [("Ka1", 4093.3, 0.5858), ("Ka2", 4088.4, 0.2940), ("Kb", 4463.7, 0.1199)],
    "Ti_K": [("Ka1", 4512.2, 0.5846), ("Ka2", 4505.8, 0.2937), ("Kb", 4933.4, 0.1210)],
    "Cr_K": [("Ka1", 5414.9, 0.5824), ("Ka2", 5405.2, 0.2939), ("Kb", 5946.8, 0.1228)],
    "Mn_K": [("Ka1", 5900.3, 0.5813), ("Ka2", 5889.1, 0.2939), ("Kb", 6491.8, 0.1237)],
    "Fe_K": [("Ka1", 6405.2, 0.5803), ("Ka2", 6392.1, 0.2940), ("Kb", 7059.3, 0.1248)],
    "Co_K": [("Ka1", 6930.9, 0.5792), ("Ka2", 6915.8, 0.2941), ("Kb", 7649.1, 0.1257)],
    "Ni_K": [("Ka1", 7480.3, 0.5782), ("Ka2", 7463.0, 0.2942), ("Kb", 8266.8, 0.1266)],
    "Cu_K": [("Ka1", 8046.3, 0.5771), ("Ka2", 8026.7, 0.2943), ("Kb", 8903.9, 0.1275)],
    "Zn_K": [("Ka1", 8637.2, 0.5761), ("Ka2", 8614.1, 0.2944), ("Kb", 9570.4, 0.1284)],
    "Nb_K": [("Ka1", 16615.0, 0.5524), ("Ka2", 16521.0, 0.2891), ("Kb", 18625.4, 0.1569)],
    # L families. Within-L3 weights (La1+La2, Ll) from xraydb; L2 lines (Lb1, Ln) scaled by an
    # approximate L2/L3 factor (refined from data for Cu and Zn by fitting *_L3 and *_L2 apart).
    "Cu_L3": [("La", 927.7, 0.9326), ("Ll", 810.2, 0.0673)],
    "Cu_L2": [("Lb1", 947.3, 0.9338), ("Ln", 829.8, 0.0662)],
    "Zn_L3": [("La", 1011.7, 0.9383), ("Ll", 882.0, 0.0617)],
    "Zn_L2": [("Lb1", 1034.7, 0.9361), ("Ln", 905.1, 0.0639)],
    "Sn_L": [("La", 3444.1, 0.84), ("Lb1", 3662.8, 0.40), ("Lb2", 3904.1, 0.10), ("Lg1", 4131.1, 0.04),
             ("Ll", 3044.3, 0.03)],
    "Nb_L": [("La", 2168.7, 0.86), ("Lb1", 2260.0, 0.45), ("Lb3", 2337.4, 0.05), ("Lg", 2462.0, 0.02),
             ("Ll", 1904.4, 0.04)],
    "Rh_L": [("La", 2696.8, 0.80), ("Lb1", 2834.1, 0.40), ("Ll", 2375.9, 0.03)],
    "Xe_L": [("La", 4109.6, 0.74), ("Lb1", 4418.0, 0.40), ("Lb2", 4716.5, 0.14)],
    "Pb_L": [("La", 10551.0, 0.68), ("Lb1", 12614.0, 0.40), ("Lb2", 12600.7, 0.17), ("Ll", 9184.0, 0.04)],
    "Ta_L": [("La", 8146.0, 0.72), ("Lb1", 9343.0, 0.40), ("Lb2", 9643.1, 0.16)],
    # M families (approximate weights)
    "Pb_M": [("Ma", 2342.3, 1.0), ("Mb", 2444.3, 0.6), ("Mg", 2653.8, 0.05)],
    "Ta_M": [("Ma", 1711.5, 1.0), ("Mb", 1769.5, 0.6), ("Mg", 1967.6, 0.05)],
}

# K-shell critical excitation energies (eV) and fluorescence yields (xraydb 4.6), atomic weights
EDGE_K = {"Si": 1839.0, "Cu": 8979.0, "Zn": 9659.0}
OMEGA_K = {"Cu": 0.4411, "Zn": 0.4694}
ATOMIC_WEIGHT = {"Cu": 63.546, "Zn": 65.38}
SI_KA = 1739.6          # weighted Si K-alpha, for escape peaks of a Si detector
SI_PAIR_EV = 3.71       # eV per electron-hole pair in Si (used only through the Fano product)


def escape_family(parent: str, name: str | None = None) -> str:
    """Register (once) and return the name of the Si-escape family of `parent` (K-alpha lines only)."""
    name = name or f"esc_{parent}"
    if name not in LINES:
        LINES[name] = [(f"esc {lab}", e - SI_KA, w) for lab, e, w in LINES[parent] if lab.startswith("Ka")]
    return name


def sum_family(a: str, b: str, name: str | None = None) -> str:
    """Register (once) and return a pile-up (sum) peak family of the strongest lines of a and b."""
    name = name or f"sum_{a}+{b}"
    if name not in LINES:
        ea = _family_centroid(a, alpha_only=True)
        eb = _family_centroid(b, alpha_only=True)
        LINES[name] = [("sum", ea + eb, 1.0)]
    return name


def _family_centroid(fam: str, alpha_only: bool = False) -> float:
    ls = [(e, w) for lab, e, w in LINES[fam] if not alpha_only or lab.startswith(("Ka", "La", "Ma"))] or \
         [(e, w) for _, e, w in LINES[fam]]
    e, w = np.array(ls).T
    return float((e * w).sum() / w.sum())


# --------------------------------------------------------------------------------------------
# Detector response
# --------------------------------------------------------------------------------------------
@dataclass
class Calibration:
    offset: float = 0.0      # eV, E_true = offset + gain * E_nominal
    gain: float = 1.0
    noise: float = 50.0      # eV FWHM electronic noise
    fano: float = 0.115

    def fwhm(self, e_true):
        return np.sqrt(self.noise ** 2 + 2.3548 ** 2 * SI_PAIR_EV * self.fano * np.asarray(e_true, float))

    def sigma(self, e_true):
        return self.fwhm(e_true) / 2.3548

    def to_nominal(self, e_true):
        return (np.asarray(e_true, float) - self.offset) / self.gain

    def as_dict(self):
        return {"offset_eV": self.offset, "gain": self.gain, "noise_fwhm_eV": self.noise, "fano": self.fano,
                "fwhm_at_CuKa_eV": float(self.fwhm(8041.0)), "fwhm_at_MnKa_eV": float(self.fwhm(5895.0)),
                "fwhm_at_CuLa_eV": float(self.fwhm(928.0))}


def _bin_edges(energy: np.ndarray) -> np.ndarray:
    d = np.diff(energy)
    return np.concatenate([[energy[0] - d[0] / 2], energy[:-1] + d / 2, [energy[-1] + d[-1] / 2]])


def gaussian_bins(energy: np.ndarray, center_nominal: float, sigma_nominal: float) -> np.ndarray:
    """Unit-area Gaussian integrated over the bins of `energy` (bin centers)."""
    ed = _bin_edges(energy)
    z = (ed - center_nominal) / (np.sqrt(2) * sigma_nominal)
    return 0.5 * np.diff(special.erf(z))


def family_template(energy: np.ndarray, fam: str | list, calib: Calibration, shift_eV: float = 0.0) -> np.ndarray:
    """Expected counts per bin for one count in family `fam` (list of (label, E, w) or LINES key)."""
    lines = LINES[fam] if isinstance(fam, str) else fam
    w = np.array([l[2] for l in lines], float)
    w = w / w.sum()
    out = np.zeros(len(energy))
    for (_, e, _), wi in zip(lines, w):
        et = e + shift_eV
        out += wi * gaussian_bins(energy, calib.to_nominal(et), calib.sigma(et) / calib.gain)
    return out


def tail_template(energy: np.ndarray, e_line: float, calib: Calibration, beta_eV: float = 60.0) -> np.ndarray:
    """Unit-area low-energy exponential tail (incomplete charge collection), Gaussian-convolved."""
    e0 = calib.to_nominal(e_line)
    s = calib.sigma(e_line) / calib.gain
    x = energy - e0
    arg = x / (np.sqrt(2) * s) + s / (np.sqrt(2) * beta_eV)
    t = np.exp(np.clip(x / beta_eV + s ** 2 / (2 * beta_eV ** 2), -700, 50)) * special.erfc(arg)
    return t / max(t.sum(), 1e-300)


def shelf_template(energy: np.ndarray, e_line: float, calib: Calibration, e_min: float = 150.0) -> np.ndarray:
    """Unit-area flat shelf from e_min up to the line (Gaussian-smoothed upper edge)."""
    e0 = calib.to_nominal(e_line)
    s = calib.sigma(e_line) / calib.gain
    t = 0.5 * special.erfc((energy - e0) / (np.sqrt(2) * s)) * (energy >= e_min)
    return t / max(t.sum(), 1e-300)


def edge_step(energy: np.ndarray, e_edge: float, calib: Calibration) -> np.ndarray:
    """Smoothed unit step rising above an absorption edge (multiply by a negative amplitude for a drop)."""
    en = calib.to_nominal(e_edge)
    s = calib.sigma(e_edge) / calib.gain
    return 0.5 * special.erfc((en - energy) / (np.sqrt(2) * s))


# --------------------------------------------------------------------------------------------
# Window fits (sum spectra) and per-pixel linear fits (cubes)
# --------------------------------------------------------------------------------------------
@dataclass
class WindowModel:
    families: list            # family names (or ("name", lines) tuples)
    window: tuple             # (E_lo, E_hi) in nominal eV
    bg_order: int = 2
    edges: tuple = ()         # absorption edges (true eV) modeled as continuum steps
    edge_slopes: bool = False # add a linear term above each edge
    ratios: dict = dc_field(default_factory=dict)  # merged families: {"Cu_L": (("Cu_L3", 1.0), ("Cu_L2", r))}

    def fam_names(self):
        return [f if isinstance(f, str) else f[0] for f in self.families]


def _fam_lines(f):
    if isinstance(f, str):
        return LINES[f]
    return f[1]


def design(energy: np.ndarray, model: WindowModel, calib: Calibration):
    """Design matrix (n_bins_in_window, n_params) and the window selector.

    A family is a LINES key, a (name, [(label, E, w), ...]) tuple, or (name, template) where
    template is an array over the full energy axis (a precomputed response, e.g. Gaussian + tail),
    or (name, callable(energy_window, calib) -> array)."""
    sel = (energy >= model.window[0]) & (energy <= model.window[1])
    E = energy[sel]
    cols, names = [], []
    for f in model.families:
        name = f if isinstance(f, str) else f[0]
        if name in model.ratios:
            t = sum(r * family_template(E, sub, calib) for sub, r in model.ratios[name])
            t = t / sum(r for _, r in model.ratios[name])
        elif not isinstance(f, str) and isinstance(f[1], np.ndarray):
            t = np.asarray(f[1], float)[sel]
        elif not isinstance(f, str) and callable(f[1]):
            t = f[1](E, calib)
        else:
            t = family_template(E, _fam_lines(f), calib)
        cols.append(t)
        names.append(name)
    x = (E - E.mean()) / max(np.ptp(E) / 2, 1.0)
    for k in range(model.bg_order + 1):
        cols.append(x ** k)
        names.append(f"bg{k}")
    for e in model.edges:
        st = edge_step(E, e, calib)
        cols.append(st)
        names.append(f"edge{e:.0f}")
        if model.edge_slopes:
            cols.append(st * (x - (calib.to_nominal(e) - E.mean()) / max(np.ptp(E) / 2, 1.0)))
            names.append(f"edge{e:.0f}_slope")
    return np.column_stack(cols), sel, names


def _wls(A, y, w):
    Aw = A * w[:, None]
    M = A.T @ Aw
    Minv = np.linalg.pinv(M)
    coef = Minv @ (Aw.T @ y)
    return coef, Minv


@dataclass
class FitResult:
    names: list
    coef: np.ndarray
    sigma: np.ndarray          # statistical (Poisson) 1-sigma
    sigma_scaled: np.ndarray   # scaled by sqrt(reduced chi2) when > 1 (model-error inflation)
    chi2_red: float
    model: np.ndarray          # in-window model
    energy: np.ndarray         # in-window energies (nominal)
    data: np.ndarray
    calib: Calibration
    components: dict           # name -> in-window component curve

    def amp(self, name):
        i = self.names.index(name)
        return float(self.coef[i]), float(self.sigma_scaled[i])


def fit_window(spec: np.ndarray, energy: np.ndarray, model: WindowModel, calib: Calibration,
               free: tuple = (), bounds: dict | None = None) -> tuple[FitResult, Calibration]:
    """Fit one spectrum window. Linear amplitudes by WLS (Poisson weights from the model, iterated);
    optional nonlinear refinement of calibration parameters listed in `free`
    (subset of "offset", "gain", "noise", "fano") by variable projection."""
    spec = np.asarray(spec, float)
    bounds = bounds or {}
    default_b = {"offset": (-60, 60), "gain": (0.98, 1.02), "noise": (5, 150), "fano": (0.05, 0.25)}

    def solve(c: Calibration, n_iter=3):
        A, sel, names = design(energy, model, c)
        y = spec[sel]
        w = 1.0 / np.maximum(y, 1.0)
        for _ in range(n_iter):
            coef, Minv = _wls(A, y, w)
            mu = A @ coef
            w = 1.0 / np.maximum(mu, 1.0)
        return A, sel, names, y, coef, Minv, mu, w

    if free:
        p0 = np.array([getattr(calib, k) for k in free])
        lo = np.array([bounds.get(k, default_b[k])[0] for k in free])
        hi = np.array([bounds.get(k, default_b[k])[1] for k in free])

        def resid(p):
            c = Calibration(**{**calib.__dict__, **dict(zip(free, p))})
            A, sel, names, y, coef, Minv, mu, w = solve(c, n_iter=2)
            return (y - mu) * np.sqrt(w)

        r = optimize.least_squares(resid, p0, bounds=(lo, hi), x_scale="jac")
        calib = Calibration(**{**calib.__dict__, **dict(zip(free, r.x))})
    A, sel, names, y, coef, Minv, mu, w = solve(calib)
    # Poisson covariance of the WLS estimator with variance = model
    P = Minv @ (A * w[:, None]).T
    cov = (P * np.maximum(mu, 1e-9)[None, :]) @ P.T
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    dof = max(len(y) - len(coef) - len(free), 1)
    chi2r = float(((y - mu) ** 2 / np.maximum(mu, 1.0)).sum() / dof)
    comps = {n: A[:, i] * coef[i] for i, n in enumerate(names)}
    return FitResult(names, coef, sig, sig * max(1.0, np.sqrt(chi2r)), chi2r, mu, energy[sel], y, calib, comps), calib


def fit_free_peak(spec, energy, window, calib: Calibration, e0: float, bg_order=1, fixed_lines=(), edges=()):
    """Single Gaussian with free centroid (and width fixed by the resolution model) on a polynomial
    background, plus any `fixed_lines` families. Returns (centroid_eV, centroid_sigma_eV, amp, amp_sigma, chi2r)."""
    spec = np.asarray(spec, float)

    def run(e):
        m = WindowModel([("free", [("x", e, 1.0)])] + list(fixed_lines), window, bg_order, edges)
        fr, _ = fit_window(spec, energy, m, calib)
        return fr

    def obj(e):
        fr = run(float(e[0]))
        return (fr.data - fr.model) / np.sqrt(np.maximum(fr.model, 1.0))

    r = optimize.least_squares(obj, [e0], bounds=([window[0]], [window[1]]))
    fr = run(float(r.x[0]))
    J = r.jac
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, fr.chi2_red)
        esig = float(np.sqrt(cov[0, 0]))
    except np.linalg.LinAlgError:
        esig = np.nan
    a, s = fr.amp("free")
    return float(r.x[0]), esig, a, s, fr.chi2_red


@dataclass
class NetMaps:
    names: list                # family names, order of `net`
    net: dict                  # name -> (H, W) net counts (total counts in all lines of the family)
    sigma: dict                # name -> (H, W) 1-sigma Poisson
    cov: np.ndarray            # (H, W, F, F) covariance of family amplitudes
    chi2_red: np.ndarray       # (H, W) Pearson chi2 / dof of each pixel's fit
    background: dict           # bg/edge coefficient maps
    model: WindowModel
    calib: Calibration
    P: np.ndarray              # estimator matrix (n_params, n_bins)

    def covariance(self, a: str, b: str) -> np.ndarray:
        return self.cov[..., self.names.index(a), self.names.index(b)]


def net_maps(cube, energy: np.ndarray, families, window, calib: Calibration | None = None, *, bg_order: int = 2,
             edges=(), ratios: dict | None = None, weights: np.ndarray | None = None, chunk_rows: int = 15,
             var_model: str = "pixel", weight_floor: float = 0.0) -> NetMaps:
    """Per-pixel net intensities of line `families` in `window` with Poisson uncertainties.

    Every pixel spectrum y (n_bins) is fitted as y = A @ theta, where A holds unit-area family
    templates (fixed line ratios, so overlapping families are separated) and a polynomial continuum
    (+ edge steps). The weights are shared by all pixels (default: 1 / mean spectrum), so
    theta = P y with a fixed P, the estimate is unbiased, and its covariance under Poisson noise is
    P diag(mu) P^T with mu = A theta (the pixel's own fitted expectation, floored at 1e-3).
    At ~1 count per pixel in the window that plug-in is noisy; ``var_model="mean"`` uses the
    field-mean spectrum for mu instead (exact for a homogeneous field, the right null for "is
    there structure?"). ``weight_floor`` (fraction of the window's median mean count) stops bins
    with almost no counts (detector cut-off) from getting huge weights.
    `cube` may be a memory map; it is read `chunk_rows` rows at a time."""
    calib = calib or Calibration()
    model = WindowModel(list(families), tuple(window), bg_order, tuple(edges), ratios=ratios or {})
    A, sel, names = design(energy, model, calib)
    idx = np.flatnonzero(sel)
    i0, i1 = idx[0], idx[-1] + 1
    H, W = cube.shape[:2]
    mean = np.zeros(i1 - i0)
    for r in range(0, H, chunk_rows):
        mean += np.asarray(cube[r:r + chunk_rows, :, i0:i1], float).sum(axis=(0, 1))
    mean /= H * W
    if weights is None:
        weights = 1.0 / np.maximum(mean, max(1e-3, weight_floor * float(np.median(mean))))
    _, Minv = _wls(A, np.zeros(len(idx)), weights)
    P = Minv @ (A * weights[:, None]).T                      # (K, nb)
    K = A.shape[1]
    F = len(model.families)
    coef = np.zeros((H, W, K))
    cov = np.zeros((H, W, F, F))
    chi2 = np.zeros((H, W))
    PP = np.einsum("kj,lj->jkl", P[:F], P[:F]).reshape(len(idx), F * F)
    for r in range(0, H, chunk_rows):
        Y = np.asarray(cube[r:r + chunk_rows, :, i0:i1], float)
        h = Y.shape[0]
        Yf = Y.reshape(h * W, -1)
        th = Yf @ P.T
        mu = np.maximum(th @ A.T, 1e-3)
        coef[r:r + h] = th.reshape(h, W, K)
        mu_var = mu if var_model == "pixel" else np.broadcast_to(np.maximum(mean, 1e-6), mu.shape)
        cov[r:r + h] = (mu_var @ PP).reshape(h, W, F, F)
        chi2[r:r + h] = (((Yf - mu) ** 2 / mu).sum(axis=1) / max(len(idx) - K, 1)).reshape(h, W)
    fams = names[:F]
    net = {n: coef[..., i] for i, n in enumerate(fams)}
    sig = {n: np.sqrt(np.clip(cov[..., i, i], 0, None)) for i, n in enumerate(fams)}
    bg = {n: coef[..., F + j] for j, n in enumerate(names[F:])}
    return NetMaps(fams, net, sig, cov, chi2, bg, model, calib, P)


def ratio_map(nm: NetMaps, num: str, den: tuple[str, ...]):
    """r = net[num] / sum(net[den]) and its 1-sigma from the full amplitude covariance.
    `num` must be one of `den` or independent of them (both handled by the gradient)."""
    names = nm.names
    S = sum(nm.net[d] for d in den)
    a = nm.net[num]
    r = a / S
    grad = np.zeros(nm.cov.shape[:-1])
    for i, n in enumerate(names):
        g = 0.0
        if n == num:
            g = g + 1.0 / S
        if n in den:
            g = g - a / S ** 2
        grad[..., i] = g
    var = np.einsum("...i,...ij,...j->...", grad, nm.cov, grad)
    return r, np.sqrt(np.clip(var, 0, None))


def window_sum(cube, energy, lo, hi, chunk_rows=15):
    """Plain integrated counts in [lo, hi) for every pixel (no background subtraction)."""
    i0, i1 = np.searchsorted(energy, [lo, hi])
    H = cube.shape[0]
    out = np.zeros(cube.shape[:2])
    for r in range(0, H, chunk_rows):
        out[r:r + chunk_rows] = np.asarray(cube[r:r + chunk_rows, :, i0:i1], float).sum(axis=2)
    return out


def total_counts(cube, chunk_rows=15):
    return window_sum(cube, np.arange(cube.shape[2]), 0, cube.shape[2], chunk_rows)


# --------------------------------------------------------------------------------------------
# Mixtures with per-pixel measurement error
# --------------------------------------------------------------------------------------------
@dataclass
class PhaseModel:
    means: np.ndarray        # (K,)
    sds: np.ndarray          # (K,) intrinsic (deconvolved) standard deviations
    weights: np.ndarray      # (K,)
    posterior: np.ndarray    # (N, K) for the input pixels
    loglik: float
    bic: float
    n: int

    def as_dict(self):
        return {"means": self.means.tolist(), "intrinsic_sd": self.sds.tolist(), "weights": self.weights.tolist(),
                "loglik": self.loglik, "bic": self.bic, "n": self.n}


def _xd_em(x, s2, K, max_iter=2000, tol=1e-9, seed=0):
    rng = np.random.default_rng(seed)
    q = np.quantile(x, np.linspace(0.15, 0.85, K)) if K > 1 else np.array([np.median(x)])
    mu = q + rng.normal(0, 1e-6, K)
    v = np.full(K, max(np.var(x) / K - np.mean(s2), np.var(x) * 1e-3))
    pi = np.full(K, 1.0 / K)
    ll_old = -np.inf
    for _ in range(max_iter):
        V = v[None, :] + s2[:, None]
        logp = -0.5 * (np.log(2 * np.pi * V) + (x[:, None] - mu[None, :]) ** 2 / V) + np.log(pi)[None, :]
        lse = special.logsumexp(logp, axis=1)
        r = np.exp(logp - lse[:, None])
        ll = lse.sum()
        nk = r.sum(axis=0) + 1e-12
        b = mu[None, :] + v[None, :] / V * (x[:, None] - mu[None, :])
        B = v[None, :] - v[None, :] ** 2 / V
        mu = (r * b).sum(axis=0) / nk
        v = np.maximum((r * ((mu[None, :] - b) ** 2 + B)).sum(axis=0) / nk, 1e-12)
        pi = nk / nk.sum()
        if ll - ll_old < tol * abs(ll):
            break
        ll_old = ll
    o = np.argsort(mu)
    V = v[None, :] + s2[:, None]
    logp = -0.5 * (np.log(2 * np.pi * V) + (x[:, None] - mu[None, :]) ** 2 / V) + np.log(pi)[None, :]
    lse = special.logsumexp(logp, axis=1)
    post = np.exp(logp - lse[:, None])
    return mu[o], np.sqrt(v[o]), pi[o], post[:, o], float(lse.sum())


def phase_probability(x: np.ndarray, sigma: np.ndarray, n_components: int = 2, mask: np.ndarray | None = None,
                      n_init: int = 4) -> PhaseModel:
    """Fit x_i ~ sum_k pi_k N(mu_k, s_k^2 + sigma_i^2) by EM (Bovy, Hogg & Roweis 2011, 1-D case).

    `sigma` is each pixel's measurement error, so s_k is the intrinsic spread of a phase after
    removing counting noise. Returns posteriors for every pixel of `x` (pixels outside `mask` get
    posteriors computed from the fitted model but do not influence the fit)."""
    xf, sf = np.ravel(x).astype(float), np.ravel(sigma).astype(float)
    m = np.isfinite(xf) & np.isfinite(sf) & (sf > 0)
    if mask is not None:
        m &= np.ravel(mask)
    best = None
    for seed in range(n_init):
        res = _xd_em(xf[m], sf[m] ** 2, n_components, seed=seed)
        if best is None or res[4] > best[4]:
            best = res
    mu, sd, pi, _, ll = best
    k_par = 3 * n_components - 1
    bic = -2 * ll + k_par * np.log(m.sum())
    V = sd[None, :] ** 2 + np.where(np.isfinite(sf), sf, np.nan)[:, None] ** 2
    logp = -0.5 * (np.log(2 * np.pi * V) + (xf[:, None] - mu[None, :]) ** 2 / V) + np.log(pi)[None, :]
    post = np.exp(logp - special.logsumexp(logp, axis=1)[:, None])
    return PhaseModel(mu, sd, pi, post.reshape(np.shape(x) + (n_components,)), ll, float(bic), int(m.sum()))


def outlier_probability(z: np.ndarray, mask: np.ndarray | None = None, one_sided: str | None = "low",
                        max_iter=500):
    """Contaminated-normal model for standardized residuals z: (1-eps) N(0,1) + eps * U(z range).
    Returns (p_outlier map, eps). one_sided='low' only lets negative excursions be outliers."""
    zf = np.ravel(z).astype(float)
    m = np.isfinite(zf) if mask is None else (np.isfinite(zf) & np.ravel(mask))
    zr = zf[m]
    lo, hi = np.min(zr), np.max(zr)
    if one_sided == "low":
        hi = 0.0
    elif one_sided == "high":
        lo = 0.0
    width = max(hi - lo, 1e-6)
    eps = 0.01
    for _ in range(max_iter):
        f0 = (1 - eps) * np.exp(-0.5 * zr ** 2) / np.sqrt(2 * np.pi)
        f1 = eps * ((zr >= lo) & (zr <= hi)) / width
        r = f1 / (f0 + f1 + 1e-300)
        new = float(np.clip(r.mean(), 1e-6, 0.5))
        if abs(new - eps) < 1e-9:
            break
        eps = new
    f0 = (1 - eps) * np.exp(-0.5 * zf ** 2) / np.sqrt(2 * np.pi)
    f1 = eps * ((zf >= lo) & (zf <= hi)) / width
    p = f1 / (f0 + f1 + 1e-300)
    return p.reshape(np.shape(z)), eps


def pooling_requirement(delta: float, sigma1: float, intrinsic: float = 0.0, k_sigma: float = 2.0):
    """Pixels to pool so that two classes with mean difference `delta` are separated.

    Returns dict with
      n_sep: N such that delta >= k * sigma_N (class means k standard errors apart),
      n_call: N such that delta/2 >= k * sigma_N (a pooled region is assigned at k sigma from the
              decision midpoint, i.e. misclassification <= 2.3 % for k=2).
    sigma_N = sqrt(sigma1^2/N + intrinsic^2); if intrinsic >= delta/(2k) no N suffices (inf)."""
    out = {}
    for key, target in (("n_sep", delta / k_sigma), ("n_call", delta / (2 * k_sigma))):
        rem = target ** 2 - intrinsic ** 2
        out[key] = float(np.inf) if rem <= 0 else float(max(1.0, sigma1 ** 2 / rem))
    return out


# --------------------------------------------------------------------------------------------
# ROI spectra
# --------------------------------------------------------------------------------------------
def roi_spectrum(cube, mask: np.ndarray, chunk_rows: int = 15):
    """Summed spectrum over mask pixels; returns (spectrum, n_pixels)."""
    mask = np.asarray(mask, bool)
    out = np.zeros(cube.shape[2])
    for r in range(0, cube.shape[0], chunk_rows):
        mm = mask[r:r + chunk_rows]
        if mm.any():
            out += np.asarray(cube[r:r + chunk_rows], float)[mm].sum(axis=0)
    return out, int(mask.sum())


def compare_rois(spec_a, n_a, spec_b, n_b, energy, models: dict, calib: Calibration):
    """Per-pixel net counts of each family in ROI a vs ROI b and their ratio.

    models: {label: (WindowModel, family_name)}. Ratio errors use the statistical (Poisson) sigmas
    scaled by sqrt(chi2_red) of each fit."""
    rows = []
    for label, (wm, fam) in models.items():
        fa, _ = fit_window(spec_a, energy, wm, calib)
        fb, _ = fit_window(spec_b, energy, wm, calib)
        a, sa = fa.amp(fam)
        b, sb = fb.amp(fam)
        a, sa, b, sb = a / n_a, sa / n_a, b / n_b, sb / n_b
        ratio = a / b if b != 0 else np.nan
        rs = abs(ratio) * np.sqrt((sa / a) ** 2 + (sb / b) ** 2) if a != 0 and b != 0 else np.nan
        rows.append({"line": label, "roi_per_px": a, "roi_sigma": sa, "ref_per_px": b, "ref_sigma": sb,
                     "ratio": ratio, "ratio_sigma": rs, "diff_per_px": a - b, "diff_z": (a - b) / np.hypot(sa, sb)})
    return rows


# --------------------------------------------------------------------------------------------
# Spatial statistics
# --------------------------------------------------------------------------------------------
def standardized(x: np.ndarray, sigma: np.ndarray, detrend_rows: bool = False) -> np.ndarray:
    """(x - mean) / sigma, optionally removing each row's mean first (slow-scan drift)."""
    x = np.asarray(x, float)
    ref = np.nanmean(x, axis=1, keepdims=True) if detrend_rows else np.nanmean(x)
    return (x - ref) / sigma


def autocorrelation(z: np.ndarray, max_lag: int = 10):
    """Radially averaged normalized autocorrelation of a zero-mean field (FFT, no wrap via padding).
    Returns (lags, acf) with acf[0] = 1."""
    z = np.asarray(z, float) - np.nanmean(z)
    z = np.nan_to_num(z)
    H, W = z.shape
    F = np.fft.rfft2(z, s=(2 * H, 2 * W))
    ac = np.fft.irfft2(np.abs(F) ** 2, s=(2 * H, 2 * W))
    ones = np.fft.rfft2(np.ones_like(z), s=(2 * H, 2 * W))
    norm = np.fft.irfft2(np.abs(ones) ** 2, s=(2 * H, 2 * W))
    ac = np.fft.fftshift(ac / np.maximum(norm, 1))
    cy, cx = H, W
    yy, xx = np.indices(ac.shape)
    rr = np.hypot(yy - cy, xx - cx)
    lags = np.arange(max_lag + 1)
    acf = np.array([ac[(rr >= l - 0.5) & (rr < l + 0.5)].mean() for l in lags])
    return lags, acf / acf[0]


def morans_i(z: np.ndarray) -> float:
    """Moran's I with rook (4-neighbor) weights."""
    z = np.asarray(z, float) - np.nanmean(z)
    num = (z[:, 1:] * z[:, :-1]).sum() + (z[1:, :] * z[:-1, :]).sum()
    nw = z[:, 1:].size + z[1:, :].size
    return float((z.size / nw) * num / (z ** 2).sum())


def duane_hunt(spec: np.ndarray, energy_true: np.ndarray, sigma_det: float, lo: float = 12500.0,
               hi: float = 15700.0, grid=None):
    """Duane-Hunt limit E0 by Poisson profile likelihood.

    Model over the fixed window [lo, hi] (calibrated energies): counts = a * K(E; E0) + c, where
    K is the Kramers shape (E0 - E)/E for E < E0 convolved with the Gaussian detector response of
    width ``sigma_det`` (at ~E0), and c a flat floor (pile-up, stray). Keep ``hi`` below any
    K+K sum peaks (brass: 16.08 keV). Returns (E0_eV, half-width of the delta-NLL = 0.5 interval).
    Absolute values depend on the gain calibration at 15 keV and are biased by pile-up continuum;
    differences between blocks of the same map are the robust quantity (charging -> E0 drops)."""
    spec = np.asarray(spec, float)
    sel = (energy_true >= lo) & (energy_true <= hi)
    E, y = energy_true[sel], spec[sel]
    grid = np.arange(lo + 1500.0, hi - 100.0, 2.0) if grid is None else np.asarray(grid, float)
    sq = np.sqrt(np.maximum(y, 1.0))
    nll = []
    for e0 in grid:
        d = (e0 - E) / sigma_det
        ramp = sigma_det * (d * special.ndtr(d) + np.exp(-0.5 * d * d) / np.sqrt(2 * np.pi)) / E
        A = np.column_stack([ramp, np.ones_like(ramp)])
        th = np.maximum(np.linalg.lstsq(A / sq[:, None], y / sq, rcond=None)[0], 1e-6)
        for _ in range(30):          # Poisson ML (Newton) for (a, c)
            mu = A @ th
            g = A.T @ (y / mu - 1.0)
            Hm = -(A * (y / mu ** 2)[:, None]).T @ A
            th = np.maximum(th - np.linalg.solve(Hm, g), 1e-9)
        mu = A @ th
        nll.append(float((mu - y * np.log(mu)).sum()))
    nll = np.array(nll)
    i = int(np.argmin(nll))
    ok = nll <= nll[i] + 0.5
    step = float(grid[1] - grid[0]) if len(grid) > 1 else 0.0
    return float(grid[i]), float((grid[ok].max() - grid[ok].min()) / 2 + step / 2)


# --------------------------------------------------------------------------------------------
# Standardless brass composition
# --------------------------------------------------------------------------------------------
def thick_target_generation(U: float, model: str = "bethe") -> float:
    """Relative K-shell ionizations per electron in a thick target at overvoltage U.

    'bethe': Q ~ ln(U)/(U Ec^2) with dE/ds ~ 1/E  ->  U ln U - U + 1 (Ec cancels);
    'power:n': (U - 1)^n (Green-Cosslett-type empirical law)."""
    if model == "bethe":
        return U * np.log(U) - U + 1.0
    n = float(model.split(":")[1])
    return (U - 1.0) ** n


def brass_sensitivity(E0_eV: float = 15000.0, models=("bethe", "power:1.5", "power:1.67", "power:1.8"),
                      det_eff_ratio=(0.97, 1.0)):
    """Standardless relative sensitivity k = (I_Zn/C_Zn) / (I_Cu/C_Cu) for total K-line counts
    (C = mass fraction). Includes overvoltage generation, fluorescence yield, atomic weight and a
    detector-efficiency range; absorption and backscatter corrections are ~1 % for adjacent Z
    and are folded into the spread. Returns (k_central, k_min, k_max, components)."""
    U_cu, U_zn = E0_eV / EDGE_K["Cu"], E0_eV / EDGE_K["Zn"]
    base = (OMEGA_K["Zn"] / OMEGA_K["Cu"]) * (ATOMIC_WEIGHT["Cu"] / ATOMIC_WEIGHT["Zn"])
    gens = {m: thick_target_generation(U_zn, m) / thick_target_generation(U_cu, m) for m in models}
    ks = [base * g * d for g in gens.values() for d in det_eff_ratio]
    k_c = base * gens["bethe"] * np.mean(det_eff_ratio)
    return float(k_c), float(min(ks)), float(max(ks)), {"U_Cu": U_cu, "U_Zn": U_zn, "omega_A_factor": base,
                                                         "generation_ratio": gens}


def zn_mass_fraction(f_int, k: float):
    """Zn mass fraction from the intensity fraction f = I_Zn/(I_Cu+I_Zn) and sensitivity k."""
    f_int = np.asarray(f_int, float)
    rho = f_int / (1 - f_int) / k            # C_Zn / C_Cu
    return rho / (1 + rho)


# --------------------------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------------------------
@dataclass
class Classification:
    sample: str
    field: str
    labels: np.ndarray            # (H, W) int16 index into legend; -1 = not classified
    prob: np.ndarray              # (K, H, W) float32, sums to 1 over K where classified
    legend: list                  # K class names
    extent: tuple                 # (x0, x1, y0, y1) um, first/last pixel centers (fimi.io convention)
    evidence: dict = dc_field(default_factory=dict)   # per-class and global numbers / caveats
    maps: dict = dc_field(default_factory=dict)       # supporting maps on the same grid

    @property
    def shape(self):
        return self.labels.shape

    def to_channel(self, name: str = "labels", data: np.ndarray | None = None):
        """A fimi.io.Channel on this grid, so fimi.io.resample(ch, dst) works
        (use order=0 for labels)."""
        from fimi.io import Channel
        ch = Channel(self.sample, self.field, f"eds_class_{name}", "derived", Path(f"<eds.classify:{name}>"),
                     "", self.extent, note="fimi.eds.classify output")
        arr = self.labels if data is None else data
        if data is None and name in self.maps:
            arr = self.maps[name]
        ch.__dict__["data"] = np.asarray(arr)
        return ch

    def save(self, outdir: Path, stem: str):
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        np.save(outdir / f"{stem}_labels.npy", self.labels)
        np.save(outdir / f"{stem}_prob.npy", self.prob.astype(np.float32))
        return {"labels": f"{stem}_labels.npy", "prob": f"{stem}_prob.npy", "legend": self.legend,
                "extent_um": list(map(float, self.extent)), "shape": list(self.labels.shape)}


def _brass_pipeline(sample, n_components=2):
    """Shared brass computation used by classify() and scripts/run_eds.py."""
    cube, energy, ext = sample.eds_cube()
    calib, cal_details = calibrate_brass(cube, energy, return_details=True)
    k_nm = net_maps(cube, energy, [("Cu_K", LINES["Cu_K_meas"]), ("Zn_K", LINES["Zn_K_meas"])], BRASS_K_WINDOW,
                    calib, bg_order=2, edges=(EDGE_K["Cu"], EDGE_K["Zn"]))
    ratio, rsig = ratio_map(k_nm, "Zn_K", ("Cu_K", "Zn_K"))
    tot_k = k_nm.net["Cu_K"] + k_nm.net["Zn_K"]
    tot_k_sig = np.sqrt(k_nm.sigma["Cu_K"] ** 2 + k_nm.sigma["Zn_K"] ** 2 + 2 * k_nm.covariance("Cu_K", "Zn_K"))
    total = total_counts(cube)
    # Anomalous pixels: total X-ray counts far below what the pixel's phase gives (pits,
    # inclusions, shadowing). Two passes: global median, then phase-conditional expectation.
    med = np.median(total)
    robust_sd = 1.4826 * np.median(np.abs(total - med))
    p_anom, eps = outlier_probability((total - med) / robust_sd, one_sided="low")
    pm = phase_probability(ratio, rsig, n_components, mask=p_anom < 0.5)
    hard = np.argmax(pm.posterior, axis=-1)
    meds = np.array([np.median(total[(hard == k) & (p_anom < 0.5)]) for k in range(n_components)])
    expected = (pm.posterior * meds).sum(axis=-1)
    resid = total - expected
    robust_sd = 1.4826 * np.median(np.abs(resid[p_anom < 0.5] - np.median(resid[p_anom < 0.5])))
    z_tot = resid / robust_sd
    p_anom, eps = outlier_probability(z_tot, one_sided="low")
    pm = phase_probability(ratio, rsig, n_components, mask=p_anom < 0.5)
    med = meds
    return dict(cube=cube, energy=energy, extent=ext, calib=calib, cal_details=cal_details, k_nm=k_nm,
                ratio=ratio, ratio_sigma=rsig,
                total=total, total_k=tot_k, total_k_sigma=tot_k_sig, z_total=z_tot, p_anom=p_anom, eps_anom=eps,
                phase=pm, total_robust_sd=robust_sd, total_median=med)


BRASS_K_WINDOW = (7350.0, 10300.0)


def split_k(fam: str):
    """(K-alpha lines, K-beta lines) of a K family as two anonymous families."""
    a = [l for l in LINES[fam] if l[0].startswith("Ka")]
    b = [l for l in LINES[fam] if not l[0].startswith("Ka")]
    return (f"{fam}a", a), (f"{fam}b", b)


def register_k_ratio(fam: str, kb_over_ka: float, name: str | None = None) -> str:
    """Register a copy of K family `fam` whose K-beta/K-alpha intensity ratio is `kb_over_ka`
    (a measured, detector- and matrix-inclusive ratio) and return its name."""
    name = name or f"{fam}_meas"
    a = [l for l in LINES[fam] if l[0].startswith("Ka")]
    b = [l for l in LINES[fam] if not l[0].startswith("Ka")]
    wa, wb = sum(l[2] for l in a), sum(l[2] for l in b)
    LINES[name] = [(lab, e, w / wa) for lab, e, w in a] + [(lab, e, w / wb * kb_over_ka) for lab, e, w in b]
    return name


def brass_sum_spectrum(cube):
    spec = np.zeros(cube.shape[2])
    for r in range(0, cube.shape[0], 15):
        spec += np.asarray(cube[r:r + 15], float).sum(axis=(0, 1))
    return spec


def calibrate_brass(cube, energy, return_details: bool = False):
    """Energy offset/gain, resolution and measured K-beta/K-alpha ratios from the summed brass
    spectrum. K alpha and K beta of Cu and Zn are fitted with free amplitudes (so tabulated
    ratios, which ignore absorption of Zn K-beta above the Cu K edge and detector efficiency, do not
    bias the calibration); the resolution model is anchored at Cu K-alpha and Cu L-alpha."""
    spec = brass_sum_spectrum(cube)
    c = Calibration()
    fams = [*split_k("Cu_K"), *split_k("Zn_K")]
    wk = WindowModel(fams, BRASS_K_WINDOW, 2, (EDGE_K["Cu"], EDGE_K["Zn"]))
    frk, c = fit_window(spec, energy, wk, c, free=("offset", "gain", "noise"))
    wl = WindowModel(["Cu_L3", "Cu_L2", "Zn_L3", "Zn_L2"], (700.0, 1250.0), 1)
    _, c2 = fit_window(spec, energy, wl, c, free=("noise",))
    fk = float(c.fwhm(8041.0))
    fl = float(c2.fwhm(928.0))
    k_fano = 2.3548 ** 2 * SI_PAIR_EV
    fano = float(np.clip((fk ** 2 - fl ** 2) / (k_fano * (8041.0 - 928.0)), 0.05, 0.25))
    noise = float(np.sqrt(max(fk ** 2 - k_fano * fano * 8041.0, 1.0)))
    cal = Calibration(c.offset, c.gain, noise, fano)
    frk, _ = fit_window(spec, energy, wk, cal)
    ratios = {}
    for el in ("Cu", "Zn"):
        a, sa = frk.amp(f"{el}_Ka")
        b, sb = frk.amp(f"{el}_Kb")
        ratios[el] = (b / a, b / a * np.hypot(sa / a, sb / b))
    register_k_ratio("Cu_K", ratios["Cu"][0], "Cu_K_meas")
    register_k_ratio("Zn_K", ratios["Zn"][0], "Zn_K_meas")
    if return_details:
        return cal, {"kb_over_ka": {k: list(map(float, v)) for k, v in ratios.items()},
                     "kb_over_ka_tabulated": {"Cu": 0.1275 / 0.8714, "Zn": 0.1284 / 0.8705},
                     "k_fit_chi2_red": frk.chi2_red, "spec": spec, "k_fit": frk}
    return cal


def _classify_brass(sample):
    p = _brass_pipeline(sample)
    pm, p_anom = p["phase"], p["p_anom"]
    post = pm.posterior                       # (H, W, 2): [alpha (low Zn), beta (high Zn)]
    prob = np.stack([post[..., 0] * (1 - p_anom), post[..., 1] * (1 - p_anom), p_anom]).astype(np.float32)
    labels = np.argmax(prob, axis=0).astype(np.int16)
    legend = ["alpha (Cu-rich fcc)", "beta (Zn-rich bcc)", "anomalous low X-ray yield (pit/inclusion/shadow)"]
    k_c, k_lo, k_hi, _ = brass_sensitivity()
    ev = {"phase_means_ZnK_fraction": pm.means.tolist(), "phase_intrinsic_sd": pm.sds.tolist(),
          "phase_weights": pm.weights.tolist(), "median_pixel_sigma": float(np.nanmedian(p["ratio_sigma"])),
          "zn_wt_frac_alpha": [float(zn_mass_fraction(pm.means[0], k)) for k in (k_c, k_hi, k_lo)],
          "zn_wt_frac_beta": [float(zn_mass_fraction(pm.means[1], k)) for k in (k_c, k_hi, k_lo)],
          "note": "class probabilities are per pixel from K-line counts only (no spatial prior); "
                  "Zn wt fractions are standardless [central, low, high]"}
    return Classification("brass", "main", labels, prob, legend, tuple(map(float, p["extent"])), ev,
                          {"zn_fraction": p["ratio"], "zn_fraction_sigma": p["ratio_sigma"],
                           "cu_k_net": p["k_nm"].net["Cu_K"], "zn_k_net": p["k_nm"].net["Zn_K"],
                           "total_counts": p["total"]})


POLY_SI_WINDOW = (1250.0, 2150.0)
SI_TAIL_BETA = 60.0


def _si_families(beta=SI_TAIL_BETA):
    LSi = LINES["Si_K"]
    return [("Si_Ka", LSi[:2]), ("Si_Kb", LSi[2:]),
            ("Si_tail", lambda e, c, b=beta: tail_template(e, 1739.6, c, b))]


def calibrate_polymer(spec, energy, return_details: bool = False):
    """Offset and resolution from the Si K peak (gain fixed at 1: one strong line cannot fix both).
    Si K-alpha, K-beta and a low-energy exponential tail are fitted with free amplitudes; their
    measured ratios define the per-pixel Si response."""
    w = WindowModel(_si_families(), POLY_SI_WINDOW, 2, (EDGE_K["Si"],))
    fr, c = fit_window(spec, energy, w, Calibration(), free=("offset", "noise"))
    a = dict(zip(fr.names, fr.coef))
    fr_kb, fr_tail = a["Si_Kb"] / a["Si_Ka"], a["Si_tail"] / a["Si_Ka"]
    if return_details:
        return c, {"si_kb_over_ka": float(fr_kb), "si_tail_over_ka": float(fr_tail), "si_fit_chi2_red": fr.chi2_red,
                   "fit": fr}
    return c


def si_response(calib: Calibration, energy: np.ndarray, kb: float, tail: float, beta=SI_TAIL_BETA) -> np.ndarray:
    """Unit-area Si K response (K-alpha + K-beta + tail with measured ratios) on the full axis."""
    LSi = LINES["Si_K"]
    t = family_template(energy, LSi[:2], calib) + kb * family_template(energy, LSi[2:], calib) + \
        tail * tail_template(energy, 1739.6, calib, beta)
    return t / t.sum()


def _polymer_pipeline(sample):
    cube, energy, ext = sample.eds_cube()
    spec = np.zeros(cube.shape[2])
    for r in range(0, cube.shape[0], 15):
        spec += np.asarray(cube[r:r + 15], float).sum(axis=(0, 1))
    calib, det = calibrate_polymer(spec, energy, return_details=True)
    resp = si_response(calib, energy, det["si_kb_over_ka"], det["si_tail_over_ka"])
    si = net_maps(cube, energy, [("Si_K", resp)], (1450.0, 2050.0), calib, bg_order=1, edges=(EDGE_K["Si"],))
    # ~1 count/pixel: field-mean variance model and a weight floor (see net_maps)
    c = net_maps(cube, energy, ["C_K"], (180.0, 420.0), calib, bg_order=2, var_model="mean", weight_floor=0.1)
    o = net_maps(cube, energy, ["O_K"], (340.0, 690.0), calib, bg_order=3, var_model="mean", weight_floor=0.1)
    hi = window_sum(cube, energy, 4000.0, 12000.0)
    return dict(cube=cube, energy=energy, extent=ext, calib=calib, cal_details=det, si_resp=resp, spec=spec,
                si=si, c=c, o=o, cont_hi=hi)


def _classify_polymer(sample):
    """Polymer: EDS cannot tell PS from LDPE. The only defensible classes are based on the Si-K
    substrate signal as a film-thickness proxy: pixels whose Si K (row-detrended, i.e. beam-drift
    corrected) is anomalously LOW = locally thicker film or particle on top; HIGH = thinner film.
    Everything else is 'film, thickness within noise'."""
    p = _polymer_pipeline(sample)
    si, sig = p["si"].net["Si_K"], p["si"].sigma["Si_K"]
    rowmed = np.median(si, axis=1, keepdims=True)
    z = (si - rowmed) / sig
    # excess dispersion beyond Poisson is real structure; scale z by its robust SD so the null is N(0,1)
    z_rob = z / (1.4826 * np.median(np.abs(z - np.median(z))))
    p_low, eps_lo = outlier_probability(z_rob, one_sided="low")
    p_high, eps_hi = outlier_probability(z_rob, one_sided="high")
    p_mid = np.clip(1 - p_low - p_high, 0, 1)
    prob = np.stack([p_mid, p_low, p_high]).astype(np.float32)
    prob /= prob.sum(axis=0, keepdims=True)
    labels = np.argmax(prob, axis=0).astype(np.int16)
    legend = ["hydrocarbon film over Si, thickness within noise (PS vs LDPE not separable by EDS)",
              "Si-K deficit: locally thicker film / particle on top",
              "Si-K excess: locally thinner film"]
    ev = {"eps_low": eps_lo, "eps_high": eps_hi, "si_sigma_median_rel": float(np.median(sig / si)),
          "z_robust_scale": float(1.4826 * np.median(np.abs(z - np.median(z)))),
          "note": "Si K net counts per pixel, row-median removed (slow-scan beam drift); probabilities from a "
                  "contaminated-normal model on robust z-scores"}
    return Classification("polymer", "fine", labels, prob, legend, tuple(map(float, p["extent"])), ev,
                          {"si_k_net": si, "si_k_sigma": sig, "c_k_net": p["c"].net["C_K"],
                           "c_k_sigma": p["c"].sigma["C_K"], "si_z_rowdetrended": z_rob})


WIRE_60_CHANNELS = ("Cu", "Nb", "Sn", "Ta")
WIRE_700_CHANNELS = ("Al", "C", "Cu", "N", "Nb", "O", "Si", "Sn")


def robust_unit(a: np.ndarray, q: float = 99.5) -> np.ndarray:
    """Rescale a normalized map so its q-th percentile is 1 (removes hot-pixel-driven 0-1 scaling)."""
    a = np.asarray(a, float)
    hi = np.percentile(a, q)
    return np.clip(a / hi, 0, 1.5) if hi > 0 else a


def wire_features(sample, field: str, smooth_px: float = 1.0):
    chans = WIRE_60_CHANNELS if field == "60um" else WIRE_700_CHANNELS
    feats = {}
    for el in chans:
        a = robust_unit(sample[f"{field}/eds_{el}"].data)
        if smooth_px:
            a = ndi.gaussian_filter(a, smooth_px)
        feats[el] = a
    return feats, sample[f"{field}/eds_{chans[0]}"].extent


def _classify_wire(sample, field: str = "60um", n_components: int | None = None, seed: int = 0):
    from sklearn.mixture import GaussianMixture
    n_components = n_components or (5 if field == "60um" else 6)
    # 60 um: 60 nm px, filaments ~2-4 um wide -> light smoothing; 700 um: 0.7 um px, filaments are
    # ~pixel-sized, so smooth over ~3 um to read the filament pack as one composite region.
    feats, ext = wire_features(sample, field, smooth_px=1.5 if field == "60um" else 4.0)
    names = list(feats)
    X = np.stack([feats[n] for n in names], axis=-1)
    H, W, D = X.shape
    Xf = X.reshape(-1, D)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Xf), size=min(60000, len(Xf)), replace=False)
    gm = GaussianMixture(n_components, covariance_type="full", random_state=seed, n_init=3).fit(Xf[sub])
    post = gm.predict_proba(Xf).reshape(H, W, n_components)
    means = gm.means_
    legend = [_wire_label(dict(zip(names, m)), field) for m in means]
    # merge components that received the same physical label
    uniq = list(dict.fromkeys(legend))
    prob = np.stack([post[..., [i for i, l in enumerate(legend) if l == u]].sum(axis=-1) for u in uniq]).astype(np.float32)
    ev = {"features": names, "component_means": {legend[i] + f" #{i}": dict(zip(names, map(float, m)))
                                                 for i, m in enumerate(means)},
          "component_weights": gm.weights_.tolist(), "bic": float(gm.bic(Xf[sub])),
          "note": "maps are per-element normalized signal (0-1, robust-rescaled), not concentration; "
                  "GMM posterior on smoothed multi-element signal vectors"}
    if field == "700um":
        # The ~5 um Nb barrier is ~0.1 % of the field: too small for its own GMM component, and the
        # 4 px smoothing blurs it. Soft rule on lightly smoothed maps, restricted to the outer 20 um
        # of the Nb-bearing core: p = s((Nb - 0.3)/0.05) * s((0.5 - Cu)/0.05), s = logistic.
        fine, _ = wire_features(sample, field, smooth_px=1.5)
        px = abs(ext[1] - ext[0]) / (W - 1)
        core = core_region(feats["Nb"])
        depth = ndi.distance_transform_edt(core) * px
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        p_ring = sig((fine["Nb"] - 0.3) / 0.05) * sig((0.5 - fine["Cu"]) / 0.05) * (core & (depth < 20.0))
        prob = np.concatenate([prob * (1 - p_ring)[None], p_ring[None].astype(np.float32)]).astype(np.float32)
        uniq = uniq + ["Nb-rich barrier ring"]
        ev["barrier_rule"] = "logistic(Nb-0.3, 0.05) x logistic(0.5-Cu, 0.05) on 1.5 px-smoothed maps, within 20 um of the core edge"
    labels = np.argmax(prob, axis=0).astype(np.int16)
    return Classification("wire", field, labels, prob, uniq, tuple(map(float, ext)), ev, feats)


def core_region(nb_smoothed: np.ndarray, thr: float = 0.1) -> np.ndarray:
    """700 um wire: the Nb-bearing core (filament pack + barrier) as the filled largest connected
    region of the smoothed Nb signal above `thr`."""
    m = ndi.binary_opening(nb_smoothed > thr, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    return ndi.binary_fill_holes(m)


def _wire_label(m: dict, field: str) -> str:
    """Physical name for a GMM component from its mean normalized signals (rules stated in docs)."""
    cu, nb, sn = m.get("Cu", 0), m.get("Nb", 0), m.get("Sn", 0)
    if field == "60um":
        ta = m.get("Ta", 0)
        if ta > 0.3 and ta > max(cu, nb):
            return "Ta-rich (barrier)"
        if max(cu, nb, sn) < 0.12:
            return "low signal (void / pit / shadow)"
        if cu > 0.5 and nb < 0.25:
            return "Cu matrix"
        if nb > 0.5 and cu < 0.25:
            return "Nb filament core (Sn co-located)" if sn > 0.15 else "Nb filament core"
        if sn > 0.5 and nb < 0.3:
            return "Sn-rich"
        return "filament/matrix boundary (mixed)"
    al, o, si = m.get("Al", 0), m.get("O", 0), m.get("Si", 0)
    if cu > 0.75 and nb < 0.1 and sn < 0.1:
        return "Cu stabilizer"
    if nb > 0.35 and nb > sn + 0.15 and cu < 0.5:
        return "Nb-rich barrier ring"
    if (nb > 0.08 or sn > 0.08) and cu > 0.2:
        return "filament pack (Cu + Nb + Sn)"
    if max(al, o, si) > 0.12 and cu < 0.3:
        return "mount / background (Al, O, Si)"
    return "low signal / gap / transition"


def classify(sample, field: str | None = None) -> Classification:
    """EDS-supported material classification on the EDS grid.

    sample: a fimi.io.Sample (or its name). field: 'main' (brass), 'fine' (polymer),
    '60um' or '700um' (wire). Returns a Classification with labels (H, W), prob (K, H, W), legend,
    extent (x0, x1, y0, y1 um) and supporting maps."""
    if isinstance(sample, str):
        from fimi.io import load_sample
        sample = load_sample(sample)
    name = sample.name
    if name == "brass":
        return _classify_brass(sample)
    if name == "polymer":
        return _classify_polymer(sample)
    if name == "wire":
        return _classify_wire(sample, field or "60um")
    raise ValueError(f"unknown sample {name}")
