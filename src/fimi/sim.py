"""Calibrated simulator of the FusionScope four-quadrant BSD / SE / EDS / AFM measurement.

Purpose: unlimited synthetic scenes with exact ground truth (height, slope, composition, cause of
contrast, per-feature table) for training and testing reconstruction and attribution models. The
forward physics and its nuisance parameters follow what was measured on the real data
(docs/findings/bsd.md, afm.md, eds.md). Every default lives in `configs/sim_default.json` as
plain numbers, so nothing here reads sponsor data.

Conventions (identical to `fimi.bsd`)
-------------------------------------
Grid      x = column (right, the fast scan axis), y = row (DOWN; row 0 = first scan line).
Heights   um. Slopes dh/dx, dh/dy, dimensionless, from `np.gradient` (central differences).
Azimuths  degrees CCW from image +x, image-up positive. A facet whose normal tilts toward a
          quadrant's azimuth is brighter in it.
Quadrants (4, ny, nx) in `fimi.bsd.QUADRANTS` order (nw, ne, sw, se); opposite pairs are
          nw/ne and sw/se (bsd.md section 1).

Forward model for quadrant i (all factors per pixel)::

    S_i = o_i + G_i * A * C * T(theta) * R_i(n) * V_i * E * D * (1 - K u_i . w c) + noise

    C       blurred composition yield eta(Z) (1 = matrix)
    T       tilt yield ((1 + cos theta) / 2)^-p * cos(theta)^q     (Arnal-type yield x extra loss)
    R_i(n)  fraction of cosine^m emission about the local normal n that lands on the annular
            quadrant sector (polar range from the detector radii and height), relative to flat;
            computed numerically, so it saturates and clips at steep angles. Its small-slope
            limit is 1 - K u_i . grad h with K = `fimi.bsd.detector_slope_sensitivity` for m = 1.
    V_i     horizon-based cast-shadow visibility toward the quadrant (0 = fully shadowed)
    E       edge brightening at convex edges;  D: common-mode directional shading (detector
            asymmetry / SE cross-talk), identical in all four quadrants
    w c     composition-to-slope leak: a slope-like term proportional to the composition-like
            contrast c (bsd.md section 5)
    o_i, G_i  per-quadrant dark offset and gain; noise is shot + read, partly common to the four
            quadrants, moving-average correlated along the fast axis, plus row jitter; then the
            frame-start transient (NaN rows, spikes, decaying offset), saturation, quantization.

What is NOT modeled: charging and beam deflection (only through the generic leak term),
contamination build-up, detector cross-talk between quadrants beyond a shared noise term, the
true (energy- and tilt-dependent, forward-peaked) BSE angular distribution (a cosine^m lobe about
the normal is used), BSE energy filtering, re-emission from pit walls, and lateral spread of the
interaction volume beyond a Gaussian PSF.

Main entry points::

    from fimi import sim
    cfg = sim.load_config()
    out = sim.simulate(rng=np.random.default_rng(0), n=256)       # random scene type + parameters
    out["quadrants"], out["truth"]["slope_x"], out["meta"]["K_nom"], out["truth"]["features"]
    out = sim.simulate(preset="brass_main", n=512, with_afm=True, with_se=True, with_eds=True)
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field as dc_field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.special import erf

from fimi import bsd

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "sim_default.json"
QUADRANTS = bsd.QUADRANTS
SCENE_KINDS = ("metal", "polymer", "composite", "rough", "mixture")
CAUSE_NAMES = {0: "background", 1: "topography", 2: "composition", 3: "both"}
RELIEF_MIN_NM = 2.0          # a feature counts as topographic if |relief| >= this
ETA_MIN = 0.005              # ... and as compositional if |eta contrast| >= this


# ----------------------------------------------------------------------------- config

def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Simulator configuration (JSON). `overrides` is merged recursively."""
    cfg = json.loads(Path(path or CONFIG_PATH).read_text())
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def draw(spec, rng: np.random.Generator, size=None):
    """Sample one parameter: [a, b] uniform, {"loguniform": [a, b]}, {"choice": [...]}, or a number."""
    if isinstance(spec, dict):
        if "loguniform" in spec:
            a, b = spec["loguniform"]
            return np.exp(rng.uniform(np.log(a), np.log(b), size))
        if "choice" in spec:
            return rng.choice(spec["choice"], size)
        raise ValueError(f"unknown spec {spec}")
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        a, b = spec
        if isinstance(a, int) and isinstance(b, int):
            return rng.integers(a, b + 1, size)
        return rng.uniform(a, b, size)
    return spec


# ----------------------------------------------------------------------------- scene container

@dataclass
class Scene:
    kind: str
    pixel_um: float
    height: np.ndarray                       # um
    eta: np.ndarray                          # relative BSE yield, 1 = matrix
    cause: np.ndarray                        # uint8: 0 background, 1 topography, 2 composition, 3 both
    feature_id: np.ndarray                   # int32, 0 = none (last painter wins)
    features: list = dc_field(default_factory=list)
    film: np.ndarray | None = None           # polymer: film-thickness part of the height (um)
    film_k: float = 0.0                      # polymer: eta change per um of film (thickness gauge), else 0

    @property
    def shape(self):
        return self.height.shape


class _Painter:
    """Accumulates features (height, eta, labels, table) on one grid."""

    def __init__(self, ny, nx, p, kind):
        self.p, self.kind = p, kind
        self.h = np.zeros((ny, nx)); self.eta = np.ones((ny, nx))
        self.cause = np.zeros((ny, nx), np.uint8); self.fid = np.zeros((ny, nx), np.int32)
        self.film = np.zeros((ny, nx))
        self.film_k = 0.0
        self.features: list[dict] = []
        yy, xx = np.mgrid[0:ny, 0:nx]
        self.xx, self.yy = xx * p, yy * p     # um

    def add(self, ftype, weight, dh=None, deta=0.0, height_nm=None, eta_contrast=None, sl=None, film=False,
            label_thr=0.5, extra=None, overwrite=None):
        """weight: soft footprint in [0, 1] (array on slice `sl` or full grid). dh: height (um) to add on
        the same slice (array) or None. deta: scalar or array of eta change on the slice."""
        sl = sl or (slice(None), slice(None))
        if dh is not None:
            self.h[sl] += dh
            if film:
                self.film[sl] += dh
        if np.any(deta != 0):
            self.eta[sl] += deta
        if height_nm is None:
            height_nm = float(1000 * (dh[weight > label_thr].mean() if dh is not None and (weight > label_thr).any() else 0.0))
        if eta_contrast is None:
            eta_contrast = float(np.mean(deta)) if np.ndim(deta) == 0 else float(deta[weight > label_thr].mean()) if (weight > label_thr).any() else 0.0
        topo = abs(height_nm) >= RELIEF_MIN_NM
        comp = abs(eta_contrast) >= ETA_MIN
        code = int(topo) + 2 * int(comp)
        m = weight > label_thr
        if not m.any():
            return None
        fid = len(self.features) + 1
        sub_c = self.cause[sl]; sub_f = self.fid[sl]
        sub_c[m] |= np.uint8(code)
        if overwrite is None:                       # large background-like regions never hide small features
            overwrite = ftype not in ("mound", "phase", "plateau")
        sub_f[m & ((sub_f == 0) | overwrite)] = fid
        rows, cols = np.nonzero(m)
        r0 = (sl[0].start or 0); c0 = (sl[1].start or 0)
        rec = {"id": fid, "type": ftype, "bbox": [int(r0 + rows.min()), int(c0 + cols.min()), int(r0 + rows.max() + 1), int(c0 + cols.max() + 1)],
               "area_px": int(m.sum()), "height_nm": float(height_nm), "comp_contrast": float(eta_contrast),
               "cause": CAUSE_NAMES[code]}
        if extra:
            rec.update(extra)
        self.features.append(rec)
        return fid

    def window(self, cx, cy, r_um):
        """Slice (rows, cols) of the bounding box of a disc of radius r_um about (cx, cy) um."""
        ny, nx = self.h.shape
        c0 = max(int(np.floor((cx - r_um) / self.p)), 0); c1 = min(int(np.ceil((cx + r_um) / self.p)) + 1, nx)
        r0 = max(int(np.floor((cy - r_um) / self.p)), 0); r1 = min(int(np.ceil((cy + r_um) / self.p)) + 1, ny)
        if c1 <= c0 or r1 <= r0:
            return None
        return (slice(r0, r1), slice(c0, c1))

    def scene(self):
        return Scene(self.kind, self.p, self.h, self.eta, self.cause, self.fid, self.features, self.film, self.film_k)


def _smoothstep(x):
    """0 for x <= -1, 1 for x >= 1, erf ramp in between (x in units of the edge half-width)."""
    return 0.5 * (1 + erf(np.clip(x, -6, 6) * 1.2))


def self_affine(shape, p_um: float, hurst: float, corr_len_um: float, rms_um: float, rng) -> np.ndarray:
    """Gaussian self-affine random surface: PSD ~ (1 + (k xi)^2)^-(1 + H), rms `rms_um`, mean 0."""
    ny, nx = shape
    kx = np.fft.rfftfreq(nx, p_um) * 2 * np.pi; ky = np.fft.fftfreq(ny, p_um) * 2 * np.pi
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2
    amp = (1 + k2 * corr_len_um ** 2) ** (-(1 + hurst) / 2)
    amp[0, 0] = 0
    z = np.fft.irfft2(amp * (rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)), s=shape)
    s = z.std()
    return z * (rms_um / s) if s > 0 else z


def _random_field(shape, p_um, scale_um, rng, anisotropy=1.0, angle=0.0):
    """Smooth Gaussian random field (unit variance) with correlation scale `scale_um`; optional
    anisotropic stretch along `angle` (rad) for band-like structures."""
    ny, nx = shape
    kx = np.fft.rfftfreq(nx, p_um) * 2 * np.pi; ky = np.fft.fftfreq(ny, p_um) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky)
    ka = KX * np.cos(angle) - KY * np.sin(angle); kb = KX * np.sin(angle) + KY * np.cos(angle)
    k2 = (ka * scale_um * anisotropy) ** 2 + (kb * scale_um) ** 2
    amp = np.exp(-k2 / 2)
    amp[0, 0] = 0
    z = np.fft.irfft2(amp * (rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)), s=shape)
    return (z - z.mean()) / (z.std() + 1e-12)


# ----------------------------------------------------------------------------- feature adders

def _add_scratches(P: _Painter, c, rng):
    ny, nx = P.h.shape; p = P.p
    area = ny * nx * p * p
    nfam = int(draw(c["n_scratch_families"], rng))
    fams = rng.uniform(0, np.pi, nfam)
    n = rng.poisson(draw(c["scratches_per_um2"], rng) * area)
    W, H = nx * p, ny * p
    for _ in range(int(n)):
        ang = fams[rng.integers(nfam)] + rng.normal(0, np.radians(4))
        L = float(draw(c["scratch_length_um"], rng))
        w = max(float(draw(c["scratch_width_um"], rng)), 1.2 * p)
        d = float(draw(c["scratch_depth_nm"], rng)) / 1000
        pile = float(draw(c["scratch_pileup"], rng))
        dark = float(draw(c["scratch_dark"], rng)) * (rng.random() < 0.5)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        ux, uy = np.cos(ang), np.sin(ang)
        x0, y0, x1, y1 = cx - ux * L / 2, cy - uy * L / 2, cx + ux * L / 2, cy + uy * L / 2
        pad = 2 * w
        c0 = max(int((min(x0, x1) - pad) / p), 0); c1 = min(int((max(x0, x1) + pad) / p) + 1, nx)
        r0 = max(int((min(y0, y1) - pad) / p), 0); r1 = min(int((max(y0, y1) + pad) / p) + 1, ny)
        if c1 - c0 < 2 or r1 - r0 < 2:
            continue
        sl = (slice(r0, r1), slice(c0, c1))
        X, Y = P.xx[sl] - x0, P.yy[sl] - y0
        t = X * ux + Y * uy
        perp = -X * uy + Y * ux
        taper = _smoothstep(t / w) * _smoothstep((L - t) / w)
        prof = -d * np.exp(-4 * np.log(2) * (perp / w) ** 2)
        if pile > 0:
            prof += pile * d * np.exp(-((np.abs(perp) - w) / (0.45 * w)) ** 2)
        dh = prof * taper
        wgt = taper * np.exp(-4 * np.log(2) * (perp / w) ** 2)
        P.add("scratch", wgt, dh, deta=-dark * wgt, height_nm=-d * 1000, eta_contrast=-dark,
              sl=sl, extra={"width_um": w, "length_um": L, "angle_deg": float(np.degrees(ang) % 180)})


def _add_pits(P: _Painter, c, rng):
    ny, nx = P.h.shape; p = P.p
    for _ in range(int(draw(c["n_pits"], rng))):
        R = float(draw(c["pit_radius_um"], rng)); D = float(draw(c["pit_depth_um"], rng))
        D = min(D, 1.5 * R)
        wall = max(float(draw(c["pit_wall_um"], rng)), 0.7 * p)
        aspect = rng.uniform(1.0, 2.5); th = rng.uniform(0, np.pi)
        floor_y = float(draw(c["pit_floor_yield"], rng)) if rng.random() < 0.6 else 1.0
        cx, cy = rng.uniform(0, nx * p), rng.uniform(0, ny * p)
        sl = P.window(cx, cy, R * aspect + 2 * wall)
        if sl is None:
            continue
        X, Y = P.xx[sl] - cx, P.yy[sl] - cy
        a = X * np.cos(th) + Y * np.sin(th); b = -X * np.sin(th) + Y * np.cos(th)
        rr = np.hypot(a / aspect, b)
        phi = np.arctan2(b, a)
        rb = R * (1 + sum(rng.normal(0, 0.12 / k) * np.cos(k * phi + rng.uniform(0, 2 * np.pi)) for k in range(2, 6)))
        rb = np.maximum(rb, 0.3 * R)
        inside = _smoothstep((rb - rr) / wall)
        bowl = 1 - 0.3 * np.clip(rr / rb, 0, 1) ** 2
        dh = -D * inside * bowl
        deta = (floor_y - 1.0) * inside
        P.add("pit", inside, dh, deta=deta, height_nm=-D * 1000, eta_contrast=floor_y - 1.0, sl=sl,
              extra={"radius_um": R, "wall_um": wall, "max_wall_slope": float(D / wall)})


def _add_phases(P: _Painter, c, rng):
    if rng.random() > c["phase_probability"]:
        return
    ny, nx = P.h.shape; p = P.p
    sc = float(draw(c["phase_scale_um"], rng))
    f = _random_field((ny, nx), p, sc, rng, anisotropy=rng.uniform(1.0, 4.0), angle=rng.uniform(0, np.pi))
    frac = float(draw(c["phase_fraction"], rng))
    thr = np.quantile(f, 1 - frac)
    gm = np.hypot(*np.gradient(f, p))
    edge_um = max(1.0 * p, 0.03)
    soft = _smoothstep((f - thr) / (np.median(gm) * edge_um + 1e-9))
    deta = float(draw(c["phase_eta_contrast"], rng))
    step = float(draw(c["phase_step_nm"], rng)) / 1000 if rng.random() < c["phase_step_probability"] else 0.0
    lab, nlab = ndi.label(soft > 0.5)
    sizes = ndi.sum(np.ones_like(lab), lab, np.arange(1, nlab + 1)) if nlab else []
    P.h += step * soft; P.eta += deta * soft
    for k in np.nonzero(np.asarray(sizes) >= 20)[0]:
        m = (lab == k + 1).astype(float)
        P.add("phase", m, None, deta=0.0, height_nm=step * 1000, eta_contrast=deta)


def _add_particles(P: _Painter, density, rad_spec, h_spec, eta_spec, rng, ftype="particle", film=False):
    ny, nx = P.h.shape; p = P.p
    n = rng.poisson(float(draw(density, rng)) * ny * nx * p * p)
    for _ in range(int(n)):
        r = max(float(draw(rad_spec, rng)), 1.0 * p)
        H = float(draw(h_spec, rng)) / 1000
        de = float(draw(eta_spec, rng)) if rng.random() < 0.6 else 0.0
        cx, cy = rng.uniform(0, nx * p), rng.uniform(0, ny * p)
        sl = P.window(cx, cy, 2.5 * r)
        if sl is None:
            continue
        d = np.hypot(P.xx[sl] - cx, P.yy[sl] - cy)
        shape_pow = rng.uniform(0.5, 2.0)                     # cap (sharp edge) ... gaussian-like
        core = np.clip(1 - (d / r) ** 2, 0, None) ** (0.5 * shape_pow)
        core = ndi.gaussian_filter(core, max(0.5, 0.1 * r / p))
        dh = H * core / max(core.max(), 1e-9)
        wgt = _smoothstep((r - d) / max(0.15 * r, p))
        P.add(ftype, wgt, dh, deta=de * wgt, height_nm=H * 1000, eta_contrast=de, sl=sl, film=film,
              extra={"radius_um": r})


def _add_domains(P: _Painter, c, rng):
    ny, nx = P.h.shape; p = P.p
    n = rng.poisson(float(draw(c["domains_per_um2"], rng)) * ny * nx * p * p)
    edge = float(draw(c["domain_edge_um"], rng))
    coupling = float(draw(c["domain_eta_height_coupling"], rng))
    for _ in range(int(n)):
        R = float(draw(c["domain_diameter_um"], rng)) / 2
        e = max(edge, 0.7 * p, 0.08 * R)
        cx, cy = rng.uniform(0, nx * p), rng.uniform(0, ny * p)
        centers = [(cx, cy, R)]
        if rng.random() < c["coalesce_probability"]:
            for _k in range(rng.integers(1, 3)):
                a = rng.uniform(0, 2 * np.pi); r2 = R * rng.uniform(0.6, 1.0)
                centers.append((cx + 1.2 * R * np.cos(a), cy + 1.2 * R * np.sin(a), r2))
        span = max(np.hypot(x - cx, y - cy) + rr for x, y, rr in centers) + 3 * e
        sl = P.window(cx, cy, span)
        if sl is None:
            continue
        m = np.zeros(P.xx[sl].shape)
        for x, y, rr in centers:
            m = np.maximum(m, _smoothstep((rr - np.hypot(P.xx[sl] - x, P.yy[sl] - y)) / e))
        H = float(draw(c["domain_height_nm"], rng)) / 1000
        if rng.random() < 0.15:
            H *= 0.05                                          # flush domains (contrast without relief)
        de = float(draw(c["domain_eta_contrast"], rng)) + coupling * H
        P.add("domain", m, H * m, deta=de * m, height_nm=H * 1000, eta_contrast=de, sl=sl, film=True,
              extra={"diameter_um": 2 * R, "n_lobes": len(centers)})


def _add_dimples(P: _Painter, c, rng):
    ny, nx = P.h.shape; p = P.p
    n = rng.poisson(float(draw(c["dimples_per_um2"], rng)) * ny * nx * p * p)
    for _ in range(int(n)):
        R = rng.uniform(0.2, 0.6); D = float(draw(c["dimple_depth_nm"], rng)) / 1000
        cx, cy = rng.uniform(0, nx * p), rng.uniform(0, ny * p)
        sl = P.window(cx, cy, 1.5 * R)
        if sl is None:
            continue
        d = np.hypot(P.xx[sl] - cx, P.yy[sl] - cy)
        prof = np.exp(-(d / (0.6 * R)) ** 2)
        P.add("dimple", (d < R).astype(float), -D * prof, height_nm=-D * 1000, eta_contrast=0.0, sl=sl, film=True)


def _add_mound(P: _Painter, c, rng):
    if rng.random() > c["mound_probability"]:
        return
    ny, nx = P.h.shape; p = P.p
    sc = float(draw(c["mound_scale_um"], rng))
    f = _random_field((ny, nx), p, sc / 2, rng)
    # bias toward a region touching the frame (like the broad-field corner) with a random gradient
    ang = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(ang) * (P.xx / (nx * p) - 0.5) + np.sin(ang) * (P.yy / (ny * p) - 0.5)) * rng.uniform(0, 3)
    f = f + ramp
    thr = np.quantile(f, 1 - rng.uniform(0.1, 0.5))
    edge = max(float(draw(c["mound_edge_um"], rng)), p)
    gm = np.median(np.hypot(*np.gradient(f, p))) + 1e-9
    m = _smoothstep((f - thr) / (gm * edge))
    H = float(draw(c["mound_height_nm"], rng)) / 1000 * (1 if rng.random() < 0.8 else -1)
    inner = 1 + 0.2 * _random_field((ny, nx), p, sc / 4, rng)
    P.add("mound", m, H * m * inner, height_nm=H * 1000, eta_contrast=0.0, film=True)


# ----------------------------------------------------------------------------- scene generators

def scene_rough(n, p, cfg, rng, ny=None, painter=None, spec=None):
    ny = ny or n
    P = painter or _Painter(ny, n, p, "rough")
    s = spec or cfg["scene"]["rough"]
    P.h += self_affine((ny, n), p, float(draw(s["hurst"], rng)), float(draw(s["corr_len_um"], rng)),
                       float(draw(s["rms_nm"], rng)) / 1000, rng)
    return P.scene() if painter is None else P


def _background(P, cfg, rng):
    s = cfg["scene"]["background"]
    P.h += self_affine(P.h.shape, P.p, float(draw(s["hurst"], rng)), float(draw(s["corr_len_um"], rng)),
                       float(draw(s["rms_nm"], rng)) / 1000, rng)


def scene_metal(n, p, cfg, rng, ny=None, painter=None):
    """Polished metal (brass-like): phases with small Z contrast and optional polishing step,
    random-angle scratches, pits/voids with steep walls and dark floors, particles."""
    ny = ny or n
    c = cfg["scene"]["metal"]
    P = painter or _Painter(ny, n, p, "metal")
    if painter is None:
        _background(P, cfg, rng)
    _add_phases(P, c, rng)
    _add_scratches(P, c, rng)
    _add_pits(P, c, rng)
    _add_particles(P, c["particles_per_um2"], c["particle_radius_um"], c["particle_height_nm"],
                   c["particle_eta_contrast"], rng)
    return P.scene() if painter is None else P


def scene_polymer(n, p, cfg, rng, ny=None, painter=None):
    """Phase-separated film on Si: round/coalesced domains protruding or recessed, dimples, tall
    particles, large mounds/boundaries, and a film-thickness-linked composition signal (thicker
    film -> less substrate backscatter -> darker)."""
    ny = ny or n
    c = cfg["scene"]["polymer"]
    P = painter or _Painter(ny, n, p, "polymer")
    if painter is None:
        s = cfg["scene"]["background"]
        bg = self_affine((ny, n), p, float(draw(s["hurst"], rng)), float(draw(s["corr_len_um"], rng)),
                         float(draw(s["rms_nm"], rng)) / 1000, rng)
        P.h += bg; P.film += bg
    _add_mound(P, c, rng)
    _add_domains(P, c, rng)
    _add_dimples(P, c, rng)
    k = float(draw(c["film_eta_per_um"], rng))
    P.film_k = k
    P.eta -= k * (P.film - np.median(P.film))
    for f in P.features:
        if f["type"] in ("mound", "domain", "dimple"):
            f["comp_contrast"] -= k * f["height_nm"] / 1000
            code = int(abs(f["height_nm"]) >= RELIEF_MIN_NM) + 2 * int(abs(f["comp_contrast"]) >= ETA_MIN)
            if CAUSE_NAMES[code] != f["cause"]:
                m = P.fid == f["id"]
                P.cause[m] |= np.uint8(code)
                f["cause"] = CAUSE_NAMES[code]
    tall_film = bool(_v2(cfg).get("polymer_film", {}).get("tall_particles_are_film", False))
    film_before = P.film.copy() if tall_film else None
    _add_particles(P, c["tall_particles_per_um2"], c["tall_particle_radius_um"], c["tall_particle_height_nm"],
                   c["tall_particle_eta_contrast"], rng, ftype="tall_particle", film=tall_film)
    if tall_film:          # v2: a polymer particle on the film is extra film thickness -> darker (gauge k)
        P.eta -= k * (P.film - film_before)
    return P.scene() if painter is None else P


def scene_composite(n, p, cfg, rng, ny=None, painter=None):
    """Polished composite cross-section (wire-like): Voronoi plateaus of a hard, high-Z phase
    100-300 nm above a rough, softer matrix network."""
    from scipy.spatial import cKDTree
    ny = ny or n
    c = cfg["scene"]["composite"]
    P = painter or _Painter(ny, n, p, "composite")
    cell = float(draw(c["cell_um"], rng))
    W, H = n * p, ny * p
    npts = max(int(W * H / cell ** 2 * 1.3), 3)
    pts = np.c_[rng.uniform(-cell, W + cell, npts), rng.uniform(-cell, H + cell, npts)]
    d, idx = cKDTree(pts).query(np.c_[P.xx.ravel(), P.yy.ravel()], k=2)
    gap_d = ((d[:, 1] - d[:, 0]) / 2).reshape(ny, n)
    owner = idx[:, 0].reshape(ny, n)
    frac = float(draw(c["plateau_fraction"], rng))
    gap = np.quantile(gap_d, 1 - frac)
    edge = max(float(draw(c["plateau_edge_um"], rng)), p)
    m = _smoothstep((gap_d - gap) / edge)
    hp = float(draw(c["plateau_height_nm"], rng)) / 1000
    de = float(draw(c["eta_contrast"], rng)) * (1 if rng.random() < 0.7 else -1)
    low = self_affine((ny, n), p, rng.uniform(0.5, 0.9), rng.uniform(0.1, 0.5), float(draw(c["low_rough_nm"], rng)) / 1000, rng)
    high = self_affine((ny, n), p, rng.uniform(0.6, 1.0), rng.uniform(0.3, 2.0), float(draw(c["high_rough_nm"], rng)) / 1000, rng)
    P.h += low * (1 - m) + high * m
    P.h += hp * m; P.eta += de * m
    for k in np.unique(owner[m > 0.5]):
        mk = ((owner == k) & (m > 0.5)).astype(float)
        if mk.sum() >= 20:
            P.add("plateau", mk, None, height_nm=hp * 1000, eta_contrast=de)
    if rng.random() < c["scratch_probability"]:
        sc = dict(cfg["scene"]["metal"]); sc["scratches_per_um2"] = {"loguniform": [0.005, 0.03]}
        _add_scratches(P, sc, rng)
    return P.scene() if painter is None else P


def scene_mixture(n, p, cfg, rng, ny=None):
    """Rough base plus a random subset of metal / polymer features."""
    ny = ny or n
    P = _Painter(ny, n, p, "mixture")
    rs = dict(cfg["scene"]["rough"]); rs["rms_nm"] = {"loguniform": [1.0, 25.0]}
    scene_rough(n, p, cfg, rng, ny, painter=P, spec=rs)
    cm, cp = cfg["scene"]["metal"], cfg["scene"]["polymer"]
    adders = [lambda: _add_scratches(P, cm, rng), lambda: _add_pits(P, cm, rng), lambda: _add_phases(P, cm, rng),
              lambda: _add_domains(P, cp, rng), lambda: _add_mound(P, cp, rng),
              lambda: _add_particles(P, cm["particles_per_um2"], cm["particle_radius_um"], cm["particle_height_nm"],
                                     cm["particle_eta_contrast"], rng),
              lambda: _add_particles(P, cp["tall_particles_per_um2"], cp["tall_particle_radius_um"],
                                     cp["tall_particle_height_nm"], cp["tall_particle_eta_contrast"], rng, "tall_particle")]
    for i in rng.permutation(len(adders))[:rng.integers(1, 5)]:
        adders[i]()
    return P.scene()


GENERATORS = {"metal": scene_metal, "polymer": scene_polymer, "composite": scene_composite,
              "rough": scene_rough, "mixture": scene_mixture}


def make_scene(kind: str | None, n: int, p: float, cfg: dict, rng: np.random.Generator, ny: int | None = None) -> Scene:
    if kind is None:
        kinds, w = zip(*cfg["scene"]["mix"].items())
        kind = str(rng.choice(kinds, p=np.asarray(w) / np.sum(w)))
    sc = GENERATORS[kind](n, p, cfg, rng, ny)
    lw = _v2(cfg).get("long_wave")
    if lw:
        add_long_wave(sc, lw, _child_rng(rng))
    return sc


# ----------------------------------------------------------------------------- parameters

def preset_config(cfg: dict, preset: str) -> dict:
    """Copy of cfg with the measured scene statistics of a real field (cfg['measured'][preset]
    ['scene_overrides'], dotted keys into cfg['scene']) applied. Used for calibrated comparisons only."""
    import copy
    out = copy.deepcopy(cfg)
    for key, val in cfg["measured"][preset].get("scene_overrides", {}).items():
        d = out["scene"]
        *path, last = key.split(".")
        for k in path:
            d = d[k]
        d[last] = val
    for key, val in cfg["measured"][preset].get("v2_overrides", {}).items():     # v2 configs only
        d = out["v2"]
        *path, last = key.split(".")
        for k in path:
            d = d[k]
        d[last] = val
    return out


def sample_params(cfg: dict, rng: np.random.Generator, preset: str | None = None, jitter: float = 1.0) -> dict:
    """Draw every nuisance parameter (domain randomization). With `preset` (a key of
    cfg['measured']) the detector, signal and noise parameters are set to the measured values of
    that field (small jitter only), for calibrated comparisons with the real data."""
    d, s, fs = cfg["detector"], cfg["signal"], cfg["frame_start"]
    tab = d["azimuth_table_deg"]
    P = {}
    P["rotation_deg"] = float(draw(d["rotation_deg"], rng))
    P["azimuth_deg"] = {q: tab[q] + P["rotation_deg"] + rng.normal(0, d["per_quadrant_jitter_deg"]) for q in QUADRANTS}
    P["working_distance_mm"] = float(draw(d["working_distance_mm"], rng))
    P["r_in_mm"] = float(draw(d["r_in_mm"], rng)); P["r_out_mm"] = float(draw(d["r_out_mm"], rng))
    P["detector_height_mm"] = P["working_distance_mm"] - d["height_offset_mm"] + float(draw(d["height_error_mm"], rng))
    P["emission_exponent"] = float(draw(d["emission_exponent"], rng))
    P["tilt_yield_power"] = float(draw(d["tilt_yield_power"], rng))
    P["extra_cos_power"] = float(draw(d["extra_cos_power"], rng))
    P["common_directional"] = float(draw(d["common_directional"], rng))
    P["common_directional_azimuth_deg"] = float(rng.uniform(0, 360))
    P["edge_brightening"] = float(draw(d["edge_brightening"], rng))
    P["azimuth_estimate_error_deg"] = {q: float(rng.normal(0, d["azimuth_estimate_error_deg"])) for q in QUADRANTS}
    P["offset_nominal"] = s["offset_nominal"]
    base_off = s["offset_nominal"] + float(draw(s["offset_error"], rng))
    P["offsets"] = {q: base_off + float(rng.uniform(-1, 1) * s["offset_quadrant_jitter"]) for q in QUADRANTS}
    P["amplitude"] = float(draw(s["amplitude"], rng))
    P["gains"] = {q: float(1 + rng.normal(0, s["gain_jitter"])) for q in QUADRANTS}
    P["snr"] = float(draw(s["snr"], rng))
    P["shot_fraction"] = float(draw(s["shot_fraction"], rng))
    P["common_noise_fraction"] = float(draw(s["common_noise_fraction"], rng))
    jq = float(s.get("quadrant_noise_jitter", 0.0))
    P["quadrant_noise_factor"] = {q: float(1 + rng.uniform(-jq, jq)) for q in QUADRANTS}
    P["fast_axis_ma"] = float(draw(s["fast_axis_ma"], rng))
    P["line_noise"] = float(draw(s["line_noise"], rng))
    P["psf_sigma_px"] = float(draw(s["psf_sigma_px"], rng))
    P["comp_blur_px"] = float(draw(s["comp_blur_px"], rng))
    lm = float(draw(s["leak_magnitude"], rng)); la = rng.uniform(0, 2 * np.pi)
    P["leak_w"] = [lm * np.cos(la), lm * np.sin(la)]          # true slope units per unit contrast
    P["saturation_level"] = s["saturation_level"]; P["quantum"] = s["quantum"]
    P["frame_start"] = bool(rng.random() < fs["probability"])
    P["fs_nan_rows"] = int(draw(fs["nan_rows"], rng)); P["fs_amplitude"] = float(draw(fs["amplitude"], rng))
    P["fs_decay_rows"] = float(draw(fs["decay_rows"], rng)); P["fs_spikes"] = int(draw(fs["spike_pixels"], rng))
    P["pixel_um"] = float(draw(cfg["scene"]["pixel_um"], rng))
    P["scene_kind"] = None
    if preset:
        m = cfg["measured"][preset]
        j = jitter
        P["scene_kind"] = m["scene"]
        P["pixel_um"] = m["pixel_um"]
        P["rotation_deg"] = m["rotation_deg"]
        P["azimuth_deg"] = {q: m["azimuth_deg"][q] + rng.normal(0, 0.2 * j) for q in QUADRANTS}
        P["azimuth_estimate_error_deg"] = {q: float(rng.normal(0, 0.3 * j)) for q in QUADRANTS}
        P["working_distance_mm"] = m["working_distance_mm"]
        P["detector_height_mm"] = m["working_distance_mm"] - d["height_offset_mm"]
        P["r_in_mm"], P["r_out_mm"] = 3.0, 9.35
        P["emission_exponent"] = 1.0
        P["offsets"] = {q: m["offset"] for q in QUADRANTS}
        med = np.array([m["medians"][q] for q in QUADRANTS]) - m["offset"]
        P["amplitude"] = float(med.mean())
        P["gains"] = {q: float(med[k] / med.mean()) for k, q in enumerate(QUADRANTS)}
        if "quadrant_noise_per_q" in m:        # raw-unit noise of each quadrant -> before-gain sigma per quadrant
            sdq = np.array([m["quadrant_noise_per_q"][q] for q in QUADRANTS]) / np.array([P["gains"][q] for q in QUADRANTS])
            P["snr"] = float(P["amplitude"] / sdq.mean()) * float(np.exp(rng.normal(0, 0.02 * j)))
            P["quadrant_noise_factor"] = {q: float(sdq[k] / sdq.mean()) for k, q in enumerate(QUADRANTS)}
        else:
            P["snr"] = float(med.mean() / m["quadrant_noise"]) * float(np.exp(rng.normal(0, 0.05 * j)))
            P["quadrant_noise_factor"] = {q: 1.0 for q in QUADRANTS}
        K = bsd.detector_slope_sensitivity(3.0, 9.35, P["detector_height_mm"])
        P["leak_w"] = [m["leak_w_uncal"][0] / K, m["leak_w_uncal"][1] / K]
        rho = -float(m["fast_axis_lag1"])                 # MA(1) e_j - b e_(j-1): lag-1 corr = -b / (1 + b^2)
        P["fast_axis_ma"] = float((1 - np.sqrt(max(1 - 4 * rho * rho, 0.0))) / (2 * rho)) if abs(rho) > 1e-6 else 0.0
        P["common_noise_fraction"] = float(m["quadrant_noise_corr"])
        P["line_noise"] = 0.05
    if _v2(cfg):
        P["v2"] = sample_v2_params(preset_config(cfg, preset) if preset else cfg, _child_rng(rng))
    return P



# ----------------------------------------------------------------------------- v2 additions (config-gated)
#
# Every term below is active only when the config has a "v2" block (configs/sim_v2.json). With the v1
# configs (sim_default.json, sim_full.json) none of this code draws a random number or touches an
# array, so their outputs are bit-identical to the pre-v2 simulator (tests/test_sim_v2.py). v2 random
# numbers come from child generators (`Generator.spawn`), which do not advance the parent stream, so a
# v2 scene is the v1 scene of the same seed plus the v2 terms.
#
#   long_wave         relief at 8-40 um wavelengths (random plane waves) and broad steps (scene)
#   polymer_film      polymer particles count as film thickness, so the gauge darkens them (scene)
#   relief_darkening  sum loss that grows with the local slope magnitude averaged over the
#                     interaction range: exp(-a G_r(|grad h|)) on all four quadrants (signal)
#   comp_quadrupole   composition-like contrast in the quadrupole mode, next to the dipole leak (signal)
#   charging          solenoidal (curl-only) slope bias, slowly varying in space (signal)
#   gain_field        per-quadrant slowly varying gain: ramp + smooth field (signal)
#   line_artifacts    per-quadrant scan-line offsets and glitch rows, in noise units (noise)

QUAD_SIGN = {"nw": 1.0, "ne": 1.0, "sw": -1.0, "se": -1.0}       # quadrupole pattern of fimi.nn.features


def _v2(cfg: dict) -> dict:
    return cfg.get("v2") or {}


def _child_rng(rng: np.random.Generator) -> np.random.Generator:
    """Independent generator derived from `rng` without advancing its state."""
    try:
        return rng.spawn(1)[0]
    except (AttributeError, TypeError, ValueError):          # generator without a seed sequence
        return np.random.default_rng(int(rng.integers(0, 2 ** 62)))


def _prob(spec, kind):
    return float(spec.get(kind, spec.get("other", 0.0))) if isinstance(spec, dict) else float(spec)


def sample_v2_params(cfg: dict, rng: np.random.Generator) -> dict:
    """Draw the v2 signal and noise terms (every value is drawn, then switched off by its
    probability, so the stream does not depend on the probabilities)."""
    v = cfg["v2"]; out = {}
    rd = v.get("relief_darkening")
    if rd:
        on = rng.random() < float(rd.get("probability", 1.0))
        a = float(draw(rd["strength"], rng)); r = float(draw(rd["range_um"], rng))
        out["relief_strength"] = a if on else 0.0; out["relief_range_um"] = r
    cq = v.get("comp_quadrupole")
    if cq:
        out["comp_quad_w"] = float(draw(cq["magnitude"], rng)) * float(rng.choice([-1.0, 1.0]))
    ch = v.get("charging")
    if ch:
        out["charging_u"] = float(rng.random())
        out["charging_amplitude"] = float(draw(ch["amplitude"], rng))
        out["charging_scale_um"] = float(draw(ch["scale_um"], rng))
    gf = v.get("gain_field")
    if gf:
        on = rng.random() < float(gf.get("probability", 1.0))
        out["gain_field_amplitude"] = float(draw(gf["amplitude"], rng)) if on else 0.0
        out["gain_field_scale_um"] = float(draw(gf["scale_um"], rng))
        out["gain_field_ramp_fraction"] = float(draw(gf["ramp_fraction"], rng))
        out["gain_field_slow_axis"] = bool(rng.random() < float(gf.get("slow_axis_probability", 0.5)))
    la = v.get("line_artifacts")
    if la:
        on = rng.random() < float(la.get("probability", 1.0))
        out["line_row_sigma"] = float(draw(la["row_offset_sigma"], rng)) if on else 0.0
        out["line_glitch_fraction"] = float(draw(la["glitch_row_fraction"], rng)) if on else 0.0
        out["line_glitch_sigma"] = float(draw(la["glitch_sigma"], rng))
    out["seed"] = int(rng.integers(0, 2 ** 62))                 # stream for the per-pixel v2 fields
    return out


def add_long_wave(sc: Scene, lw: dict, rng: np.random.Generator) -> None:
    """Long-wavelength relief in place: a sum of plane waves (wavelength 8-40 um, so a crop sees
    tilt and curvature) and, independently, a broad step whose edge crosses the frame (a feature
    wider than the crop). On polymer the added relief is film thickness, darkened by the gauge."""
    ny, nx = sc.height.shape; p = sc.pixel_um
    on = rng.random() < float(lw["probability"])
    st = rng.random() < float(lw["step_probability"])
    nwav = int(draw(lw["n_waves"], rng)); rms = float(draw(lw["rms_nm"], rng)) / 1000
    waves = [(float(draw(lw["wavelength_um"], rng)), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), rng.normal())
             for _ in range(max(nwav, 1))]
    H = float(draw(lw["step_height_nm"], rng)) / 1000 * float(rng.choice([-1.0, 1.0]))
    w = float(draw(lw["step_width_um"], rng)); th = rng.uniform(0, 2 * np.pi)
    cx, cy = rng.uniform(0.15, 0.85) * nx * p, rng.uniform(0.15, 0.85) * ny * p
    curv = rng.normal(0, 0.02)                                   # 1/um, gently curved edge
    if not (on or st):
        return
    yy, xx = np.mgrid[0:ny, 0:nx] * p
    add = np.zeros((ny, nx))
    if on:
        a2 = 0.0
        for lam, ang, ph, a in waves:
            add += a * np.cos(2 * np.pi * (xx * np.cos(ang) + yy * np.sin(ang)) / lam + ph)
            a2 += a * a / 2
        add *= rms / np.sqrt(max(a2, 1e-12))
    if st:
        u = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
        v = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
        d = u + curv * v ** 2
        m = _smoothstep(d / max(w, p))
        add += H * m
        band = np.abs(d) < 1.5 * max(w, p)
        if band.any() and abs(H) * 1000 >= RELIEF_MIN_NM:
            fid = len(sc.features) + 1
            sc.cause[band] |= np.uint8(1)
            sc.feature_id[band & (sc.feature_id == 0)] = fid
            rows, cols = np.nonzero(band)
            sc.features.append({"id": fid, "type": "broad_step", "bbox": [int(rows.min()), int(cols.min()), int(rows.max() + 1), int(cols.max() + 1)],
                                "area_px": int(band.sum()), "height_nm": float(H * 1000), "comp_contrast": 0.0, "cause": "topography",
                                "width_um": float(w), "length_um": float(np.hypot(nx, ny) * p)})
    sc.height = sc.height + add
    if sc.kind == "polymer" and sc.film is not None:
        sc.film = sc.film + add
        sc.eta = sc.eta - sc.film_k * (add - np.median(add))


def _unit_field(shape, p_um, scale_um, rng):
    """Unit-variance smooth random field; generated on a coarse grid (scale >> pixel) and zoomed."""
    ny, nx = shape
    f = max(1, int(scale_um / p_um / 4))
    cy, cx = max(ny // f, 8), max(nx // f, 8)
    z = _random_field((cy, cx), p_um * ny / cy, scale_um, rng)
    if (cy, cx) != (ny, nx):
        z = ndi.zoom(z, (ny / cy, nx / cx), order=1)[:ny, :nx]
        z = (z - z.mean()) / (z.std() + 1e-12)
    return z


def _ramp(shape, ang):
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.cos(ang) * (xx / max(nx - 1, 1) - 0.5) + np.sin(ang) * (yy / max(ny - 1, 1) - 0.5)
    return r / (r.std() + 1e-12)


def v2_relief_factor(gx, gy, p_um, V: dict):
    """exp(-a G_r(|grad h|)): the sum loss from relief, averaged over the interaction range r."""
    a = V.get("relief_strength", 0.0)
    if a <= 0:
        return None
    g = ndi.gaussian_filter(np.hypot(gx, gy), max(V["relief_range_um"] / p_um, 0.3))
    return np.exp(-a * g)


def v2_quadrant_fields(shape, p_um, kind, V: dict, cfg: dict, K: float, az_deg: dict, c: np.ndarray, rng):
    """Multiplicative per-quadrant factors (4, ny, nx) of the v2 signal terms, or None."""
    v = _v2(cfg)
    fac = np.ones((4,) + tuple(shape))
    used = False
    wq = V.get("comp_quad_w", 0.0)
    if wq:
        for k, q in enumerate(QUADRANTS):
            fac[k] *= np.clip(1 - K * wq * QUAD_SIGN[q] * c, 0.05, None)
        used = True
    if "charging_u" in V and V["charging_amplitude"] > 0 and V["charging_u"] < _prob(v["charging"]["probability"], kind):
        psi = _unit_field(shape, p_um, V["charging_scale_um"], rng)
        dy, dx = np.gradient(psi)
        bx, by = dy, -dx                                       # solenoidal: pure curl, no gradient part
        s = np.sqrt(np.mean(bx ** 2 + by ** 2)) + 1e-12
        bx, by = bx / s * V["charging_amplitude"], by / s * V["charging_amplitude"]
        for k, q in enumerate(QUADRANTS):
            u = bsd._azimuth_vec(az_deg[q])
            fac[k] *= np.clip(1 - K * (u[0] * bx + u[1] * by), 0.05, None)
        used = True
    A = V.get("gain_field_amplitude", 0.0)
    if A > 0:
        rf = V["gain_field_ramp_fraction"]
        for k in range(4):
            ang = np.pi / 2 if V["gain_field_slow_axis"] else rng.uniform(0, 2 * np.pi)
            f = rf * _ramp(shape, ang) * rng.normal() + (1 - rf) * _unit_field(shape, p_um, V["gain_field_scale_um"], rng)
            fac[k] *= 1 + A * f
        used = True
    return fac if used else None


def v2_line_noise(shape, V: dict, rng):
    """Per-quadrant row offsets and glitch rows (4, ny, 1), in units of the pixel noise sd, or None."""
    s, gfrac = V.get("line_row_sigma", 0.0), V.get("line_glitch_fraction", 0.0)
    if s <= 0 and gfrac <= 0:
        return None
    ny = shape[0]
    e = s * rng.normal(size=(4, ny, 1))
    g = rng.random(ny) < gfrac
    if g.any():
        e[:, g] += V["line_glitch_sigma"] * rng.normal(size=(4, int(g.sum()), 1))
    return e


# ----------------------------------------------------------------------------- detector physics

def _directions(az_deg: dict, r_in, r_out, height, n_alpha, n_phi):
    """Quadrature directions (unit 3-vectors, image x right / y down / z up) and solid-angle
    weights over each annular quadrant sector."""
    a1, a2 = np.arctan(r_in / height), np.arctan(r_out / height)
    ea = np.linspace(a1, a2, n_alpha + 1); al = 0.5 * (ea[1:] + ea[:-1]); da = np.diff(ea)
    D, W = [], []
    for q in QUADRANTS:
        phi0 = np.radians(az_deg[q])
        ep = np.linspace(phi0 - np.pi / 4, phi0 + np.pi / 4, n_phi + 1); ph = 0.5 * (ep[1:] + ep[:-1])
        A, F = np.meshgrid(al, ph, indexing="ij")
        dirs = np.stack([np.sin(A) * np.cos(F), -np.sin(A) * np.sin(F), np.cos(A)], -1).reshape(-1, 3)
        w = (np.sin(A) * da[:, None] * (np.pi / 2 / n_phi)).ravel()
        D.append(dirs); W.append(w)
    return np.stack(D), np.stack(W), (a1, a2)


def _response(gx, gy, D, W, m):
    """R_i for slopes (gx, gy) (any shape): cosine^m emission about the normal, collected by each
    quadrant sector, relative to a flat surface. Returns (4, *shape)."""
    g = np.stack([np.ravel(gx), np.ravel(gy)], 1)
    N = np.c_[-g, np.ones(len(g))] / np.sqrt(1 + (g ** 2).sum(1))[:, None]
    dot = np.clip(np.einsum("qdk,nk->qdn", D, N), 0, None) ** m
    flat = (np.clip(D[..., 2], 0, None) ** m * W).sum(1)
    R = np.einsum("qd,qdn->qn", W, dot) / flat[:, None]
    return R.reshape((4,) + np.shape(gx))


def response_lut(az_deg, r_in, r_out, height, m, n_alpha=8, n_phi=10, size=97):
    """Lookup table of R_i on a grid uniform in arctan(slope) per axis (dense at small slopes)."""
    D, W, (a1, a2) = _directions(az_deg, r_in, r_out, height, n_alpha, n_phi)
    t = np.linspace(-1.5, 1.5, size)
    TX, TY = np.meshgrid(np.tan(t), np.tan(t))           # rows = gy, cols = gx
    R = _response(TX, TY, D, W, m)
    # small-slope sensitivity: R_i(eps u_i) = 1 - K eps
    eps = 1e-3
    K = []
    for k, q in enumerate(QUADRANTS):
        u = bsd._azimuth_vec(az_deg[q])
        K.append((1 - _response(np.array([eps * u[0]]), np.array([eps * u[1]]), D, W, m)[k, 0]) / eps)
    return {"R": R, "t": t, "K": float(np.mean(K)), "alpha_deg": (float(np.degrees(a1)), float(np.degrees(a2)))}


def _lookup(lut, gx, gy):
    t = lut["t"]; n = len(t)
    cx = (np.arctan(gx) - t[0]) / (t[-1] - t[0]) * (n - 1)
    cy = (np.arctan(gy) - t[0]) / (t[-1] - t[0]) * (n - 1)
    cx = np.clip(cx, 0, n - 1); cy = np.clip(cy, 0, n - 1)
    return np.stack([ndi.map_coordinates(lut["R"][k], [cy, cx], order=1, mode="nearest") for k in range(4)])


def _shift_edge(a, dy, dx):
    """out(y, x) = a(y + dy, x + dx) with edge replication (integer shifts)."""
    ny, nx = a.shape
    ys = np.clip(np.arange(ny) + dy, 0, ny - 1); xs = np.clip(np.arange(nx) + dx, 0, nx - 1)
    return a[ys][:, xs]


def horizon_tan(h, p_um, az_deg, max_px):
    """tan of the horizon elevation looking from each pixel toward azimuth `az_deg` (image
    convention), max over 1..max_px steps (nearest-pixel marching)."""
    u = bsd._azimuth_vec(az_deg)
    best = np.full(h.shape, -np.inf)
    for k in range(1, int(max_px) + 1):
        dx, dy = int(round(k * u[0])), int(round(k * u[1]))
        if dx == 0 and dy == 0:
            continue
        dist = np.hypot(dx, dy) * p_um
        best = np.maximum(best, (_shift_edge(h, dy, dx) - h) / dist)
    return best


def shadow_visibility(h, p_um, az_deg: dict, alpha_deg, max_px=48):
    """Fraction of each quadrant's elevation range visible over the local horizon (4, ny, nx)."""
    a1, a2 = alpha_deg
    e_lo, e_hi = np.radians(90 - a2), np.radians(90 - a1)
    g = np.hypot(*np.gradient(h, p_um))
    if g.max() < 0.8 * np.tan(e_lo):
        return np.ones((4,) + h.shape)
    rng_h = float(h.max() - h.min())
    steps = int(min(max_px, np.ceil(rng_h / (np.tan(e_lo) * p_um)) + 1))
    V = []
    for q in QUADRANTS:
        hz = np.arctan(np.maximum(horizon_tan(h, p_um, az_deg[q], steps), 0))
        V.append(np.clip((e_hi - hz) / (e_hi - e_lo), 0, 1))
    return np.stack(V)


# ----------------------------------------------------------------------------- forward model

def render_bsd(scene: Scene, P: dict, cfg: dict, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Four quadrant images (4, ny, nx), raw signal units, NaN in frame-start rows. Returns
    (quadrants, aux) with aux holding the true slope sensitivity K, shadow map, contrast etc."""
    h = scene.height; p = scene.pixel_um
    d = cfg["detector"]
    gy, gx = np.gradient(h, p)
    lut = response_lut(P["azimuth_deg"], P["r_in_mm"], P["r_out_mm"], P["detector_height_mm"], P["emission_exponent"],
                       d["n_alpha"], d["n_phi"], d["lut_size"])
    R = _lookup(lut, gx, gy)
    cos_t = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
    T = ((1 + cos_t) / 2) ** (-P["tilt_yield_power"]) * cos_t ** P["extra_cos_power"]
    V = shadow_visibility(h, p, P["azimuth_deg"], lut["alpha_deg"])
    C = ndi.gaussian_filter(scene.eta, P["comp_blur_px"]) if P["comp_blur_px"] > 0.05 else scene.eta
    hs = ndi.gaussian_filter(h, 1.0)
    curv = -ndi.laplace(hs) / p                                     # slope change per pixel (convex > 0)
    E = 1 + P["edge_brightening"] * np.tanh(np.clip(curv, 0, None) / 0.1)
    uc = bsd._azimuth_vec(P["common_directional_azimuth_deg"])
    Dc = np.clip(1 - P["common_directional"] * lut["K"] * (uc[0] * gx + uc[1] * gy), 0.2, None)
    common_factor = P["amplitude"] * C * T * E * Dc
    V2P = P.get("v2")
    if V2P:
        rng2 = np.random.default_rng(V2P["seed"])
        Yr = v2_relief_factor(gx, gy, p, V2P)
        if Yr is not None:
            common_factor = common_factor * Yr
    base = common_factor[None] * R * V
    # composition-to-slope leak, proportional to the composition-like contrast
    cm = base.mean(0)
    c = cm / np.median(cm) - 1
    w = P["leak_w"]
    for k, q in enumerate(QUADRANTS):
        u = bsd._azimuth_vec(P["azimuth_deg"][q])
        base[k] *= np.clip(1 - lut["K"] * (u[0] * w[0] + u[1] * w[1]) * c, 0.05, None)
    if V2P:
        fq = v2_quadrant_fields(h.shape, p, scene.kind, V2P, cfg, lut["K"], P["azimuth_deg"], c, rng2)
        if fq is not None:
            base = base * fq
    if P["psf_sigma_px"] > 0.05:
        base = np.stack([ndi.gaussian_filter(b, P["psf_sigma_px"]) for b in base])
    ny, nx = h.shape
    rows = np.arange(ny)
    if P["frame_start"]:
        n0 = P["fs_nan_rows"]
        base *= (1 + P["fs_amplitude"] * np.exp(-np.clip(rows - n0, 0, None) / P["fs_decay_rows"]))[None, :, None]
    # noise: shot + read, partly common, MA-correlated along the fast axis, row jitter
    med = float(np.median(base))
    sig0 = P["amplitude"] / P["snr"]
    rel = np.clip(base / max(med, 1e-9), 0, None)
    qf = np.array([P.get("quadrant_noise_factor", {}).get(q, 1.0) for q in QUADRANTS])[:, None, None]
    sd = sig0 * qf * np.sqrt(P["shot_fraction"] * rel + (1 - P["shot_fraction"]))
    cf = P["common_noise_fraction"]
    e = np.sqrt(1 - cf) * rng.normal(size=base.shape) + np.sqrt(cf) * rng.normal(size=(1, ny, nx))
    b = P["fast_axis_ma"]
    if abs(b) > 1e-3:
        e = (e - b * np.concatenate([e[..., :1], e[..., :-1]], -1)) / np.sqrt(1 + b * b)
    e += P["line_noise"] * rng.normal(size=(1, ny, 1))
    if V2P:
        el = v2_line_noise(h.shape, V2P, rng2)
        if el is not None:
            e = e + el
    gains = np.array([P["gains"][q] for q in QUADRANTS])[:, None, None]
    offs = np.array([P["offsets"][q] for q in QUADRANTS])[:, None, None]
    S = offs + gains * (base + sd * e)
    if P["frame_start"]:
        n0 = min(P["fs_nan_rows"], ny - 1)
        if P["fs_spikes"] > 0:
            c0 = rng.integers(0, max(nx - P["fs_spikes"], 1))
            vals = rng.uniform(0.3, 0.97, P["fs_spikes"])
            S[:, n0, c0:c0 + P["fs_spikes"]] = vals[None, :S[:, n0, c0:c0 + P["fs_spikes"]].shape[-1]]
        S[:, :n0] = np.nan
    S = np.clip(S, 0.0, P["saturation_level"])
    if P["quantum"]:
        S = np.round(S / P["quantum"]) * P["quantum"]
    K_nom = bsd.detector_slope_sensitivity(3.0, 9.35, P["working_distance_mm"] - d["height_offset_mm"])
    aux = {"K_true": lut["K"], "K_nom": K_nom, "alpha_deg": lut["alpha_deg"], "shadow": V.min(0),
           "contrast_true": c, "noise_sigma": sig0}
    return S.astype(np.float32), aux


def render_se(scene: Scene, P_se: dict, rng) -> np.ndarray:
    """Secondary-electron image: sec(theta)^k tilt contrast, edge brightening, shadowing toward the
    side detector, weak composition term, shot noise. Arbitrary units around 1."""
    h, p = scene.height, scene.pixel_um
    gy, gx = np.gradient(h, p)
    sec = np.sqrt(1 + gx ** 2 + gy ** 2)
    tilt = sec ** P_se["tilt_power"]
    s = max(P_se["edge_sigma_um"] / p, 0.5)
    curv = np.clip(-ndi.gaussian_laplace(h, s) / p, 0, None)
    edge = 1 + P_se["edge_gain"] * np.tanh(curv / 0.05)
    el = np.radians(P_se["detector_elevation_deg"])
    hz = np.arctan(np.maximum(horizon_tan(h, p, P_se["detector_azimuth_deg"], 24), 0))
    vis = 0.6 + 0.4 * np.clip((np.pi / 2 - hz) / (np.pi / 2 - el), 0, 1)
    img = tilt * edge * vis * (1 + P_se["eta_weight"] * (scene.eta - 1))
    img = img / np.median(img)
    return (img + rng.normal(size=img.shape) * np.sqrt(np.clip(img, 0, None)) / P_se["snr"]).astype(np.float32)


def render_eds(scene: Scene, P_eds: dict, rng) -> dict:
    """Coarse two-element EDS maps (Poisson counts) binned to the EDS pixel. The B fraction tracks
    eta linearly (a proxy for Z contrast); X-ray range blur; exit-path absorption where the local
    horizon toward the EDS detector exceeds its take-off angle."""
    h, p = scene.height, scene.pixel_um
    fb = np.clip(P_eds["matrix_fraction_b"] + P_eds["fraction_b_per_eta"] * (scene.eta - 1), 0, 1)
    fb = ndi.gaussian_filter(fb, P_eds["xray_range_um"] / p / 2.355)
    el = np.radians(P_eds["detector_elevation_deg"])
    hz = np.arctan(np.maximum(horizon_tan(h, p, P_eds["detector_azimuth_deg"], 32), 0))
    trans = np.clip(1 - (hz - el) / (np.pi / 2 - el), 0.2, 1)
    trans = np.where(hz > el, trans, 1.0)
    b = max(int(round(P_eds["pixel_um"] / p)), 1)
    ny, nx = (h.shape[0] // b) * b, (h.shape[1] // b) * b
    def binned(a):
        return a[:ny, :nx].reshape(ny // b, b, nx // b, b).mean((1, 3))
    N = P_eds["counts_per_pixel"]
    lam_b = binned(fb * trans) * N; lam_a = binned((1 - fb) * trans) * N
    A, B = P_eds["elements"]
    return {A: rng.poisson(lam_a).astype(np.float32), B: rng.poisson(lam_b).astype(np.float32),
            "fraction_true_" + B: binned(fb).astype(np.float32), "bin": b}


def simulate_afm(scene: Scene, P_afm: dict, rng) -> dict:
    """AFM 'measurement' of the true height on the BSD grid, with the artifacts measured on the
    real scans (afm.md): tip dilation (cone + sphere), resampling to the AFM pixel, directional
    feedback low-pass and parachuting on downhill slopes in each pass, line offsets, frame-start
    transient and bow, white noise; then the same leveling as `fimi.afm.ground_truth` (masked plane
    + median-of-differences line offsets) on the mean of the two passes."""
    from fimi import afm as fafm
    h, p = scene.height, scene.pixel_um
    ny, nx = h.shape
    tip = fafm.nominal_tip(p, P_afm["tip_half_angle_deg"], P_afm["tip_radius_nm"] / 1000, P_afm["tip_half_size_px"])
    z = fafm.dilate(h, tip)
    # resample to the AFM pixel and back (AFM pixels are coarser than BSD pixels)
    f = p / P_afm["afm_pixel_um"]
    if f < 0.98:
        zs = ndi.zoom(ndi.gaussian_filter(z, 0.42 * np.sqrt(1 / f ** 2 - 1)), f, order=1)
        z = ndi.zoom(zs, (ny / zs.shape[0], nx / zs.shape[1]), order=1)[:ny, :nx]

    def one_pass(zz, reverse):
        a = zz[:, ::-1] if reverse else zz
        out = np.empty_like(a)
        tau = P_afm["feedback_tau_px"]; k = 1.0 / (1.0 + tau)
        drop = P_afm["parachute_slope"] * p
        out[:, 0] = a[:, 0]
        for j in range(1, a.shape[1]):
            follow = out[:, j - 1] + k * (a[:, j] - out[:, j - 1])  # first-order feedback lag
            out[:, j] = np.maximum(follow, out[:, j - 1] - drop)     # parachuting: cannot fall faster than `drop`
        return out[:, ::-1] if reverse else out
    tr, rr = one_pass(z, False), one_pass(z, True)
    rows = np.arange(ny)
    line = rng.normal(0, P_afm["line_offset_nm"] / 1000, ny)
    trans = P_afm["transient_nm"] / 1000 * np.exp(-rows / max(P_afm["transient_rows"] / 3, 1))
    bow = P_afm["bow_nm"] / 1000 * ((rows / ny - 0.5) ** 2 - 1 / 12) * 4
    common = (line + trans + bow)[:, None]
    sig = P_afm["noise_nm"] / 1000
    tr = tr + common + rng.normal(0, sig, h.shape)
    rr = rr + common + rng.normal(0, sig, h.shape)
    mean = 0.5 * (tr + rr)
    lev, bg = fafm.level(mean, "lines_median_diff_masked")
    if not np.isfinite(lev).all():                  # degenerate (noise-free, featureless) input
        lev = mean - np.median(mean)
    return {"height": lev.astype(np.float32), "trace": tr.astype(np.float32), "retrace": rr.astype(np.float32),
            "noise_um": sig / np.sqrt(2), "transient_rows": int(P_afm["transient_rows"])}


def sample_aux_params(cfg: dict, rng) -> dict:
    """Parameters for the SE, EDS and AFM renderers."""
    out = {}
    for key in ("se", "eds", "afm"):
        out[key] = {k: (draw(v, rng) if k not in ("elements",) else v) for k, v in cfg[key].items()}
    out["afm"]["tip_half_size_px"] = int(cfg["afm"]["tip_half_size_px"])
    out["afm"]["transient_rows"] = int(out["afm"]["transient_rows"])
    return out


# ----------------------------------------------------------------------------- top level

def simulate(rng: np.random.Generator | None = None, n: int = 256, *, ny: int | None = None, cfg: dict | None = None,
             kind: str | None = None, preset: str | None = None, params: dict | None = None,
             pixel_um: float | None = None, with_se: bool = False, with_eds: bool = False, with_afm: bool = False,
             scene: Scene | None = None) -> dict:
    """One synthetic acquisition with exact truth.

    Returns {"quadrants": (4, ny, n) float32 raw signal (NaN rows at frame start),
             "truth": {height (um), slope_x, slope_y (dimensionless, np.gradient), eta, cause, feature_id,
                       shadow (min visibility over quadrants), features (list of dicts), kind},
             "meta": what a user of the real instrument knows: pixel_um, offset_nominal (0.048),
                     K_nom (Lambertian prior from the nominal detector geometry), azimuth_deg_est
                     (true azimuths + estimation error), working_distance_mm,
             "params": every sampled nuisance parameter (incl. K_true),
             optional "se", "eds", "afm"}.
    """
    rng = rng or np.random.default_rng()
    cfg = cfg or load_config()
    P = params or sample_params(cfg, rng, preset)
    if preset:
        cfg = preset_config(cfg, preset)
    if pixel_um is not None:
        P["pixel_um"] = float(pixel_um)
    sc = scene or make_scene(kind or P.get("scene_kind"), n, P["pixel_um"], cfg, rng, ny)
    q, aux = render_bsd(sc, P, cfg, rng)
    gy, gx = np.gradient(sc.height, sc.pixel_um)
    az_est = {k: P["azimuth_deg"][k] + P["azimuth_estimate_error_deg"][k] for k in QUADRANTS}
    P = dict(P, K_true=aux["K_true"], K_nom=aux["K_nom"], noise_sigma=aux["noise_sigma"])
    out = {"quadrants": q,
           "truth": {"height": sc.height.astype(np.float32), "slope_x": gx.astype(np.float32), "slope_y": gy.astype(np.float32),
                     "eta": sc.eta.astype(np.float32), "cause": sc.cause, "feature_id": sc.feature_id,
                     "shadow": aux["shadow"].astype(np.float32), "features": sc.features, "kind": sc.kind},
           "meta": {"pixel_um": sc.pixel_um, "offset_nominal": P["offset_nominal"], "K_nom": aux["K_nom"],
                    "azimuth_deg_est": az_est, "working_distance_mm": P["working_distance_mm"]},
           "params": P}
    if with_se or with_eds or with_afm:
        A = sample_aux_params(cfg, rng)
        out["params"]["aux"] = A
        if with_se:
            out["se"] = render_se(sc, A["se"], rng)
        if with_eds:
            out["eds"] = render_eds(sc, A["eds"], rng)
        if with_afm:
            out["afm"] = simulate_afm(sc, A["afm"], rng)
    return out


def classical_inputs(sim_out: dict) -> tuple[np.ndarray, "bsd.Geometry", float, float]:
    """(quadrants, geometry from the estimated azimuths, K_nom, nominal offset): what a classical
    pipeline gets for a simulated acquisition."""
    m = sim_out["meta"]
    return sim_out["quadrants"].astype(np.float64), bsd.geometry_from_azimuths(m["azimuth_deg_est"], "custom"), m["K_nom"], m["offset_nominal"]
