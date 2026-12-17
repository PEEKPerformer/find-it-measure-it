"""Sequential planner: plan -> measure -> update -> re-plan, on top of fimi.planner.

    from fimi.twin import ReplayTwin
    from fimi.loop import build_tiles, SequentialPlanner
    tw = ReplayTwin.from_field("brass", "main")
    tiles = build_tiles(tw)                                   # candidate 3 um tiles, fast channels only
    sp = SequentialPlanner(tiles, "Find the roughest areas ...", costs=tile_costs(tw, tiles))
    while (step := sp.plan()) is not None:
        ob = tw.measure(step["action"])
        sp.update(step["action"], ob)                         # gain, thickness coefficient, proxy calibration, ranking

What is updated after every measurement (all closed form, nothing learned by gradient descent):

(i)  PhysCal.  The field's BSD height gain g (AFM height per unit of BSD height at the Lambertian prior
     gain) and, on a thin film, the BSD-sum thickness coefficient k (nm of AFM height per 1 % of sum
     contrast): Gaussian linear regression of the measured AFM pixels on the BSD height (and sum contrast)
     pixels of the same box, each plane-leveled over the tile; conjugate normal prior, residual variance
     plugged in, pixel count deflated to an effective count (pixels closer than the BSD band limit of
     0.5 um are not independent). Prior: g = 1 +- the no-AFM uncertainty of that field
     (fimi.calibrate.prior_gain_rel_sigma, 39-62 %, from the OTHER fields); k from the other polymer field.
(ii) ProxyCal. Tile-level calibration from the fast-channel proxies to the AFM statistic the request asks
     about (Sq in 1 um windows, or relief p98-p2):
         log AFM_q(tile) = mean_log(F_q) + a + b (log F_q(tile) - mean_log(F_q)) + c z_SE(tile) [+ EDS terms] + e
     F_q = the same statistic of the fused map g * BSD + k * contrast at the current (g, k); z_SE = z-scored
     log SE texture. Normal-inverse-gamma prior on (a, b, c, ..., noise) taken from the other fields
     (leave-one-field-out, fimi.loop_eval.lofo_prior), posterior by the textbook update. The intercept's
     prior variance contains the current relative variance of the fused level, so it tightens when (i) does.
     Without BSD (shipping configuration, wire) the level prior comes from the other fields' AFM levels.
(iii) Match probabilities. Posterior samples of the unmeasured tiles' values give, per sample, the field
     quantile the request refers to ("roughest" = above the 90th percentile of the field); P(match) of a
     tile is the fraction of samples in which it qualifies, times the material probability from EDS.

Lookahead. The next tile maximizes the expected number of qualifying tiles in the next 1 + R scans,
    score(i) = P_i + E_y[ sum of the R largest P_j(y), j != i ],
with R = (targets still needed) - 1 (at least 1) and the expectation over the predictive distribution of
tile i's own outcome y (5 quantile nodes); P_j(y) is recomputed after a fantasy update that includes the
gain information tile i's BSD relief would add. Greedy (lookahead off) is score(i) = P_i. Because the sum
of the R largest is convex in the P_j, the lookahead term can only add value for information: a tile that
pins the calibration can be chosen ahead of the currently likeliest target. Every plan step reports both.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field

import numpy as np
import pandas as pd
from scipy import stats as sps

from fimi import planner as P
from fimi.query import QuerySpec, parse

QSTAT = {"roughness": "sq", "relief": "relief"}            # request quantity -> tile statistic
CORR_LEN_UM = 0.5        # BSD band limit: pixels closer than this are not independent (effective sample size)
LOOK_TOL = 0.02          # numerical tolerance: lookahead overrides greedy only by more than this (MC resolution)
N_MC = 512
FANTASY_Q = (0.1, 0.3, 0.5, 0.7, 0.9)


# =============================================================================== tiles (fast channels only)

@dataclass
class Tiles:
    sample: str
    field: str
    df: pd.DataFrame                 # one row per candidate tile; no AFM-derived column
    px: float
    tpx: int
    wpx: int
    tile_um: float
    window_um: float
    offset_um: tuple
    box_um: float                    # AFM box side = tile + 2 k sigma_registration
    smooth_um: float = 0.1
    B: np.ndarray | None = None      # (n, tpx, tpx) BSD height at the prior gain, nm
    C: np.ndarray | None = None      # (n, tpx, tpx) BSD sum contrast, %
    V: np.ndarray | None = None      # (n, tpx, tpx) valid fast-channel pixels
    thin_film: bool = False
    XtX: list | None = None          # per tile: X'X of the plane-leveled [BSD height, (contrast)] pixels
    var_b: float = 0.0               # mean within-tile variance of the BSD height (nm^2) and of the contrast (%^2)
    var_c: float = 0.0

    def subset(self, keep) -> "Tiles":
        """The same tiles restricted to index array `keep` (block jackknife)."""
        keep = np.asarray(keep, int)
        cut = lambda a: None if a is None else a[keep]
        return Tiles(self.sample, self.field, self.df.iloc[keep].reset_index(drop=True), self.px, self.tpx, self.wpx,
                     self.tile_um, self.window_um, self.offset_um, self.box_um, self.smooth_um, cut(self.B), cut(self.C),
                     cut(self.V), self.thin_film, None if self.XtX is None else [self.XtX[i] for i in keep],
                     self.var_b, self.var_c)

    def __len__(self):
        return len(self.df)

    def center_um(self, i: int) -> tuple:
        return (float(self.df.c0.iat[i]) + self.tpx / 2) * self.px, (float(self.df.r0.iat[i]) + self.tpx / 2) * self.px

    def box_action(self, i: int, shift_um=(0.0, 0.0)) -> dict:
        x, y = self.center_um(i)
        t = self.tpx * self.px
        return {"kind": "afm_scan", "x_um": x + shift_um[0], "y_um": y + shift_um[1], "w_um": self.box_um,
                "h_um": self.box_um, "core": [x + shift_um[0], y + shift_um[1], t, t], "tile": str(self.df.feature_id.iat[i])}

    def eds_action(self, i: int) -> dict:
        x, y = self.center_um(i)
        t = self.tpx * self.px
        return {"kind": "eds_map", "x_um": x, "y_um": y, "w_um": t, "h_um": t, "tile": str(self.df.feature_id.iat[i])}


def _deplane(z: np.ndarray, m: np.ndarray) -> np.ndarray:
    """z minus its least-squares plane over mask m (NaN outside m)."""
    out = np.full(z.shape, np.nan)
    yy, xx = np.nonzero(m)
    if yy.size < 12:
        return out
    A = np.c_[np.ones(yy.size), xx, yy]
    coef, *_ = np.linalg.lstsq(A, z[yy, xx], rcond=None)
    out[yy, xx] = z[yy, xx] - A @ coef
    return out


def tile_table(fast: dict, tile_um: float = 3.0, window_um: float = 1.0, offset_um=(0.0, 0.0), sample="brass",
               field="main", afm_h=None, afm_valid=None, afm_rel_sigma: float = 0.1, afm_noise_nm: float = 4.0,
               bsd_rel_sigma: float = 0.5) -> pd.DataFrame:
    """Site table computed from maps alone, with the columns fimi.planner.find needs (used for synthetic fields
    and by tests; real fields use fimi.planner.grid_sites, which this mirrors). afm_h / afm_valid given: the
    AFM truth columns are added (evaluator side only)."""
    px = float(fast["pixel_um"])
    se, foot = fast["se_hp"], fast["footprint"]
    bsd, bval = fast.get("bsd_h"), fast.get("bsd_valid")
    ny, nx = se.shape
    tpx, wpx = int(round(tile_um / px)), max(5, int(round(window_um / px)))
    o_r, o_c = int(round(offset_um[1] / px)), int(round(offset_um[0] / px))
    rows = []
    for r0 in range(o_r, ny - tpx + 1, tpx):
        for c0 in range(o_c, nx - tpx + 1, tpx):
            sl = (slice(r0, r0 + tpx), slice(c0, c0 + tpx))
            row = {"feature_id": f"T{r0 // tpx:02d}{c0 // tpx:02d}", "tile_row": r0 // tpx, "tile_col": c0 // tpx,
                   "scan_footprint_frac": float(foot[sl].mean()), "sample": sample, "field": field, "kind": "site",
                   "cx_um": (c0 + tpx / 2) * px, "cy_um": (r0 + tpx / 2) * px, "bbox_x0_um": c0 * px,
                   "bbox_x1_um": (c0 + tpx) * px, "bbox_y0_um": r0 * px, "bbox_y1_um": (r0 + tpx) * px,
                   "area_um2": tile_um ** 2, "equiv_diam_um": tile_um, "elongation": 1.0, "detected_in": "grid",
                   "resolvable_afm": 1.0, "resolvable_bsd": float(bsd is not None), "resolvable_eds": 1.0,
                   "reg_sigma_um": 0.05, "se_texture": float(np.sqrt(np.nanmean(se[sl] ** 2)))}
            if bsd is not None:
                st = P._tile_height_stats(bsd, bval & np.isfinite(bsd), r0, c0, tpx, wpx)
                row.update(in_bsd=float(st["frac"] >= 0.8), bsd_frac=st["frac"], bsd_sq_nm=st["sq"] * 1e3,
                           bsd_relief_nm=st["relief"] * 1e3, bsd_height_nm=st["height"] * 1e3, bsd_depth_nm=st["depth"] * 1e3)
                for q in ("sq", "relief", "height", "depth"):
                    row[f"bsd_{q}_sigma_nm"] = bsd_rel_sigma * abs(row[f"bsd_{q}_nm"]) + 0.1
            else:
                row.update(in_bsd=0.0, bsd_frac=0.0)
            for nm, a in (fast.get("eds") or {}).items():
                row[f"eds_p_{nm}"] = float(np.nanmean(a[sl]))
            if fast.get("eds"):
                row["in_eds"] = 1.0
            if afm_h is not None:
                hs = P._nan_smooth(np.where(afm_valid, afm_h, np.nan), 0.1 / px) if "_afm_s" not in fast else fast["_afm_s"]
                fast["_afm_s"] = hs
                st = P._tile_height_stats(hs, afm_valid & np.isfinite(hs), r0, c0, tpx, wpx)
                row.update(afm_frac=st["frac"], in_afm=float(st["frac"] >= 0.5), afm_sq_nm=st["sq"] * 1e3,
                           afm_relief_nm=st["relief"] * 1e3, afm_height_nm=st["height"] * 1e3, afm_depth_nm=st["depth"] * 1e3,
                           afm_sq_sigma_nm=math.hypot(afm_rel_sigma * st["sq"] * 1e3, afm_noise_nm / 10),
                           afm_relief_sigma_nm=math.hypot(afm_rel_sigma * st["relief"] * 1e3, afm_noise_nm / 2),
                           afm_height_sigma_nm=math.hypot(afm_rel_sigma * st["height"] * 1e3, afm_noise_nm / 2))
            rows.append(row)
    fast.pop("_afm_s", None)
    df = P._ensure_columns(pd.DataFrame(rows))
    df.attrs.update(tile_um=tile_um, window_um=window_um, notes=["site table from maps (fimi.loop.tile_table)"])
    return df


def candidate_sites(sites: pd.DataFrame) -> pd.DataFrame:
    """Evaluation tiles chosen by geometry only: fimi.planner.retro_eval_sites (>= 90 % inside the AFM scan
    rectangle, >= 80 % valid BSD); on a field without BSD the BSD condition is dropped."""
    if "bsd_frac" in sites and (pd.to_numeric(sites["bsd_frac"], errors="coerce").fillna(0) > 0).any():
        return P.retro_eval_sites(sites)
    ev = sites[sites["scan_footprint_frac"] >= P.RETRO_FOOTPRINT_MIN].reset_index(drop=True)
    ev.attrs = dict(sites.attrs)
    return ev


def build_tiles(twin, sites: pd.DataFrame | None = None, *, tile_um: float = 3.0, window_um: float = 1.0,
                offset_um=(0.0, 0.0), k_sigma: float | None = None) -> Tiles:
    """Candidate tiles of a twin's field with their fast-channel features. `sites`: the field's site table
    (fimi.planner.grid_sites; AFM columns are stripped here). None: computed from the twin's fast channels."""
    fast = twin.fast_channels()
    px = float(fast["pixel_um"])
    if sites is None:
        sites = tile_table(fast, tile_um, window_um, offset_um, twin.sample, twin.field)
    cand = P.hide_afm(candidate_sites(sites)).reset_index(drop=True)
    cand = cand.drop(columns=[c for c in P.afm_derived_columns(cand) if c not in ("in_afm", "resolvable_afm")])
    tpx, wpx = int(round(tile_um / px)), max(5, int(round(window_um / px)))
    o_r, o_c = int(round(offset_um[1] / px)), int(round(offset_um[0] / px))
    cand["r0"] = o_r + cand["tile_row"].astype(int) * tpx
    cand["c0"] = o_c + cand["tile_col"].astype(int) * tpx
    n = len(cand)
    bsd, con, ven = fast.get("bsd_h"), fast.get("contrast_pct"), fast.get("vendor_h")
    thin = twin.sample in ("polymer",) and con is not None
    B = C = None
    V = np.ones((n, tpx, tpx), bool)
    if bsd is not None:
        B = np.zeros((n, tpx, tpx))
        C = np.zeros((n, tpx, tpx)) if thin else None
    cols = {k: np.full(n, np.nan) for k in ("c_sq_pct", "c_relief_pct", "vendor_sq_nm", "vendor_relief_nm", "bsd_energy")}
    for i, (r0, c0) in enumerate(zip(cand.r0, cand.c0)):
        sl = (slice(r0, r0 + tpx), slice(c0, c0 + tpx))
        if bsd is not None:
            v = fast["bsd_valid"][sl] & np.isfinite(bsd[sl])
            if thin:
                v &= np.isfinite(con[sl])
                C[i] = np.where(v, con[sl], 0.0)
                st = P._tile_height_stats(con, np.isfinite(con), r0, c0, tpx, wpx)
                cols["c_sq_pct"][i], cols["c_relief_pct"][i] = st["sq"], st["relief"]
            B[i] = np.where(v, bsd[sl], 0.0) * 1e3
            V[i] = v
            cols["bsd_energy"][i] = float(np.nansum(_deplane(B[i], v) ** 2))
        if ven is not None:
            st = P._tile_height_stats(ven, np.isfinite(ven), r0, c0, tpx, wpx)
            cols["vendor_sq_nm"][i], cols["vendor_relief_nm"][i] = st["sq"] * 1e3, st["relief"] * 1e3
    for k, v in cols.items():
        cand[k] = v
    k_sigma = P.A("k_sigma_pad") if k_sigma is None else k_sigma
    box = tile_um + 2 * k_sigma * twin.reg_sigma_um
    XtX, vb, vc = None, 0.0, 0.0
    if B is not None:
        XtX = []
        for i in range(n):
            m = V[i]
            cs = [_deplane(B[i], m)] + ([_deplane(C[i], m)] if C is not None else [])
            X = np.stack([np.nan_to_num(c[m]) for c in cs], 1) if m.sum() >= 12 else np.zeros((0, len(cs)))
            XtX.append(X.T @ X)
        nn = np.array([max(int(V[i].sum()), 1) for i in range(n)], float)
        vb = float(np.mean([XtX[i][0, 0] / nn[i] for i in range(n)]))
        vc = float(np.mean([XtX[i][1, 1] / nn[i] for i in range(n)])) if C is not None else 0.0
    return Tiles(twin.sample, twin.field, cand, px, tpx, wpx, tile_um, window_um, tuple(offset_um), box, B=B, C=C, V=V,
                 thin_film=thin, XtX=XtX, var_b=vb, var_c=vc)


def tile_costs(twin, tiles: Tiles) -> dict:
    """Seconds per AFM tile box and per EDS tile map, from the twin's instrument model."""
    out = {"afm_tile_s": float(twin.cost(tiles.box_action(0))["time_s"])}
    try:
        out["eds_tile_s"] = float(twin.cost(tiles.eds_action(0))["time_s"])
    except Exception:  # noqa: BLE001
        out["eds_tile_s"] = float("nan")
    return out


# =============================================================================== reading one observation

def tile_measurement(ob, tiles: Tiles, i: int, believed_shift_px=(0, 0)) -> dict | None:
    """Statistics of tile i from the AFM box the twin returned: Sq (1 um windows) and relief (p98-p2), computed
    exactly as the site tables do (0.1 um Gaussian, plane-leveled), plus the sums for the gain regression.
    believed_shift_px: where the client believes the box landed relative to the request (registration)."""
    if ob.status != "ok" or ob.height_um is None:
        return None
    px, tpx, wpx = tiles.px, tiles.tpx, tiles.wpx
    ir = int(tiles.df.r0.iat[i]) - (ob.origin_px[0] + believed_shift_px[0])
    ic = int(tiles.df.c0.iat[i]) - (ob.origin_px[1] + believed_shift_px[1])
    nr, nc = ob.height_um.shape
    if ir < 0 or ic < 0 or ir + tpx > nr or ic + tpx > nc:
        # the box is a pixel short on one side (rounding of the padding): use the part of the tile it holds
        ir, ic = min(max(ir, 0), max(nr - tpx, 0)), min(max(ic, 0), max(nc - tpx, 0))
    hs = P._nan_smooth(ob.height_um, tiles.smooth_um / px)       # as the site tables: smooth every recorded sample,
    val = ob.valid & np.isfinite(hs)                             # then keep the trusted ones
    st = P._tile_height_stats(hs, val, ir, ic, min(tpx, nr), min(wpx, nr))
    if not np.isfinite(st["sq"]) or not np.isfinite(st["relief"]):
        return None
    out = {"sq": st["sq"] * 1e3, "relief": st["relief"] * 1e3, "frac": st["frac"]}
    if tiles.B is not None and nr >= tpx and nc >= tpx:
        a = hs[ir:ir + tpx, ic:ic + tpx] * 1e3
        m = val[ir:ir + tpx, ic:ic + tpx] & tiles.V[i]
        if m.sum() >= 50:
            cols = [_deplane(tiles.B[i], m)] + ([_deplane(tiles.C[i], m)] if tiles.C is not None else [])
            ad = _deplane(a, m)
            X = np.stack([c[m] for c in cols], 1)
            y = ad[m]
            out.update(XtX=X.T @ X, Xty=X.T @ y, yty=float(y @ y), n=int(m.sum()))
    return out


# =============================================================================== (i) gain and thickness

class PhysCal:
    """Conjugate normal regression of AFM pixels on [BSD height, (sum contrast)] pooled over measured boxes."""

    def __init__(self, names, mu0, sd0, px: float, sigma2_guess: float, corr_len_um: float = CORR_LEN_UM):
        self.names = list(names)
        self.mu0, self.sd0 = np.asarray(mu0, float), np.asarray(sd0, float)
        d = len(self.names)
        self.XtX, self.Xty, self.yty, self.n = np.zeros((d, d)), np.zeros(d), 0.0, 0
        self.f = min(1.0, px * px / corr_len_um ** 2)       # effective samples per pixel
        self.sigma2_guess = float(sigma2_guess)
        self.n_boxes = 0

    def add(self, XtX, Xty, yty, n):
        self.XtX += XtX
        self.Xty += Xty
        self.yty += yty
        self.n += int(n)
        self.n_boxes += 1

    def sigma2(self) -> float:
        if self.n < 50:
            return self.sigma2_guess
        th = np.linalg.solve(self.XtX + 1e-9 * np.eye(len(self.names)) * max(np.trace(self.XtX), 1e-12), self.Xty)
        return max(float(self.yty - th @ self.Xty) / self.n, 1e-12)

    def posterior(self, extra_XtX=None):
        """(mean, covariance). extra_XtX: information of a box not yet measured (lookahead; mean unchanged)."""
        s2 = self.sigma2()
        L0 = np.diag(1.0 / self.sd0 ** 2)
        XtX = self.XtX if extra_XtX is None else self.XtX + extra_XtX
        Lam = L0 + self.f * XtX / s2
        cov = np.linalg.inv(Lam)
        mean = np.linalg.solve(L0 + self.f * self.XtX / s2, L0 @ self.mu0 + self.f * self.Xty / s2)
        return mean, cov

    def summary(self, z_floor: float = 0.0) -> dict:
        m, c = self.posterior()
        out = {"boxes": self.n_boxes, "residual_rms_nm": float(np.sqrt(self.sigma2())) if self.n >= 50 else None}
        for j, nm in enumerate(self.names):
            sd = float(np.sqrt(c[j, j]))
            out[nm] = {"mean": float(m[j]), "sd": sd, "prior_mean": float(self.mu0[j]), "prior_sd": float(self.sd0[j])}
            if nm == "gain":
                rel = sd / max(abs(m[j]), 1e-6)
                out[nm].update(rel_sd_statistical=rel, rel_sd_with_afm_z_scale=float(math.hypot(rel, z_floor)),
                               prior_rel_sd=float(self.sd0[j] / abs(self.mu0[j])))
        return out


# =============================================================================== (ii) proxy calibration (NIG)

def nig_posterior(X, y, m0, V0inv, a0, b0):
    """Normal-inverse-gamma posterior of y = X w + e, e ~ N(0, s2), w | s2 ~ N(m0, s2 V0), s2 ~ IG(a0, b0)."""
    Vn_inv = V0inv + X.T @ X
    Vn = np.linalg.inv(Vn_inv)
    mn = Vn @ (V0inv @ m0 + X.T @ y)
    an = a0 + len(y) / 2.0
    bn = b0 + 0.5 * float(y @ y + m0 @ V0inv @ m0 - mn @ Vn_inv @ mn)
    return mn, Vn, an, max(bn, 1e-12)


@dataclass
class Prior:
    """Priors of one field / quantity / configuration. Defaults are the values used when no other field is
    available (synthetic tests); the evaluation replaces them leave-one-field-out (fimi.loop_eval.lofo_prior)."""
    gain_mu: float = 1.0
    gain_sd: float = 0.5
    k_mu: float = -6.0              # nm per 1 % sum contrast (thin films only)
    k_sd: float = 1.5
    w_mean: dict = dc_field(default_factory=lambda: {"a": 0.0, "fused": 1.0, "se": 0.0, "eds_mix": 0.0, "eds_p1": 0.0})
    w_sd: dict = dc_field(default_factory=lambda: {"a": 0.5, "fused": 0.5, "se": 0.5, "eds_mix": 0.5, "eds_p1": 0.5})
    noise_sd: float = 0.4           # prior scale of the tile-level residual (log units)
    noise_dof: float = 4.0          # 2 a0
    level: dict = dc_field(default_factory=lambda: {"sq": (math.log(5.0), 1.5), "relief": (math.log(40.0), 1.5)})
    source: str = "defaults (no other field)"

    def to_dict(self):
        return {"gain": [self.gain_mu, self.gain_sd], "k": [self.k_mu, self.k_sd], "w_mean": self.w_mean,
                "w_sd": self.w_sd, "noise_sd": self.noise_sd, "noise_dof": self.noise_dof,
                "level": {k: list(v) for k, v in self.level.items()}, "source": self.source}


def _z(v):
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return np.nan_to_num((v - np.nanmean(v)) / (s if s > 1e-12 else 1.0))


def eds_features(df: pd.DataFrame) -> dict:
    """Two EDS tile features: mixing (1 - sum p_k^2: how much phase boundary the tile holds) and the area
    fraction of the first named phase. Empty if the field has no registered EDS."""
    cols = [c for c in df.columns if c.startswith("eds_p_") and c not in ("eds_p_soft_phase", "eds_p_stiff_phase")
            and np.isfinite(pd.to_numeric(df[c], errors="coerce")).any()]
    if not cols:
        return {}
    Pm = np.nan_to_num(np.stack([pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in cols], 1))
    first = next((c for c in ("eds_p_cu_rich", "eds_p_nb_rich") if c in cols), cols[0])
    return {"eds_mix": _z(1.0 - (Pm ** 2).sum(1)), "eds_p1": _z(pd.to_numeric(df[first], errors="coerce").to_numpy(float))}


def fused_stats(tiles: Tiles, theta) -> dict:
    """{"sq": nm, "relief": nm} per tile of the fused map g * BSD (+ k * contrast). One coefficient: the table's
    BSD statistics scale linearly; two: recomputed from the tile crops."""
    g = float(theta[0])
    g = g if abs(g) > 0.05 else 0.05
    if tiles.C is None or len(theta) < 2:
        return {"sq": np.abs(g) * tiles.df["bsd_sq_nm"].to_numpy(float),
                "relief": np.abs(g) * tiles.df["bsd_relief_nm"].to_numpy(float)}
    k = float(theta[1])
    out = {"sq": np.full(len(tiles), np.nan), "relief": np.full(len(tiles), np.nan)}
    for i in range(len(tiles)):
        st = P._tile_height_stats(g * tiles.B[i] + k * tiles.C[i], tiles.V[i], 0, 0, tiles.tpx, tiles.wpx)
        out["sq"][i], out["relief"][i] = st["sq"], st["relief"]
    return out


def design(tiles: Tiles, config: str, fused_q: np.ndarray | None, level: tuple | None, eds_feat: bool = True):
    """(X, names, offset, has_fused). Columns: intercept, centered log fused statistic (full configuration on a
    BSD field), z-scored log SE texture, EDS features (shipping configuration or a field without BSD)."""
    df = tiles.df
    n = len(df)
    cols, names = [np.ones(n)], ["a"]
    use_bsd = config == "full" and fused_q is not None
    if use_bsd:
        lf = np.log(np.clip(fused_q, 1e-3, None))
        lf = np.where(np.isfinite(lf), lf, np.nanmean(lf))
        off = float(np.mean(lf))
        cols.append(lf - off)
        names.append("fused")
    else:
        off = float(level[0])
    cols.append(_z(np.log(np.clip(df["se_texture"].to_numpy(float), 1e-9, None))))
    names.append("se")
    if not use_bsd and eds_feat:
        for k, v in eds_features(df).items():
            cols.append(v)
            names.append(k)
    return np.stack(cols, 1), names, off, use_bsd


# =============================================================================== the sequential planner

class SequentialPlanner:
    """plan() -> action; update(action, observation) -> what changed; state() -> the whole belief."""

    def __init__(self, tiles: Tiles, request: str | QuerySpec, *, prior: Prior | dict | None = None, config: str = "full",
                 lookahead: bool = True, m_find: int = 3, costs: dict | None = None, eds: str = "map",
                 registration: str = "assumed", reg_box_um: float = 8.0, reg_reference: dict | None = None,
                 z_floor: float = 0.0, n_mc: int = N_MC, seed: int = 0, eds_features_on: bool | None = None):
        """config  "full": every fast channel the field has; "shipping": SE + EDS + AFM, no BSD.
        eds        "map": the field's registered EDS map is at hand; "on_demand": no map; a tile EDS map is
                   requested before an AFM box when that is cheaper in expectation; "none": never used.
        registration "assumed": commands land where asked; "scan_first": the first action is one larger AFM
                   box used to find the stage offset (estimate_offset), later commands are corrected by it.
        prior      Prior, or {quantity statistic: Prior}."""
        self.t = tiles
        self.request = request if isinstance(request, str) else ""
        self.spec = parse(request) if isinstance(request, str) else request
        self.config, self.lookahead, self.m_find = config, bool(lookahead), int(m_find)
        self.costs = dict(costs or {"afm_tile_s": 100.0, "eds_tile_s": 35.0})
        self.eds_mode = eds
        # tile EDS features enter the proxy model only when a registered EDS map is at hand
        self.eds_feat = (eds == "map") if eds_features_on is None else bool(eds_features_on)
        self.registration, self.reg_box_um, self.reg_reference = registration, float(reg_box_um), reg_reference
        self.z_floor = float(z_floor)
        self.n = n = len(tiles)
        self.rng = np.random.default_rng(seed)
        self.n_mc = int(n_mc)
        # ---- criteria: numeric ones are handled here, the rest (material, kind) by fimi.planner.find
        fr = P.find(self.spec, tiles.df, sample=tiles.sample, field=tiles.field, hide=True)
        tab = fr.table.set_index("feature_id").loc[tiles.df["feature_id"]]
        self.numeric, self.other = [], []
        for key, c, _src in fr.criteria:
            if c.quantity in QSTAT:
                if c.relation not in ("gt", "lt"):
                    raise NotImplementedError(f"sequential planner: relation {c.relation!r} on {c.quantity}")
                self.numeric.append((key, c, QSTAT[c.quantity]))
            elif c.quantity in ("relief", "height", "depth", "roughness"):
                raise NotImplementedError(f"sequential planner: quantity {c.quantity!r}")
            else:
                self.other.append((key, c, tab[f"p_{key}"].to_numpy(float)))
        if not self.numeric:
            raise NotImplementedError("sequential planner needs a roughness or relief criterion in the request")
        self.stats = sorted({s for _, _, s in self.numeric})
        self.oneshot_order = [str(x) for x in fr.table["feature_id"]]
        pri = prior if isinstance(prior, dict) else {s: (prior or Prior()) for s in self.stats}
        self.prior = {s: pri.get(s) or Prior() for s in self.stats}
        p0 = self.prior[self.stats[0]]
        # ---- (i) gain / thickness
        self.phys = None
        if tiles.B is not None and config == "full":
            names, mu, sd = ["gain"], [p0.gain_mu], [p0.gain_sd]
            if tiles.C is not None:
                names, mu, sd = names + ["k_nm_per_pct"], mu + [p0.k_mu], sd + [p0.k_sd]
            en = tiles.df["bsd_energy"].to_numpy(float) / (tiles.tpx ** 2)
            self.phys = PhysCal(names, mu, sd, tiles.px, sigma2_guess=p0.gain_mu ** 2 * float(np.nanmedian(en)))
            self._tile_XtX = tiles.XtX
        # ---- state
        self.status = np.array(["open"] * n, dtype=object)
        self.values = {s: np.full(n, np.nan) for s in ("sq", "relief")}
        self.order: list[int] = []
        self.afm_time_s = self.eds_time_s = 0.0
        self.history: list[dict] = []
        self.eds_screened = np.zeros(n, bool)
        self.eds_beta = {key: [1.0, 1.0] for key, c, _ in self.other if c.quantity == "material"}
        self._eds_p = {key: np.full(n, np.nan) for key in self.eds_beta}
        self.registered = registration != "scan_first"
        self.shift_px = (0, 0)             # estimated landing offset (row, col), added to commands with a minus sign
        self.reg_report = None
        # ---- fixed random numbers (common across fantasies)
        self._u = self.rng.uniform(size=self.n_mc)
        self._zw = self.rng.standard_normal((self.n_mc, 6))
        self._ze = self.rng.standard_normal((self.n_mc, n))
        self._fused_cache = None
        self._design_cache = {}

    # ---- belief pieces
    def _theta(self):
        return self.phys.posterior()[0] if self.phys is not None else None

    def _fused(self):
        if self.phys is None:
            return None
        th = self._theta()
        key = tuple(np.round(th, 6))
        if self._fused_cache is None or self._fused_cache[0] != key:
            self._fused_cache = (key, fused_stats(self.t, th))
        return self._fused_cache[1]

    def _level_relvar(self, extra_tile: int | None = None) -> float:
        """Relative variance of the fused level from the (g, k) posterior (delta method on the field-wide
        variance shares of the two terms). extra_tile: as if that tile's box had been measured too."""
        if self.phys is None:
            return 0.0
        m, c = self.phys.posterior(None if extra_tile is None else self._tile_XtX[extra_tile])
        if len(m) == 1:
            return float(c[0, 0] / max(m[0] ** 2, 1e-6))
        eb, ec = m[0] ** 2 * self.t.var_b, m[1] ** 2 * self.t.var_c
        wb = eb / max(eb + ec, 1e-12)
        return float(wb ** 2 * c[0, 0] / max(m[0] ** 2, 1e-6) + (1 - wb) ** 2 * c[1, 1] / max(m[1] ** 2, 1e-6))

    def _model(self, s: str, extra=None):
        """NIG posterior of statistic s. extra = (tile, log value): a fantasy observation.
        Returns (X, offset, mn, Vn, an, bn, names)."""
        pr = self.prior[s]
        fu = self._fused()
        dk = (s, None if self._fused_cache is None else self._fused_cache[0])
        if dk not in self._design_cache:
            self._design_cache = {dk: design(self.t, self.config, None if fu is None else fu[s], pr.level.get(s),
                                              self.eds_feat)}
        X, names, off, has_fused = self._design_cache[dk]
        m0 = np.array([pr.w_mean.get(k, 0.0) for k in names])
        sd = np.array([pr.w_sd.get(k, 0.5) for k in names])
        if has_fused:
            sd[0] = math.sqrt(sd[0] ** 2 + self._level_relvar(None if extra is None else extra[0]))
        else:
            sd[0] = math.hypot(sd[0], pr.level[s][1])
        s0 = pr.noise_sd
        V0inv = np.diag(s0 ** 2 / sd ** 2)
        a0 = pr.noise_dof / 2.0
        b0 = a0 * s0 ** 2
        idx = [i for i in self.order if np.isfinite(self.values[s][i])]
        y = np.log(np.clip(self.values[s][idx], 1e-6, None)) - off
        Xm = X[idx]
        if extra is not None:
            Xm = np.vstack([Xm, X[extra[0]][None]])
            y = np.r_[y, extra[1] - off]
        mn, Vn, an, bn = nig_posterior(Xm, y, m0, V0inv, a0, b0)
        return X, off, mn, Vn, an, bn, names

    def _samples(self, s: str, extra=None):
        """(n_mc, n) posterior samples of log statistic s for every tile (measured tiles fixed at their value)."""
        X, off, mn, Vn, an, bn, _ = self._model(s, extra)
        s2 = bn / sps.gamma.ppf(self._u, an)
        L = np.linalg.cholesky(Vn + 1e-12 * np.eye(len(mn)))
        w = mn[None] + np.sqrt(s2)[:, None] * (self._zw[:, :len(mn)] @ L.T)
        v = off + w @ X.T + np.sqrt(s2)[:, None] * self._ze
        meas = np.isfinite(self.values[s])
        v[:, meas] = np.log(np.clip(self.values[s][meas], 1e-6, None))[None]
        if extra is not None:
            v[:, extra[0]] = extra[1]
        return v

    def _material_p(self, key, base):
        if self.eds_mode == "map":
            return base
        if self.eds_mode == "none":
            return np.full(self.n, 0.5)
        a, b = self.eds_beta[key]
        return np.where(self.eds_screened, self._eds_p[key], a / (a + b))

    def p_match(self, extra=None) -> np.ndarray:
        """P(tile satisfies the request) for every tile under the current belief (or a fantasy)."""
        pop = self.status != "no_data"
        p = np.ones(self.n)
        cache = {}
        for key, c, s in self.numeric:
            if s not in cache:
                cache[s] = self._samples(s, extra)
            v = cache[s]
            if c.unit == "quantile":
                thr = np.quantile(v[:, pop], c.value, axis=1)[:, None]
            else:
                thr = math.log(max(float(c.value), 1e-6))
            ind = (v > thr) if c.relation == "gt" else (v < thr)
            pc = ind.mean(0)
            p = p * (pc if c.strength == "required" else 0.5 + 0.5 * pc)
        for key, c, base in self.other:
            pc = self._material_p(key, base) if c.quantity == "material" else base
            p = p * (pc if c.strength == "required" else 0.5 + 0.5 * pc)
        return p

    def predict(self, s: str | None = None) -> dict:
        """Predictive median and 68 % interval (nm) of statistic s for every tile."""
        s = s or self.stats[0]
        X, off, mn, Vn, an, bn, names = self._model(s)
        mu = off + X @ mn
        sc = np.sqrt(bn / an * (1.0 + np.einsum("ij,jk,ik->i", X, Vn, X)))
        t = sps.t.ppf(0.84, 2 * an)
        return {"stat": s, "median_nm": np.exp(mu), "lo_nm": np.exp(mu - t * sc), "hi_nm": np.exp(mu + t * sc),
                "log_mean": mu, "log_scale": sc, "dof": 2 * an, "weights": dict(zip(names, mn.tolist())),
                "weights_sd": dict(zip(names, np.sqrt(bn / max(an - 1, 0.5) * np.diag(Vn)).tolist())), "offset": off,
                "noise_sd": float(math.sqrt(bn / max(an - 1, 0.5)))}

    # ---- planning
    def _direction(self):
        _, c, s = self.numeric[0]
        return s, (1.0 if c.relation == "gt" else -1.0)

    def _rank_key(self, p):
        s, sgn = self._direction()
        mu = self.predict(s)["log_mean"]
        r = np.argsort(np.argsort(sgn * mu)) / max(self.n - 1, 1)
        return p + 1e-6 * r

    def _need(self, p) -> float:
        done = np.array([i for i in self.order], int)
        found = float(p[done].sum()) if done.size else 0.0
        return max(1.0, self.m_find - found)

    def _registration_action(self):
        df = self.t.df
        t = self.t.tpx * self.t.px
        x0, x1 = df.c0.min() * self.t.px, df.c0.max() * self.t.px + t
        y0, y1 = df.r0.min() * self.t.px, df.r0.max() * self.t.px + t
        L = min(self.reg_box_um, x1 - x0, y1 - y0)
        return {"kind": "afm_scan", "x_um": (x0 + x1) / 2, "y_um": (y0 + y1) / 2, "w_um": L, "h_um": L,
                "purpose": "registration"}

    def plan(self) -> dict | None:
        """The next action and why. None when no candidate tile is left."""
        if not self.registered:
            return {"action": self._registration_action(), "purpose": "registration",
                    "why": f"stage coordinates are not registered on this field (regionIsCorrelated = False; observed "
                           f"offsets 0.05-19.5 um): one {self.reg_box_um:g} um AFM box first, matched against the fast "
                           f"channel to find the offset; the tiles it covers are used as measurements"}
        open_ = np.flatnonzero(self.status == "open")
        if open_.size == 0:
            return None
        p = self.p_match()
        key = self._rank_key(p)
        greedy = int(open_[np.argmax(key[open_])])
        choice, look = greedy, {}
        need = self._need(p)
        R = max(1, int(math.ceil(need)) - 1)
        if self.lookahead and open_.size > 2:
            s, _ = self._direction()
            pd_ = self.predict(s)
            by_key = open_[np.argsort(-key[open_])][:10]
            by_sd = open_[np.argsort(-pd_["log_scale"][open_])][:4]
            by_en = open_[np.argsort(-np.nan_to_num(self.t.df["bsd_energy"].to_numpy(float))[open_])][:4] \
                if self.phys is not None else np.array([], int)
            cands = list(dict.fromkeys([int(i) for i in np.r_[by_key, by_sd, by_en]]))
            tq = sps.t.ppf(np.array(FANTASY_Q), pd_["dof"])
            for i in cands:
                rest = open_[open_ != i]
                noinfo = float(np.sort(p[rest])[::-1][:R].sum())
                vals = []
                for z in tq:
                    y = float(pd_["log_mean"][i] + z * pd_["log_scale"][i])
                    p2 = self.p_match(extra=(i, y))
                    vals.append(float(np.sort(p2[rest])[::-1][:R].sum()))
                look[i] = {"p": float(p[i]), "after": float(np.mean(vals)), "noinfo": noinfo,
                           "info_gain": float(np.mean(vals) - noinfo), "score": float(p[i] + np.mean(vals))}
            best = max(look, key=lambda i: (look[i]["score"], key[i]))
            if best != greedy and look[best]["score"] > look[greedy]["score"] + LOOK_TOL:
                choice = best
        i = choice
        fid = str(self.t.df.feature_id.iat[i])
        # EDS before AFM? (no EDS map at hand and the request has a material criterion)
        for mkey, c, _ in self.other:
            if c.quantity == "material" and self.eds_mode == "on_demand" and not self.eds_screened[i]:
                a, b = self.eds_beta[mkey]
                pm = a / (a + b)
                if self.costs["eds_tile_s"] < (1.0 - pm) * self.costs["afm_tile_s"]:
                    return {"action": self.t.eds_action(i), "purpose": "eds_screen", "tile": fid, "p_match": float(p[i]),
                            "why": f"EDS tile map before the AFM box on {fid}: {self.costs['eds_tile_s']:.0f} s < "
                                   f"(1 - P({c.material}) = {1 - pm:.2f}) x {self.costs['afm_tile_s']:.0f} s AFM"}
        shift = (-self.shift_px[1] * self.t.px, -self.shift_px[0] * self.t.px)
        act = self.t.box_action(i, shift)
        s, _ = self._direction()
        pr = self.predict(s)
        why = (f"{fid}: P(match) {p[i]:.2f}; predicted {s} {pr['median_nm'][i]:.3g} nm "
               f"[{pr['lo_nm'][i]:.3g}, {pr['hi_nm'][i]:.3g}]")
        if choice != greedy:
            g = str(self.t.df.feature_id.iat[greedy])
            why += (f"; chosen for information over the likeliest target {g} (P {p[greedy]:.2f}): expected hits in the next "
                    f"{1 + R} scans {look[choice]['score']:.2f} vs {look[greedy]['score']:.2f}")
        return {"action": act, "purpose": "target" if choice == greedy else "information", "tile": fid,
                "p_match": float(p[i]), "greedy_tile": str(self.t.df.feature_id.iat[greedy]), "need": need, "horizon": 1 + R,
                "lookahead": {str(self.t.df.feature_id.iat[j]): v for j, v in look.items()}, "why": why}

    def ranking(self, top: int | None = None) -> pd.DataFrame:
        p = self.p_match()
        s, _ = self._direction()
        pr = self.predict(s)
        df = pd.DataFrame({"tile": self.t.df["feature_id"].astype(str), "status": self.status, "p_match": p,
                           f"pred_{s}_nm": pr["median_nm"], "lo_nm": pr["lo_nm"], "hi_nm": pr["hi_nm"],
                           f"afm_{s}_nm": self.values[s]})
        df = df.iloc[np.argsort(-self._rank_key(p))].reset_index(drop=True)
        return df if top is None else df.head(top)

    # ---- updating
    def _ingest(self, i: int, m: dict | None):
        if m is None:
            self.status[i] = "no_data"
            return None
        for s in ("sq", "relief"):
            self.values[s][i] = m[s]
        if self.phys is not None and "XtX" in m:
            self.phys.add(m["XtX"], m["Xty"], m["yty"], m["n"])
        self.status[i] = "measured"
        self.order.append(i)
        return m

    def update(self, action: dict, ob) -> dict:
        """Fold one observation into the belief; returns what changed (for the transcript)."""
        before = self.snapshot()
        rec = {"n": len(self.history) + 1, "kind": action["kind"], "tile": action.get("tile"), "status": ob.status,
               "time_s": ob.time_s}
        if action["kind"] == "eds_map":
            self.eds_time_s += ob.time_s
            i = self._index(action["tile"])
            for mkey, c, _ in self.other:
                if c.quantity != "material":
                    continue
                pv = float(np.nanmean(ob.eds[c.material])) if (ob.status == "ok" and c.material in (ob.eds or {})) else 0.5
                self._eds_p[mkey][i] = pv
                self.eds_beta[mkey][0] += pv
                self.eds_beta[mkey][1] += 1 - pv
                rec[f"p_{c.material}"] = pv
            self.eds_screened[i] = True
        elif action.get("purpose") == "registration":
            self.afm_time_s += ob.time_s
            rec.update(self._register(action, ob))
        else:
            self.afm_time_s += ob.time_s
            i = self._index(action["tile"])
            m = self._ingest(i, tile_measurement(ob, self.t, i) if ob.status == "ok" else None)
            if m is not None:
                rec.update(afm_sq_nm=m["sq"], afm_relief_nm=m["relief"])
        rec["belief"] = self.snapshot()
        rec["belief_before"] = before
        self.history.append(rec)
        return rec

    def _index(self, fid) -> int:
        return int(np.flatnonzero(self.t.df["feature_id"].astype(str).to_numpy() == str(fid))[0])

    def _register(self, action, ob) -> dict:
        self.registered = True
        if ob.status != "ok":
            self.reg_report = {"locked": False, "note": "registration box returned no data"}
            return {"registration": self.reg_report}
        est = estimate_offset(ob, self.reg_reference, self.t.px)
        self.reg_report = est
        self.shift_px = (int(round(est["dy_um"] / self.t.px)), int(round(est["dx_um"] / self.t.px)))
        # tiles that lie entirely inside the box at its estimated true position are measurements
        r0 = ob.origin_px[0] + self.shift_px[0]
        c0 = ob.origin_px[1] + self.shift_px[1]
        nr, nc = ob.height_um.shape
        got = []
        for i in range(self.n):
            tr, tc = int(self.t.df.r0.iat[i]), int(self.t.df.c0.iat[i])
            if tr >= r0 and tc >= c0 and tr + self.t.tpx <= r0 + nr and tc + self.t.tpx <= c0 + nc and self.status[i] == "open":
                m = tile_measurement(ob, self.t, i, self.shift_px)
                if m is not None and m["frac"] >= 0.5:
                    self._ingest(i, m)
                    got.append(str(self.t.df.feature_id.iat[i]))
        return {"registration": est, "tiles_from_registration_box": got}

    # ---- reporting
    def snapshot(self) -> dict:
        d = {"n_measured": len(self.order), "afm_min": self.afm_time_s / 60, "eds_min": self.eds_time_s / 60}
        if self.phys is not None:
            d["phys"] = self.phys.summary(self.z_floor)
        s, _ = self._direction()
        pr = self.predict(s)
        d["proxy"] = {"stat": s, "weights": pr["weights"], "weights_sd": pr["weights_sd"], "noise_sd": pr["noise_sd"],
                      "level_nm": float(math.exp(pr["offset"]))}
        return d

    def state(self) -> dict:
        p = self.p_match()
        d = self.snapshot()
        d.update(request=self.request, parsed=self.spec.summary(), config=self.config, lookahead=self.lookahead,
                 eds=self.eds_mode, registration={"mode": self.registration, "done": self.registered,
                                                  "shift_px": list(self.shift_px), "report": self.reg_report},
                 measured=[str(self.t.df.feature_id.iat[i]) for i in self.order],
                 no_data=[str(x) for x in self.t.df.feature_id[self.status == "no_data"]],
                 expected_targets_found=float(p[self.order].sum()) if self.order else 0.0,
                 open_tiles=int((self.status == "open").sum()),
                 priors={s: pr.to_dict() for s, pr in self.prior.items()})
        return d


# =============================================================================== what to acquire (full clock)

def decide_acquisitions(channel_times: dict, t_whole_afm_s: float, t_tile_s: float, m_find: int = 3) -> dict:
    """Which whole-field fast channels are worth their acquisition time, by one closed-form rule: a channel
    is acquired only if it takes less than the most AFM time any ranking could save on this field,
    t(whole-field AFM scan) - m_find x t(tile box). BSD comes with the SE frame at no extra time.
    Returns {channel: {"acquire": bool, "time_s", "why"}} and the budget."""
    budget = float(t_whole_afm_s - m_find * t_tile_s)
    out = {"budget_s": budget}
    for ch, rec in channel_times.items():
        t = float(rec["time_s"])
        ok = t < budget
        out[ch] = {"acquire": bool(ok), "time_s": t, "status": rec.get("status", ""),
                   "why": f"{ch}: {t / 60:.1f} min {'<' if ok else '>='} {budget / 60:.1f} min (whole-field AFM scan minus "
                          f"{m_find} tile boxes): {'acquire' if ok else 'not worth a whole-field map'}"}
    return out


# =============================================================================== registration from one box

def estimate_offset(ob, reference: dict | None, px: float, down_um: float = 0.1, hp_um: float = 3.0,
                    sigma_um: float = 0.15) -> dict:
    """Where did an AFM box really land? Masked normalized cross-correlation (fimi.registration.masked_ncc)
    of the returned patch against a fast-channel map of the whole field.

    reference {"kind": "bsd", "map": BSD height, "valid": mask}: heights against heights (high-passed);
              {"kind": "se",  "map": SE image}: gradient magnitude against gradient magnitude, the pairing
              fimi.registration used for AFM -> SE.
    Returns dx_um, dy_um (landed minus commanded), the peak NCC and the ratio to the best peak elsewhere."""
    from scipy import ndimage as ndi
    from fimi import registration as R
    if reference is None:
        return {"dx_um": 0.0, "dy_um": 0.0, "locked": False, "note": "no reference map given"}
    b = max(1, int(round(down_um / px)))
    p = px * b

    def down(a, m):
        ny, nx = (a.shape[0] // b) * b, (a.shape[1] // b) * b
        a2 = np.where(m, a, 0.0)[:ny, :nx].reshape(ny // b, b, nx // b, b).sum((1, 3))
        m2 = m[:ny, :nx].reshape(ny // b, b, nx // b, b).sum((1, 3))
        return a2 / np.maximum(m2, 1), m2 >= 0.5 * b * b

    ref, rm = down(np.nan_to_num(reference["map"]), reference.get("valid", np.isfinite(reference["map"])) & np.isfinite(reference["map"]))
    mov, mm = down(np.nan_to_num(ob.height_um), ob.valid)
    kind = "hp" if reference["kind"] == "bsd" else "gmag"
    f_ref, m_ref = R.feature(ref, rm, kind, p, sigma_um=sigma_um, hp_um=hp_um)
    f_mov, m_mov = R.feature(mov, mm, kind, p, sigma_um=sigma_um, hp_um=hp_um)
    ncc, off = R.masked_ncc(f_ref, f_mov, m_ref, m_mov, min_overlap=0.6)
    if not np.isfinite(ncc).any():
        return {"dx_um": 0.0, "dy_um": 0.0, "locked": False, "note": "no overlap"}
    k = np.unravel_index(np.nanargmax(ncc), ncc.shape)
    peak = float(ncc[k])
    rr, cc = R._subpixel(np.nan_to_num(ncc, nan=-1.0), int(k[0]), int(k[1]))
    ex = int(round(1.0 / p))
    other = np.nan_to_num(ncc.copy(), nan=-1.0)
    other[max(0, k[0] - ex):k[0] + ex + 1, max(0, k[1] - ex):k[1] + ex + 1] = -1.0
    second = float(other.max())
    r_land, c_land = (rr - off[0]) * b, (cc - off[1]) * b           # landed origin, field pixels
    dy, dx = (r_land - ob.origin_px[0]) * px, (c_land - ob.origin_px[1]) * px
    return {"dx_um": float(dx), "dy_um": float(dy), "peak_ncc": peak, "second_peak_ncc": second,
            "peak_ratio": float(peak / second) if second > 1e-6 else float("inf"), "locked": True,
            "reference": reference["kind"], "pixel_um": p}
