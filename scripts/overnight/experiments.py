"""Overnight experiments E2 (interval calibration), E3 (band-wise fusion of network and classical
heights) and E4 (the polymer BSD-sum thickness gauge as a height channel). Every fitted quantity
comes from the fit quadrant of a SELECT fold (or from other fields' SELECT, leave-one-field-out);
scores are on the other SELECT quadrant (perfold.evaluate). Every method tried is appended to the
ledger.

    .venv/bin/python -I scripts/overnight/experiments.py e3 --net ens3
    .venv/bin/python -I scripts/overnight/experiments.py e4 --net ens3
    .venv/bin/python -I scripts/overnight/experiments.py e2 --net ens3
    .venv/bin/python -I scripts/overnight/experiments.py gauge_check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402
import perfold as PF  # noqa: E402
import protocol as P  # noqa: E402
from fimi import calibrate as C  # noqa: E402

BANDS = PF.BAND_SET
BL = [PF.band_label(*b) for b in BANDS]


# ----------------------------------------------------------------------------- inputs (no AFM)

@lru_cache(maxsize=8)
def net_maps(name, key):
    import nnutil as N
    return N.load_preds(name.split("+")[0], key, ("height", "height_sd", "height_sd_alea", "height_sd_epi"))


def CL(net, sample, field):
    """Classical partner of the fusion builders: the default reconstruction (P.classical), or, when the
    network label ends in '+clleak' (E6), the leak-corrected one. The scoring reference stays the default."""
    if net and net.endswith("+clleak"):
        return _classical_leak(sample, field)
    return P.classical(sample, field)


@lru_cache(maxsize=3)
def _classical_leak(sample, field):
    from fimi.bsd import reconstruct
    return reconstruct(sample, field, leak_correction=True)


@lru_cache(maxsize=3)
def contrast(sample, field):
    r = P.classical(sample, field)
    return np.where(r.model.bad, np.nan, r.contrast)


@lru_cache(maxsize=24)
def field_bands(name, sample, field):
    """Whole-field band decomposition (over the finite support of all inputs) of the network height
    (`name`), the classical height and the sum contrast; no AFM."""
    k = P.fkey(sample, field)
    N = net_maps(name, k)["height"] if name else None
    Cl = CL(name, sample, field).height
    K = contrast(sample, field)
    sup = np.isfinite(Cl) & np.isfinite(K) & (np.isfinite(N) if N is not None else True)
    px = C.pixel_um(sample, field)
    out = {"support": sup, "C": PF.split_bands(Cl, sup, px), "K": PF.split_bands(K, sup, px)}
    if N is not None:
        out["N"] = PF.split_bands(N, sup, px)
        # classical in network units: regression of N on Cl in the 0.5-8 um band (AFM-free)
        nb = out["N"]["0.5-2"] + out["N"]["2-8"]; cb = out["C"]["0.5-2"] + out["C"]["2-8"]
        ok = sup & np.isfinite(nb) & np.isfinite(cb)
        out["kappa"] = float(nb[ok] @ cb[ok] / (cb[ok] @ cb[ok]))
    return out


def _afm_bands(ctx):
    """Band decomposition of the AFM over the fit mask only (and of the coordinates, for the >8 band)."""
    m = ctx.fit_mask
    return PF.split_bands(np.where(m, ctx.afm_fit, 0.0), m, ctx.pixel_um), m


def _pred_bands_on(maps: dict, m, px):
    """Band-split given maps over the fit mask (so that fit regressions use the same support as the AFM)."""
    return {k: PF.split_bands(np.where(m, v, 0.0), m, px) for k, v in maps.items()}


def _ls(y, X):
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return c


def band_regression(ctx, regs: dict, with_plane_in_low=True):
    """Per band: least squares AFM_b ~ sum_j coef_bj * reg_j,b on the fit mask (the >8 band also gets
    offset + tilts). Returns {band: {reg: coef}}."""
    A, m = _afm_bands(ctx)
    px = ctx.pixel_um
    Rb = _pred_bands_on(regs, m, px)
    ny, nx = m.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    out = {}
    for b in BL:
        ok = m & np.isfinite(A[b]) & np.all([np.isfinite(Rb[j][b]) for j in regs], 0)
        cols = [Rb[j][b][ok] for j in regs]
        if b.startswith(">") and with_plane_in_low:
            cols += [np.ones(ok.sum()), xx[ok] * px, yy[ok] * px]
        c = _ls(A[b][ok], np.stack(cols, 1))
        out[b] = {j: float(c[i]) for i, j in enumerate(regs)}
    return out


def assemble(fb: dict, coefs: dict, regs_map: dict):
    """Fused map = sum_b sum_j coef_bj * whole-field band b of regressor j."""
    out = 0.0
    for b, cj in coefs.items():
        for j, c in cj.items():
            out = out + c * regs_map[j][b]
    return np.where(fb["support"], out, np.nan)


# ----------------------------------------------------------------------------- E3: band-wise fusion

def e3_builders(net):
    def regs(fb):
        return {"N": fb["N"], "C": fb["C"]}

    def wiener_w(ctx, fb):
        """Mixing weight per band: w = alpha / (alpha + beta) of AFM_b ~ alpha N_b + beta kappa C_b."""
        co = band_regression(ctx, {"N": net_maps(net, ctx.key)["height"], "Ck": fb["kappa"] * CL(net, ctx.sample, ctx.field).height})
        w = {}
        for b, c in co.items():
            a, bb = c["N"], c["Ck"]
            w[b] = float(np.clip(a / (a + bb), 0, 1)) if (a + bb) > 1e-12 else 0.5
        return w

    def fuse_w(fb, w):
        return np.where(fb["support"], sum(w[b] * fb["N"][b] + (1 - w[b]) * fb["kappa"] * fb["C"][b] for b in BL), np.nan)

    def b_wiener(ctx):
        fb = field_bands(net, ctx.sample, ctx.field)
        return fuse_w(fb, wiener_w(ctx, fb))

    def b_bandgain_nc(ctx):
        fb = field_bands(net, ctx.sample, ctx.field)
        co = band_regression(ctx, {"N": net_maps(net, ctx.key)["height"], "C": CL(net, ctx.sample, ctx.field).height})
        return assemble(fb, co, regs(fb))

    def b_bandgain_c(ctx):
        fb = field_bands(net, ctx.sample, ctx.field)
        co = band_regression(ctx, {"C": CL(net, ctx.sample, ctx.field).height})
        return assemble(fb, co, regs(fb))

    def b_bandgain_n(ctx):
        fb = field_bands(net, ctx.sample, ctx.field)
        co = band_regression(ctx, {"N": net_maps(net, ctx.key)["height"]})
        return assemble(fb, co, regs(fb))

    def b_net_hi_cl_lo(ctx):           # fixed rule, no fitting: classical below 8 um, network above
        fb = field_bands(net, ctx.sample, ctx.field)
        w = {b: (1.0 if b.startswith(">") else 0.0) for b in BL}
        return fuse_w(fb, w)

    # leave-one-field-out Wiener weights: fit on the other fields' SELECT (both quadrants)
    lofo_w = {}
    for s, f in P.FIELDS:
        ws = []
        for s2, f2 in P.FIELDS:
            if (s2, f2) == (s, f):
                continue
            afm, sig, m = PF.select_afm(s2, f2)
            ctx2 = PF.Ctx(s2, f2, "SELECT", "-", m, None, afm, sig, C.pixel_um(s2, f2), "all")
            ws.append(wiener_w(ctx2, field_bands(net, s2, f2)))
        lofo_w[P.fkey(s, f)] = {b: float(np.mean([w[b] for w in ws])) for b in BL}

    def b_wiener_lofo(ctx):
        return fuse_w(field_bands(net, ctx.sample, ctx.field), lofo_w[ctx.key])

    return {f"e3_wiener[{net}]": b_wiener, f"e3_wiener_lofo[{net}]": b_wiener_lofo,
            f"e3_bandgain_nc[{net}]": b_bandgain_nc, f"e3_bandgain_c": b_bandgain_c, f"e3_bandgain_n[{net}]": b_bandgain_n,
            f"e3_net>8_cl<8[{net}]": b_net_hi_cl_lo}, {"lofo_weights": lofo_w}


# ----------------------------------------------------------------------------- E4: thickness gauge

POLY = {("polymer", "fine"): ("polymer", "broad"), ("polymer", "broad"): ("polymer", "fine")}


def e4_builders(net, with_hybrid=False):
    e3b = e3_builders(net)[0] if with_hybrid else None

    def base(ctx, which):
        if which == "H":                              # E3 Wiener hybrid, weights fitted on ctx's fit mask
            return e3b[f"e3_wiener[{net}]"](ctx)
        return net_maps(net, ctx.key)["height"] if which == "N" else CL(net, ctx.sample, ctx.field).height

    def two_gain(which):
        def b(ctx):
            return {"pred": [base(ctx, which), contrast(ctx.sample, ctx.field)], "fit": "gain+plane"}
        return b

    def band_stack(which):
        def b(ctx):
            fb = field_bands(net, ctx.sample, ctx.field)
            regs = {w: base(ctx, w) for w in which} | {"K": contrast(ctx.sample, ctx.field)}
            co = band_regression(ctx, regs)
            return assemble(fb, co, {w: fb["N" if w == "N" else "C"] for w in which} | {"K": fb["K"]})
        return b

    def band_stack_poly(which):
        """As band_stack, but the contrast regressor only on the polymer fields (on brass the sum
        contrast is not a film-thickness signal: brass gets the same band regression without it)."""
        def b(ctx):
            fb = field_bands(net, ctx.sample, ctx.field)
            use_k = (ctx.sample, ctx.field) in POLY
            regs = {w: base(ctx, w) for w in which} | ({"K": contrast(ctx.sample, ctx.field)} if use_k else {})
            co = band_regression(ctx, regs)
            return assemble(fb, co, {w: fb["N" if w == "N" else "C"] for w in which} | ({"K": fb["K"]} if use_k else {}))
        return b

    def contrast_only(ctx):
        return contrast(ctx.sample, ctx.field)

    # transferred gauge: AFM per unit contrast in the 0.5-8 um band from the OTHER polymer field's SELECT
    # (joint regression with the slope height of the same base), applied as a fixed term; the slope
    # height's gain and the plane come from the fit quadrant (fit="plane" on the assembled map).
    xfer = {}
    for which in ("C", "N") + (("H",) if with_hybrid else ()):
        for tgt, src in POLY.items():
            afm, sig, m = PF.select_afm(*src)
            ctx2 = PF.Ctx(src[0], src[1], "SELECT", "-", m, None, afm, sig, C.pixel_um(*src), "all")
            regs = {"H": base(ctx2, which), "K": contrast(*src)}
            co = band_regression(ctx2, regs)
            # one coefficient for the 0.5-8 band: the two sub-bands' K coefficients weighted by K power in the target... keep simple:
            A, mm = _afm_bands(ctx2)
            Rb = _pred_bands_on(regs, mm, ctx2.pixel_um)
            y = A["0.5-2"] + A["2-8"]; h = Rb["H"]["0.5-2"] + Rb["H"]["2-8"]; kk = Rb["K"]["0.5-2"] + Rb["K"]["2-8"]
            ok = mm & np.isfinite(y) & np.isfinite(h) & np.isfinite(kk)
            c = _ls(y[ok], np.stack([h[ok], kk[ok]], 1))
            xfer[(which, P.fkey(*tgt))] = {"um_per_unit_contrast": float(c[1]), "from": P.fkey(*src), "slope_coef": float(c[0]),
                                           "per_band": co}

    def transfer(which, band_only=False):
        """band_only: add the contrast term only in the 0.5-8 um band in which its coefficient was
        transferred (the contrast's < 0.5 and > 8 um content is not a thickness signal at that scale)."""
        def b(ctx):
            key = (which, ctx.key)
            H = base(ctx, which)
            if key not in xfer:                       # brass: no polymer gauge applies; the base alone
                return H
            if band_only:
                fbK = field_bands(net, ctx.sample, ctx.field)["K"]
                Kc = fbK["0.5-2"] + fbK["2-8"]
            else:
                Kc = contrast(ctx.sample, ctx.field)
            cK = xfer[key]["um_per_unit_contrast"] * Kc
            p, _, m, (xc, yc) = ctx.nuisance(H)       # placeholder to get coordinates
            ok = m & np.isfinite(cK)
            y = (ctx.afm_fit - cK)[ok]
            X = np.stack([H[ok], np.ones(ok.sum()), xc[ok], yc[ok]], 1)
            g = _ls(y, X)[0]
            return {"pred": g * H + cK, "fit": "plane"}
        return b

    b = {f"e4_2gain_c": two_gain("C"), f"e4_2gain_n[{net}]": two_gain("N"),
         f"e4_bandstack_c": band_stack(("C",)), f"e4_bandstack_n[{net}]": band_stack(("N",)),
         f"e4_bandstack_nc[{net}]": band_stack(("N", "C")), "e4_contrast_only": contrast_only,
         "e4_xfer_c": transfer("C"), f"e4_xfer_n[{net}]": transfer("N"),
         "e4_bandstack_c_poly": band_stack_poly(("C",)), f"e4_bandstack_n_poly[{net}]": band_stack_poly(("N",)),
         f"e4_bandstack_nc_poly[{net}]": band_stack_poly(("N", "C"))}
    b[f"e4_xfer_n_band[{net}]"] = transfer("N", band_only=True)
    b["e4_xfer_c_band"] = transfer("C", band_only=True)
    if with_hybrid:
        b[f"e4_xfer_h[{net}]"] = transfer("H")
        b[f"e4_xfer_h_band[{net}]"] = transfer("H", band_only=True)
    return b, {"transfer_coefficients": {f"{w}->{k}": v for (w, k), v in xfer.items()}}


# ----------------------------------------------------------------------------- E2: interval calibration

def e2_builders(net):
    """Scaled height sd for the network `net`: raw; temperature (rms z) and 68 / 95 % quantile scaling
    fitted on the fit quadrant; the same transferred leave-one-field-out (other fields' SELECT); and
    a constant-sigma classical model with its scale fitted on the fit quadrant."""
    def zs(ctx, sd):
        r = ctx.fit_residual_df(net_maps(net, ctx.key)["height"], sd)
        z = r["z"]
        return z[np.isfinite(z)]

    def scaled(kind, lofo=False, sdkey="height_sd"):
        def b(ctx):
            H = net_maps(net, ctx.key)["height"]; sd = net_maps(net, ctx.key)[sdkey]
            if lofo:
                f = lofo_scale[(sdkey, kind)][ctx.key]
            else:
                z = np.abs(zs(ctx, sd))
                f = {"temp": np.sqrt(np.mean(z ** 2)), "q68": np.quantile(z, 0.68) / P.Z_68, "q95": np.quantile(z, 0.95) / P.Z_95}[kind]
            return H, sd * f
        return b

    def raw(sdkey):
        def b(ctx):
            return net_maps(net, ctx.key)["height"], net_maps(net, ctx.key)[sdkey]
        return b

    lofo_scale = {}
    for sdkey in ("height_sd", "height_sd_alea"):
        if not np.isfinite(net_maps(net, "brass/main").get(sdkey, np.array([np.nan]))).any():
            continue
        zall = {}
        for s, f in P.FIELDS:
            afm, sig, m = PF.select_afm(s, f)
            ctx2 = PF.Ctx(s, f, "SELECT", "-", m, None, afm, sig, C.pixel_um(s, f), "all")
            zall[P.fkey(s, f)] = np.abs(zs(ctx2, net_maps(net, P.fkey(s, f))[sdkey]))
        for kind in ("temp", "q68", "q95"):
            d = {}
            for k in zall:
                z = np.concatenate([v for kk, v in zall.items() if kk != k])
                d[k] = float({"temp": np.sqrt(np.mean(z ** 2)), "q68": np.quantile(z, 0.68) / P.Z_68,
                              "q95": np.quantile(z, 0.95) / P.Z_95}[kind])
            lofo_scale[(sdkey, kind)] = d

    def const_sigma(ctx):
        Cl = P.classical(ctx.sample, ctx.field).height
        one = np.ones_like(Cl)
        r = ctx.fit_residual_df(Cl, one)
        z = np.abs(r["z"][np.isfinite(r["z"])])
        return Cl, one * np.quantile(z, 0.68) / P.Z_68

    b = {f"e2_raw[{net}]": raw("height_sd"), f"e2_temp[{net}]": scaled("temp"), f"e2_q68[{net}]": scaled("q68"),
         f"e2_q95[{net}]": scaled("q95"), f"e2_temp_lofo[{net}]": scaled("temp", True), f"e2_q68_lofo[{net}]": scaled("q68", True),
         f"e2_q95_lofo[{net}]": scaled("q95", True), "e2_const_sigma_classical_q68": const_sigma}
    if ("height_sd_alea", "temp") in lofo_scale:
        b.update({f"e2_raw_alea[{net}]": raw("height_sd_alea"), f"e2_q68_alea[{net}]": scaled("q68", sdkey="height_sd_alea"),
                  f"e2_q68_lofo_alea[{net}]": scaled("q68", True, "height_sd_alea")})
    return b, {"lofo_scales": {f"{a}|{b}": v for (a, b), v in lofo_scale.items()}}


def block_conformal(net, block_um=8.0, levels=(0.68, 0.95)):
    """Split-conformal scaling with spatial blocks (>= the longest scored wavelength), leave-one-field-out:
    per block the alpha-quantile of |z|/z_alpha; the conformal scale is the ceil((n+1) alpha)-th smallest
    of the n calibration blocks (infinite if that exceeds n). Exchangeability assumed: blocks of the
    residual field are exchangeable across the fields."""
    out = {}
    per_field_blocks = {}
    for s, f in P.FIELDS:
        k = P.fkey(s, f)
        afm, sig, m = PF.select_afm(s, f)
        px = C.pixel_um(s, f)
        q = {}
        for qn in P.SELECT_QUADRANTS:
            qm = P.quadrant(s, f, qn) & m
            ctx2 = PF.Ctx(s, f, qn, "-", qm, None, np.where(qm, afm, np.nan), np.where(qm, sig, np.nan), px, "all")
            r = ctx2.fit_residual_df(net_maps(net, k)["height"], net_maps(net, k)["height_sd"])
            zmap = np.full(qm.shape, np.nan); zmap[r["mask"]] = np.abs(r["z"])
            blk = P.block_ids(qm.shape, px, block_um)
            ids = blk[r["mask"]]
            zz = zmap[r["mask"]]
            for bid in np.unique(ids):
                v = zz[ids == bid]
                if v.size > 0.25 * (block_um / px) ** 2:            # at least a quarter-filled block
                    q.setdefault(bid, v)
        per_field_blocks[k] = list(q.values())
    for k in per_field_blocks:
        cal = [v for kk, vs in per_field_blocks.items() if kk != k for v in vs]
        n = len(cal)
        d = {"n_calibration_blocks": n}
        for a, za in zip(levels, (P.Z_68, P.Z_95)):
            sc = sorted(float(np.quantile(v, a) / za) for v in cal)
            idx = int(np.ceil((n + 1) * a))
            d[f"scale_{int(a * 100)}"] = sc[idx - 1] if idx <= n else float("inf")
            d[f"block_scales_{int(a * 100)}"] = sc
        out[k] = d
    return out


def e2_all_builders(net):
    """e2_builders plus block-wise split-conformal scaling (8 um blocks, leave-one-field-out), scored
    as two maps: the sd scaled for the 68 % level and for the 95 % level."""
    b, meta = e2_builders(net)
    meta["block_conformal_8um_lofo"] = block_conformal(net, 8.0)
    meta["block_conformal_4um_lofo"] = block_conformal(net, 4.0)
    bc = meta["block_conformal_8um_lofo"]

    def bconf(level):
        def f(ctx):
            m = net_maps(net, ctx.key)
            return m["height"], m["height_sd"] * bc[ctx.key][f"scale_{level}"]
        return f
    b[f"e2_blockconf68_lofo[{net}]"] = bconf(68)
    b[f"e2_blockconf95_lofo[{net}]"] = bconf(95)
    return b, meta


# ----------------------------------------------------------------------------- gauge discrepancy (SELECT only)

def gauge_check(region="select"):
    """Why do two implementations of the polymer-fine gauge disagree (-5.8 task2 vs -8.2 features)?
    Recompute the 0.5-8 um OLS slope (nm AFM per 1 % offset-corrected sum contrast) on SELECT pixels
    only, switching one difference at a time: AFM validity mask (task2 uses AFM-valid; features
    uses every finite AFM pixel, tip-limited and steep included), the 4 um erosion of the data edge
    (features), the dx/2 trace-frame shift and local registration (calibrate) vs global."""
    from fimi import spatial_stats as SS
    from fimi.afm import ground_truth
    res = {}
    for s, f in (("polymer", "fine"), ("polymer", "broad")):
        k = P.fkey(s, f)
        px = C.pixel_um(s, f)
        if region == "select":
            sel = P.region_mask(s, f, "select")
        else:                                         # FINAL only: REPORT, or the whole AFM overlap
            if not P.report_unlocked():
                raise PermissionError("REPORT is sealed until FINAL")
            P._log_opening(f"gauge_check {region} {s}/{f}")
            sel = P.region_mask(s, f, "report") if region == "report" else C.afm_footprint_on_grid(s, f)
        K = contrast(s, f)
        afm_loc, _, valid_loc = C.afm_on_grid(s, f, local=True)
        afm_glob, _, valid_glob = C.afm_on_grid(s, f, local=False)
        fp = C.afm_footprint_on_grid(s, f)
        eroded = ndi_erode(fp, int(round(4.0 / px)))
        dom = C.dominant_feature_mask(s, f)
        variants = {
            "task2 (AFM-valid, local reg.)": (afm_loc, valid_loc),
            "all finite AFM (incl. tip-limited/steep), local": (afm_loc, np.isfinite(afm_loc)),
            "AFM-valid + 4 um edge erosion": (afm_loc, valid_loc & eroded),
            "all finite + 4 um edge erosion (features-like)": (afm_loc, np.isfinite(afm_loc) & eroded),
            "AFM-valid, global registration": (afm_glob, valid_glob),
            "all finite, global reg. + erosion": (afm_glob, np.isfinite(afm_glob) & eroded),
            "AFM-valid, without dominant feature": (afm_loc, valid_loc & ~dom),
        }
        out = {}
        for name, (A0, m0) in variants.items():
            m = m0 & sel & np.isfinite(K) & np.isfinite(A0)
            sl = C._bbox(m, 2)
            mm = m[sl]
            Ab = C.band_split(np.where(mm, A0[sl], 0.0), mm, px, (0.5, 8.0))["0.5-8"] * 1e3
            Kb = C.band_split(np.where(mm, K[sl], 0.0), mm, px, (0.5, 8.0))["0.5-8"] * 100
            ok = mm & np.isfinite(Ab) & np.isfinite(Kb)
            neff = min(SS.effective_n(Kb, Ab, ok, stride=2), float(ok.sum()))
            fit = SS.slope_ci_neff(Kb[ok], Ab[ok], neff)
            out[name] = {"nm_per_percent": fit["slope"], "ci95": fit["ci"], "r": fit["r"], "n_px": int(ok.sum()), "n_eff": neff}
            print(f"[gauge] {k} {region} | {name:50s} {fit['slope']:+.2f} nm/% (CI {fit['ci'][0]:+.2f}..{fit['ci'][1]:+.2f}) r {fit['r']:+.2f} n {ok.sum()}", flush=True)
        res[k] = out
    return res


def ndi_erode(m, it):
    from scipy import ndimage as ndi
    return ndi.binary_erosion(m, iterations=max(it, 1))


# ----------------------------------------------------------------------------- driver

def run(builders, meta, family, notes, tag, extra_fixed=None):
    t0 = time.time()
    with ledger.mac_lock():
        ev = PF.evaluate(builders, "select", extra_fixed=extra_fixed)
    wall = time.time() - t0
    (P.OUT / "evals").mkdir(parents=True, exist_ok=True)
    (P.OUT / "evals" / f"{tag}.json").write_text(json.dumps({"meta": meta, "fields": ev["fields"], "summary": ev["summary"]},
                                                           indent=1, default=float))
    for m in builders:
        sel = {"region": "select", "summary": ev["summary"].get(m, {}), "fields": {}, "reference": {}}
        for k, fd in ev["fields"].items():
            if m in fd["all"]:
                d = dict(fd["all"][m]); d["nodom"] = fd["nodom"][m]
                sel["fields"][k] = d
                sel["reference"][k] = {"rmse_0.5-8": fd["all"]["classical"]["rmse_0.5-8"],
                                       "nodom_rmse_0.5-8": fd["nodom"]["classical"]["rmse_0.5-8"], "rmse_df": fd["all"]["classical"]["rmse_df"]}
        fam = family(m) if callable(family) else family
        ledger.append({"name": m, "family": fam, "what_changed": notes.get(m, notes.get("_default", "")), "kind": tag,
                       "status": "ok", "select": sel, "wall_s": wall / max(len(builders), 1), "meta_file": f"outputs/overnight/evals/{tag}.json"})
        sm = sel["summary"]
        cov = " ".join(f"{k.split('/')[1]} cov68 {v.get('cov68_df', float('nan')):.2f}/95 {v.get('cov95_df', float('nan')):.2f}"
                       for k, v in sel["fields"].items() if "cov68_df" in v)
        print(f"{m:38s} geo {sm.get('geo_ratio_all', float('nan')):.3f} / nodom {sm.get('geo_ratio_nodom', float('nan')):.3f}  " +
              "  ".join(f"{k.split('/')[1]} {v['rmse_0.5-8']:.2f}" for k, v in sel["fields"].items()) + ("  " + cov if cov else ""), flush=True)
    return ev


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp", choices=["e2", "e3", "e4", "gauge_check"])
    ap.add_argument("--net", default="ens3")
    ap.add_argument("--only", default=None, help="comma list of builder names to run (others skipped)")
    ap.add_argument("--with-hybrid", action="store_true", help="E4: also the gauge transfer on the E3 Wiener hybrid")
    a = ap.parse_args(argv)
    _orig_run = run

    def run_f(b, *args, **kw):                     # optional builder filter
        if a.only:
            keep = set(a.only.split(","))
            b = {k: v for k, v in b.items() if k in keep}
        return _orig_run(b, *args, **kw)
    globals()["run"] = run_f
    if a.net.endswith("+clleak"):                   # E6: leak-corrected classical as the fusion partner
        _r = globals()["run"]

        def run_p(b, meta, family, notes, tag, **kw):
            notes = {k: ("E6: classical partner = leak-corrected reconstruction; " + v) for k, v in notes.items()}
            return _r(b, meta, family, notes, tag, **kw)
        globals()["run"] = run_p
    if a.exp == "e3":
        b, meta = e3_builders(a.net)
        notes = {f"e3_wiener[{a.net}]": f"E3: per-band mixing weight w_b of network ({a.net}) and classical (kappa-scaled), fitted on the fit quadrant",
                 f"e3_wiener_lofo[{a.net}]": "E3: same, weights from the other two fields' SELECT (leave-one-field-out)",
                 f"e3_bandgain_nc[{a.net}]": "E3: free per-band gains of network and classical (2 regressors per band), fit quadrant",
                 "e3_bandgain_c": "E3 control: classical alone with a free gain per band (fit quadrant), no network",
                 f"e3_bandgain_n[{a.net}]": "E3 control: network alone with a free gain per band (fit quadrant)",
                 f"e3_net>8_cl<8[{a.net}]": "E3: fixed rule without fitting: classical below 8 um, network above"}
        run(b, meta, lambda m: "classical" if m == "e3_bandgain_c" else "hybrid", notes, f"e3_{a.net}")
    elif a.exp == "e4":
        b, meta = e4_builders(a.net, with_hybrid=a.with_hybrid)
        notes = {"e4_2gain_c": "E4: [classical, sum contrast] with one gain each (broadband, fit quadrant)",
                 f"e4_2gain_n[{a.net}]": f"E4: [network {a.net}, sum contrast], one gain each",
                 "e4_bandstack_c": "E4: per band AFM ~ a_b classical_b + c_b contrast_b (fit quadrant)",
                 f"e4_bandstack_n[{a.net}]": "E4: per band AFM ~ a_b network_b + c_b contrast_b",
                 f"e4_bandstack_nc[{a.net}]": "E4: per band AFM ~ a_b network_b + b_b classical_b + c_b contrast_b",
                 "e4_contrast_only": "E4 control: the BSD sum contrast alone as the height map (gain + plane)",
                 "e4_xfer_c": "E4: gauge coefficient (0.5-8 um) from the OTHER polymer field's SELECT, fixed; classical gain + plane from the fit quadrant; brass = classical",
                 f"e4_xfer_n[{a.net}]": "E4: as e4_xfer_c with the network as the slope height; brass = network",
                 "e4_bandstack_c_poly": "E4: as e4_bandstack_c but contrast regressor on the polymer fields only (brass: classical per-band gains); added after e4_bandstack_* overfit brass on SELECT",
                 f"e4_bandstack_n_poly[{a.net}]": "E4: as e4_bandstack_n, contrast on polymer fields only",
                 f"e4_bandstack_nc_poly[{a.net}]": "E4: as e4_bandstack_nc, contrast on polymer fields only",
                 f"e4_xfer_h[{a.net}]": "E4/E6: transferred gauge (other polymer field's SELECT) on the E3 Wiener hybrid of the same net; brass = hybrid",
                 f"e4_xfer_h_band[{a.net}]": "E4/E6: as e4_xfer_h, contrast term added only in the 0.5-8 um band (added after e4_xfer_* raised the total plane-free RMSE on SELECT)",
                 f"e4_xfer_n_band[{a.net}]": "E4: as e4_xfer_n, contrast term only in the 0.5-8 um band",
                 "e4_xfer_c_band": "E4: as e4_xfer_c, contrast term only in the 0.5-8 um band"}
        run(b, meta, lambda m: "gauge", notes, f"e4_{a.net}")
        print(json.dumps(meta, indent=1, default=float)[:3000])
    elif a.exp == "e2":
        b, meta = e2_all_builders(a.net)
        notes = {"_default": f"E2: interval calibration of the {a.net} height sd (fit quadrant or leave-one-field-out); heights unchanged"}
        run(b, meta, "calibration", notes, f"e2_{a.net}")
        print(json.dumps({k: v for k, v in meta.items()}, indent=1, default=float)[:4000])
    elif a.exp == "gauge_check":
        t0 = time.time()
        with ledger.mac_lock():
            res = gauge_check()
        (P.OUT / "evals" / "gauge_check.json").write_text(json.dumps(res, indent=1, default=float))
        ledger.append({"name": "e4_gauge_discrepancy_check", "family": "diagnostic", "kind": "gauge_check", "status": "ok",
                       "what_changed": "E4 diagnostic (no method scored): fine-field gauge -5.8 vs -8.2 nm/%; one implementation "
                                       "difference switched at a time, SELECT pixels only", "result": res, "wall_s": time.time() - t0})


if __name__ == "__main__":
    with ledger.mac_lock():          # the builders load AFM / classical maps at construction: hold the lock throughout
        main()
