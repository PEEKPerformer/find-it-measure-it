"""Detection, segmentation and EDS-classification numbers against independent modalities, and the
physics checks asked for by the mock jury. Findings: docs/findings/metrics.md.

    .venv/bin/python -I scripts/metrics/run_metrics.py                  # everything (about 10 min)
    .venv/bin/python -I scripts/metrics/run_metrics.py --only detect    # one section
    sections: stacks detect brass wire polymer eds gauge pit geometry times

Outputs: outputs/metrics/<section>.json and outputs/metrics/metrics.json (all sections merged).
The co-registered stacks are cached in outputs/metrics/cache/ (derived from the sponsor data: keep
local). Nothing here writes to outputs/features, outputs/task2 or outputs/overnight.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fimi import features as F          # noqa: E402
from fimi import metrics as M           # noqa: E402

OUT = ROOT / "outputs" / "metrics"
CACHE = OUT / "cache"
FIELDS = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "60um")]
SECTIONS = ["stacks", "detect", "brass", "wire", "polymer", "eds", "gauge", "pit", "geometry", "times"]
FAST_BLOB = ("se", "bsd_contrast", "se15", "bsd_height")      # fast-channel maps searched for blobs
FAST_LINE = ("se", "bsd_contrast")
FAST_LEVEL = ("bsd_contrast",)
SHIP_BLOB, SHIP_LINE = ("se", "se15"), ("se",)                # shipping configuration: no BSD
TOL_CAP_UM = 0.25
REGION_UM2 = F.REGION_AREA_UM2
NM = 1e3


def jdump(obj, path: Path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=conv, allow_nan=True))
    tmp.replace(path)


# ============================================================================ stacks (cached)

def _afm_reference_maps(st, s) -> dict:
    """AFM-only segmentations written by scripts/run_afm.py (docs/findings/afm.md section 6), put on
    the work grid with the measured AFM transform. They are the detector-independent reference."""
    key = (st.sample, st.field)
    afm_fld, afm_key = F.AFM_SOURCE[key]
    src = s[afm_key]
    d = ROOT / "outputs" / "afm"
    out = {}
    reg = lambda a: F._reg(src, st.work, s, data=np.asarray(a, float), order=0)
    if key == ("brass", "main"):
        lab = np.load(d / "seg_brass_labels.npy")
        for i, n in enumerate(("pit", "scratch", "protrusion")):
            out[f"ref_{n}"] = reg(lab[i])
    elif key == ("polymer", "fine"):
        lab = np.load(d / "seg_polymer_fine_labels.npy")
        out["ref_topo_obj"] = reg(lab[0])
        out["ref_fire_soft"] = reg(lab[1])
    elif key == ("polymer", "broad"):
        out["ref_raised"] = reg(np.load(d / "seg_polymer_broad_raised_region.npy"))
    elif key == ("wire", "60um"):
        out["ref_high"] = reg(np.load(d / "seg_wire_high_region.npy"))
    return out


def load_stack(sample: str, fld: str, rebuild: bool = False):
    """The fimi.features Stack of one field, cached as npz + json (build: 30-100 s per field)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    pz, pj = CACHE / f"stack_{sample}_{fld}.npz", CACHE / f"stack_{sample}_{fld}.json"
    if pz.exists() and pj.exists() and not rebuild:
        z = np.load(pz)
        meta = json.loads(pj.read_text())
        maps = {k: z[k].astype(float) for k in z.files}
        cover = {k: np.isfinite(maps[v]) for k, v in meta["cover_from"].items() if v in maps}
        st = F.Stack(sample, fld, None, SimpleNamespace(shape=tuple(meta["shape"])), meta["bin"], meta["px"], maps,
                     cover, meta["res"], meta["reg"], {"legend": meta.get("eds_legend"), "shape": meta.get("eds_shape")},
                     meta.get("info", {}))
        return st
    from fimi.io import load_sample
    s = load_sample(sample)
    st = F.build_stack(sample, fld, verbose=False)
    st.maps.update(_afm_reference_maps(st, s))
    np.savez_compressed(pz, **{k: np.asarray(v, np.float32) for k, v in st.maps.items()})
    cover_from = {"se": "se", "bsd": "bsd_contrast", "afm": "afm_height", "fire": "fire_logk", "eds": "eds_index"}
    meta = {"shape": list(st.shape), "bin": st.bin, "px": st.px, "res": st.res, "reg": st.reg,
            "cover_from": {k: v for k, v in cover_from.items() if v in st.maps},
            "eds_legend": st.eds.get("legend"), "eds_shape": list(st.eds["shape"]) if st.eds.get("shape") else None,
            "info": {k: v for k, v in st.info.items() if k in ("beam_kV", "work_px_um", "reference")}}
    jdump(meta, pj)
    return load_stack(sample, fld)


def run_stacks(rebuild=True):
    out = {}
    for s, f in FIELDS:
        t0 = time.time()
        st = load_stack(s, f, rebuild=rebuild)
        out[f"{s}/{f}"] = {"shape": list(st.shape), "px_um": st.px, "reg_sigma_um": st.reg, "maps": sorted(st.maps),
                           "coverage": {k: float(v.mean()) for k, v in st.cover.items()}, "seconds": time.time() - t0}
        print(f"[stacks] {s}/{f} {time.time() - t0:.0f} s", flush=True)
    return out


# ============================================================================ Part 1a: detection vs AFM

def _feats(st, blob, line, level):
    c = []
    for n in blob:
        if n in st.maps:
            c += F._blob_candidates(st, n)
    for n in line:
        if n in st.maps:
            c += F._line_candidates(st, n)
    for n in level:
        if n in st.maps:
            c += F._level_candidates(st, n)
    feats = F.merge(st, c)
    disc = [f.pix for f in feats if f.tier != "region" and f.pix.size * st.px ** 2 < REGION_UM2]
    return disc, len(feats) - len(disc)


def _relief_nm(pix, h, shape, px):
    """|median height in the mask - median height in a 0.1-0.5 um ring| (nm)."""
    rr, cc = np.unravel_index(pix, shape)
    pad = int(round(0.6 / px)) + 2
    r0, r1, c0, c1 = max(0, rr.min() - pad), min(shape[0], rr.max() + pad + 1), max(0, cc.min() - pad), min(shape[1], cc.max() + pad + 1)
    m = np.zeros((r1 - r0, c1 - c0), bool); m[rr - r0, cc - c0] = True
    d = ndi.distance_transform_edt(~m) * px
    sub = h[r0:r1, c0:c1]
    ring = (d > 0.1) & (d <= 0.5) & np.isfinite(sub)
    inside = m & np.isfinite(sub)
    if ring.sum() < 8 or inside.sum() < 2:
        return float("nan")
    med = np.median(sub[inside]) - np.median(sub[ring])
    ext = (np.percentile(sub[inside], 98) if med >= 0 else np.percentile(sub[inside], 2)) - np.median(sub[ring])
    return float(abs(ext) * NM)


def _null_relief(masks, h, shape, px, E, n=400, seed=0):
    """The relief statistic of _relief_nm at random places: the same masks moved to random centers
    inside the evaluation area. Its 95th percentile is what 'no relief' looks like to this statistic."""
    rng = np.random.default_rng(seed)
    if not masks:
        return np.array([])
    rr_e, cc_e = np.nonzero(E)
    out = []
    for _ in range(n):
        pix = masks[rng.integers(len(masks))]
        r, c = np.unravel_index(pix, shape)
        j = rng.integers(rr_e.size)
        r2, c2 = r - int(round(r.mean())) + rr_e[j], c - int(round(c.mean())) + cc_e[j]
        ok = (r2 >= 0) & (r2 < shape[0]) & (c2 >= 0) & (c2 < shape[1])
        if ok.mean() < 0.9:
            continue
        v = _relief_nm(np.ravel_multi_index((r2[ok], c2[ok]), shape), h, shape, px)
        if np.isfinite(v):
            out.append(v)
    return np.array(out)


def _unmatched_relief(pred, matched, keep, h, st, E):
    """Do the fast-channel features with no AFM counterpart have AFM relief? Relief of every
    prediction on the AFM height, against the same statistic at random places."""
    rel = np.array([_relief_nm(p, h, st.shape, st.px) for p in pred])
    null = _null_relief(pred, h, st.shape, st.px, E)
    if null.size < 50:
        return {"note": "too few null placements"}
    p95 = float(np.percentile(null, 95))
    out = {"null_relief_p50_p95_nm": [float(np.median(null)), p95], "n_null": int(null.size)}
    for name, m in (("matched", keep & matched), ("unmatched", keep & ~matched)):
        v = rel[m & np.isfinite(rel)]
        out[name] = {"n": int(m.sum()), "n_with_relief_value": int(v.size),
                     "relief_above_null_p95": int((v > p95).sum()),
                     "share_above_null_p95": float((v > p95).mean()) if v.size else None,
                     "median_relief_nm": float(np.median(v)) if v.size else None}
    return out


def _eval_detector(pred, ref, st, E, tol_px, ref_relief=None, min_score=M.MATCH_MIN_SCORE, full=True):
    shape, px = st.shape, st.px
    pp = [M.object_props(p, shape, px) for p in pred]
    rp = [M.object_props(p, shape, px) for p in ref]
    inE = lambda o: bool(E[int(round(o["row"])), int(round(o["col"]))])
    pk = np.array([inE(o) for o in pp], bool)
    rk = np.array([inE(o) for o in rp], bool)
    mt = M.match_objects(pred, ref, shape, tol_px, min_score)
    bpx = int(round(M.BLOCK_UM / px))
    strict = M.detection_scores(pp, mt["pred_matched"], rp, mt["ref_matched"], shape, bpx, pk, rk)
    out = {"strict": strict}
    if not full:
        return out
    ph = M.coverage_hits(pred, ref, shape, tol_px)
    rh = M.coverage_hits(ref, pred, shape, tol_px)
    out["lenient"] = M.detection_scores(pp, ph, rp, rh, shape, bpx, pk, rk)
    d_ref = np.array([o["d_eq_um"] for o in rp])
    d_pred = np.array([o["d_eq_um"] for o in pp])
    out["recall_by_size"] = M.recall_by_bins(d_ref, mt["ref_matched"], M.SIZE_EDGES_UM, rk)
    out["recall_by_size_lenient"] = M.recall_by_bins(d_ref, rh, M.SIZE_EDGES_UM, rk)
    out["precision_by_size"] = M.recall_by_bins(d_pred, mt["pred_matched"], M.SIZE_EDGES_UM, pk)
    out["collapse_below_um"] = M.collapse_size(out["recall_by_size"])
    out["collapse_below_um_lenient"] = M.collapse_size(out["recall_by_size_lenient"])
    big = pk & (d_pred >= 0.35)
    out["precision_d_ge_0.35um"] = {"n": int(big.sum()), "tp": int((big & mt["pred_matched"]).sum()),
                                   "precision": float((big & mt["pred_matched"]).sum() / max(1, big.sum()))}
    if ref_relief is not None:
        out["recall_by_relief_nm"] = M.recall_by_bins(ref_relief, mt["ref_matched"], M.RELIEF_EDGES_NM, rk)
        big_r = rk & (d_ref >= 0.5)
        out["recall_by_relief_nm_d_ge_0.5um"] = M.recall_by_bins(ref_relief, mt["ref_matched"], M.RELIEF_EDGES_NM, big_r)
    out["unmatched_pred"] = _unmatched_relief(pred, mt["pred_matched"], pk, st.maps["afm_height"], st, E)
    kept_pairs = [p for p in mt["pairs"] if rk[p[1]]]
    out["boundary"] = M.boundary_agreement(kept_pairs)
    # pooled Dice over matched pairs (area-weighted)
    if kept_pairs:
        inter = sum(p[4] * (pred[p[0]].size + ref[p[1]].size) / 2 for p in kept_pairs)
        out["boundary"]["pooled_dice"] = float(2 * inter / sum(pred[p[0]].size + ref[p[1]].size for p in kept_pairs))
    out["ref_d_eq_um_quartiles"] = [float(x) for x in np.quantile(d_ref[rk], [0.25, 0.5, 0.75])] if rk.any() else None
    return out


def run_detect():
    out = {"rule": {"match": f"one-to-one Hungarian assignment on the IoU of the two masks each dilated by tol; a pair "
                             f"counts at tolerance IoU >= {M.MATCH_MIN_SCORE}",
                    "lenient": f"many-to-many: an object is hit when >= {M.COVER_FRAC:.0%} of its pixels lie within tol of the other set",
                    "tol": f"min({TOL_CAP_UM} um, 2 x hypot(sigma_reg AFM, sigma_reg BSD))",
                    "evaluation_area": "AFM coverage eroded by 0.5 um, inside the BSD data where BSD exists; objects "
                                       "count by centroid; regions (>= 40 um2 or two-level surfaces) are left to the "
                                       "segmentation scores",
                    "bootstrap": f"{M.N_BOOT} resamples of {M.BLOCK_UM} um blocks, objects assigned by centroid",
                    "size_bins_um": [x if np.isfinite(x) else None for x in M.SIZE_EDGES_UM]}}
    for s, f in FIELDS:
        t0 = time.time()
        st = load_stack(s, f)
        px = st.px
        tol_um = min(TOL_CAP_UM, 2 * math.hypot(st.reg.get("afm", 0.0), st.reg.get("bsd", 0.0)))
        tol_px = max(1.0, tol_um / px)
        E = ndi.binary_erosion(st.cover["afm"], iterations=max(1, int(round(0.5 / px))))
        if "bsd" in st.cover:
            E &= st.cover["bsd"]
        fast, n_fast_regions = _feats(st, FAST_BLOB, FAST_LINE, FAST_LEVEL)
        ship, _ = _feats(st, SHIP_BLOB, SHIP_LINE, ())
        ref, n_ref_regions = _feats(st, ("afm_height",), ("afm_height",), ("afm_height",))
        relief = np.array([_relief_nm(p, st.maps["afm_height"], st.shape, px) for p in ref])
        max_px = int(REGION_UM2 / px ** 2)
        valid_se = np.isfinite(st.maps["se"])
        ose, ose_info = M.otsu_objects(st.maps["se"], valid_se, 4, max_px)
        res = {"tol_um": tol_um, "eval_area_um2": float(E.sum() * px ** 2), "n_fast_regions_excluded": n_fast_regions,
               "n_ref_regions_excluded": n_ref_regions,
               "fimi_fast": _eval_detector(fast, ref, st, E, tol_px, relief),
               "fimi_se_only": _eval_detector(ship, ref, st, E, tol_px, relief),
               "otsu_se": {**_eval_detector(ose, ref, st, E, tol_px, relief), "info": ose_info}}
        if "bsd_contrast" in st.maps:
            ob, ob_info = M.otsu_objects(st.maps["bsd_contrast"], np.isfinite(st.maps["bsd_contrast"]), 4, max_px)
            res["otsu_bsd_sum"] = {**_eval_detector(ob, ref, st, E, tol_px, relief), "info": ob_info}
        # sensitivity of the headline to the matching rule
        sens = {}
        for name, tp, ms in (("tol_x0.5", 0.5 * tol_px, M.MATCH_MIN_SCORE), ("tol_x2", 2 * tol_px, M.MATCH_MIN_SCORE),
                             ("iou_0.1", tol_px, 0.1), ("iou_0.3", tol_px, 0.3)):
            r = _eval_detector(fast, ref, st, E, max(1.0, tp), None, ms, full=False)["strict"]
            sens[name] = {k: r[k] for k in ("precision", "recall", "f1")}
        res["sensitivity"] = sens
        # reference B: the AFM module's own segmentation (different algorithm, same AFM data)
        refB = []
        if (s, f) == ("brass", "main"):
            for n in ("pit", "scratch", "protrusion"):
                refB += M.objects_from_mask(np.nan_to_num(st.maps[f"ref_{n}"]) > 0, 4, max_px)
        elif (s, f) == ("polymer", "fine"):
            refB = M.objects_from_labels(st.maps["ref_topo_obj"], 4, max_px)
        if refB:
            reliefB = np.array([_relief_nm(p, st.maps["afm_height"], st.shape, px) for p in refB])
            res["fimi_fast_vs_afm_module_segmentation"] = _eval_detector(fast, refB, st, E, tol_px, reliefB)
            res["otsu_se_vs_afm_module_segmentation"] = _eval_detector(ose, refB, st, E, tol_px, reliefB, full=False)
        out[f"{s}/{f}"] = res
        a = res["fimi_fast"]["strict"]
        print(f"[detect] {s}/{f}: fast P {a['precision']:.2f} R {a['recall']:.2f} F1 {a['f1']:.2f} "
              f"(n_pred {a['n_pred']}, n_ref {a['n_ref']}); Otsu-SE F1 {res['otsu_se']['strict']['f1']:.2f}; "
              f"{time.time() - t0:.0f} s", flush=True)
    # how the shipped 924-row table was detected
    tab = {}
    fast_tags = {"se", "bsd_sum", "se15", "bsd_height"}
    for s, f in FIELDS:
        df, _ = F.load_features(s, f)
        tags = [set(str(t).split(",")) for t in df["detected_tags"]]
        tab[f"{s}/{f}"] = {"n": len(df), "with_fast_tag": int(sum(bool(t & fast_tags) for t in tags)),
                           "se_tag": int(sum("se" in t or "se15" in t for t in tags)),
                           "only_slow_tags": int(sum(not (t & fast_tags) for t in tags))}
    out["shipped_table_detection_tags"] = tab
    return out


# ============================================================================ Part 1b: brass alpha / beta

def _brass_grid(st):
    H, W = st.eds["shape"]
    ind = st.maps["eds_index"]
    _, n0 = M.aggregate_on_index(st.maps["se"], ind, H * W)
    n0 = n0.reshape(H, W)
    inside = n0 >= 0.8 * np.median(n0[n0 > 0])
    return H, W, ind, inside


def _brass_candidates(st, H, W, ind, inside):
    cands = {}
    feats = {}
    for ch in ("bsd_contrast", "se"):
        for clip in (None, 2.0, 3.0, 4.0):
            a, n = M.aggregate_on_index(st.maps[ch], ind, H * W, clip)
            a, n = a.reshape(H, W), n.reshape(H, W)
            v = inside & np.isfinite(a)
            for sig in (0, 1, 2, 3):
                y = M.smooth_nan(a, v, sig)
                for hp in (None, 10, 20):
                    yy = y - M.smooth_nan(np.nan_to_num(y), v, hp) if hp else y
                    if not np.isfinite(yy[v]).all():
                        continue
                    t = M.otsu(yy[v])
                    for pol in (1, -1):
                        cands[f"{ch}|clip={clip}|smooth={sig}|hp={hp}|pol={pol:+d}"] = v & (pol * yy > pol * t)
                    feats[f"{ch}|clip={clip}|smooth={sig}|hp={hp}"] = yy
    return cands, feats


def run_brass():
    st = load_stack("brass", "main")
    H, W, ind, inside = _brass_grid(st)
    lab = np.load(ROOT / "outputs" / "eds" / "brass_eds_class_labels.npy")
    prob = np.load(ROOT / "outputs" / "eds" / "brass_eds_class_prob.npy")
    zn = np.load(ROOT / "outputs" / "eds" / "brass_zn_fraction.npy")
    eds_px = float(abs(st.px) * math.sqrt(np.median(np.bincount(ind[np.isfinite(ind)].astype(int)))))
    mask = inside & (lab < 2)
    ref = lab == 1
    conf = mask & (prob[:2].max(0) > 0.95)
    block = 10                                                    # 10 EDS px = 4.5 um
    out = {"grid": {"eds_px_um": eds_px, "n_eds_px_in_se_field": int(inside.sum()), "n_scored": int(mask.sum()),
                    "n_anomalous_excluded": int((inside & (lab == 2)).sum()), "beta_fraction": float(ref[mask].mean()),
                    "n_confident_p_gt_0.95": int(conf.sum()), "block_px": block, "block_um": block * eds_px,
                    "eds_registration_sigma_um": st.reg.get("eds")},
           "reference": "EDS Zn K fraction classes (fimi.eds.classify, posterior argmax), anomalous class excluded"}
    cands, feats = _brass_candidates(st, H, W, ind, inside)
    sc = lambda p, m=mask: M.binary_scores(p, ref, m, block_px=block)
    # --- baselines (no tuning; polarity taken as the better of the two, which favors the baseline)
    base = {}
    for ch in ("se", "bsd_contrast"):
        both = [sc(cands[f"{ch}|clip=None|smooth=0|hp=None|pol={p:+d}"]) for p in (1, -1)]
        best = max(both, key=lambda r: r["balanced_accuracy"])
        base[f"otsu_{ch}_at_eds_resolution"] = best
    base["all_beta"] = sc(mask)
    out["baselines"] = base
    # --- tuned fast-channel segmentation, two-fold spatial cross-fitting (left/right and top/bottom)
    for axis, name in ((1, "left_right"), (0, "top_bottom")):
        tf = M.tune_two_fold(cands, ref, mask, axis)
        r = sc(tf["pred"])
        r["chosen"] = tf["chosen"]
        r["per_half"] = [M.binary_scores(tf["pred"], ref, h) for h in tf["halves"]]
        r["confident_pixels_only"] = M.binary_scores(tf["pred"], ref, conf & mask, block_px=block)
        # interior vs boundary pixels of the EDS phase map (registration sigma is 1.3 EDS px)
        edge = ndi.binary_dilation(ref & mask, iterations=2) & ndi.binary_dilation(~ref & mask, iterations=2)
        r["interior_gt2px_from_boundary"] = M.binary_scores(tf["pred"], ref, mask & ~edge)
        r["within_2px_of_boundary"] = M.binary_scores(tf["pred"], ref, mask & edge)
        out[f"fimi_fast_{name}"] = r
        if axis == 1:
            pred_lr = tf["pred"]
    # --- BSD sum only with the physical polarity fixed (beta has higher mean Z, so it is brighter)
    bs = {k: v for k, v in cands.items() if k.startswith("bsd_contrast") and k.endswith("pol=+1")}
    tf = M.tune_two_fold(bs, ref, mask, 1)
    out["fimi_bsd_sum_physical_polarity"] = {**sc(tf["pred"]), "chosen": tf["chosen"]}
    se = {k: v for k, v in cands.items() if k.startswith("se|")}
    tf = M.tune_two_fold(se, ref, mask, 1)
    out["fimi_se_only"] = {**sc(tf["pred"]), "chosen": tf["chosen"]}
    # --- supervised ceiling: logistic regression on fast-channel features, trained on one half
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        keys = [k for k in feats if "clip=3.0" in k and "hp=None" in k]
        X = np.stack([np.nan_to_num(feats[k]) for k in keys], -1)
        A, B = M.halves(mask, 1)
        pred = np.zeros(mask.shape, bool)
        for test, train in ((A, B), (B, A)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            clf.fit(X[train], ref[train])
            pred[test] = clf.predict(X[test])
        out["supervised_logistic_ceiling"] = {**sc(pred), "features": keys}
    except Exception as e:                                         # pragma: no cover
        out["supervised_logistic_ceiling"] = {"error": repr(e)}
    # --- correlation of the chosen feature with the Zn fraction, and the phase contrast it implies
    k0 = out["fimi_fast_left_right"]["chosen"][0].rsplit("|pol", 1)[0]
    y = feats[k0]
    out["chosen_feature"] = {"name": k0, "r_with_zn_fraction": float(np.corrcoef(y[mask], zn[mask])[0, 1]),
                             "beta_minus_alpha": float(np.median(y[mask & ref]) - np.median(y[mask & ~ref])),
                             "within_alpha_sd": M.robust_sd(y[mask & ~ref]), "within_beta_sd": M.robust_sd(y[mask & ref])}
    raw = feats["bsd_contrast|clip=None|smooth=0|hp=None"]
    out["raw_bsd_sum_feature"] = {"r_with_zn_fraction": float(np.corrcoef(raw[mask], zn[mask])[0, 1])}
    np.save(OUT / "brass_phase_pred_fast.npy", pred_lr.astype(np.uint8))
    np.save(OUT / "brass_phase_mask.npy", mask.astype(np.uint8))
    a = out["fimi_fast_left_right"]
    print(f"[brass] fast-channel alpha/beta vs EDS: Dice(beta) {a['dice']:.2f} {np.round(a['ci']['dice'], 2)}, "
          f"acc {a['accuracy']:.2f}; Otsu SE acc {base['otsu_se_at_eds_resolution']['accuracy']:.2f}", flush=True)
    return out


# ============================================================================ Part 1c: wire

def _wire_instances(mask, px, erode_um):
    """EDS- (or SE-) distinct filaments: connected components of the class mask after an erosion of
    erode_um (touching filaments separate; anything narrower than 2 x erode_um disappears)."""
    d = ndi.distance_transform_edt(mask) * px
    lab, n = ndi.label(d >= erode_um)
    sizes = ndi.sum(d >= erode_um, lab, np.arange(1, n + 1))
    keep = 1 + np.flatnonzero(sizes >= 5)
    out = np.zeros(mask.shape, np.int32)
    for i, k in enumerate(keep, 1):
        out[lab == k] = i
    return out, len(keep)


def _count_inside(feature_lab, feature_ids, inst_lab, n_inst):
    """For each feature id: number of instances with >= 50 % of their pixels inside it. And for each
    instance: number of features that hold >= 10 % of it."""
    per_feat = {}
    inst_size = np.bincount(inst_lab.ravel(), minlength=n_inst + 1).astype(float)
    pairs = feature_lab.astype(np.int64) * (n_inst + 1) + inst_lab
    u, c = np.unique(pairs[(feature_lab > 0) & (inst_lab > 0)], return_counts=True)
    fid, iid = u // (n_inst + 1), u % (n_inst + 1)
    frac = c / inst_size[iid]
    for f_ in feature_ids:
        per_feat[int(f_)] = int(((fid == f_) & (frac >= 0.5)).sum())
    per_inst = np.zeros(n_inst + 1, int)
    for i_, fr in zip(iid, frac):
        if fr >= 0.1:
            per_inst[i_] += 1
    return per_feat, per_inst[1:]


def _hist(v, top=4):
    v = np.asarray(list(v), int)
    h = {str(k): int((v == k).sum()) for k in range(top)}
    h[f"{top}+"] = int((v >= top).sum())
    return h


def run_wire():
    st = load_stack("wire", "60um")
    px = st.px
    se = st.maps["se"]
    lab = st.maps["eds_label"]                    # 0 mixed boundary, 1 Nb filament core, 2 Cu matrix
    ok = np.isfinite(lab) & np.isfinite(se)
    legend = st.eds["legend"]
    block = int(round(6.0 / px))
    out = {"legend": legend, "n": int(ok.sum()), "px_um": px, "block_um": block * px,
           "eds_registration_sigma_um": st.reg.get("eds"),
           "class_fraction": {legend[k]: float((lab[ok] == k).mean()) for k in range(3)},
           "reference": "fimi.eds.classify('wire', '60um'): Gaussian mixture on the vendor-normalized Cu/Nb/Sn/Ta maps"}
    pcore = st.maps["eds_p1"]
    ref_nb = lab == 1
    # ---- 2-class: Nb filament core vs everything else, and core vs Cu on EDS-confident pixels
    sm = {s_: (ndi.gaussian_filter(np.where(ok, se, np.nanmedian(se)), s_) if s_ else se) for s_ in (0, 1, 2, 4, 8)}
    cands = {}
    for s_, y in sm.items():
        t = M.otsu(y[ok])
        for pol in (1, -1):
            cands[f"smooth={s_}px|pol={pol:+d}"] = ok & (pol * y > pol * t)
    best_raw = max((M.binary_scores(cands[f"smooth=0px|pol={p:+d}"], ref_nb, ok, block_px=block) for p in (1, -1)),
                   key=lambda r: r["balanced_accuracy"])
    out["nb_core_vs_rest"] = {"otsu_se_raw": best_raw, "all_nb": M.binary_scores(ok, ref_nb, ok)}
    tf = M.tune_two_fold(cands, ref_nb, ok, 1)
    out["nb_core_vs_rest"]["fimi_se"] = {**M.binary_scores(tf["pred"], ref_nb, ok, block_px=block), "chosen": tf["chosen"]}
    pure = ok & (lab > 0) & (np.maximum(st.maps["eds_p1"], st.maps["eds_p2"]) >= 0.9)
    out["nb_core_vs_cu_confident_pixels"] = {
        "n": int(pure.sum()), "share_of_field": float(pure.sum() / ok.sum()),
        "otsu_se_raw": max((M.binary_scores(cands[f"smooth=0px|pol={p:+d}"], ref_nb, pure, block_px=block) for p in (1, -1)),
                           key=lambda r: r["balanced_accuracy"]),
        "fimi_se": M.binary_scores(tf["pred"], ref_nb, pure, block_px=block)}
    pred_nb = tf["pred"]
    # ---- 3-class: multi-Otsu on (smoothed) SE; dark = Cu, mid = mixed boundary, bright = Nb core
    from skimage.filters import threshold_multiotsu
    order = np.array([2, 0, 1])                    # SE level (dark, mid, bright) -> EDS class index
    three = {}
    for s_, y in sm.items():
        t3 = threshold_multiotsu(y[ok], 3)
        three[s_] = order[np.digitize(y, t3)]
    A, B = M.halves(ok, 1)
    pred3 = np.full(se.shape, -1)
    chosen = []
    for test, tune in ((A, B), (B, A)):
        best = max(three, key=lambda s_: (three[s_][tune] == lab[tune]).mean())
        chosen.append(f"smooth={best}px")
        pred3[test] = three[best][test]
    out["three_class"] = {"fimi_se": {**M.multiclass_scores(pred3, np.where(ok, lab, -1), 3, ok, block_px=block), "chosen": chosen},
                          "multiotsu_se_raw": M.multiclass_scores(three[0], np.where(ok, lab, -1), 3, ok, block_px=block),
                          "all_majority": M.multiclass_scores(np.full(se.shape, 1), np.where(ok, lab, -1), 3, ok)}
    # ---- other constituents
    out["other_constituents"] = {
        "ta": "no Ta class: the vendor Ta map exceeds 0.3 on 0.10 % of pixels (docs/findings/eds.md); nothing to score",
        "sn": "no Sn-rich class: Sn follows Nb (r 0.78); nothing to score",
        "voids_gaps": "SE-dark gaps and voids (38 table rows) are 0.6-0.8 um wide, below what the EDS can classify"}
    # ---- over- / under-segmentation: EDS-distinct filaments per detected feature
    df, tlab_full = F.load_features("wire", "60um")
    b = st.bin
    tlab = tlab_full[b // 2::b, b // 2::b][:st.shape[0], :st.shape[1]]
    fil_ids = (df.index[df["kind"] == "filament"] + 1).to_numpy()
    seg = {"definition": "an EDS-distinct filament is a connected component of the EDS Nb-core class after an erosion "
                         "of r; a feature under-segments when it holds >= 2 of them (>= 50 % of each inside it)",
           "table_filament_rows": int(len(fil_ids))}
    se_comp, _ = ndi.label(pred_nb)
    se_ids = 1 + np.flatnonzero(ndi.sum(pred_nb, se_comp, np.arange(1, se_comp.max() + 1)) * px ** 2 >= 2.0)
    for r_um in (0.25, 0.5, 0.75):
        inst, n_inst = _wire_instances(ok & ref_nb, px, r_um)
        per_feat, per_inst = _count_inside(tlab, fil_ids, inst, n_inst)
        v = np.array(list(per_feat.values()))
        per_feat_se, per_inst_se = _count_inside(se_comp, se_ids, inst, n_inst)
        vs = np.array(list(per_feat_se.values()))
        # the same question asked of SE: does the SE image separate what the EDS feature lumps?
        inst_se, n_se = _wire_instances(pred_nb, px, r_um)
        per_feat_sedist, _ = _count_inside(tlab, fil_ids, inst_se, n_se)
        vd = np.array(list(per_feat_sedist.values()))
        seg[f"erosion_{r_um}um"] = {
            "n_eds_distinct_filaments": int(n_inst),
            "shipped_table_filament_features": {
                "eds_filaments_per_feature_hist": _hist(v), "mean": float(v.mean()), "max": int(v.max()),
                "under_segmented_ge2": int((v >= 2).sum()), "share_under_segmented": float((v >= 2).mean()),
                "features_per_eds_filament_hist": _hist(per_inst), "over_segmented_ge2": int((per_inst >= 2).sum()),
                "eds_filaments_in_no_feature": int((per_inst == 0).sum()),
                "se_distinct_filaments_per_feature_hist": _hist(vd), "se_mean": float(vd.mean())},
            "se_only_components_ge_2um2": {
                "n": int(len(se_ids)), "eds_filaments_per_component_hist": _hist(vs), "max": int(vs.max()) if len(vs) else 0,
                "under_segmented_ge2": int((vs >= 2).sum()), "share_under_segmented": float((vs >= 2).mean()) if len(vs) else None,
                "components_per_eds_filament_hist": _hist(per_inst_se), "over_segmented_ge2": int((per_inst_se >= 2).sum()),
                "eds_filaments_in_no_component": int((per_inst_se == 0).sum())}}
    big = df.loc[df["kind"] == "filament"].sort_values("area_um2", ascending=False).head(5)
    seg["largest_table_filament_rows"] = [{"feature_id": r["feature_id"], "area_um2": float(r["area_um2"]),
                                           "equiv_diam_um": float(r["equiv_diam_um"])} for _, r in big.iterrows()]
    seg["table_filament_equiv_diam_um_quartiles"] = [float(x) for x in np.quantile(df.loc[df["kind"] == "filament", "equiv_diam_um"], [0.25, 0.5, 0.75])]
    out["filament_segmentation"] = seg
    a = out["nb_core_vs_rest"]["fimi_se"]
    print(f"[wire] SE-only Nb core vs rest: Dice {a['dice']:.2f}; 3-class acc {out['three_class']['fimi_se']['accuracy']:.2f} "
          f"kappa {out['three_class']['fimi_se']['kappa']:.2f}", flush=True)
    return out


# ============================================================================ Part 1d: polymer domains

def run_polymer():
    out = {}
    # ---- fine field: soft domains (FIRE stiffness) and raised objects (AFM height)
    st = load_stack("polymer", "fine")
    px = st.px
    soft = np.nan_to_num(st.maps["ref_fire_soft"]) > 0
    topo = np.nan_to_num(st.maps["ref_topo_obj"]) > 0
    E = ndi.binary_erosion(st.cover["afm"] & st.cover["fire"], iterations=int(round(0.5 / px))) & st.cover["bsd"]
    block = int(round(M.BLOCK_UM / px))
    cands = {}
    for ch in ("bsd_contrast", "se"):
        a = st.maps[ch]
        v = np.isfinite(a)
        for hp in (2.0, 4.0, 8.0):
            hi = a - M.smooth_nan(a, v, hp / px)
            for sg in (0.05, 0.1, 0.2):
                y = M.smooth_nan(hi, v, sg / px)
                sd = M.robust_sd(y[v])
                for thr_name, t in (("otsu", M.otsu(-y[v])), ("2sd", 2 * sd), ("3sd", 3 * sd)):
                    cands[f"{ch}|hp={hp}um|smooth={sg}um|thr={thr_name}"] = v & (-y > t)
    raw = {}
    for ch in ("se", "bsd_contrast"):
        a = st.maps[ch]
        v = np.isfinite(a)
        raw[ch] = v & (a <= M.otsu(a[v]))                       # dark side
    res = {"n_px": int(E.sum()), "eval_area_um2": float(E.sum() * px ** 2), "block_um": M.BLOCK_UM,
           "soft_fraction": float(soft[E].mean()), "raised_fraction": float(topo[E].mean()),
           "references": {"fire_soft": "Otsu threshold on log10 FIRE stiffness (afm.md 6.2, seg_polymer_fine_labels[1])",
                          "afm_raised": "AFM topography objects above a rolling background (afm.md 6.2, seg_polymer_fine_labels[0])"},
           "reference_agreement_fire_soft_vs_afm_raised": M.binary_scores(soft, topo, E, block_px=block)}
    for refname, ref in (("fire_soft", soft), ("afm_raised", topo)):
        tf = M.tune_two_fold(cands, ref, E, 1, criterion="dice")
        r = {"fimi_fast": {**M.binary_scores(tf["pred"], ref, E, block_px=block), "chosen": tf["chosen"]},
             "otsu_se_dark": M.binary_scores(raw["se"], ref, E, block_px=block),
             "otsu_bsd_sum_dark": M.binary_scores(raw["bsd_contrast"], ref, E, block_px=block)}
        se_c = {k: v for k, v in cands.items() if k.startswith("se|")}
        tfs = M.tune_two_fold(se_c, ref, E, 1, criterion="dice")
        r["fimi_se_only"] = {**M.binary_scores(tfs["pred"], ref, E, block_px=block), "chosen": tfs["chosen"]}
        res[f"vs_{refname}"] = r
        if refname == "fire_soft":
            np.save(OUT / "polymer_fine_domain_pred_fast.npy", tf["pred"].astype(np.uint8))
    out["polymer/fine"] = res
    a = res["vs_fire_soft"]["fimi_fast"]
    print(f"[polymer] fine: fast vs FIRE-soft Dice {a['dice']:.2f} {np.round(a['ci']['dice'], 2)}; "
          f"Otsu SE {res['vs_fire_soft']['otsu_se_dark']['dice']:.2f}", flush=True)
    # ---- broad field: the raised region (AFM two-level surface); no tuning (fixed 0.5 um smoothing, Otsu)
    st = load_stack("polymer", "broad")
    px = st.px
    raised = np.nan_to_num(st.maps["ref_raised"]) > 0
    E = ndi.binary_erosion(st.cover["afm"], iterations=int(round(0.5 / px))) & st.cover["bsd"]
    block = int(round(M.BLOCK_UM / px))
    resb = {"n_px": int(E.sum()), "eval_area_um2": float(E.sum() * px ** 2), "raised_fraction": float(raised[E].mean()),
            "reference": "AFM raised region: two-class height mixture, largest component (afm.md 6.3)"}
    for ch in ("bsd_contrast", "se"):
        a = st.maps[ch]
        v = np.isfinite(a)
        y = M.smooth_nan(a, v, 0.5 / px)
        dark = v & (y <= M.otsu(y[v]))
        resb[f"otsu_smoothed_{ch}_dark"] = M.binary_scores(dark, raised, E, block_px=block)
        resb[f"otsu_raw_{ch}_dark"] = M.binary_scores(v & (a <= M.otsu(a[v])), raised, E, block_px=block)
    # FIRE: does stiffness see the same region? (it should not, if the region is the same material)
    k = st.maps["fire_logk"]
    vk = np.isfinite(k)
    ks = M.smooth_nan(k, vk, 0.5 / px)
    resb["fire_stiffness_otsu_soft_vs_raised"] = M.binary_scores(vk & (ks <= M.otsu(ks[vk])), raised, E & vk, block_px=block)
    resb["log10_stiffness_raised_minus_outside"] = float(np.nanmedian(k[E & raised]) - np.nanmedian(k[E & ~raised]))
    resb["stiffness_ratio_raised_over_outside"] = float(10 ** resb["log10_stiffness_raised_minus_outside"])
    out["polymer/broad"] = resb
    print(f"[polymer] broad raised region: BSD-sum dark Dice {resb['otsu_smoothed_bsd_contrast_dark']['dice']:.2f}", flush=True)
    return out


# ============================================================================ Part 2: EDS classification

def _point_spectrum_zn_fraction():
    """Zn K intensity fraction of the brass point spectrum, with the K-window model of the map."""
    from fimi import eds
    from fimi.io import load_sample, SAMPLE_DIRS
    s = load_sample("brass")
    cube, energy, ext = s.eds_cube()
    eds.calibrate_brass(cube, energy)                     # registers the measured K-beta / K-alpha ratios
    d = SAMPLE_DIRS["brass"] / "EDS"
    spec = np.load(d / "eds_point_spectrum_counts.npy").astype(float).ravel()
    meta = json.loads((d / "eds_point_spectrum_counts.json").read_text())
    sm = meta["static_metadata"]
    e = sm["offset"] + np.arange(spec.size) * sm["eVperBin"]
    wm = eds.WindowModel([("Cu_K", eds.LINES["Cu_K_meas"]), ("Zn_K", eds.LINES["Zn_K_meas"])], eds.BRASS_K_WINDOW, 2,
                         (eds.EDGE_K["Cu"], eds.EDGE_K["Zn"]))
    fr, cal = eds.fit_window(spec, e, wm, eds.Calibration(), free=("offset", "gain", "noise"))
    cu, scu = fr.amp("Cu_K")
    zn, szn = fr.amp("Zn_K")
    f = zn / (cu + zn)
    sf = math.hypot(szn * cu, scu * zn) / (cu + zn) ** 2
    live = float(np.ravel(meta["per_spectrum_metadata"]["liveTime"])[0])
    real = float(np.ravel(meta["per_spectrum_metadata"]["realTime"])[0])
    return {"zn_k_fraction": float(f), "sigma": float(sf), "cu_k_counts": float(cu), "zn_k_counts": float(zn),
            "chi2_red": float(fr.chi2_red), "total_counts": float(spec.sum()), "live_s": live, "real_s": real,
            "position_um": [sm["scanXstart"], sm["scanYstart"]], "scan_um": [sm["scanW"], sm["scanH"]],
            "calibration": {"offset_eV": float(cal.offset), "gain": float(cal.gain)}, "eds_extent": [float(x) for x in ext]}


def run_eds():
    from fimi import eds
    from fimi.registration import load_transforms
    out = {}
    # ---------------- brass, per pixel
    cl = eds.classify("brass")
    lab, prob = cl.labels, cl.prob
    zn, zs = cl.maps["zn_fraction"], cl.maps["zn_fraction_sigma"]
    ev = cl.evidence
    pmax = prob.max(0)
    blocks = M.block_ids(lab.shape, 10)
    rng = np.random.default_rng(0)

    def boot_mean(mask):
        ub = np.unique(blocks[mask])
        vals = []
        for _ in range(1000):
            pick = rng.choice(ub, ub.size)
            num = den = 0.0
            for b in pick:
                m = mask & (blocks == b)
                num += zn[m].sum(); den += m.sum()
            vals.append(num / den)
        return M._percentile_ci(vals)
    conf = pmax > 0.95
    br = {"n_px": int(lab.size), "legend": cl.legend,
          "class_counts": {cl.legend[k]: int((lab == k).sum()) for k in range(3)},
          "share_p_gt_0.95": float(conf.mean()), "share_p_gt_0.99": float((pmax > 0.99).mean()),
          "ambiguous_p_le_0.95": int((~conf).sum()),
          "mixture_means_zn_k_fraction": ev["phase_means_ZnK_fraction"], "mixture_intrinsic_sd": ev["phase_intrinsic_sd"],
          "mixture_weights": ev["phase_weights"], "median_pixel_sigma": ev["median_pixel_sigma"],
          "class_mean_zn_k_fraction": {}, "zn_wt_pct_standardless_central_low_high": {
              "alpha": [100 * x for x in ev["zn_wt_frac_alpha"]], "beta": [100 * x for x in ev["zn_wt_frac_beta"]]}}
    for k, n in ((0, "alpha"), (1, "beta")):
        m = (lab == k) & conf
        br["class_mean_zn_k_fraction"][n] = {"mean": float(zn[m].mean()), "ci95_block_bootstrap": boot_mean(m),
                                              "sd_between_pixels": float(zn[m].std()), "n_px": int(m.sum())}
    # expected misclassification from the fitted mixture and each pixel's own sigma (analytic, no simulation)
    from scipy.stats import norm
    mu, sd, w = np.array(ev["phase_means_ZnK_fraction"]), np.array(ev["phase_intrinsic_sd"]), np.array(ev["phase_weights"])
    post = np.stack([prob[0], prob[1]]) / np.maximum(prob[0] + prob[1], 1e-9)
    br["expected_misclassification_from_posteriors"] = float(np.mean(1 - post.max(0)[lab < 2]))
    s_med = float(np.median(zs))
    thr = np.linspace(0.2, 0.5, 3001)
    pa = w[0] * norm.pdf(thr, mu[0], math.hypot(sd[0], s_med)); pb = w[1] * norm.pdf(thr, mu[1], math.hypot(sd[1], s_med))
    t = thr[np.argmin(np.abs(pa - pb) + 1e3 * ((thr < mu[0]) | (thr > mu[1])))]
    br["decision_threshold_zn_k_fraction"] = float(t)
    br["expected_misclassification_at_median_sigma"] = float(w[0] * norm.sf(t, mu[0], math.hypot(sd[0], s_med)) +
                                                           w[1] * norm.cdf(t, mu[1], math.hypot(sd[1], s_med)))
    br["separation_in_pixel_sigma"] = float((mu[1] - mu[0]) / s_med)
    # ---------------- brass, point spectrum vs spectrum image
    try:
        pt = _point_spectrum_zn_fraction()
        H, W = lab.shape
        x0, x1, y0, y1 = pt["eds_extent"]
        from fimi.registration import affine_for, apply_affine, invert_affine
        from fimi.io import load_sample
        ed = load_sample("brass")["main/eds_Cu"]
        A_eds, fr_eds = affine_for("brass", "main/eds_Cu", load_transforms())    # EDS nominal -> SE frame (um)
        px_c = pt["position_um"][0] + pt["scan_um"][0] / 2
        py_c = pt["position_um"][1] + pt["scan_um"][1] / 2
        ex, ey = apply_affine(invert_affine(A_eds), px_c, py_c)

        def cell(x, y):
            c, r = ed.world_to_pixel(x, y)
            return float(r), float(c)
        # the point spectrum was saved in the SE experiment (Hackathon 5.0); the map in another (6.0)
        places = {"measured_eds_to_se_transform": (float(ex), float(ey)), "nominal_coordinates_unchanged": (px_c, py_c)}
        pt["eds_registration_sigma_um"] = fr_eds.get("pixelwise_error_budget_um")
        rr_b, cc_b = np.nonzero(lab == 1)
        cmp_ = {}
        for name, (x, y) in places.items():
            r, c = cell(x, y)
            ri, ci = int(round(r)), int(round(c))
            if 1 <= ri < H - 1 and 1 <= ci < W - 1:
                sl = (slice(ri - 1, ri + 2), slice(ci - 1, ci + 2))
                wgt = 1 / zs[sl] ** 2
                m3 = float((zn[sl] * wgt).sum() / wgt.sum()); s3 = float(1 / math.sqrt(wgt.sum()))
                cmp_[name] = {"row_col": [r, c], "map_3x3_zn_k_fraction": m3, "sigma": s3,
                              "map_pixel": float(zn[ri, ci]), "map_pixel_sigma": float(zs[ri, ci]),
                              "map_class_3x3": [cl.legend[int(v)].split(" ")[0] for v in lab[sl].ravel()],
                              "nearest_beta_pixel_um": float(np.hypot(rr_b - r, cc_b - c).min() * abs(ed.pixel_size[0])),
                              "difference_point_minus_map": pt["zn_k_fraction"] - m3,
                              "z": (pt["zn_k_fraction"] - m3) / math.hypot(pt["sigma"], s3)}
            else:
                cmp_[name] = {"row_col": [r, c], "note": "outside the map or on its edge"}
        pt["against_map"] = cmp_
        pt["z_vs_alpha_mean"] = (pt["zn_k_fraction"] - mu[0]) / math.hypot(pt["sigma"], sd[0])
        pt["z_vs_beta_mean"] = (pt["zn_k_fraction"] - mu[1]) / math.hypot(pt["sigma"], sd[1])
        pt["class_call"] = "alpha" if pt["zn_k_fraction"] < t else "beta"
        k_c = eds.brass_sensitivity()[0]
        pt["zn_wt_pct_standardless"] = float(100 * eds.zn_mass_fraction(pt["zn_k_fraction"], k_c))
        br["point_spectrum"] = pt
    except Exception as e:                                       # pragma: no cover
        br["point_spectrum"] = {"error": repr(e)}
    # ---------------- per feature (all four fields), full pipeline and shipping configuration
    feat = {}
    fast_bsd = {"bsd_sum", "bsd_height"}
    for s, f in FIELDS:
        df, _ = F.load_features(s, f)
        tags = [set(str(t).split(",")) for t in df["detected_tags"]]
        no_bsd = np.array([bool(t - fast_bsd) for t in tags])       # found by at least one non-BSD channel
        cov = df["in_eds"].to_numpy(bool) if "in_eds" in df else np.zeros(len(df), bool)
        resv = df["resolvable_eds"].to_numpy(bool)
        has = df["eds_class"].notna().to_numpy() if "eds_class" in df else np.zeros(len(df), bool)
        p = df["eds_prob"].to_numpy(float) if "eds_prob" in df else np.full(len(df), np.nan)
        called = has & resv & (p >= 0.8)
        d = {"n_features": len(df), "eds_covers": int(cov.sum()), "eds_resolves": int(resv.sum()),
             "classified_resolvable_and_p_ge_0.8": int(called.sum()),
             "unclassified": int(len(df) - called.sum()),
             "unclassified_why": {"no_eds_on_feature": int((~cov).sum()),
                                  "covered_but_below_eds_resolution": int((cov & ~resv).sum()),
                                  "resolved_but_mixed_p_lt_0.8": int((cov & resv & ~(p >= 0.8)).sum())},
             "class_calls": df.loc[called, "eds_class"].value_counts().to_dict(),
             "class_calls_by_kind": {k: v["eds_class"].value_counts().to_dict() for k, v in df.loc[called].groupby("kind")},
             "eds_class_p_quartiles_called": [float(x) for x in np.quantile(p[called], [0.25, 0.5, 0.75])] if called.any() else None,
             "needed_width_um_median": float(np.nanmedian(df["res_needed_eds_um"])) if "res_needed_eds_um" in df else None,
             "smallest_classified_minor_axis_um": float(df.loc[called, "minor_axis_um"].min()) if called.any() else None}
        # shipping configuration: SE + EDS + AFM topography. No BSD detections, no BSD evidence, no FIRE.
        ship_rows = np.array([bool(t & {"se", "se15", "afm"} or any(x.startswith("eds") for x in t)) for t in tags])
        inf = F.infer(df, drop=("bsd_slope",))
        d["shipping_se_eds_afm"] = {
            "features_detectable_without_bsd_or_fire": int(ship_rows.sum()),
            "features_lost_bsd_or_fire_only": int((~ship_rows).sum()),
            "classified_resolvable_and_p_ge_0.8": int((called & ship_rows).sum()),
            "class_calls": df.loc[called & ship_rows, "eds_class"].value_counts().to_dict(),
            "verdicts_all_evidence": df.loc[ship_rows, "contrast_cause"].value_counts().to_dict(),
            "verdicts_without_bsd_evidence": inf.loc[ship_rows, "contrast_cause"].value_counts().to_dict(),
            "verdicts_changed_by_dropping_bsd": int((inf.loc[ship_rows, "contrast_cause"] != df.loc[ship_rows, "contrast_cause"]).sum()),
            "note": "EDS class calls do not use BSD, so they are unchanged; what changes is which features exist "
                    "(rows found only by BSD or FIRE are lost) and the relief evidence outside the AFM"}
        d["found_by_non_bsd_channel"] = int(no_bsd.sum())
        feat[f"{s}/{f}"] = d
    out["brass_per_pixel"] = br
    out["per_feature"] = feat
    # ---------------- brass inclusions / particles (minor-element hot spots)
    dfb, _ = F.load_features("brass", "main")
    ne = dfb["eds_new_element"].dropna()
    out["brass_inclusions"] = {"features_with_new_element": ne.value_counts().to_dict(),
                               "hotspot_rows": int(dfb["detected_tags"].astype(str).str.contains("eds_").sum()),
                               "kinds": dfb.loc[ne.index, "kind"].value_counts().to_dict(),
                               "note": "particle identities (Pb, Mn-P(-S), Fe-Mn) are ROI-spectrum calls in docs/findings/eds.md"}
    # ---------------- wire, per pixel
    clw = eds.classify("wire", "60um")
    pw = clw.prob.max(0)
    out["wire_per_pixel"] = {"legend": clw.legend, "class_share": {clw.legend[k]: float((clw.labels == k).mean()) for k in range(len(clw.legend))},
                             "share_p_ge_0.9": float((pw >= 0.9).mean()), "median_max_posterior": float(np.median(pw)),
                             "ta_share_gt_0.3": float((np.asarray(clw.maps["Ta"]) > 0.3).mean()) if "Ta" in clw.maps else None,
                             "note": "vendor-normalized maps: no counts, no stoichiometry; posteriors are model-based"}
    # ---------------- polymer
    clp = eds.classify("polymer")
    out["polymer_per_pixel"] = {"legend": clp.legend, "class_counts": {clp.legend[k]: int((clp.labels == k).sum()) for k in range(len(clp.legend))},
                                "note": "thickness-anomaly classes, not polymer phases"}
    # ---------------- smallest classifiable feature
    def anderson_hasler(rho, e0, ec):
        return 0.064 / rho * (e0 ** 1.68 - ec ** 1.68)
    tr = load_transforms()
    out["smallest_classifiable"] = {
        "xray_range_um_anderson_hasler": {"Cu K in brass (rho 8.4, 15 kV)": anderson_hasler(8.4, 15, 8.979),
                                           "Zn K in brass": anderson_hasler(8.4, 15, 9.659),
                                           "Nb L in Nb3Sn (rho 8.9, 15 kV)": anderson_hasler(8.9, 15, 2.371),
                                           "Cu K in Cu (rho 8.96)": anderson_hasler(8.96, 15, 8.979),
                                           "Si K in Si (rho 2.33)": anderson_hasler(2.33, 15, 1.839)},
        "brass": {"map_px_um": 0.449, "px_for_2sigma_call": [1.41, 1.25], "statistical_limit_um": 0.9,
                  "registration_sigma_um": 0.58, "needed_width_with_registration_um": math.hypot(0.9, 2 * 0.58)},
        "wire": {"map_px_um": 0.06, "resolution_um": 0.5, "registration_sigma_um": 0.059,
                 "needed_width_with_registration_um": math.hypot(0.5, 2 * 0.059)},
        "polymer": "no class can be assigned: C K is 1.1 counts per pixel and the map has no transform to the SEM"}
    b = br["class_mean_zn_k_fraction"]
    print(f"[eds] brass Zn K fraction alpha {b['alpha']['mean']:.4f} beta {b['beta']['mean']:.4f}; point spectrum "
          f"{br['point_spectrum'].get('zn_k_fraction')}", flush=True)
    return out


# ============================================================================ 3a: the polymer thickness gauge

def _slope(x, y, m, shape, block_px, n_boot=1000, seed=0):
    """OLS slope of y on x over mask m with a block-bootstrap interval; also the reverse-regression
    slope (1 / slope of x on y) and r."""
    xx, yy = x[m], y[m]
    b = M.block_ids(shape, block_px)[m]
    ub, inv = np.unique(b, return_inverse=True)
    S = np.zeros((ub.size, 6))
    for k, v in enumerate((np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy)):
        S[:, k] = np.bincount(inv, v, ub.size)

    def stats(s):
        n, sx, sy, sxx, sxy, syy = (s[..., i] for i in range(6))
        cxx, cxy, cyy = sxx - sx * sx / n, sxy - sx * sy / n, syy - sy * sy / n
        return cxy / cxx, cyy / cxy, cxy / np.sqrt(cxx * cyy)
    f, r_, r = stats(S.sum(0))
    rng = np.random.default_rng(seed)
    bs = stats(S[rng.integers(0, ub.size, size=(n_boot, ub.size))].sum(1))
    return {"slope": float(f), "ci": M._percentile_ci(bs[0]), "reverse": float(r_), "r": float(r), "n_px": int(m.sum()),
            "n_blocks": int(ub.size)}


def run_gauge():
    out = {"contrast_definition": "c = mean over the four quadrants of (S_i - 0.048) / (median(S_i) - 0.048) - 1 "
                                  "(fimi.bsd.quadrant_model); '1 %' is c = 0.01",
           "band": "0.5-8 um (difference of normalized Gaussian low-passes, half power at the band edges)"}
    import pandas as pd
    for fld in ("fine", "broad"):
        st = load_stack("polymer", fld)
        px = st.px
        h = st.maps["afm_height"] * NM                           # nm
        c = st.maps["bsd_contrast"] * 100.0                      # percent
        k = st.maps["fire_logk"]
        trusted = (np.nan_to_num(st.maps["afm_valid"]) > 0.5) & np.isfinite(h) & np.isfinite(c) & np.isfinite(k)
        cover = ndi.binary_erosion(st.cover["afm"], iterations=int(round(1.0 / px)))
        trusted &= cover
        block = int(round(M.BLOCK_UM / px))
        res = {"n_trusted_px": int(trusted.sum())}
        # (A) every trusted pixel
        hb, cb = M.bandpass(h, trusted, px), M.bandpass(c, trusted, px)
        mA = trusted & np.isfinite(hb) & np.isfinite(cb)
        res["all_trusted_pixels"] = _slope(cb, hb, mA, st.shape, block)
        # (B) one phase only: mechanically matrix-like pixels, away from soft and tall objects
        thr = M.otsu(k[trusted])
        soft = trusted & (k < thr)
        bg = M.smooth_nan(h, trusted, 3.0 / px)
        tall = trusted & (np.abs(h - bg) > 60.0)
        near = ndi.distance_transform_edt(~(soft | tall)) * px
        sd_m = M.robust_sd(k[trusted & (k >= thr)])
        med_m = float(np.median(k[trusted & (k >= thr)]))
        matrix = trusted & (near >= 0.4) & (np.abs(k - med_m) < 2.5 * sd_m)
        hbm, cbm = M.bandpass(h, matrix, px), M.bandpass(c, matrix, px)
        mB = matrix & np.isfinite(hbm) & np.isfinite(cbm)
        res["matrix_only_fire_selected"] = {**_slope(cbm, hbm, mB, st.shape, block),
                                            "share_of_trusted": float(matrix.sum() / trusted.sum()),
                                            "log10_k_threshold": float(thr), "matrix_log10_k_median": med_m,
                                            "height_sd_nm_in_band": float(np.std(hbm[mB])),
                                            "contrast_sd_pct_in_band": float(np.std(cbm[mB]))}
        res["soft_fraction_of_trusted"] = float(soft.sum() / trusted.sum())
        # (C) phase offset at equal height: c = a + b h + d [soft], both maps high-passed at 8 um; flat
        #     pixels only (|h| < 60 nm above background, AFM slope < 10 deg) so that neither tall particles
        #     nor domain walls enter
        hh = h - M.smooth_nan(h, trusted, 0.1874 * 8.0 / px)
        ch = c - M.smooth_nan(c, trusted, 0.1874 * 8.0 / px)
        core_soft = ndi.binary_erosion(soft, iterations=max(1, int(round(0.1 / px))))
        flat = trusted & ~tall & (np.nan_to_num(st.maps["afm_slope_deg"], nan=90.0) < 10.0)
        sel = flat & (core_soft | matrix)
        if core_soft.sum() > 200:
            b = M.block_ids(st.shape, block)[sel]
            ub, inv = np.unique(b, return_inverse=True)
            X = np.stack([np.ones(sel.sum()), hh[sel], core_soft[sel].astype(float)], 1)
            y = ch[sel]
            XtX = np.zeros((ub.size, 3, 3)); Xty = np.zeros((ub.size, 3))
            for i in range(3):
                Xty[:, i] = np.bincount(inv, X[:, i] * y, ub.size)
                for j in range(3):
                    XtX[:, i, j] = np.bincount(inv, X[:, i] * X[:, j], ub.size)
            beta = np.linalg.solve(XtX.sum(0), Xty.sum(0))
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(1000):
                pk = rng.integers(0, ub.size, ub.size)
                try:
                    bs.append(np.linalg.solve(XtX[pk].sum(0), Xty[pk].sum(0)))
                except np.linalg.LinAlgError:
                    continue
            bs = np.array(bs)
            dh = float(np.median(hh[sel & core_soft]) - np.median(hh[sel & matrix]))
            dc = float(np.median(ch[sel & core_soft]) - np.median(ch[sel & matrix]))
            res["phase_offset_at_equal_height"] = {
                "model": "contrast_% = a + b x height_nm + d x [soft phase], flat pixels, 8 um high-pass",
                "b_pct_per_nm": float(beta[1]), "b_ci": M._percentile_ci(bs[:, 1]),
                "nm_per_pct_from_b": float(1 / beta[1]),
                "d_soft_pct": float(beta[2]), "d_ci": M._percentile_ci(bs[:, 2]),
                "soft_minus_matrix_height_nm": dh, "soft_minus_matrix_contrast_pct": dc,
                "share_of_soft_contrast_not_explained_by_height": float(beta[2] / dc) if dc else None,
                "n_soft_px": int((sel & core_soft).sum()), "n_matrix_px": int((sel & matrix).sum()), "n_blocks": int(ub.size)}
            # slope within each phase separately (unfiltered apart from the 8 um high-pass)
            res["within_matrix_highpass"] = _slope(ch, hh, sel & matrix, st.shape, block)
            res["within_soft_highpass"] = _slope(ch, hh, sel & core_soft, st.shape, block)
        # (B2) broad field: the two levels of the film separately (the FIRE split is not a phase split there)
        if "ref_raised" in st.maps:
            raised = np.nan_to_num(st.maps["ref_raised"]) > 0
            # distance to the region boundary, from either side
            edge = np.where(raised, ndi.distance_transform_edt(raised), ndi.distance_transform_edt(~raised)) * px
            for name, m in (("outside_raised_region", trusted & ~raised & (edge >= 1.0)),
                            ("inside_raised_region", trusted & raised & (edge >= 1.0))):
                if m.sum() < 2000:
                    continue
                hbr, cbr = M.bandpass(h, m, px), M.bandpass(c, m, px)
                mm = m & np.isfinite(hbr) & np.isfinite(cbr)
                res[name] = {**_slope(cbr, hbr, mm, st.shape, block), "share_of_trusted": float(m.sum() / trusted.sum()),
                             "height_sd_nm_in_band": float(np.std(hbr[mm])), "contrast_sd_pct_in_band": float(np.std(cbr[mm]))}
            a_, b_ = trusted & raised & (edge >= 1.0), trusted & ~raised & (edge >= 1.0)
            if a_.sum() > 500 and b_.sum() > 500:
                dh_ = float(np.median(h[a_]) - np.median(h[b_]))
                dc_ = float(np.median(c[a_]) - np.median(c[b_]))
                res["raised_region_step"] = {"height_nm": dh_, "contrast_pct": dc_, "nm_per_pct": dh_ / dc_ if dc_ else None,
                                             "note": "medians, pixels at least 1 um from the region boundary; the height "
                                                     "step depends on the leveling of a two-level surface"}
        # (D) per feature, mechanically matrix-like features (the saved feature table)
        df, _ = F.load_features("polymer", fld)
        g = df[(df["stiffness_ratio"].between(0.8, 1.25)) & df["afm_relief_mean_nm"].notna() & df["bsd_sum_contrast"].notna()
               & (df["tier"] != "region")]
        if len(g) >= 5:
            x, y = 100 * g["bsd_sum_contrast"].to_numpy(float), g["afm_relief_mean_nm"].to_numpy(float)
            sl = np.polyfit(x, y, 1)[0]
            rng = np.random.default_rng(0)
            bs = [np.polyfit(x[i], y[i], 1)[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
            res["per_feature_matrix_like"] = {"n": int(len(g)), "slope_nm_per_pct": float(sl), "ci": M._percentile_ci(bs),
                                              "r": float(np.corrcoef(x, y)[0, 1]),
                                              "reverse_nm_per_pct": float(1 / np.polyfit(y, x, 1)[0])}
        out[f"polymer/{fld}"] = res
        a, bm = res["all_trusted_pixels"], res["matrix_only_fire_selected"]
        print(f"[gauge] {fld}: all {a['slope']:.2f} nm/% {np.round(a['ci'], 2)} r {a['r']:.2f}; matrix-only "
              f"{bm['slope']:.2f} {np.round(bm['ci'], 2)} r {bm['r']:.2f}", flush=True)
    # offset factor: without the 0.048 dark offset the contrast is smaller by (median - 0.048) / median
    try:
        from fimi.io import load_sample
        s = load_sample("polymer")
        fac = {}
        for fld, suff in (("fine", ""), ("broad", "")):
            med = [float(np.nanmedian(s[f"{fld}/bsd_{q}"].data)) for q in ("nw", "ne", "sw", "se")]
            fac[fld] = {"quadrant_medians": med, "nm_per_pct_multiplier_without_offset": float(np.mean([m / (m - 0.048) for m in med]))}
        out["offset_factor"] = fac
    except Exception as e:                                       # pragma: no cover
        out["offset_factor"] = {"error": repr(e)}
    out["backscatter_model"] = {n: M.film_on_si_slope(n, 7.5) for n in ("PS", "LDPE")}
    ps, pe = out["backscatter_model"]["PS"], out["backscatter_model"]["LDPE"]
    out["backscatter_model"]["ldpe_over_ps_slope_per_nm"] = pe["rel_slope_per_nm_linear"] / ps["rel_slope_per_nm_linear"]
    em = M.ETA_MEASURED_7P5_KEV
    out["backscatter_model"]["with_measured_eta_7keV"] = {
        n: M.film_on_si_slope(n, 7.5, eta_si=em["Si"], eta_film=em["PMMA"]) for n in ("PS", "LDPE")}
    out["backscatter_model"]["measured_eta"] = em
    out["backscatter_model"]["note"] = ("slope sign: negative (thicker film, darker). The two shapes bracket the initial "
                                        "slope; neither is a fit.")
    return out


# ============================================================================ 3b: the brass pit depth

def run_pit():
    from fimi import afm
    gt = afm.ground_truth("brass", "main")
    pit = np.load(ROOT / "outputs" / "afm" / "seg_brass_labels.npy")[0] > 0
    S = json.loads((ROOT / "outputs" / "afm" / "summary.json").read_text())
    n_tr = int(S["tip"]["brass_pit"]["start_transient_rows"])
    px = float(abs(gt.pixel_um[0]))
    ch = {}
    for name in ("topography", "z position"):
        for d in ("trace", "retrace"):
            a, _ = afm.native_channel("brass", "main", name, d)
            ch[(name, d)] = np.asarray(a, float)
    topo_mean_raw = 0.5 * (ch[("topography", "trace")] + ch[("topography", "retrace")])
    bg = afm.robust_background_mask(topo_mean_raw, order=2) & ~ndi.binary_dilation(pit, iterations=10)

    def lev(z):
        z = z * NM if np.nanmax(np.abs(z)) < 50 else z                     # um -> nm
        return afm.level_with_mask(z, "lines_median_diff_masked", bg)
    L = {k: lev(v) for k, v in ch.items()}
    sign = {n: float(np.sign(np.corrcoef(L[(n, "trace")][pit], L[("topography", "trace")][pit])[0, 1])) for n in ("topography", "z position")}
    rows = np.arange(pit.shape[0])[:, None] >= n_tr
    floor_n = int(round(0.5 / px ** 2))

    def depths(z, m):
        v = np.sort(z[m])
        return {"deepest_pixel_nm": float(-v[0]), "p1_nm": float(-np.percentile(v, 1)), "p2_nm": float(-np.percentile(v, 2)),
                "median_deepest_0.5um2_nm": float(-np.median(v[:floor_n])), "median_nm": float(-np.median(v))}
    out = {"pixel_um": px, "pit_px": int(pit.sum()), "start_transient_rows": n_tr,
           "leveling": "masked plane, then masked median-of-differences line offsets (the afm.md default); background "
                        "mask from the two-pass mean, pit dilated by 0.5 um excluded; reference level = background median = 0"}
    for n in ("topography", "z position"):
        t, r = sign[n] * L[(n, "trace")], sign[n] * L[(n, "retrace")]
        mean = 0.5 * (t + r)
        d = {"trace": depths(t, pit), "retrace": depths(r, pit), "two_pass_mean": depths(mean, pit),
             "two_pass_mean_rows_after_transient": depths(mean, pit & rows)}
        i = np.argmin(np.where(pit, mean, np.inf))
        d["trace_minus_retrace_at_deepest_pixel_nm"] = float(t.ravel()[i] - r.ravel()[i])
        d["rms_trace_minus_retrace_on_floor_nm"] = float(np.sqrt(np.mean((t - r)[pit & (mean < 0.9 * mean[pit].min())] ** 2)))
        out[n] = d
    zt, tt = sign["z position"] * 0.5 * (L[("z position", "trace")] + L[("z position", "retrace")]), 0.5 * (L[("topography", "trace")] + L[("topography", "retrace")])
    m = np.isfinite(zt) & np.isfinite(tt) & rows
    out["topography_per_z_sensor"] = {"forward": float(np.polyfit(zt[m], tt[m], 1)[0]), "reverse": float(1 / np.polyfit(tt[m], zt[m], 1)[0]),
                                      "r": float(np.corrcoef(zt[m], tt[m])[0, 1]),
                                      "in_pit_only_forward": float(np.polyfit(zt[pit & rows], tt[pit & rows], 1)[0])}
    out["canonical_from_gt"] = {"deepest_nm": float(-np.nanmin(gt.height[pit]) * NM),
                                "sigma_at_deepest_nm": float(gt.uncertainty.ravel()[np.nanargmin(np.where(pit, gt.height, np.inf))] * NM)}
    df, _ = F.load_features("brass", "main")
    row = df[df["feature_id"] == "brass_main_0057"].iloc[0]
    out["feature_table_row"] = {"afm_height_nm": float(row["afm_height_nm"]), "afm_height_sigma_nm": float(row["afm_height_sigma_nm"]),
                                "afm_relief_mean_nm": float(row["afm_relief_mean_nm"]),
                                "definition": "2nd percentile of the relief against a plane fitted to a ring around the feature mask"}
    from fimi.calibrate import afm_z_scale_bracket
    out["z_scale_bracket_k"] = list(map(float, afm_z_scale_bracket("brass", "main")))
    t = out["topography"]["two_pass_mean_rows_after_transient"]["deepest_pixel_nm"]
    z = out["z position"]["two_pass_mean_rows_after_transient"]["deepest_pixel_nm"]
    print(f"[pit] topography {t:.0f} nm, z-sensor {z:.0f} nm (rows after the transient, two-pass mean, deepest pixel)", flush=True)
    return out


# ============================================================================ 3c: BSD height vs AFM, ours and vendor

def run_geometry():
    from fimi import calibrate as C
    out = {"protocol": "fimi.calibrate.score_heights: gain + offset + two tilts fitted on one half of the AFM overlap, "
                       "scored on the other; four folds, fold means; band 0.5-8 um; no registration draws",
           "band_um": [0.5, 8.0]}
    for s, f in (("brass", "main"), ("polymer", "fine"), ("polymer", "broad")):
        r0 = C._reconstruct(s, f, False)
        P = {"ours": r0.height_ls, "vendor": r0.vendor_height, "flat": np.zeros_like(r0.height_ls)}
        res = C.score_heights(P, s, f, which="afm", bands=(0.5, 8.0), n_registration_draws=0, seed=1)
        d = {"beam_kV": F.BEAM_KV[(s, f)], "n_px": res.get("n_pixels")}
        for name in P:
            mth = res["methods"][name]
            ho = mth.get("holdout", mth)
            band = ho["band"]["0.5-8"] if "band" in ho else None
            d[name] = {"band_0.5_8": band, "plane_free": {"r": ho.get("r_datum_free"), "rmse_nm": ho.get("rmse_nm_datum_free")},
                       "strict": {"r": ho.get("r"), "rmse_nm": ho.get("rmse_nm")}}
            if "folds" in mth:
                fb = [fo["band"]["0.5-8"] for fo in mth["folds"] if "band" in fo]
                if fb:
                    d[name]["band_0.5_8_fold_range"] = {"rmse_nm": [min(x["rmse_nm"] for x in fb), max(x["rmse_nm"] for x in fb)],
                                                        "r": [min((x.get("r") or 0) for x in fb), max((x.get("r") or 0) for x in fb)]}
        c = res.get("afm_ceiling") or {}
        d["afm_ceiling_band_0.5_8"] = (c.get("band") or {}).get("0.5-8")
        d["afm_relief_rms_nm_band_0.5_8"] = d["flat"]["band_0.5_8"]["rmse_nm"]
        d["holdout_gain_ours"] = res["methods"]["ours"]["holdout"].get("gain")
        d["holdout_gain_vendor"] = res["methods"]["vendor"]["holdout"].get("gain")
        out[f"{s}/{f}"] = d
        print(f"[geometry] {s}/{f}: ours {d['ours']['band_0.5_8']}, vendor {d['vendor']['band_0.5_8']}", flush=True)
    return out


# ============================================================================ acquisition times

def run_times():
    """Acquisition time of every exported channel, from the JSON sidecars and the native containers.
    AFM frame time = lines / line frequency. EDS map time = the recorded real time. SE and BSD frames
    carry no dwell or frame time: only pixelAverages and an end-of-frame timestamp are recorded."""
    import h5py
    from fimi.io import SAMPLE_DIRS
    out = {"frames": {}}
    for sample, rels in (("brass", ["native_experiment/Hackathon 5.0.fsexp", "native_experiment/Hackathon 6.0.fsexp"]),
                         ("polymer", ["native_experiment/Hackathon 7.0.fsexp"]),
                         ("wire", ["native_experiment/SuperConductingWire10.fsexp", "native_experiment/SuperconductingWire11.fsexp"])):
        for rel in rels:
            p = SAMPLE_DIRS[sample] / rel
            rows = []
            with h5py.File(p, "r") as h:
                for reg in h["PipelineData"]:
                    g = h["PipelineData"][reg]
                    rinfo = {}
                    for k in g.attrs:
                        if "REGION" in k.upper():
                            try:
                                rinfo = json.loads(g.attrs[k])
                            except Exception:
                                pass
                    fr = g.get("SourceFrames")
                    if fr is None:
                        continue
                    seen = set()
                    for name in fr:
                        a = fr[name].attrs
                        if "FRAME_INFO" not in a:
                            continue
                        fi = json.loads(a["FRAME_INFO"])
                        raw = fi.get("meta_data_raw_0", {}) or {}
                        lay = json.loads(a["IMAGE_LAYERS_JSON_0"]).get("name") if "IMAGE_LAYERS_JSON_0" in a else None
                        stamps = sorted({v["timeStamp"] for v in fi.values() if isinstance(v, dict) and v.get("timeStamp")})
                        if stamps and not raw.get("timeStamp"):
                            raw = {**raw, "timeStamp": stamps[0]}
                        key = (fi.get("num_lines"), fi.get("samplesPerLine"), raw.get("timeStamp"))
                        if key in seen:
                            continue
                        seen.add(key)
                        d = {"region": reg, "region_name": rinfo.get("regionName"), "correlated": rinfo.get("regionIsCorrelated"),
                             "first_layer": lay, "lines": fi.get("num_lines"), "samples": fi.get("samplesPerLine"),
                             "timestamp": int(raw["timeStamp"]) if raw.get("timeStamp") else None}
                        for k in ("afm_lineFrequency", "beamVoltage", "pixelAverages", "frameAverages", "dwell_time"):
                            if k in raw:
                                d[k] = raw[k]
                        if "afm_lineFrequency" in raw and raw["afm_lineFrequency"]:
                            d["frame_s"] = fi["num_lines"] / float(raw["afm_lineFrequency"])
                        if "dwell_time" in raw:
                            d["frame_s"] = fi["num_lines"] * fi["samplesPerLine"] * float(raw["dwell_time"]) * 1e-6
                        rows.append(d)
                eds = []
                for base in ("SupplementalPipelineData/EDS/SpectralData", "SpectralData/EDS"):
                    if base in h:
                        for sp in h[base]:
                            g = h[base][sp]
                            st_ = json.loads(g.attrs["EDS_SPECTRA_STATIC_METADATA"]) if "EDS_SPECTRA_STATIC_METADATA" in g.attrs else {}
                            e = {"group": f"{base}/{sp}", "x": st_.get("xCount"), "y": st_.get("yCount"), "dwell_us": st_.get("dwellTime"),
                                 "beam_V": st_.get("beamVoltage")}
                            for sub in g:
                                for k in g[sub].attrs:
                                    if "OVERVIEW" in k:
                                        try:
                                            o = json.loads(g[sub].attrs[k]); e["real_s"] = o.get("realTime"); e["live_s"] = o.get("liveTime")
                                        except Exception:
                                            pass
                            eds.append(e)
            rows.sort(key=lambda r: (r["timestamp"] or 0))
            # the only bound on frames with no recorded duration: time since the previous frame ended
            prev = None
            for r in rows:
                if r["timestamp"] and prev and "frame_s" not in r and r["timestamp"] - prev > 1:
                    r["upper_bound_s_since_previous_frame_end"] = r["timestamp"] - prev
                if r["timestamp"]:
                    prev = r["timestamp"]
            out["frames"][f"{sample}:{Path(rel).name}"] = {"frames": rows, "eds_spectra": eds}
    return out


RUNNERS = {"stacks": run_stacks, "detect": run_detect, "brass": run_brass, "wire": run_wire, "polymer": run_polymer,
           "eds": run_eds, "gauge": run_gauge, "pit": run_pit, "geometry": run_geometry, "times": run_times}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=SECTIONS)
    ap.add_argument("--use-cache", action="store_true", help="do not rebuild the co-registered stacks")
    a = ap.parse_args()
    todo = a.only or SECTIONS
    OUT.mkdir(parents=True, exist_ok=True)
    for sec in todo:
        if sec == "stacks" and a.use_cache and all((CACHE / f"stack_{s}_{f}.npz").exists() for s, f in FIELDS):
            continue
        t0 = time.time()
        res = RUNNERS[sec]()
        res["_seconds"] = time.time() - t0
        jdump(res, OUT / f"{sec}.json")
        print(f"== {sec}: {time.time() - t0:.0f} s", flush=True)
    merged = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if p.stem != "metrics"}
    jdump(merged, OUT / "metrics.json")


if __name__ == "__main__":
    main()
