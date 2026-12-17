"""Logic behind the demo server (scripts/demo/serve.py), kept free of HTTP so tests can call it.

Every number returned here comes from a live call into fimi (fimi.query.parse, fimi.planner.find /
recommend, fimi.features.load_features) or from a pipeline output file (outputs/features/,
outputs/planner/retrospective.json, outputs/task2/parts/q3.json via the pre-rendered gauge, and the
assets written by scripts/demo/build_assets.py). Nothing is typed in by hand.

Demo-only helpers that might belong in the package one day (they are here because src/fimi/ is
not edited for the demo):
  * resolve_demo_field: which field a request runs on when the request names no sample (the field on
    screen, if the request's material or kind allows that sample);
  * split_estimates: the BSD-only and AFM-only values of a quantity, side by side, using
    fimi.planner.QUANTITY_SOURCES (planner._best_estimate merges them into one best value).
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "outputs" / "demo"

FIELDS = OrderedDict([
    ("brass_main", ("brass", "main", "Brass")),
    ("polymer_fine", ("polymer", "fine", "Polymer, fine")),
    ("polymer_broad", ("polymer", "broad", "Polymer, broad")),
    ("wire_60um", ("wire", "60um", "Superconducting wire")),
])
KEY_OF = {(s, f): k for k, (s, f, _) in FIELDS.items()}
BSD_FIELDS = {"brass_main", "polymer_fine", "polymer_broad"}
N_MARKERS = 10

SPONSOR = "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"
# One-click examples, one per sample plus one the parser must refuse. The polymer and wire texts are the
# planner's demonstration requests (scripts/run_planner.py); "deepest pits" is from
# docs/findings/task3_planner.md; the EBSD refusal uses the unsupported-measurement rule of
# fimi.query. budget_min: what the demo's budget box is set to (None = as requested; the sponsor
# example uses the 20 min of README Quick start and docs/findings/task3_planner.md).
EXAMPLES = [
    {"id": "sponsor", "label": "Sponsor example (brass)", "text": SPONSOR, "budget_min": 20, "field": "brass_main"},
    {"id": "brass_pits", "label": "Brass: deepest pits",
     "text": "Find the deepest pits on brass", "budget_min": None, "field": "brass_main"},
    {"id": "fine_rough", "label": "Polymer fine: roughest outside the AFM",
     "text": "On the polymer fine field, find the roughest areas outside the existing AFM scan and plan 2 um "
             "roughness scans, 15 min", "budget_min": None, "field": "polymer_fine"},
    {"id": "broad_step", "label": "Polymer broad: step height",
     "text": "Plan AFM line profiles to measure the step height of the raised region in the broad polymer field",
     "budget_min": None, "field": "polymer_broad"},
    {"id": "wire_nb", "label": "Wire: image Nb filaments",
     "text": "Nb-rich filaments in the superconducting wire: take high-magnification SE images of the 4 most "
             "certain ones", "budget_min": None, "field": "wire_60um"},
    {"id": "refuse", "label": "Refused: EBSD request",
     "text": "Measure the grain orientation of the beta phase with EBSD", "budget_min": None, "field": None},
]

_LOCK = threading.RLock()          # planner / pandas calls are serialized
_PLAN_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_PLAN_CACHE_MAX = 64
STATS = {"parse_ms": [], "plan_ms": []}


# ----------------------------------------------------------------------------- lazy imports

def _fimi():
    from fimi import planner as P
    from fimi.query import parse, implied_samples
    return P, parse, implied_samples


def warm_up():
    """Import fimi and read the feature tables once, so the first request is not the slow one."""
    with _LOCK:
        P, parse, _ = _fimi()
        parse(SPONSOR)
        for k in FIELDS:
            feature_table(k)


# ----------------------------------------------------------------------------- assets and tables

def _json_file(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=8)
def asset_meta(key: str) -> dict | None:
    return _json_file(ASSETS / key / "meta.json")


@lru_cache(maxsize=8)
def asset_crops(key: str) -> dict:
    return _json_file(ASSETS / key / "crops.json") or {}


@lru_cache(maxsize=8)
def asset_checks(key: str) -> dict:
    """Per-feature geometry checks written by build_assets (table centroid vs label-mask centroid)."""
    return {c["id"]: c for c in (_json_file(ASSETS / key / "checks.json") or [])}


@lru_cache(maxsize=8)
def asset_gauge(key: str) -> dict | None:
    return _json_file(ASSETS / key / "gauge.json")


@lru_cache(maxsize=8)
def feature_table(key: str):
    """The cross-modal feature table exactly as the planner reads it (fimi.planner.load_feature_table,
    which calls fimi.features.load_features)."""
    P, _, _ = _fimi()
    s, f, _ = FIELDS[key]
    with _LOCK:
        df, info = P.load_feature_table(s, f, source="features")
    return df.set_index("feature_id", drop=False), info


@lru_cache(maxsize=1)
def retrospective() -> dict:
    return _json_file(ROOT / "outputs" / "planner" / "retrospective.json") or {}


def grid(key: str) -> dict:
    """Work-grid geometry of a field (from the assets; fallback: the reference raster via fimi.features)."""
    m = asset_meta(key)
    if m:
        return m["grid"]
    from fimi.features import REFERENCE, WORK_BIN, work_grid
    from fimi.io import load_sample
    s, f, _ = FIELDS[key]
    ref, work, b = work_grid(load_sample(s), f)
    return {"nx": int(work.shape[1]), "ny": int(work.shape[0]), "px_um": float(abs(work.pixel_size[0])),
            "extent": [float(v) for v in work.extent]}


def to_px(key: str, x, y):
    """Reference-frame stage um -> SVG coordinates of the field image (pixel centers at i + 0.5)."""
    g = grid(key)
    x0, x1, y0, y1 = g["extent"]
    dx, dy = (x1 - x0) / (g["nx"] - 1), (y1 - y0) / (g["ny"] - 1)
    return (np.asarray(x, float) - x0) / dx + 0.5, (np.asarray(y, float) - y0) / dy + 0.5


def um_to_px(key: str, d):
    return float(d) / grid(key)["px_um"]


def marker_px(key: str, row) -> tuple[float, float, bool]:
    """(u, v, centroid inside mask) of the point where a feature's marker is drawn: the table's site point
    (site_x_um, site_y_um: the pole of inaccessibility of the mask, fimi.features.inner_point), which is
    always on the feature; the centroid of a ring or a branched feature is not. Tables written before
    those columns existed fall back to the centroid."""
    sx, sy = _f(row.get("site_x_um")), _f(row.get("site_y_um"))
    inside = str(row.get("centroid_in_mask")).lower() != "false"
    if sx is None or sy is None:
        sx, sy = float(row.cx_um), float(row.cy_um)
    u, v = to_px(key, sx, sy)
    return float(u), float(v), inside


def reveal_status(key: str) -> tuple[bool, str]:
    if key in BSD_FIELDS:
        return True, ""
    return False, ("The wire has no BSD quadrant images. With the AFM hidden, nothing on this field predicts "
                   "height, so there is no prediction to reveal the AFM against.")


# ----------------------------------------------------------------------------- field list

def fields_payload() -> dict:
    out = []
    for k, (s, f, lab) in FIELDS.items():
        ok, why = reveal_status(k)
        m = asset_meta(k)
        out.append({"key": k, "sample": s, "field": f, "label": lab, "assets": bool(m),
                    "reveal_available": ok, "reveal_reason": why, "gauge": bool(m and m.get("gauge"))})
    return {"fields": out, "examples": EXAMPLES, "n_markers": N_MARKERS}


def field_payload(key: str) -> dict:
    if key not in FIELDS:
        raise KeyError(key)
    m = asset_meta(key)
    if not m:
        raise FileNotFoundError(f"assets for {key} missing: run scripts/demo/build_assets.py")
    s, f, lab = FIELDS[key]
    ok, why = reveal_status(key)
    df, _ = feature_table(key)
    counts = df["contrast_cause"].value_counts().to_dict()
    retro = retrospective().get(f"{s}/{f}")
    retro_rows = []
    if retro:
        for q, v in retro["queries"].items():
            p = v["pooled"]
            retro_rows.append({"query": q, "text": v["text"], "rho_bsd": p.get("spearman_bsd"),
                               "rho_se": p.get("spearman_se"), "t_planner": p.get("time_planner_min"),
                               "t_random": p.get("time_random_median_min"),
                               "t_whole": p.get("time_whole_field_min"), "t_oracle": p.get("time_oracle_min"),
                               "p3_planner": p.get("precision@3_planner"), "p3_random": p.get("precision@3_random")})
    return {**m, "reveal_available": ok, "reveal_reason": why, "gauge": asset_gauge(key),
            "n_features": int(len(df)), "verdict_counts": {k2: int(v) for k2, v in counts.items()},
            "retrospective": retro_rows,
            "retrospective_source": "outputs/planner/retrospective.json, pooled over 4 tile-grid offsets"}


# ----------------------------------------------------------------------------- parse

def _spec_items(spec, P=None) -> list[dict]:
    """Readable rows of a QuerySpec (fimi.query.Criterion.describe for the criteria)."""
    items = [{"label": "Sample", "value": spec.scope.sample if spec.scope.sample != "any" else "not named"},
             {"label": "Field", "value": spec.scope.field if spec.scope.field != "any" else "not named"}]
    for c in spec.criteria:
        items.append({"label": "Must" if c.strength == "required" else "Prefer", "value": c.describe()})
    g = spec.goal.measurement.replace("_", " ") + (f" at {spec.goal.scale_um:g} um" if spec.goal.scale_um else "")
    items.append({"label": "Goal", "value": g})
    c = spec.constraints
    if c.time_budget_min is not None:
        items.append({"label": "Budget", "value": f"{c.time_budget_min:g} min"})
    if c.max_sites is not None:
        items.append({"label": "Max sites", "value": str(c.max_sites)})
    if c.coverage != "any":
        items.append({"label": "Where", "value": c.coverage.replace("_", " ")})
    if c.exclude_instruments:
        items.append({"label": "Exclude", "value": ", ".join(c.exclude_instruments)})
    if spec.ranking.order_by != "match_probability":
        items.append({"label": "Rank by", "value": spec.ranking.order_by.replace("_", " ")
                      + (f" ({spec.ranking.quantity})" if spec.ranking.quantity else "")})
    return items


def parse_request(text: str) -> dict:
    P, parse, _ = _fimi()
    t0 = time.perf_counter()
    with _LOCK:
        spec = parse(text)
    ms = (time.perf_counter() - t0) * 1e3
    STATS["parse_ms"].append(ms)
    out = {"text": text, "spec_json": spec.to_dict(), "parse_ms": ms, "summary": spec.summary()}
    if spec.clarification_needed:
        out["clarification"] = {"reason": spec.clarification_reason, "question": spec.clarification_question}
        out["items"] = []
    else:
        out["clarification"] = None
        out["items"] = _spec_items(spec)
    return out, spec


def resolve_demo_field(spec, current_key: str | None) -> tuple[str, str]:
    """(field key, how) for a parsed request: the request's own sample/field if it names one; else the
    field on screen when the request's material or kind allows that sample (fimi.query.implied_samples);
    else the first allowed sample's default field (fimi.planner.DEFAULT_FIELD)."""
    P, _, implied_samples = _fimi()
    cur = current_key if current_key in FIELDS else "brass_main"
    cs, cf, _ = FIELDS[cur]
    s = spec.scope.sample
    if s != "any":
        if spec.scope.field not in ("any", None) and (s, spec.scope.field) in KEY_OF:
            return KEY_OF[(s, spec.scope.field)], f"the request names {s} / {spec.scope.field}"
        if s == cs:
            return cur, f"the request names {s}; using the {s} field on screen"
        return KEY_OF[(s, P.DEFAULT_FIELD[s])], f"the request names {s}"
    allowed = implied_samples(spec.criteria)
    if not allowed or cs in allowed:
        return cur, "the request names no sample; using the field on screen"
    s2 = sorted(allowed)[0]
    return KEY_OF[(s2, P.DEFAULT_FIELD[s2])], (f"the request names no sample and its criteria exist only on "
                                               f"{' / '.join(sorted(allowed))}")


# ----------------------------------------------------------------------------- estimates

def split_estimates(df, q: str) -> dict:
    """{"BSD": (value, sigma), "AFM": (value, sigma)} arrays for quantity q, each from its own columns
    in fimi.planner.QUANTITY_SOURCES order (the planner's _best_estimate takes AFM first, then BSD)."""
    P, _, _ = _fimi()
    n = len(df)
    out = {}
    for group in ("AFM", "BSD"):
        val, sig = np.full(n, np.nan), np.full(n, np.nan)
        for col, scol, lab in P.QUANTITY_SOURCES.get(q, []):
            if not lab.startswith(group) or col not in df:
                continue
            v = np.asarray(df[col], float)
            s = np.asarray(df[scol], float) if scol and scol in df else np.full(n, np.nan)
            if lab.endswith("|abs"):
                v = np.abs(v)
            elif lab.endswith("|neg"):
                v = -v
            take = np.isnan(val) & np.isfinite(v)
            val[take], sig[take] = v[take], s[take]
        rel = P.DEFAULT_REL_SIGMA.get(q, 0.3)
        miss = np.isfinite(val) & ~np.isfinite(sig)
        sig[miss] = rel * np.abs(val[miss])
        out[group] = (val, sig)
    return out


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ----------------------------------------------------------------------------- plan

def _budget(budget_min, spec, P):
    if budget_min:
        return float(budget_min), "set in the demo"
    if spec.constraints.time_budget_min:
        return float(spec.constraints.time_budget_min), "from the request"
    return float(P.A("default_budget_min")), "planner default"


def plan_request(text: str, current_key: str | None = None, budget_min=None, afm_mode: str = "use") -> dict:
    """Parse, pick the field, rank (fimi.planner.find) and plan (fimi.planner.recommend), live.
    afm_mode "use": the planner sees the existing AFM; "hidden": every AFM-derived column is hidden
    from the ranking and the plan (fimi.planner.hide_afm), the retrospective set-up."""
    text = (text or "").strip()
    if afm_mode not in ("use", "hidden"):
        raise ValueError("afm_mode must be 'use' or 'hidden'")
    budget_min = _f(budget_min)
    key = (text, current_key, budget_min, afm_mode)
    t_all = time.perf_counter()
    if key in _PLAN_CACHE:
        _PLAN_CACHE.move_to_end(key)
        out = dict(_PLAN_CACHE[key])
        out["cached"] = True
        out["timing_ms"] = dict(out["timing_ms"], total_this_call=(time.perf_counter() - t_all) * 1e3)
        return out
    P, _, _ = _fimi()
    parsed, spec = parse_request(text)
    out = {"text": text, "parsed": parsed, "afm_mode": afm_mode, "cached": False}
    if spec.clarification_needed:
        out.update(clarification=parsed["clarification"], timing_ms={"parse": parsed["parse_ms"]})
        return out
    fkey, how = resolve_demo_field(spec, current_key)
    s, f, flabel = FIELDS[fkey]
    ok, why = reveal_status(fkey)
    if afm_mode == "hidden" and not ok:
        out.update(field=fkey, resolved_how=how, error=why, timing_ms={"parse": parsed["parse_ms"]})
        return out
    bmin, bsrc = _budget(budget_min, spec, P)
    full, _ = feature_table(fkey)
    with _LOCK:
        t1 = time.perf_counter()
        found = P.find(spec, table=full.reset_index(drop=True), sample=s, field=f, hide=(afm_mode == "hidden"))
        t2 = time.perf_counter()
        plan = P.recommend(spec, found, budget_min=bmin, request=text)
        t3 = time.perf_counter()
    found.info.update(source="features", detail="fimi.features.load_features")
    timing = {"parse": parsed["parse_ms"], "find": (t2 - t1) * 1e3, "recommend": (t3 - t2) * 1e3}
    timing["total"] = timing["parse"] + timing["find"] + timing["recommend"]
    STATS["plan_ms"].append(timing["find"] + timing["recommend"])

    tab = found.table
    served_by = {}
    for a in plan.actions:
        for fid in a.features:
            served_by.setdefault(fid, []).append(a.order)
    # quantities to show: the goal quantity (if numeric) and every numeric criterion
    q_goal = P.GOAL_QUANTITY.get(spec.goal.measurement)
    qs = []
    for q in [q_goal] + [c.quantity for c in spec.criteria]:
        if q and q in P.QUANTITY_SOURCES and q not in qs:
            qs.append(q)
    if spec.goal.measurement == "step_height" and "relief" not in qs:
        qs.append("relief")
    top = tab.head(N_MARKERS)
    ids = list(top["feature_id"])
    extra = [fid for fid in served_by if fid not in ids]
    rows = full.loc[ids + extra]
    seen = P.hide_afm(rows) if afm_mode == "hidden" else rows      # what the planner saw
    est = {}
    for q in qs:
        b = P._best_estimate(seen, q)                               # the planner's own best estimate
        est[q] = dict(split_estimates(rows, q), best=b)
    # a quantity no ranked feature has a value for is dropped (e.g. Zn fraction on a table without it)
    qs = [q for q in qs if np.isfinite(est[q]["best"][0][:len(ids)]).any()
          or np.isfinite(est[q]["AFM"][0][:len(ids)]).any()]
    in_afm_full = full["in_afm"].astype(float)

    def row_out(i, fid, rank):
        r = tab[tab.feature_id == fid].iloc[0]
        fr = full.loc[fid]
        u, v = to_px(fkey, fr.cx_um, fr.cy_um)                 # centroid (kept); the marker is drawn at mu, mv
        mu, mv, cen_in = marker_px(fkey, fr)
        bx0, by0 = to_px(fkey, fr.bbox_x0_um, fr.bbox_y0_um)
        bx1, by1 = to_px(fkey, fr.bbox_x1_um, fr.bbox_y1_um)
        crit = []
        for k, c, src in found.criteria:
            d = {"key": k, "desc": c.describe(), "p": _f(r.get(f"p_{k}"))}
            if f"value_{k}" in tab:
                d.update(value=_f(r.get(f"value_{k}")), sigma=_f(r.get(f"sigma_{k}")),
                         source=str(r.get(f"source_{k}") or ""), unit=P.QUANTITY_UNIT.get(c.quantity, ""))
            crit.append(d)
        vals = {}
        for q in qs:
            j = (ids + extra).index(fid)
            b, a, bb = est[q]["BSD"], est[q]["AFM"], est[q]["best"]
            vals[q] = {"unit": P.QUANTITY_UNIT.get(q, ""), "bsd": _f(b[0][j]), "bsd_sigma": _f(b[1][j]),
                       "afm": _f(a[0][j]), "afm_sigma": _f(a[1][j]),
                       "best": _f(bb[0][j]), "best_sigma": _f(bb[1][j]) if _f(bb[0][j]) is not None else None,
                       "best_src": str(bb[2][j] or "")}
        return {"rank": rank, "id": fid, "kind": str(fr.kind), "u": float(u), "v": float(v),
                "mu": mu, "mv": mv, "centroid_in_mask": cen_in,
                "bbox": [float(min(bx0, bx1)), float(min(by0, by1)), float(abs(bx1 - bx0)), float(abs(by1 - by0))],
                "p_match": _f(r.p_match), "criteria": crit, "values": vals,
                "in_afm": bool(in_afm_full.loc[fid] > 0), "served_by": served_by.get(fid, []),
                "flags": [x for x in str(r.get("flags") or "").split("; ") if x],
                "verdict": str(fr.contrast_cause), "confidence": _f(fr.confidence),
                "cx_um": float(fr.cx_um), "cy_um": float(fr.cy_um)}

    ranked = [row_out(i, fid, int(tab[tab.feature_id == fid]["rank"].iloc[0])) for i, fid in enumerate(ids)]
    served_extra = [row_out(None, fid, int(tab[tab.feature_id == fid]["rank"].iloc[0])) for fid in extra]
    actions = []
    for a in plan.actions:
        (cx, cy), (w, h) = a.center_um, a.size_um
        u, v = to_px(fkey, cx, cy)
        d = {"n": a.order, "kind": a.kind, "label": a.label(), "time_min": a.time_s / 60.0,
             "u": float(u), "v": float(v), "w_px": um_to_px(fkey, w), "h_px": um_to_px(fkey, h),
             "w_um": float(w), "h_um": float(h), "pad_px": um_to_px(fkey, a.pad_um), "pad_um": float(a.pad_um),
             "features": list(a.features), "why": a.why, "gain_bits": float(a.gain_bits), "command": a.command}
        if a.kind == "afm_fused":
            d["n_lines"] = int(a.detail.get("n_lines", 0))
            d["fused"] = bool(a.detail.get("fused", True))
        actions.append(d)
    covered = sum(1 for r in ranked if r["in_afm"])
    reveal = None
    if afm_mode == "hidden":
        reveal = reveal_summary(fkey, ranked, qs)
    out.update(
        field=fkey, field_label=flabel, resolved_how=how, clarification=None,
        budget={"min": bmin, "source": bsrc},
        criteria=[{"key": k, "desc": c.describe(), "source": src, "threshold": found.thresholds.get(k)}
                  for k, c, src in found.criteria],
        quantities=qs, goal_quantity=q_goal if q_goal in qs else None,
        ranked=ranked, served_extra=served_extra, actions=actions,
        readout={"used_min": plan.total_time_s / 60.0, "budget_min": plan.budget_s / 60.0,
                 "bits": float(plan.objective_bits), "n_actions": len(plan.actions), "top_n": len(ranked),
                 "covered_by_afm": covered, "candidates": int(plan.candidates), "method": plan.method},
        unserved=plan.unserved, notes=list(found.notes) + list(plan.notes),
        table_source="fimi.features.load_features (outputs/features/%s_%s.csv)" % (s, f),
        reveal_available=ok, reveal_reason=why, reveal=reveal, timing_ms=timing)
    _PLAN_CACHE[key] = out
    while len(_PLAN_CACHE) > _PLAN_CACHE_MAX:
        _PLAN_CACHE.popitem(last=False)
    out = dict(out)
    out["timing_ms"] = dict(timing, total_this_call=(time.perf_counter() - t_all) * 1e3)
    return out


def reveal_summary(fkey: str, ranked: list, qs: list) -> dict:
    """What the AFM shows at the features the planner ranked with the AFM hidden."""
    from scipy.stats import spearmanr
    s, f, _ = FIELDS[fkey]
    per_q = {}
    for q in qs:
        pairs = [(r["values"][q]["bsd"], r["values"][q]["afm"]) for r in ranked
                 if r["values"][q]["bsd"] is not None and r["values"][q]["afm"] is not None]
        d = {"n_with_afm": len(pairs), "n_ranked": len(ranked)}
        if len(pairs) >= 5:
            rho = spearmanr([p[0] for p in pairs], [p[1] for p in pairs])[0]
            d["spearman"] = _f(rho)
        per_q[q] = d
    return {"per_quantity": per_q,
            "caveat": ("Illustration on the feature table: every AFM-derived column was hidden from the ranking and "
                       "the plan, but on this field the feature detection itself also used the AFM. The table is the "
                       "sealed test, which ranks fixed 3 um tiles instead."),
            "retrospective_key": f"{s}/{f}"}


# ----------------------------------------------------------------------------- feature card

def _evidence_lines(raw) -> list[dict]:
    try:
        items = json.loads(raw) if isinstance(raw, str) else []
    except ValueError:
        items = [str(raw)]
    out = []
    for it in items:
        it = str(it)
        q = "relief" if it.startswith("T ") else "composition" if it.startswith("C ") else "summary"
        out.append({"question": q, "text": it[2:] if q != "summary" else it})
    return out


VALUE_ROWS = [  # label, BSD-side (col, sigma col), AFM-side (col, sigma col), unit, scale
    ("Peak height (2nd/98th pct.)", ("bsd_height_nm", "bsd_height_sigma_nm"), ("afm_height_nm", "afm_height_sigma_nm"), "nm", 1.0),
    ("Median relief", ("bsd_relief_mean_nm", "bsd_relief_sigma_nm"), ("afm_relief_mean_nm", "afm_relief_sigma_nm"), "nm", 1.0),
    ("Roughness Sq (1 um)", ("bsd_sq_nm", "bsd_sq_sigma_nm"), ("afm_sq_nm", "afm_sq_sigma_nm"), "nm", 1.0),
]
SINGLE_ROWS = [  # label, col, sigma col, unit, scale
    ("SE contrast", "se_contrast", "se_contrast_sigma", "", 1.0),
    ("BSD sum contrast", "bsd_sum_contrast", "bsd_sum_contrast_sigma", "%", 100.0),
    ("BSD sum predicted from slopes", "bsd_sum_pred_contrast", None, "%", 100.0),
    ("BSD sum residual", "bsd_sum_residual", "bsd_sum_residual_sigma", "%", 100.0),
    ("BSD sum left after film thickness", "bsd_sum_residual_thick", "bsd_sum_residual_thick_sigma", "%", 100.0),
    ("EDS contrast", "eds_contrast", "eds_contrast_sigma", "", 1.0),
    ("EDS total X-ray yield change", "eds_yield_change", "eds_yield_sigma", "%", 100.0),
    ("FIRE stiffness ratio", "stiffness_ratio", "stiffness_ratio_sigma", "", 1.0),
    ("FIRE adhesion ratio", "adhesion_ratio", "adhesion_ratio_sigma", "", 1.0),
]
MODALITY_NAMES = {"afm": "AFM", "eds": "EDS", "bsd": "BSD"}


def _flags(r) -> list[str]:
    out = []
    cause, conf = str(r.get("contrast_cause")), _f(r.get("confidence"))
    if str(r.get("kind")) == "matrix":
        out.append("Matrix row: the reference level the other features are measured against; no verdict.")
    elif cause == "undetermined":
        out.append("Undetermined: neither relief nor a material difference reaches P >= 0.8 here.")
    elif conf is not None and conf < 0.8:
        out.append(f"The joint probability of the stated verdict is {conf:.2f}, below 0.8 "
                   f"(each established cause passed 0.8 on its own).")
    vf = r.get("verdict_flag")
    if isinstance(vf, str) and vf and vf.lower() != "nan":
        txt = {"Ta_overlap": "Ta evidence capped: Ta lines overlap Nb L and Sn L within 98 eV.",
               "single_minor_line": "Low confidence: the only composition support is one minor line of a "
                                    "vendor-normalized EDS map."}
        out.append(txt.get(vf, f"Flag: {vf}"))
    if str(r.get("bsd_height_in_band")).lower() == "false":
        out.append("BSD height is outside the 0.5-8 um band where BSD height has skill.")
    if str(r.get("afm_tip_limited")).lower() == "true":
        out.append("AFM tip-limited: the walls are steeper than the tip can follow, so depth may be larger.")
    for m, nm in MODALITY_NAMES.items():
        cov, rr = _f(r.get(f"{m}_coverage")), _f(r.get(f"res_ratio_{m}"))
        if cov is not None and cov >= 0.5 and rr is not None and rr < 1:
            out.append(f"{nm} covers this feature but cannot resolve it (width is {rr:.2f} of the "
                       f"{_f(r.get(f'res_needed_{m}_um')) or float('nan'):.2f} um it needs): '{nm} cannot say'.")
    if not (_f(r.get("afm_coverage")) or 0) >= 0.5:
        out.append("Outside the existing AFM scan: relief can only come from the BSD slopes here.")
    return out


def feature_card(key: str, fid: str, text: str | None = None, current_key: str | None = None,
                 budget_min=None, afm_mode: str = "use") -> dict:
    if key not in FIELDS:
        raise KeyError(key)
    df, _ = feature_table(key)
    if fid not in df.index:
        raise KeyError(fid)
    r = df.loc[fid]
    s, f, flabel = FIELDS[key]
    flags = _flags(r)
    mu, mv, cen_in = marker_px(key, r)
    if not cen_in:
        flags.append("The centroid lies outside this feature's own mask (ring, branched or multi-part shape). "
                     "The numbered marker and any point or line measurement use an interior point of the mask "
                     "instead (site_x_um, site_y_um); the dashed box shows the extent.")
    probs = [{"cause": c, "p": _f(r.get(f"p_{c}"))} for c in ("topography", "composition", "both", "undetermined")]
    paired = []
    for lab, (bc, bs), (ac, as_), unit, sc in VALUE_ROWS:
        b, bsig, a, asig = (_f(r.get(x)) for x in (bc, bs, ac, as_))
        if b is None and a is None:
            continue
        paired.append({"label": lab, "unit": unit, "bsd": b, "bsd_sigma": bsig, "afm": a, "afm_sigma": asig})
    single = []
    for lab, col, scol, unit, sc in SINGLE_ROWS:
        v = _f(r.get(col))
        if v is None:
            continue
        sg = _f(r.get(scol)) if scol else None
        name = lab
        if col == "eds_contrast" and isinstance(r.get("eds_contrast_quantity"), str):
            name = f"EDS {r.get('eds_contrast_quantity')}"
        single.append({"label": name, "value": v * sc, "sigma": sg * sc if sg is not None else None, "unit": unit})
    if isinstance(r.get("eds_new_element"), str) and r.get("eds_new_element") not in ("", "nan"):
        single.append({"label": "EDS new element", "text": str(r.get("eds_new_element"))})
    size = {"equiv_diam_um": _f(r.get("equiv_diam_um")), "area_um2": _f(r.get("area_um2")),
            "elongation": _f(r.get("elongation")), "major_um": _f(r.get("major_axis_um")),
            "minor_um": _f(r.get("minor_axis_um"))}
    crops = asset_crops(key).get(fid, {})
    meta = asset_meta(key) or {"channels": []}
    tiles = []
    for ch in meta["channels"]:
        c = crops.get("channels", {}).get(ch["id"])
        if not ch.get("available"):
            tiles.append({"id": ch["id"], "label": ch["label"], "state": "not acquired", "reason": ch.get("reason")})
        elif not c or not c.get("covered"):
            tiles.append({"id": ch["id"], "label": ch["label"], "state": "not covered",
                          "reason": "This channel does not cover the feature."})
        else:
            tiles.append({"id": ch["id"], "label": ch["label"], "state": "ok",
                          "url": f"/assets/{key}/{c['png']}", "range": c.get("range")})
    u, v = to_px(key, r.cx_um, r.cy_um)
    nxt = None
    if text:
        try:
            pl = plan_request(text, current_key or key, budget_min, afm_mode)
        except Exception as e:  # noqa: BLE001
            pl = {"error": f"{type(e).__name__}: {e}"}
        if pl.get("field") == key and not pl.get("clarification") and not pl.get("error"):
            acts = [a for a in pl["actions"] if fid in a["features"]]
            uns = [x for x in pl["unserved"] if x["feature_id"] == fid]
            rk = next((x for x in pl["ranked"] + pl["served_extra"] if x["id"] == fid), None)
            if acts:
                nxt = {"kind": "action", "actions": [{"n": a["n"], "label": a["label"], "time_min": a["time_min"],
                                                      "why": a["why"]} for a in acts]}
            elif uns:
                nxt = {"kind": "unserved", "text": uns[0]["reason"], "p_match": uns[0]["p_match"]}
            elif rk:
                nxt = {"kind": "ranked", "text": f"Ranked #{rk['rank']} (P(match) {rk['p_match']:.2f}) but not "
                                                 f"measured within the budget."}
            else:
                nxt = {"kind": "none", "text": "Not among the planner's targets for this request."}
    return {"field": key, "field_label": flabel, "id": fid, "kind": str(r.get("kind")),
            "subkind": str(r.get("subkind") or ""), "tier": str(r.get("tier") or ""),
            "u": float(u), "v": float(v), "cx_um": float(r.cx_um), "cy_um": float(r.cy_um),
            "mu": mu, "mv": mv, "centroid_in_mask": cen_in,
            "verdict": {"cause": str(r.get("contrast_cause")), "confidence": _f(r.get("confidence")),
                        "basis": str(r.get("verdict_basis") or ""), "p_T": _f(r.get("p_T")), "p_C": _f(r.get("p_C")),
                        "relief_tested": str(r.get("relief_tested")), "composition_tested": str(r.get("composition_tested")),
                        "probs": probs, "threshold": 0.8},
            "flags": flags, "evidence": _evidence_lines(r.get("evidence")),
            "paired": paired, "single": single, "size": size,
            "eds_class": str(r.get("eds_class") or ""), "eds_prob": _f(r.get("eds_prob")),
            "crop_width_um": crops.get("width_um"), "tiles": tiles, "next": nxt,
            "source": f"outputs/features/{s}_{f}.csv via fimi.features.load_features"}


def latency_summary() -> dict:
    def st(v):
        if not v:
            return None
        a = np.asarray(v, float)
        return {"n": int(a.size), "median_ms": float(np.median(a)), "max_ms": float(a.max())}
    return {k: st(v) for k, v in STATS.items()}
