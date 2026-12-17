"""Evaluation of the closed loop on the replay twin (protocol: outputs/loop/protocol.md).

Everything that sees AFM truth lives here (Evaluator) or in fimi.twin; fimi.loop sees fast channels and
the observations it asked for. The conventions are those of fimi.planner.retrospective, so that the one-shot
planner's numbers reproduce outputs/planner/retrospective*.json:

* candidate tiles by geometry only; tiles without AFM truth (< 50 % valid) are skipped at no charge (the
  one-shot ranking drops them after ranking; a sequential policy is told "no data" by the twin);
* "qualifying" = the same request evaluated on the AFM values of the scored tiles;
* time to M = AFM time (instrument model, one box per tile incl. overhead) until M qualifying tiles are measured;
* without the dominant feature: tiles touching it are declined at no charge and are not in the truth set.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fimi import planner as P
from fimi.loop import (QSTAT, Prior, SequentialPlanner, Tiles, build_tiles, candidate_sites, decide_acquisitions, design,
                       estimate_offset, fused_stats, tile_costs, tile_measurement, tile_table, PhysCal)
from fimi.twin import OBSERVED_OFFSETS_UM
from fimi.query import parse
from fimi.twin import ReplayTwin, load_field_maps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "loop"
FIELDS = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "60um")]
TILE_UM, WINDOW_UM = 3.0, 1.0
OFFSETS = ((0.0, 0.0), (1.5, 0.0), (0.0, 1.5), (1.5, 1.5))
M_FIND = 3
LC_STEPS = 12                       # learning curves are recorded for the first 12 measured tiles
FLOOR_A_FULL, FLOOR_A_SHIP, FLOOR_W = 0.3, 1.0, 0.5       # prior-sd floors (protocol section 5)
K_SD = 1.5

POLICIES = ["oracle", "seq_lookahead", "seq_greedy", "seq_shipping", "static_prior", "oneshot", "se_texture",
            "vendor_bsd", "raster", "serpentine", "random", "whole_field"]


def requests_for(sample: str) -> dict:
    return P.default_retro_queries(sample)


# =============================================================================== field set-up

def sites_for(sample: str, field: str, offset=(0.0, 0.0)) -> pd.DataFrame:
    return P.grid_sites(sample, field, tile_um=TILE_UM, window_um=WINDOW_UM, offset_um=offset)


def dominant_overlap(maps, cand: pd.DataFrame, tpx: int, offset, px: float) -> np.ndarray:
    """Fraction of each candidate tile covered by the dominant-feature mask (same pixels as
    fimi.planner._dominant_overlap)."""
    if maps.exclude is None:
        return np.zeros(len(cand))
    o_r, o_c = int(round(offset[1] / px)), int(round(offset[0] / px))
    out = np.zeros(len(cand))
    for i, (tr, tc) in enumerate(zip(cand["tile_row"].to_numpy(int), cand["tile_col"].to_numpy(int))):
        r0, c0 = o_r + tr * tpx, o_c + tc * tpx
        out[i] = float(np.mean(maps.exclude[r0:r0 + tpx, c0:c0 + tpx]))
    return out


@dataclass
class Setup:
    """One field at one tile-grid offset: maps, candidate tiles (fast channels) and the truth table."""
    sample: str
    field: str
    offset: tuple
    maps: object
    tiles: Tiles
    truth: pd.DataFrame            # candidate tiles WITH the AFM columns (evaluator only), same order as tiles.df
    dom: np.ndarray                # dominant-feature overlap per candidate tile
    model: P.InstrumentModel

    def twin(self, **kw) -> ReplayTwin:
        return ReplayTwin(self.maps, self.model, **kw)

    def subset(self, keep) -> "Setup":
        keep = np.asarray(keep, int)
        tr = self.truth.iloc[keep].reset_index(drop=True)
        tr.attrs = dict(self.truth.attrs)
        return Setup(self.sample, self.field, self.offset, self.maps, self.tiles.subset(keep), tr, self.dom[keep], self.model)


_SETUPS: dict = {}


def setup(sample: str, field: str, offset=(0.0, 0.0), maps=None, model=None) -> Setup:
    """Real field (maps None) or a synthetic one (maps = fimi.twin.synthetic_maps(...))."""
    key = (sample, field, tuple(offset), id(maps) if maps is not None else None)
    if key in _SETUPS:
        return _SETUPS[key]
    if maps is None:
        maps = load_field_maps(sample, field)
        model = model or P.instrument_model(sample)
        sites = sites_for(sample, field, offset)
    else:
        model = model or P.default_instrument_model(sample)
        tw0 = ReplayTwin(maps, model)
        afm, val, _ = tw0._evaluator_truth()
        sites = tile_table(tw0.fast_channels(), TILE_UM, WINDOW_UM, offset, sample, field, afm_h=afm, afm_valid=val)
    tw = ReplayTwin(maps, model)
    tiles = build_tiles(tw, sites, tile_um=TILE_UM, window_um=WINDOW_UM, offset_um=offset)
    truth = candidate_sites(sites).reset_index(drop=True)
    truth.attrs = dict(sites.attrs)
    assert list(truth["feature_id"]) == list(tiles.df["feature_id"])
    dom = dominant_overlap(maps, truth, tiles.tpx, offset, tiles.px)
    st = Setup(sample, field, tuple(offset), maps, tiles, truth, dom, model)
    _SETUPS[key] = st
    return st


# =============================================================================== truth

class Evaluator:
    """Truth for one request on one Setup: which candidate tiles are scorable, which qualify, and the AFM
    statistic of each (for the learning curve)."""

    def __init__(self, st: Setup, text: str, exclude_dominant: bool = False):
        self.st, self.text, self.spec = st, text, parse(text)
        ev_all = st.truth
        scor = pd.to_numeric(ev_all["afm_frac"], errors="coerce").fillna(0).to_numpy() >= P.RETRO_SCORABLE_AFM_MIN
        self.n_dropped_dominant = 0
        if exclude_dominant:
            self.n_dropped_dominant = int(((st.dom > 0) & scor).sum())
            scor = scor & ~(st.dom > 0)
        self.scorable = scor
        keep = np.flatnonzero(scor)
        ev = ev_all.iloc[keep].reset_index(drop=True)
        ev.attrs = dict(ev_all.attrs)
        self.ev = ev
        tr = P.find(self.spec, P.truth_table(ev), sample=st.sample, field=st.field)
        tp = tr.table.set_index("feature_id").loc[ev["feature_id"], "p_match"].to_numpy()
        self.qual = np.zeros(len(ev_all), bool)
        self.qual[keep] = tp >= 0.5
        self.thresholds = tr.thresholds
        self.truth_nm = {"sq": ev_all["afm_sq_nm"].to_numpy(float), "relief": ev_all["afm_relief_nm"].to_numpy(float)}
        self.stat = next(QSTAT[c.quantity] for c in self.spec.criteria if c.quantity in QSTAT)
        self.lt = any(c.quantity in QSTAT and c.relation == "lt" for c in self.spec.criteria)
        box = st.tiles.box_um
        self.t_site = float(st.model.afm_scan(box)["time_s"])
        self.scan_s = float(st.model.afm_scan(box)["scan_s"])
        xs = np.r_[ev["bbox_x0_um"], ev["bbox_x1_um"]]
        ys = np.r_[ev["bbox_y0_um"], ev["bbox_y1_um"]]
        self.whole_um = float(max(xs.max() - xs.min(), ys.max() - ys.min())) if len(ev) else float("nan")
        wf = st.model.afm_scan(self.whole_um) if len(ev) else {"time_s": float("nan"), "scan_s": float("nan")}
        self.t_whole, self.whole_scan_s = float(wf["time_s"]), float(wf["scan_s"])
        self.n_qual = int(self.qual.sum())

    # ---- order-based policies (no twin needed: exactly the accounting of fimi.planner.retrospective)
    def sites_to_m(self, order, m: int = M_FIND) -> float:
        """Number of scored tiles visited, in `order` (indices of candidate tiles), until m qualifying ones."""
        o = np.asarray([i for i in order if self.scorable[i]], int)
        hits = np.cumsum(self.qual[o])
        idx = np.flatnonzero(hits >= m)
        return float(idx[0] + 1) if idx.size else float("nan")

    def orders(self) -> dict:
        """Fixed orders of the candidate tiles for the order-based baselines."""
        st, df = self.st, self.st.tiles.df
        n = len(df)
        out = {}
        fr, order = P.retro_rank(self.spec, st.truth, st.sample, st.field)         # AFM hidden inside (hide=True)
        out["oneshot"] = [int(i) for i in order]
        rows, cols = df["tile_row"].to_numpy(int), df["tile_col"].to_numpy(int)
        out["raster"] = [int(i) for i in np.lexsort((cols, rows))]
        scol = np.where((rows - rows.min()) % 2 == 0, cols, -cols)
        out["serpentine"] = [int(i) for i in np.lexsort((scol, rows))]
        sgn = 1.0 if self.lt else -1.0
        se = df["se_texture"].to_numpy(float)
        out["se_texture"] = [int(i) for i in np.argsort(sgn * se, kind="stable")]
        vc = f"vendor_{self.stat}_nm"
        if vc in df and np.isfinite(df[vc].to_numpy(float)).any():
            v = df[vc].to_numpy(float)
            out["vendor_bsd"] = [int(i) for i in np.argsort(np.where(np.isfinite(v), sgn * v, np.inf), kind="stable")]
        return out

    def random_sites_to_m(self, n_random: int = 2000, seed: int = 0, m: int = M_FIND) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = np.flatnonzero(self.scorable)
        q = self.qual[idx]
        out = np.full(n_random, np.nan)
        for k in range(n_random):
            hits = np.cumsum(q[rng.permutation(idx.size)])
            j = np.flatnonzero(hits >= m)
            if j.size:
                out[k] = j[0] + 1
        return out

    # ---- positioning: was the window that was REALLY measured a qualifying one?
    def window_stats(self, i: int, res_px) -> dict | None:
        """AFM statistics of the tile-sized window at tile i displaced by res_px (row, col); None if the recorded
        frame does not cover half of it."""
        st, t = self.st, self.st.tiles
        if not hasattr(self, "_afm_s"):
            afm, val = st.maps.afm_h, st.maps.afm_valid
            self._afm_s = P._nan_smooth(afm, t.smooth_um / t.px)
            self._afm_v = val & np.isfinite(self._afm_s)
        r0, c0 = int(t.df.r0.iat[i]) + int(res_px[0]), int(t.df.c0.iat[i]) + int(res_px[1])
        ny, nx = self._afm_s.shape
        if r0 < 0 or c0 < 0 or r0 + t.tpx > ny or c0 + t.tpx > nx:
            return None
        s = P._tile_height_stats(self._afm_s, self._afm_v, r0, c0, t.tpx, t.wpx)
        if s["frac"] < P.RETRO_SCORABLE_AFM_MIN or not np.isfinite(s["sq"]):
            return None
        out = {f"afm_{q}_nm": s[q] * 1e3 for q in ("sq", "relief", "height", "depth")}
        for nm, a in (st.maps.eds or {}).items():
            out[f"eds_p_{nm}"] = float(np.nanmean(a[r0:r0 + t.tpx, c0:c0 + t.tpx]))
        return out

    def window_qualifies(self, i: int, res_px) -> bool:
        """The request evaluated on the displaced window, against the field's truth table (the row of tile i is
        replaced by the window that was really measured)."""
        key = (int(i), int(res_px[0]), int(res_px[1]))
        cache = self.__dict__.setdefault("_wq", {})
        if key in cache:
            return cache[key]
        w = self.window_stats(i, res_px)
        if w is None:
            cache[key] = False
            return False
        row = self.st.truth.iloc[[i]].copy()
        for k, v in w.items():
            if k in row:
                row[k] = v
        fid = str(row["feature_id"].iat[0])
        tab = pd.concat([self.ev[self.ev["feature_id"].astype(str) != fid], row], ignore_index=True)
        tab.attrs = dict(self.ev.attrs)
        tr = P.find(self.spec, P.truth_table(tab), sample=self.st.sample, field=self.st.field)
        pm = float(tr.table.set_index(tr.table["feature_id"].astype(str)).loc[fid, "p_match"])
        cache[key] = pm >= 0.5
        return cache[key]

    def bootstrap_mare(self, pred_nm: np.ndarray, measured: np.ndarray, n_boot: int = 1000, seed: int = 0) -> list:
        """95 % interval of the median absolute relative error on never-measured tiles: 2 x 2-tile spatial
        block bootstrap."""
        from fimi.spatial_stats import block_ids
        t = self.truth_nm[self.stat]
        m = self.scorable & ~measured & np.isfinite(t) & np.isfinite(pred_nm) & (t > 0)
        if m.sum() < 5:
            return [float("nan"), float("nan")]
        df = self.st.tiles.df
        blk = block_ids(df["tile_row"].to_numpy(int)[m], df["tile_col"].to_numpy(int)[m], 2)
        err = np.abs(pred_nm[m] - t[m]) / t[m]
        ub = np.unique(blk)
        groups = [np.flatnonzero(blk == b) for b in ub]
        rng = np.random.default_rng(seed)
        out = np.empty(n_boot)
        for k in range(n_boot):
            pick = rng.integers(0, len(groups), len(groups))
            out[k] = np.median(np.concatenate([err[groups[j]] for j in pick]))
        return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]

    # ---- learning-curve metrics
    def learn_metrics(self, pred_nm: np.ndarray, measured: np.ndarray, stat: str | None = None) -> dict:
        """Error of a field-wide prediction on the scored tiles that have not been measured."""
        s = stat or self.stat
        t = self.truth_nm[s]
        m = self.scorable & ~measured & np.isfinite(t) & np.isfinite(pred_nm) & (t > 0) & (pred_nm > 0)
        if m.sum() < 5:
            return {"n": int(m.sum()), "mare": float("nan"), "rmsle": float("nan"), "rho": float("nan")}
        e = np.log(pred_nm[m] / t[m])
        return {"n": int(m.sum()), "mare": float(np.median(np.abs(pred_nm[m] - t[m]) / t[m])),
                "rmsle": float(np.sqrt(np.mean(e ** 2))), "rho": float(spearmanr(pred_nm[m], t[m])[0])}


# =============================================================================== running a policy on a twin

def run_sequential(st: Setup, ev: Evaluator, planner: SequentialPlanner, twin: ReplayTwin, *, m_find: int = M_FIND,
                   min_ok: int = 0, max_actions: int = 400, record_curve: bool = True, d_px=(0, 0),
                   keep_pred=(0, 3, 6, 12)) -> dict:
    """plan -> measure -> update until m_find qualifying tiles have been AFM-measured and at least min_ok tiles
    measured (or nothing is left). Returns the trace, the clock at the m-th hit and the learning curve.

    d_px: the twin's hidden landing offset (row, col), known to this scoring code only. A tile the planner
    believes it measured is scored on the window that was really measured: tile + d_px - the planner's
    correction."""
    idx = {str(f): i for i, f in enumerate(st.tiles.df["feature_id"])}
    measured = np.zeros(len(st.tiles), bool)
    hits, n_ok, t_hit, sites_hit, mismatch = 0, 0, float("nan"), float("nan"), 0
    trace, curve, preds = [], [], {}
    positioned = tuple(d_px) != (0, 0)

    def point():
        pr = planner.predict(ev.stat)
        d = ev.learn_metrics(pr["median_nm"], measured)
        d.update(n_measured=int(n_ok), minutes=twin.clock_s / 60)
        if n_ok in keep_pred:
            preds[int(n_ok)] = {"pred": pr["median_nm"].copy(), "measured": measured.copy()}
        if planner.phys is not None:
            ph = planner.phys.summary(planner.z_floor)
            d.update(gain=ph["gain"]["mean"], gain_rel_sd=ph["gain"]["rel_sd_with_afm_z_scale"],
                     gain_rel_sd_stat=ph["gain"]["rel_sd_statistical"])
            if "k_nm_per_pct" in ph:
                d.update(k=ph["k_nm_per_pct"]["mean"], k_sd=ph["k_nm_per_pct"]["sd"])
        return d

    if record_curve:
        curve.append(point())
    for _ in range(max_actions):
        if hits >= m_find and n_ok >= min_ok:
            break
        step = planner.plan()
        if step is None:
            break
        act = step["action"]
        n_before = len(planner.order)
        ob = twin.measure(act)
        planner.update(act, ob)
        rec = {"kind": act["kind"], "tile": act.get("tile"), "purpose": step.get("purpose"), "status": ob.status,
               "p_match": step.get("p_match"), "greedy_tile": step.get("greedy_tile"), "clock_min": twin.clock_s / 60,
               "x_um": act["x_um"], "y_um": act["y_um"], "w_um": act["w_um"], "why": step.get("why")}
        if act["kind"] == "afm_scan" and act.get("tile") is not None and not positioned:
            if (ob.status == "ok") != bool(ev.scorable[idx[act["tile"]]]):
                mismatch += 1
        if step.get("purpose") == "registration":
            rec["registration"] = planner.reg_report
        res = (d_px[0] - planner.shift_px[0], d_px[1] - planner.shift_px[1])
        quals = []
        for i in planner.order[n_before:]:
            n_ok += 1
            measured[i] = True
            q = bool(ev.qual[i]) if res == (0, 0) else bool(ev.window_qualifies(i, res))
            quals.append(q)
            if q:
                hits += 1
                if hits == m_find:
                    t_hit, sites_hit = twin.clock_s, n_ok
            if record_curve and n_ok <= max(LC_STEPS, min_ok):
                curve.append(point())
        if quals:
            rec["qualifies"] = quals[0] if len(quals) == 1 else quals
        trace.append(rec)
    return {"time_to_m_s": t_hit, "sites_to_m": sites_hit, "n_ok": n_ok, "hits": hits, "trace": trace, "curve": curve,
            "twin_truth_mismatch": mismatch, "afm_s": planner.afm_time_s, "eds_s": planner.eds_time_s, "preds": preds,
            "n_information_steps": int(sum(1 for r in trace if r.get("purpose") == "information"))}


def run_order_learner(st: Setup, ev: Evaluator, order, planner: SequentialPlanner, twin: ReplayTwin,
                      n_steps: int = LC_STEPS) -> list:
    """Measure tiles in a FIXED order while the same learner updates: the learning curve of that order.
    Also the 'no model' reference: every unmeasured tile predicted as the geometric mean of the measured ones."""
    measured = np.zeros(len(st.tiles), bool)
    vals = []
    curve = [dict(ev.learn_metrics(planner.predict(ev.stat)["median_nm"], measured), n_measured=0, minutes=0.0,
                  mare_mean_so_far=float("nan"))]
    n_ok = 0
    for i in order:
        if n_ok >= n_steps:
            break
        act = st.tiles.box_action(int(i))
        ob = twin.measure(act)
        planner.update(act, ob)
        if ob.status != "ok":
            continue
        n_ok += 1
        measured[int(i)] = True
        vals.append(planner.values[ev.stat][int(i)])
        d = ev.learn_metrics(planner.predict(ev.stat)["median_nm"], measured)
        naive = ev.learn_metrics(np.full(len(st.tiles), float(np.exp(np.mean(np.log(vals))))), measured)
        d.update(n_measured=n_ok, minutes=twin.clock_s / 60, mare_mean_so_far=naive["mare"])
        curve.append(d)
    return curve


# =============================================================================== priors, leave one field out

def field_fit(sample: str, field: str, config: str, maps=None) -> dict:
    """What a field's FULL AFM says about the model's parameters (used only as a prior for OTHER fields):
    gain / thickness coefficient from all tiles, and the least-squares proxy weights per statistic."""
    st = setup(sample, field, (0.0, 0.0), maps)
    tw = st.twin()
    tiles = st.tiles
    use_bsd = config == "full" and tiles.B is not None
    ms = {}
    for i in range(len(tiles)):
        ob = tw.measure(tiles.box_action(i))
        m = tile_measurement(ob, tiles, i) if ob.status == "ok" else None
        if m is not None:
            ms[i] = m
    out = {"sample": sample, "field": field, "config": config, "n_tiles": len(ms), "has_bsd": bool(use_bsd)}
    theta = None
    if use_bsd:
        names = ["gain"] + (["k_nm_per_pct"] if tiles.C is not None else [])
        ph = PhysCal(names, [1.0] + ([-6.0] if tiles.C is not None else []), [10.0] + ([60.0] if tiles.C is not None else []),
                     tiles.px, 1.0)
        for m in ms.values():
            if "XtX" in m:
                ph.add(m["XtX"], m["Xty"], m["yty"], m["n"])
        theta, cov = ph.posterior()
        out["theta"] = dict(zip(names, theta.tolist()))
        out["theta_sd"] = dict(zip(names, np.sqrt(np.diag(cov)).tolist()))
    fu = fused_stats(tiles, theta) if use_bsd else None
    idx = np.array(sorted(ms), int)
    for s in ("sq", "relief"):
        y = np.log(np.array([ms[i][s] for i in idx]))
        X, names, off, has_fused = design(tiles, config, None if fu is None else fu[s], (0.0, 1.0))
        Xm = X[idx]
        if has_fused:
            yy = y - off
        else:
            yy = y - y.mean()
        w = np.linalg.solve(Xm.T @ Xm + 1e-6 * np.eye(Xm.shape[1]), Xm.T @ yy)
        res = yy - Xm @ w
        out[s] = {"names": names, "weights": dict(zip(names, w.tolist())), "resid_sd": float(res.std(ddof=min(len(names), len(yy) - 1))),
                  "level_log_nm": float(y.mean()), "n": int(len(y))}
    return out


_FITS: dict = {}


def all_field_fits(fields=None, cache: bool = True) -> dict:
    fields = fields or FIELDS
    key = tuple(fields)
    if key in _FITS:
        return _FITS[key]
    p = OUT / "prior_fits.json"
    if cache and p.exists():
        d = json.loads(p.read_text())
        if all(f"{s}/{f}/{c}" in d for s, f in fields for c in ("full", "shipping")):
            _FITS[key] = d
            return d
    d = {f"{s}/{f}/{c}": field_fit(s, f, c) for s, f in fields for c in ("full", "shipping")}
    if cache:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "prior_fits.json").write_text(json.dumps(d, indent=1))
    _FITS[key] = d
    return d


def lofo_prior(sample: str, field: str, config: str, fits: dict | None = None, fields=None) -> dict:
    """{statistic: Prior} for a field, from the OTHER fields only.

    gain   1 +- fimi.calibrate.prior_gain_rel_sigma (the no-AFM uncertainty of docs/findings/task2_geometry.md);
    k      the other polymer field's coefficient +- K_SD;
    proxy weights: mean over the other fields that have the same design, sd = sqrt(between-field variance +
           floor^2) (floors: intercept 0.3 with BSD, 1.0 without; slopes 0.5);
    noise  rms of the other fields' residual sd; level (no BSD): mean and sd of the other fields' log levels."""
    fields = fields or FIELDS
    fits = fits or all_field_fits(fields)
    me = f"{sample}/{field}/{config}"
    mine = fits[me]
    others = {k: v for k, v in fits.items() if k.endswith("/" + config) and k != me}
    out = {}
    g_sd, src_g = 0.5, "default 0.5"
    if (sample, field) in P.BSD_FIELDS:
        try:
            from fimi.calibrate import prior_gain_rel_sigma
            pg = prior_gain_rel_sigma(sample, field)
            g_sd, src_g = float(pg["rel_sigma"]), f"prior_gain_rel_sigma from {pg['from_fields']}"
        except Exception as e:  # noqa: BLE001
            src_g = f"default 0.5 ({type(e).__name__})"
    kk = [v["theta"]["k_nm_per_pct"] for k, v in others.items() if k.startswith(sample + "/") and "k_nm_per_pct" in v.get("theta", {})]
    for s in ("sq", "relief"):
        names = mine[s]["names"]
        same = [v for v in others.values() if v["has_bsd"] == mine["has_bsd"]]
        w_mean, w_sd, used = {}, {}, {}
        for nm in names:
            vals = [v[s]["weights"][nm] for v in same if nm in v[s]["weights"]]
            floor = (FLOOR_A_FULL if mine["has_bsd"] else FLOOR_A_SHIP) if nm == "a" else FLOOR_W
            if nm == "a" and not mine["has_bsd"]:
                vals = [0.0]
            default = 1.0 if nm == "fused" else 0.0
            w_mean[nm] = float(np.mean(vals)) if vals else default
            w_sd[nm] = float(math.sqrt((np.var(vals) if len(vals) > 1 else 0.0) + floor ** 2)) if vals else 1.0
            used[nm] = len(vals)
        rs = [v[s]["resid_sd"] for v in same] or [0.4]
        lv = [v[s]["level_log_nm"] for v in others.values()]
        level = {s: (float(np.mean(lv)), float(np.std(lv)) if len(lv) > 1 else 1.0)} if lv else {}
        out[s] = Prior(gain_mu=1.0, gain_sd=g_sd, k_mu=float(np.mean(kk)) if kk else -6.0, k_sd=K_SD, w_mean=w_mean,
                       w_sd=w_sd, noise_sd=float(max(0.15, math.sqrt(np.mean(np.square(rs))))), noise_dof=4.0,
                       level=level or Prior().level,
                       source=f"leave-one-field-out from {sorted(k for k in others)} (same design: {len(same)}; fields per "
                              f"weight {used}); gain sd: {src_g}; k from {len(kk)} other field(s) of this sample")
    return out


def make_planner(st: Setup, text: str, policy: str, priors: dict | None = None, twin: ReplayTwin | None = None, **kw):
    """The sequential planner behind a policy name: seq_lookahead, seq_greedy, seq_shipping, static_prior."""
    config = "shipping" if (policy.startswith("seq_shipping") or st.tiles.B is None) else "full"
    if priors is None:
        priors = lofo_prior(st.sample, st.field, config)
    z = 0.0
    try:
        z = float(P.afm_rel_sigma_field(st.sample, st.field)[0])
    except Exception:  # noqa: BLE001
        z = P.A("afm_rel_sigma")
    tw = twin or st.twin()
    args = dict(prior=priors, config=config, lookahead=policy in ("seq_lookahead", "seq_shipping"), m_find=M_FIND,
                costs=tile_costs(tw, st.tiles), z_floor=z)
    args.update(kw)
    return SequentialPlanner(st.tiles, text, **args)


# =============================================================================== one request on one setup

def evaluate_once(st: Setup, text: str, *, exclude_dominant: bool = False, priors: dict | None = None,
                  policies=("seq_lookahead", "seq_greedy", "seq_shipping"), curves: bool = True, n_random: int = 2000,
                  seed: int = 0, n_random_curve: int = 20) -> dict:
    """Every policy on one Setup. Returns sites-to-3 and minutes-to-3 per policy, plus learning curves."""
    ev = Evaluator(st, text, exclude_dominant)
    out = {"offset_um": list(st.offset), "n_candidates": len(st.tiles), "n_scored": int(ev.scorable.sum()),
           "n_qualifying": ev.n_qual, "t_site_s": ev.t_site, "site_scan_s": ev.scan_s, "t_whole_s": ev.t_whole,
           "whole_scan_s": ev.whole_scan_s, "whole_um": ev.whole_um, "n_dropped_dominant": ev.n_dropped_dominant,
           "stat": ev.stat, "sites": {}, "minutes": {}, "extra": {}, "curves": {}}
    if ev.scorable.sum() < 8 or ev.n_qual < M_FIND:
        out["skipped"] = "fewer than 8 scored tiles or fewer than 3 qualifying"
        return out
    orders = ev.orders()
    for name, o in orders.items():
        out["sites"][name] = ev.sites_to_m(o)
    rs = ev.random_sites_to_m(n_random, seed)
    out["sites"]["random"] = float(np.nanmedian(rs))
    out["extra"]["random_sites_95"] = [float(np.nanquantile(rs, 0.025)), float(np.nanquantile(rs, 0.975))]
    out["sites"]["oracle"] = float(M_FIND)
    for name, v in out["sites"].items():
        out["minutes"][name] = v * ev.t_site / 60
    out["minutes"]["whole_field"] = ev.t_whole / 60
    pri = {c: (priors or {}).get(c) or lofo_prior(st.sample, st.field, c) for c in ("full", "shipping")}
    if st.tiles.B is None:
        pri["full"] = pri["shipping"]           # a field without BSD: the full configuration IS the shipping one
    # static prior of the sequential model: its step-0 ranking, never updated
    sp0 = make_planner(st, text, "seq_greedy", pri["full"])
    static_order = [sp0._index(t) for t in sp0.ranking()["tile"]]
    out["sites"]["static_prior"] = ev.sites_to_m(static_order)
    out["minutes"]["static_prior"] = out["sites"]["static_prior"] * ev.t_site / 60
    orders["static_prior"] = static_order
    for pol in policies:
        tw = st.twin(exclude_dominant=exclude_dominant)
        sp = make_planner(st, text, pol, pri["shipping" if pol == "seq_shipping" else "full"], tw)
        r = run_sequential(st, ev, sp, tw, min_ok=LC_STEPS if curves else 0, record_curve=curves)
        out["sites"][pol] = r["sites_to_m"]
        out["minutes"][pol] = r["time_to_m_s"] / 60
        out["extra"][pol] = {"n_information_steps": r["n_information_steps"], "twin_truth_mismatch": r["twin_truth_mismatch"],
                             "trace": [{k: v for k, v in t.items() if k != "why"} for t in r["trace"]],
                             "final_belief": sp.snapshot()}
        if curves:
            for n_m, pm in r["preds"].items():
                ci = ev.bootstrap_mare(pm["pred"], pm["measured"], seed=seed)
                for c in r["curve"]:
                    if c["n_measured"] == n_m:
                        c["mare_ci95"] = ci
            out["curves"][pol] = r["curve"]
    if curves:
        rng = np.random.default_rng(seed + 1)
        for name in ("oneshot", "se_texture", "raster"):
            if name in orders:
                tw = st.twin(exclude_dominant=exclude_dominant)
                out["curves"][name + "+learner"] = run_order_learner(st, ev, orders[name], make_planner(st, text, "seq_greedy", pri["full"], tw), tw)
        rc = []
        for _ in range(n_random_curve):
            tw = st.twin(exclude_dominant=exclude_dominant)
            rc.append(run_order_learner(st, ev, rng.permutation(len(st.tiles)), make_planner(st, text, "seq_greedy", pri["full"], tw), tw))
        L = min(len(c) for c in rc)
        out["curves"]["random+learner"] = [
            {k: float(np.nanmean([c[j][k] for c in rc])) for k in ("mare", "rmsle", "rho", "minutes", "mare_mean_so_far")}
            | {"n_measured": j, "mare_orders_95": [float(np.nanquantile([c[j]["mare"] for c in rc], q)) for q in (0.025, 0.975)]}
            for j in range(L)]
        # the one-shot planner never updates: its field-wide prediction is the BSD statistic at the prior gain
        bq = f"bsd_{ev.stat}_nm"
        if bq in st.tiles.df and np.isfinite(st.tiles.df[bq].to_numpy(float)).any():
            b = st.tiles.df[bq].to_numpy(float)
            out["curves"]["oneshot_static"] = ev.learn_metrics(b, np.zeros(len(st.tiles), bool))
            out["curves"]["oneshot_static"]["mare_ci95"] = ev.bootstrap_mare(b, np.zeros(len(st.tiles), bool), seed=seed)
    return out


def jackknife_blocks(st: Setup, block_tiles: int = 2) -> list:
    """Index arrays of the candidate tiles with one block_tiles x block_tiles block removed."""
    from fimi.spatial_stats import block_ids
    blk = block_ids(st.tiles.df["tile_row"].to_numpy(int), st.tiles.df["tile_col"].to_numpy(int), block_tiles)
    return [np.flatnonzero(blk != b) for b in np.unique(blk)]


def summarize(vals) -> dict:
    v = np.asarray([x for x in vals if x is not None], float)
    ok = np.isfinite(v)
    if not ok.any():
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0, "n_failed": int(v.size)}
    return {"mean": float(v[ok].mean()), "min": float(v[ok].min()), "max": float(v[ok].max()), "n": int(ok.sum()),
            "n_failed": int((~ok).sum())}


# =============================================================================== full clock (protocol 8.1)

def has_material(text: str) -> bool:
    return any(c.quantity == "material" for c in parse(text).criteria)


def evaluate_charged(st: Setup, text: str, free: dict, *, exclude_dominant: bool = False) -> dict:
    """Minutes to 3 with fast-channel acquisition charged. Order-based policies: the free result plus the
    channels they use. Sequential policies decide what to acquire (fimi.loop.decide_acquisitions) and, for a
    material criterion without an EDS map, screen tiles with a tile EDS map when that is cheaper in
    expectation; they are rerun."""
    ev = Evaluator(st, text, exclude_dominant)
    tw0 = st.twin()
    ct = tw0.channel_times()
    se, eds_full = ct["se"]["time_s"], ct.get("eds", {}).get("time_s")
    mat = has_material(text)
    acq = decide_acquisitions(ct, ev.t_whole, ev.t_site)
    out = {"acquisitions": acq, "channel_s": {k: v["time_s"] for k, v in ct.items()}, "minutes": {}, "uses": {}}
    if "skipped" in free:
        return out
    uses = {"random": [], "raster": [], "serpentine": [], "whole_field": [], "oracle": [], "se_texture": ["se"],
            "vendor_bsd": ["se", "bsd"], "oneshot": ["se", "bsd"] + (["eds"] if (mat and eds_full) else []),
            "static_prior": ["se", "bsd"] + (["eds"] if (mat and eds_full) else [])}
    for pol, ch in uses.items():
        if pol in free["minutes"]:
            out["minutes"][pol] = free["minutes"][pol] + sum(ct[c]["time_s"] for c in ch if c in ct) / 60
            out["uses"][pol] = [c for c in ch if c in ct]
    pri = {c: lofo_prior(st.sample, st.field, c) for c in ("full", "shipping")}
    if st.tiles.B is None:
        pri["full"] = pri["shipping"]
    for pol in ("seq_lookahead", "seq_shipping"):
        tw = st.twin(exclude_dominant=exclude_dominant)
        whole_eds = bool(acq.get("eds", {}).get("acquire", False))
        eds_mode = "map" if whole_eds else ("on_demand" if (mat and eds_full) else "none")
        sp = make_planner(st, text, pol, pri["shipping" if pol == "seq_shipping" else "full"], tw, eds=eds_mode)
        r = run_sequential(st, ev, sp, tw, record_curve=False)
        fixed = (se if acq["se"]["acquire"] else 0.0) + (eds_full if whole_eds else 0.0)
        out["minutes"][pol] = (r["time_to_m_s"] + fixed) / 60
        out["uses"][pol] = ["se"] + (["bsd"] if (pol == "seq_lookahead" and st.tiles.B is not None) else []) + \
            (["eds whole map"] if whole_eds else (["eds tile maps on demand"] if eds_mode == "on_demand" else []))
        out.setdefault("detail", {})[pol] = {"afm_min": r["afm_s"] / 60, "eds_tile_min": r["eds_s"] / 60, "fixed_min": fixed / 60,
                                             "n_eds_tile_maps": int(sum(1 for t in r["trace"] if t["kind"] == "eds_map")),
                                             "afm_boxes": r["sites_to_m"], "eds_mode": eds_mode}
    return out


# =============================================================================== positioning (protocol 8.3)

REG_SIZES_UM = (4.0, 6.0, 8.0, 10.0, 12.0)
LOCK_TOL_UM = 0.3


def reg_reference(st: Setup, kind: str) -> dict | None:
    fast = st.twin().fast_channels()
    if kind == "bsd":
        if fast.get("bsd_h") is None:
            return None
        return {"kind": "bsd", "map": fast["bsd_h"], "valid": fast["bsd_valid"]}
    img = fast.get("se_image")
    return None if img is None else {"kind": "se", "map": np.asarray(img, float)}


def observed_offset_draws(n_dir: int = 4, seed: int = 0) -> list:
    """Each observed cross-instrument offset magnitude with n_dir random directions: [(dx_um, dy_um, magnitude, pair)]."""
    rng = np.random.default_rng(seed)
    out = []
    for rec in OBSERVED_OFFSETS_UM:
        mag = float(rec[1])
        for _ in range(n_dir):
            a = rng.uniform(0, 2 * np.pi)
            out.append((mag * math.cos(a), mag * math.sin(a), mag, rec[0]))
    return out


def lock_rate(st: Setup, kind: str, box_um: float, n: int = 40, seed: int = 0) -> dict:
    """How often one AFM box of side box_um, commanded at the center of the candidate tiles and landing at an
    unknown offset, is located to LOCK_TOL_UM by estimate_offset. Offsets: observed magnitudes, random
    directions; draws the replay cannot answer (box outside the recorded frame) are redrawn and counted."""
    ref = reg_reference(st, kind)
    if ref is None:
        return {"kind": kind, "box_um": box_um, "n": 0, "rate": float("nan"), "note": f"no {kind} reference on this field"}
    rng = np.random.default_rng(seed)
    mags = [float(r[1]) for r in OBSERVED_OFFSETS_UM]
    sp = SequentialPlanner(st.tiles, next(iter(requests_for(st.sample).values())), registration="scan_first",
                           reg_box_um=box_um, reg_reference=ref)
    act = sp._registration_action()
    ok, errs, unanswerable, tries = 0, [], 0, 0
    while len(errs) < n and tries < 20 * n:
        tries += 1
        a, mag = rng.uniform(0, 2 * np.pi), mags[rng.integers(len(mags))]
        dx, dy = mag * math.cos(a), mag * math.sin(a)
        tw = st.twin(positioning="unregistered", stage_offset_um=(dx, dy))
        ob = tw.measure(act)
        if ob.status != "ok":
            unanswerable += 1
            continue
        est = estimate_offset(ob, ref, st.tiles.px)
        e = math.hypot(est["dx_um"] - dx, est["dy_um"] - dy)
        errs.append(e)
        ok += int(e <= LOCK_TOL_UM)
    return {"kind": kind, "box_um": box_um, "n": len(errs), "rate": ok / max(len(errs), 1), "median_err_um": float(np.median(errs)) if errs else float("nan"),
            "unanswerable_draws": unanswerable, "box_time_s": float(st.model.afm_scan(act["w_um"])["time_s"])}


def lock_table(fields=None, n: int = 40, seed: int = 0) -> dict:
    fields = fields or FIELDS
    out = {}
    for s, f in fields:
        st = setup(s, f)
        for kind in ("bsd", "se"):
            for L in REG_SIZES_UM:
                out[f"{s}/{f}|{kind}|{L:g}"] = lock_rate(st, kind, L, n, seed)
    return out


def choose_reg_box(sample: str, field: str, kind: str, table: dict, fields=None, min_rate: float = 0.9) -> dict:
    """Registration box size for a field, from the OTHER fields' lock rates: the smallest size at which every
    other field with that reference locks at least min_rate of the time; the largest size if none does."""
    fields = fields or FIELDS
    others = [(s, f) for s, f in fields if (s, f) != (sample, field)]
    for L in REG_SIZES_UM:
        rates = [table[f"{s}/{f}|{kind}|{L:g}"]["rate"] for s, f in others if table[f"{s}/{f}|{kind}|{L:g}"]["n"] > 0]
        if rates and min(rates) >= min_rate:
            return {"box_um": L, "rule": f"smallest size with >= {min_rate:.0%} lock on each other field", "other_rates": rates}
    L = REG_SIZES_UM[-1]
    rates = [table[f"{s}/{f}|{kind}|{L:g}"]["rate"] for s, f in others if table[f"{s}/{f}|{kind}|{L:g}"]["n"] > 0]
    return {"box_um": L, "rule": f"no size reaches {min_rate:.0%} on every other field: largest size", "other_rates": rates}


def run_order_positioned(st: Setup, ev: Evaluator, order, twin: ReplayTwin, d_px, shift_px=(0, 0), m_find: int = M_FIND) -> dict:
    """A fixed order on a twin whose boxes land at commanded + d_px; commands corrected by shift_px. Hits are
    scored on the windows really measured. Boxes the replay cannot answer are skipped at no charge."""
    hits, n_ok, t0 = 0, 0, twin.clock_s
    res = (d_px[0] - shift_px[0], d_px[1] - shift_px[1])
    shift_um = (-shift_px[1] * st.tiles.px, -shift_px[0] * st.tiles.px)
    for i in order:
        ob = twin.measure(st.tiles.box_action(int(i), shift_um))
        if ob.status != "ok":
            continue
        n_ok += 1
        q = bool(ev.qual[int(i)]) if res == (0, 0) else ev.window_qualifies(int(i), res)
        hits += int(q)
        if hits >= m_find:
            return {"time_to_m_s": twin.clock_s, "sites_to_m": n_ok}
    return {"time_to_m_s": float("nan"), "sites_to_m": float("nan"), "n_ok": n_ok, "hits": hits}


def positioning_cell(st: Setup, text: str, draw: tuple, reg: dict, n_random: int = 200, seed: int = 0) -> dict:
    """One request, one hidden offset: unaware and registration-first, for the one-shot order and the sequential
    planner (full and shipping), plus random order unaware."""
    dx, dy, mag, pair = draw
    ev = Evaluator(st, text)
    px = st.tiles.px
    d_px = (int(round(dy / px)), int(round(dx / px)))
    n = len(st.tiles)
    answerable = np.array([ev.window_stats(i, d_px) is not None for i in range(n)])
    wq = np.array([bool(answerable[i]) and ev.window_qualifies(i, d_px) for i in range(n)])
    out = {"offset_um": mag, "pair": pair, "dx_um": dx, "dy_um": dy, "n_answerable_unaware": int(answerable.sum()),
           "n_qualifying_unaware": int(wq.sum()), "minutes": {}, "registration": {}}
    kw = dict(positioning="unregistered", stage_offset_um=(dx, dy))
    orders = ev.orders()
    if answerable.sum() >= 8 and wq.sum() >= M_FIND:
        out["minutes"]["oneshot|unaware"] = run_order_positioned(st, ev, orders["oneshot"], st.twin(**kw), d_px)["time_to_m_s"] / 60
        out["minutes"]["se_texture|unaware"] = run_order_positioned(st, ev, orders["se_texture"], st.twin(**kw), d_px)["time_to_m_s"] / 60
        rng = np.random.default_rng(seed)
        idx = np.flatnonzero(answerable)
        rs = []
        for _ in range(n_random):
            h = np.cumsum(wq[idx][rng.permutation(idx.size)])
            j = np.flatnonzero(h >= M_FIND)
            rs.append(j[0] + 1 if j.size else np.nan)
        out["minutes"]["random|unaware"] = float(np.nanmedian(rs)) * ev.t_site / 60
        for pol in ("seq_lookahead", "seq_shipping"):
            tw = st.twin(**kw)
            r = run_sequential(st, ev, make_planner(st, text, pol, None, tw), tw, record_curve=False, d_px=d_px)
            out["minutes"][f"{pol}|unaware"] = r["time_to_m_s"] / 60
    else:
        out["unaware_not_replayable"] = "fewer than 8 answerable landed windows or fewer than 3 qualifying"
    for pol, kind in (("seq_lookahead", "bsd"), ("seq_shipping", "se")):
        if st.tiles.B is None and kind == "bsd":
            kind = "se"
        ref = reg_reference(st, kind)
        box = reg[kind]["box_um"]
        tw = st.twin(**kw)
        sp = make_planner(st, text, pol, None, tw, registration="scan_first", reg_box_um=box, reg_reference=ref)
        r = run_sequential(st, ev, sp, tw, record_curve=False, d_px=d_px)
        rr = sp.reg_report or {}
        if not rr.get("locked", False):
            out["registration"][pol] = {"replayable": False, "note": rr.get("note", "registration box had no data")}
            continue
        err = math.hypot(rr["dx_um"] - dx, rr["dy_um"] - dy)
        out["registration"][pol] = {"replayable": True, "kind": kind, "box_um": box, "err_um": err, "good": bool(err <= LOCK_TOL_UM),
                                    "peak_ncc": rr.get("peak_ncc"), "reg_box_min": float(tw.log[0]["time_s"]) / 60 if tw.log else None,
                                    "tiles_from_box": len(sp.history[0].get("tiles_from_registration_box", [])) if sp.history else 0}
        out["minutes"][f"{pol}|registration_first"] = r["time_to_m_s"] / 60
        if pol == "seq_lookahead" or st.tiles.B is None:
            # the one-shot order after the same registration scan (it uses the offset, not the box's data)
            tw2 = st.twin(**kw)
            sp2 = make_planner(st, text, pol, None, tw2, registration="scan_first", reg_box_um=box, reg_reference=ref)
            step = sp2.plan()
            sp2.update(step["action"], tw2.measure(step["action"]))
            r2 = run_order_positioned(st, ev, orders["oneshot"], tw2, d_px, sp2.shift_px)
            out["minutes"]["oneshot|registration_first"] = r2["time_to_m_s"] / 60
    return out


# =============================================================================== block jackknife

def jackknife_cell(st: Setup, text: str, exclude_dominant: bool = False,
                   policies=("seq_lookahead", "seq_greedy", "seq_shipping")) -> dict:
    """Delete one 2 x 2-tile block at a time and rerun every deterministic policy. Returns the leave-one-out
    minutes per policy (list over blocks)."""
    out = {}
    for keep in jackknife_blocks(st):
        sub = st.subset(keep)
        r = evaluate_once(sub, text, exclude_dominant=exclude_dominant, policies=policies, curves=False, n_random=200)
        for k, v in r.get("minutes", {}).items():
            out.setdefault(k, []).append(v)
        if "skipped" in r:
            out.setdefault("_skipped", []).append(1)
    return out


def jackknife_se(a, b=None) -> dict:
    """Jackknife standard error of mean(a) (or of the paired difference a - b) from leave-one-block-out values."""
    a = np.asarray(a, float)
    d = a if b is None else a - np.asarray(b, float)
    d = d[np.isfinite(d)]
    g = d.size
    if g < 3:
        return {"se": float("nan"), "n_blocks": int(g)}
    return {"se": float(math.sqrt((g - 1) / g * np.sum((d - d.mean()) ** 2))), "n_blocks": int(g), "loo_mean": float(d.mean())}


# =============================================================================== tasks for the driver (picklable)

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def task_main(args) -> dict:
    """(sample, field, request key, offset, exclude_dominant) -> free + charged results of every policy."""
    s, f, q, off, excl = args
    st = setup(s, f, tuple(off))
    text = requests_for(s)[q]
    free = evaluate_once(st, text, exclude_dominant=excl, curves=True)
    charged = evaluate_charged(st, text, free, exclude_dominant=excl)
    if tuple(off) != (0.0, 0.0) or excl:
        for pol in free["extra"]:
            if isinstance(free["extra"][pol], dict):
                free["extra"][pol].pop("trace", None)
    return jsonable({"sample": s, "field": f, "request": q, "text": text, "offset": list(off), "exclude_dominant": excl,
                     "free": free, "charged": charged})


def task_jackknife(args) -> dict:
    s, f, q, off, excl = args
    st = setup(s, f, tuple(off))
    return jsonable({"sample": s, "field": f, "request": q, "offset": list(off), "exclude_dominant": excl,
                     "loo_minutes": jackknife_cell(st, requests_for(s)[q], excl)})


def task_lock(args) -> dict:
    s, f, kind, L, n = args
    return jsonable({"key": f"{s}/{f}|{kind}|{L:g}", "value": lock_rate(setup(s, f), kind, L, n)})


def task_position(args) -> dict:
    s, f, q, draw, reg = args
    st = setup(s, f)
    return jsonable({"sample": s, "field": f, "request": q, **positioning_cell(st, requests_for(s)[q], tuple(draw), reg)})
