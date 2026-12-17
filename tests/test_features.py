"""Synthetic tests for fimi.features (no data/ access, a few seconds)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fimi import features as F
from fimi.io import Channel


# ----------------------------------------------------------------------------- likelihoods

def test_lr_shape():
    assert F.lr_from_z(0.0) < 0.5                       # no signal argues against an effect
    assert F.lr_from_z(5.0) > 10                         # strong signal argues for it
    zs = np.linspace(1 / F.LAMBDA_Z, 6, 25)            # log LR = const - z / lambda + z^2 / 2: minimum at 1/lambda
    lrs = [F.lr_from_z(z) for z in zs]
    assert all(b >= a - 1e-12 for a, b in zip(lrs, lrs[1:]))
    assert F.lr_from_z(30.0) <= math.exp(F.ITEM_CLIP[1]) + 1e-9


def test_unresolved_silence_is_not_evidence():
    assert F.lr_from_z(0.0, resolvable=False) == 1.0
    assert F.lr_from_z(5.0, resolvable=False) > 10      # a difference it does see still counts


def test_look_elsewhere():
    assert F.sidak_z(3.0, 1) == 3.0
    assert F.sidak_z(3.0, 8) < F.sidak_z(3.0, 2) < 3.0
    assert F.lr_from_z(3.0, n=8, one_sided=True) < F.lr_from_z(3.0, one_sided=True)
    assert F.lr_from_z(-2.0, one_sided=True) == F.lr_from_z(0.0)


def test_sidak_no_underflow_at_large_z():
    """Regression (docs/findings/verification.md problem 8): the plain form underflowed for z > 37.5
    (p_single -> 0, z -> inf) and the LR collapsed to the 0.1 floor for 132 wire rows."""
    from scipy.stats import norm
    for n in (2, 7, 30):
        zs = [5.0, 20.0, 37.0, 37.6, 38.0, 40.0, 60.0, 120.0, 1e3]
        out = [F.sidak_z(z, n) for z in zs]
        assert all(np.isfinite(out)), out
        assert all(b > a for a, b in zip(out, out[1:])), out            # strictly increasing in z
        for z, s in zip(zs, out):
            assert s < z                                                  # a family max is weaker evidence ...
            assert z - s < math.sqrt(2 * math.log(n)) + 0.5               # ... but not by more than ~sqrt(2 ln n)
        # matches the exact formula where that is representable
        p = norm.sf(5.0)
        assert F.sidak_z(5.0, n) == pytest.approx(norm.isf(1 - (1 - p) ** n), rel=1e-6)
        # one-sided LR at a huge z sits at the upper item clip, never at the floor
        for z in (37.6, 40.0, 120.0):
            assert F.lr_from_z(z, n, one_sided=True) == pytest.approx(math.exp(F.ITEM_CLIP[1]))
            assert F.lr_from_z(z, n, one_sided=False) == pytest.approx(math.exp(F.ITEM_CLIP[1]))
    # two-sided
    assert np.isfinite(F.sidak_z(-50.0, 5, one_sided=False)) and F.sidak_z(-50.0, 5, one_sided=False) > 40
    # monotone LR over the whole range, through the old cliff
    zs = np.linspace(2, 200, 400)
    lrs = [F.lr_from_z(z, 7, one_sided=True) for z in zs]
    assert all(b >= a - 1e-12 for a, b in zip(lrs, lrs[1:]))


def test_overlapping_line_cannot_establish_composition_alone():
    """Wire: Ta L-alpha sits 98 eV from Cu K-alpha, so a Ta 'new element' alone is capped and flagged."""
    row = {"in_eds": True, "resolvable_eds": True, "eds_minor_z": json.dumps({"Ta": 40.0, "Sn": 0.5}),
           "eds_contrast": np.nan}
    its = [it for it in F.evidence_items(row, "wire") if it["item"] == "eds_new_element"]
    assert its and its[0]["lr"] <= F.OVERLAP_LR_CAP + 1e-9 and its[0]["flag"] == "Ta_overlap"
    # with a non-overlapping line that is strong, that line is used at full strength
    row["eds_minor_z"] = json.dumps({"Ta": 40.0, "Sn": 12.0})
    its = [it for it in F.evidence_items(row, "wire") if it["item"] == "eds_new_element"]
    assert "Sn" in its[0]["note"] and its[0]["lr"] > F.OVERLAP_LR_CAP and its[0]["flag"] is None
    # brass is not affected
    row["eds_minor_z"] = json.dumps({"Ta": 40.0})
    its = [it for it in F.evidence_items(row, "brass") if it["item"] == "eds_new_element"]
    assert its[0]["lr"] > F.OVERLAP_LR_CAP


def test_single_minor_line_verdict_is_flagged():
    """Wire (vendor-normalized EDS maps): a composition verdict carried by one minor line alone (here Sn)
    keeps its verdict but is flagged low-confidence; the same evidence on brass (count-based maps) is not."""
    def r(sample):
        return _row(sample=sample, in_eds=True, resolvable_eds=True, eds_contrast=np.nan,
                    eds_minor_z=json.dumps({"Ta": 0.2, "Sn": 30.0} if sample == "wire" else {"Mn": 30.0}))
    out = F.infer(pd.DataFrame([r("wire"), r("brass")]))
    w, b = out.iloc[0], out.iloc[1]
    assert w["contrast_cause"] in ("composition", "both") and "single_minor_line" in w["verdict_flag"]
    assert "Sn" in w["verdict_flag"]
    assert b["contrast_cause"] in ("composition", "both") and "single_minor_line" not in b["verdict_flag"]
    # a negligible second item (effective LR < SUPPORT_LR_MIN) does not count as support
    weak = dict(r("wire"), eds_contrast=0.002, eds_contrast_sigma=0.02, eds_contrast_quantity="Nb/(Nb+Cu)")
    o = F.infer(pd.DataFrame([weak])).iloc[0]
    assert o["contrast_cause"] in ("composition", "both") and "single_minor_line" in o["verdict_flag"]


def test_atomic_csv_keeps_existing_columns(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({"a": [1, 2], "old": [3, 4]}).to_csv(p, index=False)
    F.write_csv_atomic(pd.DataFrame({"a": [5, 6], "new": [7, 8]}), p)
    d = pd.read_csv(p)
    assert list(d.columns) == ["a", "new", "old"] and d["a"].tolist() == [5, 6]
    assert not list(tmp_path.glob("*.tmp-*"))


# ----------------------------------------------------------------------------- inference on rows

def _row(**kw):
    base = {"sample": "brass", "kind": "x", "in_afm": False, "in_eds": False, "in_bsd": False,
            "resolvable_afm": False, "resolvable_eds": False, "resolvable_bsd": False,
            "minor_axis_um": 1.0, "res_needed_afm_um": 0.2, "res_needed_eds_um": 1.5, "res_needed_bsd_um": 0.3}
    base.update(kw)
    return base


PIT = _row(in_afm=True, resolvable_afm=True, afm_relief_mean_nm=-400.0, afm_relief_sigma_nm=5.0, afm_height_nm=-450,
           in_eds=True, resolvable_eds=True, eds_contrast=0.0005, eds_contrast_sigma=0.002,
           eds_contrast_quantity="Zn K fraction", eds_minor_z=json.dumps({"Pb": 0.3, "Mn": -0.5, "S": 0.1, "Fe": 0.2}),
           eds_yield_change=-0.12, eds_yield_sigma=0.01)
PATCH = _row(in_afm=True, resolvable_afm=True, afm_relief_mean_nm=0.3, afm_relief_sigma_nm=0.8, afm_height_nm=1.0,
             in_eds=True, resolvable_eds=True, eds_contrast=0.06, eds_contrast_sigma=0.002,
             eds_contrast_quantity="Zn K fraction", eds_minor_z=json.dumps({"Pb": 0.3, "Mn": 0.1}))
BOTH = dict(PATCH, afm_relief_mean_nm=-80.0, afm_relief_sigma_nm=2.0, afm_height_nm=-120)
NOTHING = _row()


def _infer(*rows, **kw):
    return F.infer(pd.DataFrame(list(rows)), **kw)


def test_verdicts():
    df = _infer(PIT, PATCH, BOTH, NOTHING)
    assert list(df.contrast_cause) == ["topography", "composition", "both", "undetermined"]
    assert df.confidence.iloc[0] > 0.6 and df.confidence.iloc[1] > 0.6
    p = df[["p_topography", "p_composition", "p_both", "p_undetermined"]].sum(axis=1)
    assert np.allclose(p, 1.0)
    for e in df.evidence:
        assert isinstance(json.loads(e), list)


def test_cannot_say_vs_says_no():
    # EDS covers a feature but cannot resolve it: no ratio item, flagged as "cannot resolve"
    small = dict(PATCH, resolvable_eds=False, eds_contrast=0.0)
    items = {it["item"] for it in F.evidence_items(small, "brass")}
    assert "eds_ratio" not in items
    ev = json.loads(_infer(small).evidence.iloc[0])
    assert any("cannot resolve" in l for l in ev)
    # resolved and flat: EDS says "no difference", which lowers P_C below the uninformed 0.5
    flat = dict(PATCH, eds_contrast=0.0)
    assert _infer(flat).p_C.iloc[0] < 0.5
    assert _infer(small).p_C.iloc[0] >= 0.5 - 1e-9


def test_ablation_removes_items():
    full = _infer(PIT)
    no_afm = _infer(PIT, drop=("afm",))
    assert full.p_T.iloc[0] > 0.95
    assert no_afm.p_T.iloc[0] < full.p_T.iloc[0]
    assert "withheld: afm" in json.loads(no_afm.evidence.iloc[0])[-1]


# ----------------------------------------------------------------------------- geometry and labels

def test_geometry_orientation():
    shape = (60, 60)
    bar = np.zeros(shape, bool); bar[30, 10:50] = True; bar[31, 10:50] = True
    g = F._geometry(np.flatnonzero(bar), shape, 0.1)
    assert abs(g["orientation_deg"]) < 1 and g["elongation"] > 5
    assert g["area_um2"] == pytest.approx(80 * 0.01)
    vert = bar.T
    assert abs(abs(F._geometry(np.flatnonzero(vert), shape, 0.1)["orientation_deg"]) - 90) < 1
    diag = np.zeros(shape, bool)
    for i in range(40):
        diag[50 - i, 10 + i] = True                       # up and to the right in the displayed image
    assert F._geometry(np.flatnonzero(diag), shape, 0.1)["orientation_deg"] == pytest.approx(45, abs=2)


def test_paint_discrete_over_region():
    region = F.Feature(np.arange(0, 100), "region", [])
    disc = F.Feature(np.arange(40, 50), "discrete", [])
    lab = F.paint((10, 10), [region, disc])
    assert lab.dtype == np.int32
    assert (lab.ravel()[40:50] == 2).all() and (lab.ravel()[:40] == 1).all()


# ----------------------------------------------------------------------------- end to end on a synthetic stack

def _channel(arr, extent):
    ch = Channel("brass", "main", "se", "se", Path("/nonexistent.npy"), extent=extent)
    ch.__dict__["data"] = arr
    return ch


def _synthetic_stack():
    rng = np.random.default_rng(0)
    n, px = 240, 0.05
    yy, xx = np.mgrid[:n, :n]
    pit = (yy - 70) ** 2 + (xx - 70) ** 2 <= 12 ** 2         # 1.2 um wide pit: dark in SE, 150 nm deep
    patch = (yy - 170) ** 2 + (xx - 160) ** 2 <= 12 ** 2     # flat bright patch: SE only
    se = 1.0 + 0.01 * rng.standard_normal((n, n)) - 0.25 * pit + 0.25 * patch
    h = 0.0015 * rng.standard_normal((n, n)) - 0.15 * pit
    work = _channel(se, (0.0, (n - 1) * px, 0.0, (n - 1) * px))
    from fimi.afm import local_roughness
    maps = {"se": se, "afm_height": h, "afm_sigma": np.full((n, n), 0.0015), "afm_valid": np.ones((n, n)),
            "afm_sq": local_roughness(h, px, 1.0), "afm_slope_deg": np.zeros((n, n))}
    st = F.Stack("brass", "main", work, work, 1, px, maps, {"afm": np.ones((n, n), bool)},
                 {"se": 0.06, "afm": 0.2, "eds": 0.9, "bsd": 0.3, "bsd_sum": 0.15}, {"se": 0.0, "afm": 0.02},
                 {}, {})
    return st, pit, patch


def test_end_to_end_synthetic():
    st, pit, patch = _synthetic_stack()
    feats, lab = F.detect(st)
    assert len(feats) >= 2
    meas = F.measure(st, feats, lab)
    df = F.infer(F.assemble(st, feats, meas))
    ip = lab[70, 70] - 1
    iq = lab[170, 160] - 1
    assert ip >= 0 and iq >= 0 and ip != iq
    rp, rq = df.iloc[ip], df.iloc[iq]
    assert rp.afm_relief_mean_nm < -100                      # the pit is found deep
    assert abs(rq.afm_relief_mean_nm) < 5                    # the patch is flat
    assert rp.contrast_cause == "topography"                 # relief established, composition not testable
    assert rq.contrast_cause == "undetermined"               # flat and no composition channel: cannot say
    assert rq.p_T < 0.2
    for c in F.CONTRACT_COLUMNS:
        assert c in df.columns


# ----------------------------------------------------------------------------- roughness windows at the data edge

def test_sq_map_blanks_windows_that_reach_past_the_data_edge():
    """A registered map need not reach the array border. local_roughness fills the missing pixels with
    the median, so windows that straddle the data edge report a step that is not on the sample."""
    from fimi.afm import local_roughness
    rng = np.random.default_rng(0)
    n, px = 200, 0.04                                   # 1 um window = 25 px, half window = 12 px
    h = 0.002 * rng.standard_normal((n, n)) + 0.100     # flat film 100 nm above the map median that fills the gap
    h[:, 100:] -= 0.100
    h[:, :11] = np.nan                                  # data start at column 11
    naive = np.where(np.isfinite(h), local_roughness(h, px, 1.0), np.nan)
    sq = F.sq_map(h, px, 1.0)
    assert np.nanmedian(naive[40:160, 12:20]) > 10 * 0.002          # the artifact this guards against
    assert np.isnan(sq[:, :23]).all()                               # 11 + 12: windows cut by the data edge
    assert np.isfinite(sq[40:160, 23:80]).all()
    assert np.nanmax(sq[40:160, 23:80]) < 0.004                     # flat film: Sq at the noise level
    inner = np.isfinite(sq)
    np.testing.assert_allclose(sq[inner], naive[inner])             # unchanged where the window is inside the data
    one = h.copy()
    one[100, 60] = np.nan                                           # one missing pixel is not an edge
    assert np.isfinite(F.sq_map(one, px, 1.0)[95:106, 55:66]).sum() == 120


def test_feature_cut_by_data_edge_gets_no_edge_roughness():
    st, pit, patch = _synthetic_stack()
    h = st.maps["afm_height"]
    st.maps["bsd_height"] = h.copy()
    st.maps["bsd_height"][:, :64] = np.nan              # BSD data end inside the pit (columns 58-82)
    for k in ("bsd_contrast", "bsd_sum_pred", "bsd_slope", "bsd_E_slope", "bsd_E_total", "bsd_hard"):
        st.maps[k] = np.where(np.isfinite(st.maps["bsd_height"]), 0.0, np.nan)
    st.maps["bsd_height_sigma"] = np.full(h.shape, 0.002)
    st.cover["bsd"] = np.isfinite(st.maps["bsd_height"])
    st.reg["bsd"] = 0.02
    st.info["bsd"] = {"contrast_noise_per_px": 0.01, "slope_noise_per_px": 0.01, "gain_rel_sigma": 0.1}
    feats, lab = F.detect(st)
    df = F.assemble(st, feats, F.measure(st, feats, lab))
    rp, rq = df.iloc[lab[70, 70] - 1], df.iloc[lab[170, 160] - 1]
    assert rp.in_bsd and rp.bsd_edge_dist_um == 0 and rp.bsd_coverage < 1     # the pit crosses the BSD edge
    assert rq.bsd_edge_dist_um > 1.0 and rq.bsd_sq_coverage == 1 and np.isfinite(rq.bsd_sq_nm)   # the patch is well inside
    assert rq.border_dist_um > 1.0
    # the pit's Sq comes only from windows inside the BSD data; the windows cut by the data edge are left out
    w = max(3, int(round(F.SQ_WINDOW_UM / st.px)) | 1)
    cols = np.nonzero((lab == rp.label_value).any(0))[0]
    assert 0 < rp.bsd_sq_coverage < 0.6
    used = np.isfinite(st.maps["bsd_sq"]) & (lab == rp.label_value)
    assert used.any() and np.nonzero(used.any(0))[0].min() == 64 + w // 2 and cols.min() < 64
    assert rp.bsd_sq_nm == pytest.approx(np.median(st.maps["bsd_sq"][used]) * 1e3)


# ----------------------------------------------------------------------------- a point inside the mask

def _pix(mask):
    return np.flatnonzero(mask.ravel())


def test_inner_point_is_inside_ring_branched_and_two_part_masks():
    yy, xx = np.mgrid[:80, :80]
    r = np.hypot(yy - 40, xx - 40)
    ring = (r >= 14) & (r <= 20)                                       # centroid in the hole
    L = np.zeros((80, 80), bool); L[10:70, 10:16] = True; L[64:70, 10:70] = True      # centroid off the arms
    two = np.zeros((80, 80), bool); two[5:25, 5:25] = True; two[50:75, 50:75] = True   # centroid between the parts
    for m in (ring, L, two):
        rr, cc = np.nonzero(m)
        assert not m[int(round(rr.mean())), int(round(cc.mean()))]     # the centroid is outside each mask
        pr, pc, rad = F.inner_point(_pix(m), m.shape)
        assert m[pr, pc] and rad >= 3                                  # the site point is inside, away from the edge
    assert 50 <= F.inner_point(_pix(two), two.shape)[0] < 75           # in the larger part
    # a convex blob: the site point is the center
    disc = r <= 10
    assert F.inner_point(_pix(disc), disc.shape)[:2] == (40, 40)
    # a mask on the array border: the border counts as an edge
    edge = np.zeros((40, 40), bool); edge[:, :9] = True
    assert F.inner_point(_pix(edge), edge.shape)[1] == 4


def test_table_site_point_is_inside_every_mask():
    st, pit, patch = _synthetic_stack()
    ring = (np.hypot(*(np.mgrid[:240, :240] - np.array([120, 60])[:, None, None])) >= 10) & \
           (np.hypot(*(np.mgrid[:240, :240] - np.array([120, 60])[:, None, None])) <= 16)
    feats, lab = F.detect(st)
    feats.append(F.Feature(_pix(ring), "discrete", [F.Cand("se", "se", 0, 1, _pix(ring), 0.2, 9.0)], "spot"))
    lab = F.paint(st.shape, feats)
    df = F.assemble(st, feats, F.measure(st, feats, lab))
    for i, r in df.iterrows():
        c, rw = st.work.world_to_pixel(r.site_x_um, r.site_y_um)
        assert lab[int(round(float(rw))), int(round(float(c)))] == i + 1, r.feature_id
    rr = df.iloc[-1]
    assert not rr.centroid_in_mask and df.iloc[lab[70, 70] - 1].centroid_in_mask
    c, rw = st.work.world_to_pixel(rr.cx_um, rr.cy_um)                 # the true centroid is still in the table
    assert abs(float(rw) - 120) < 0.5 and abs(float(c) - 60) < 0.5


_REAL = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "60um")]


@pytest.mark.skipif(not (F.ROOT / "data").exists() or not all((F.OUT / f"{s}_{f}.csv").exists() for s, f in _REAL),
                    reason="sponsor data or feature tables missing")
def test_real_tables_site_points_and_edge_columns():
    from fimi.io import load_sample
    n_out = 0
    for s, f in _REAL:
        df, lab = F.load_features(s, f)
        if "site_x_um" not in df:
            pytest.skip("feature tables predate the site-point columns: run scripts/run_features.py")
        ref = load_sample(s)[F.REFERENCE[(s, f)]]
        for xc, yc, inside in (("site_x_um", "site_y_um", True), ("cx_um", "cy_um", False)):
            c, r = ref.world_to_pixel(df[xc].to_numpy(), df[yc].to_numpy())
            hit = lab[np.rint(r).astype(int), np.rint(c).astype(int)] == df.label_value.to_numpy()
            if inside:
                assert hit.all(), (s, f, df.feature_id[~hit].tolist())      # every site point is on its own mask
            else:
                assert (hit == df.centroid_in_mask.to_numpy(bool)).all()     # the centroid is not, and the table says so
                n_out += int((~hit).sum())
        assert (df.border_dist_um >= 0).all()
        if (s, f) != ("wire", "60um"):
            assert df.loc[df.in_bsd, "bsd_edge_dist_um"].notna().all()
    assert n_out > 0                                                   # the reason the site point exists
    fine, _ = F.load_features("polymer", "fine")
    sliver = fine.set_index("feature_id").loc["polymer_fine_0009"]
    assert sliver.bsd_edge_dist_um == 0 and sliver.bsd_coverage < 0.9 and sliver.bsd_sq_coverage < 0.5
