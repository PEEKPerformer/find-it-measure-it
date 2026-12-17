"""Fast tests for fimi.planner on the synthetic fixture (no data access)."""
import math

import numpy as np
import pandas as pd
import pytest

from fimi import planner as P
from fimi.query import parse


@pytest.fixture
def table():
    return P.synthetic_features("brass", "main", n=40, seed=1)


@pytest.fixture
def im():
    return P.default_instrument_model("brass")


def test_fixture_has_contract_columns(table):
    assert set(P.CONTRACT_COLUMNS) <= set(table.columns)


def test_afm_timing_from_metadata_values(im):
    # the recorded frame: 500 lines at 0.5 Hz = 16.7 min
    assert abs(im.afm["contact"].frame_time_s - 1000) < 1e-6
    d = im.afm_scan(5.0)
    # f = v / (2 W) = 24 / 10 = 2.4 Hz, capped at 2 Hz; lines = 5 / 0.048 = 105 + 21 overscan
    assert d["line_rate_hz"] == pytest.approx(2.0)
    assert d["lines"] == math.ceil(5.0 / im.afm["contact"].pixel_um)
    assert d["time_s"] == pytest.approx((d["lines"] + d["overscan_lines"]) / 2.0 + P.A("afm_site_overhead_s"))
    big = im.afm_scan(24.0128)
    assert big["line_rate_hz"] == pytest.approx(0.5, rel=1e-3)   # recorded tip speed -> recorded line rate
    assert im.eds_point()["time_s"] == pytest.approx(25.04 + P.A("eds_point_overhead_s"))
    assert im.eds_map(4.49)["pixels"] == 10


def test_find_probabilities_and_ranking(table):
    spec = parse("Find Cu-rich regions with notable surface relief and recommend where to measure roughness")
    fr = P.find(spec, table, sample="brass", field="main")
    t = fr.table
    assert t["p_match"].between(0, 1).all()
    assert (np.diff(t["p_match"].to_numpy()) <= 1e-12).all()       # ranked by P(match)
    # P(match) is the product of the two required criteria
    np.testing.assert_allclose(t["p_match"], t["p_c0"] * t["p_c1"])
    # the relief threshold is the 75th percentile of the best estimates
    th = fr.thresholds["c1"]["value"][0]
    assert th == pytest.approx(np.quantile(t["value_c1"], 0.75))
    # AFM is preferred over BSD where present
    src = t.set_index("feature_id")["source_c1"]
    inafm = t.set_index("feature_id")["in_afm"] > 0
    assert (src[inafm] == "AFM").all() and (src[~inafm] == "BSD").all()


def test_small_features_get_eds_flag_and_shrink(table):
    spec = parse("Cu-rich particles on brass")
    fr = P.find(spec, table, sample="brass")
    small = fr.table[fr.table["resolvable_eds"] == 0]
    assert len(small)
    assert small["flags"].str.contains("EDS resolvable size").all()


def test_missing_evidence_uses_prior(table):
    t = table.copy()
    t["bsd_sq_nm"] = np.nan
    t["afm_sq_nm"] = np.nan
    spec = parse("roughest areas on brass")
    fr = P.find(spec, t, sample="brass")
    q = [c for c in spec.criteria if c.quantity == "roughness"][0]
    k = [k for k, c, _ in fr.criteria if c is q][0]
    np.testing.assert_allclose(fr.table[f"p_{k}"], 1 - q.value)


def test_coverage_constraint(table):
    fr = P.find(parse("rough areas on brass outside the existing AFM scan"), table, sample="brass")
    assert (fr.table.loc[fr.table["in_afm"] > 0, "p_match"] == 0).all()


def test_recommend_respects_budget_and_padding(table, im):
    spec = parse("Find Cu-rich regions with notable surface relief and recommend where to measure roughness, 10 minutes")
    fr = P.find(spec, table, sample="brass")
    plan = P.recommend(spec, fr, model=im, request="test")
    assert plan.total_time_s <= 600 + 1e-6
    assert plan.actions
    for a in plan.actions:
        assert a.kind == "afm_scan"
        assert a.pad_um == pytest.approx(P.A("k_sigma_pad") * a.reg_sigma_um)
        assert a.time_s > P.A("afm_site_overhead_s")
        assert a.why
    # objective = sum of per-(feature, channel) maxima over selected actions
    best = {}
    for a in plan.actions:
        for k, v in a.values.items():
            best[k] = max(best.get(k, 0), v)
    assert plan.objective_bits == pytest.approx(sum(best.values()))


def test_no_remeasure_of_afm_covered_features(im):
    t = P.synthetic_features("brass", "main", n=30, seed=3)
    spec = parse("roughest areas on brass, plan AFM roughness scans")
    fr = P.find(spec, t, sample="brass")
    plan = P.recommend(spec, fr, model=im, budget_min=60)
    inafm = set(t.loc[t["in_afm"] > 0, "feature_id"])
    for a in plan.actions:
        for (fid, ch), v in a.values.items():
            if fid in inafm and ch == "goal":
                assert v == 0 or v < 1e-6


def test_one_box_can_serve_several_features(im):
    rows = P.synthetic_features("brass", "main", n=4, seed=0)
    for i, (x, y) in enumerate([(10, 10), (11, 10.5), (10.5, 11.2), (24, 24)]):
        rows.loc[i, ["cx_um", "cy_um", "bbox_x0_um", "bbox_x1_um", "bbox_y0_um", "bbox_y1_um"]] = \
            [x, y, x - 0.2, x + 0.2, y - 0.2, y + 0.2]
    rows["in_afm"] = 0.0
    rows["afm_sq_nm"] = np.nan
    rows["bsd_sq_nm"] = [20.0, 21.0, 22.0, 1.0]
    rows["bsd_sq_sigma_nm"] = 5.0
    spec = parse("areas on brass with Sq above 5 nm, recommend AFM roughness scans, 3 minutes")
    fr = P.find(spec, rows, sample="brass")
    plan = P.recommend(spec, fr, model=im)
    assert len(plan.actions) == 1
    assert len(plan.actions[0].features) >= 3


def test_max_sites(table, im):
    spec = parse("rough Cu-rich areas, roughness scans, max 2 sites, 60 minutes")
    plan = P.recommend(spec, P.find(spec, table, sample="brass"), model=im)
    assert len(plan.actions) <= 2


def test_composition_goal_plans_eds(table, im):
    spec = parse("Confirm by EDS which particles on brass are Zn-rich, 5 minutes")
    plan = P.recommend(spec, P.find(spec, table, sample="brass"), model=im)
    assert plan.actions and all(a.kind in ("eds_point", "eds_map") for a in plan.actions)


def test_clarification_spec_is_rejected(table):
    with pytest.raises(ValueError):
        P.find(parse("tell me a joke"), table)


def test_hide_and_truth_tables(table):
    h = P.hide_afm(table)
    assert h["afm_sq_nm"].isna().all() and (h["in_afm"] == 0).all()
    tr = P.truth_table(table)
    m = table["afm_sq_nm"].notna()
    np.testing.assert_allclose(tr.loc[m, "bsd_sq_nm"], table.loc[m, "afm_sq_nm"])


def test_report_markdown_renders(table, im):
    spec = parse("Find Cu-rich regions with notable surface relief and recommend where to measure roughness")
    fr = P.find(spec, table, sample="brass")
    plan = P.recommend(spec, fr, model=im, request="sponsor")
    md = P.report_markdown(plan, fr)
    assert "## Plan" in md and "Assumptions not in the metadata" in md
    d = plan.to_dict()
    assert d["actions"] and d["request"] == "sponsor"


def test_fused_lines_action_from_fusion_curve(table):
    im = P.default_instrument_model("brass")
    im.fusion["main"] = {"curve": [(0, 0, 10.0), (1, 2, 7.0), (3, 6, 5.6), (6, 12, 4.3), (12, 24, 3.8), (16, 32, 3.9)],
                         "afm_only": [(6, 12, 9.8)], "line_period_s": 2.0, "full_frame_time_s": 880.0}
    d = im.afm_fused("main", 6.0)
    assert d["n_lines"] == 6 and d["rms_nm"] == pytest.approx(4.3)        # knee: within 15 % of the best (3.8)
    assert d["time_s"] == pytest.approx(7 / d["line_rate_hz"] + P.A("afm_site_overhead_s"))
    t = table.copy()
    t["in_afm"] = 0.0
    for c in ("afm_sq_nm", "afm_height_nm"):
        t[c] = np.nan
    spec = parse("Plan AFM line profiles to measure the step height of brass areas with notable relief, 30 minutes")
    plan = P.recommend(spec, P.find(spec, t, sample="brass"), model=im)
    kinds = {a.kind for a in plan.actions}
    assert "afm_fused" in kinds
    a = next(a for a in plan.actions if a.kind == "afm_fused")
    assert "fused" in a.label() and "BSD" in a.why


# ----------------------------------------------------------------------------- AFM leakage (audit fix 2026-12)

HIDDEN_QUERIES = [
    "Find the roughest areas (highest Sq at the 1 um scale) and recommend AFM roughness scans",
    "Find areas with notable surface relief and plan AFM scans there",
    "Find the smoothest areas for a reference roughness scan",
    "Find Cu-rich regions with notable surface relief and recommend where to measure roughness",
    "Find pits deeper than 50 nm",
]


def _site_like(table, seed=0):
    rng = np.random.default_rng(seed)
    t = table.copy()
    n = len(t)
    t["feature_id"] = [f"T{i:03d}" for i in range(n)]
    t["kind"] = "site"
    t["tile_row"], t["tile_col"] = np.arange(n) // 7, np.arange(n) % 7
    t["scan_footprint_frac"] = np.where(np.arange(n) % 5 == 0, 0.5, 1.0)
    t["bsd_frac"] = 1.0
    t["afm_frac"] = rng.uniform(0, 1, n)
    for c in ("afm_relief_nm", "afm_relief_sigma_nm", "afm_depth_nm", "afm_sq_full_nm", "afm_relief_full_nm"):
        t[c] = rng.uniform(1, 100, n)
    for c in ("bsd_relief_nm", "bsd_depth_nm"):
        t[c] = rng.uniform(1, 100, n)
        t[c.replace("_nm", "_sigma_nm")] = 5.0
    return t


def _perturb_afm(t, seed):
    rng = np.random.default_rng(seed)
    t = t.copy()
    for c in P.afm_derived_columns(t):
        if pd.api.types.is_numeric_dtype(t[c]):
            t[c] = rng.uniform(-1e3, 1e3, len(t))
        else:
            t[c] = [f"junk{rng.integers(9)}" for _ in range(len(t))]
    return t


def test_hidden_ranking_ignores_every_afm_derived_column(table):
    """Fails if any AFM-derived column (afm_*, afm_frac, in_afm, FIRE mechanics, AFM-informed contrast-cause
    columns) can change a ranking made with hide=True."""
    for t in (table, _site_like(table)):
        for text in HIDDEN_QUERIES:
            spec = parse(text)
            if spec.clarification_needed:
                continue
            a = P.find(spec, t, sample="brass", hide=True).table
            for seed in (1, 2):
                b = P.find(spec, _perturb_afm(t, seed), sample="brass", hide=True).table
                assert a["feature_id"].tolist() == b["feature_id"].tolist(), text
                np.testing.assert_allclose(a["p_match"], b["p_match"])
    h = P.hide_afm(_perturb_afm(_site_like(table), 3))
    for c in P.afm_derived_columns(h):
        if c in ("in_afm", "resolvable_afm"):
            assert (h[c] == 0).all()
        else:
            assert h[c].isna().all(), c
    assert "afm_frac" in P.afm_derived_columns(h)
    assert "scan_footprint_frac" not in P.afm_derived_columns(h)     # geometry, kept


def test_retrospective_selection_and_ranking_use_no_afm(table):
    """Evaluation tiles are chosen by scan geometry and BSD validity only; the hidden ranking of those
    tiles is the same whatever the AFM columns hold."""
    t = _site_like(table)
    ev = P.retro_eval_sites(t)
    assert (ev["scan_footprint_frac"] >= P.RETRO_FOOTPRINT_MIN).all()
    for seed in (4, 5):
        t2 = _perturb_afm(t, seed)
        ev2 = P.retro_eval_sites(t2)
        assert ev["feature_id"].tolist() == ev2["feature_id"].tolist()
        for text in HIDDEN_QUERIES[:3]:
            spec = parse(text)
            _, o1 = P.retro_rank(spec, ev, "brass", "main")
            _, o2 = P.retro_rank(spec, ev2, "brass", "main")
            assert o1.tolist() == o2.tolist()


def test_fused_lines_not_offered_as_fusion_without_measured_benefit(table):
    im = P.default_instrument_model("brass")
    im.fusion["main"] = {"curve": [(0, 0, 10.0), (3, 6, 7.4), (6, 12, 7.3), (12, 24, 6.2), (16, 32, 6.0)],
                         "afm_only": [(3, 6, 7.5), (6, 12, 7.2), (12, 24, 6.1), (16, 32, 6.0)],
                         "line_period_s": 2.0, "full_frame_time_s": 880.0, "variant": "without_dominant_feature",
                         "dominant_feature": "the 400-nm pit"}
    d = im.afm_fused("main", 6.0)
    assert d["fused"] is False and d["rms_nm"] == pytest.approx(next(e for n, _, e in im.fusion["main"]["afm_only"]
                                                                       if n == d["n_lines"]))
    t = table.copy()
    t["in_afm"] = 0.0
    for c in ("afm_sq_nm", "afm_height_nm"):
        t[c] = np.nan
    spec = parse("Plan AFM line profiles to measure the step height of brass areas with notable relief, 30 minutes")
    plan = P.recommend(spec, P.find(spec, t, sample="brass"), model=im)
    for a in plan.actions:
        if a.kind == "afm_fused":
            assert "fused with BSD" not in a.label() and "NOT recommended" in a.why
    assert any("below the threshold" in n for n in plan.notes)


# ----------------------------------------------------------------------------- defects found by the demo

def _no_afm(t):
    t = t.copy()
    t["in_afm"] = 0.0
    for c in [c for c in t.columns if c.startswith("afm_")]:
        t[c] = np.nan
    return t


def test_feature_cut_by_bsd_edge_does_not_win_a_ranking(table):
    """polymer_fine_0009: a 0.39 um sliver on the field border, 63 % inside the BSD data, BSD Sq 65 nm from
    windows straddling the data edge, ranked first as the "roughest" region with P(match) 1.00."""
    t = _no_afm(table)
    t["tier"] = np.where(t["kind"] == "phase_region", "region", "discrete")
    t["bsd_coverage"] = 1.0
    t["bsd_edge_dist_um"] = 2.0
    i = int(t.index[t["kind"] == "scratch"][0])
    t.loc[i, ["bsd_sq_nm", "bsd_sq_sigma_nm"]] = [10 * t["bsd_sq_nm"].max(), 1.0]
    spec = parse("Find the roughest areas on brass and measure their roughness")
    fid = t.loc[i, "feature_id"]
    before = P.find(spec, t, sample="brass").table.set_index("feature_id")
    assert before.index[0] == fid and before.loc[fid, "p_match"] > 0.99          # whole feature: it does win
    cut = t.copy()
    cut.loc[i, ["bsd_coverage", "bsd_edge_dist_um"]] = [0.63, 0.0]
    assert P.bsd_edge_truncated(cut).sum() == 1 and P.bsd_edge_truncated(cut)[i]
    fr = P.find(spec, cut, sample="brass")
    after = fr.table.set_index("feature_id")
    assert after.index[0] != fid
    assert after.loc[fid, "p_match"] < 0.5 and after.loc[fid, "source_c0"] == ""    # the prior, not the BSD value
    assert np.isnan(after.loc[fid, "value_c0"])
    assert "cut off by the edge of the BSD data (63 % of it covered)" in after.loc[fid, "flags"]
    others = [f for f in after.index if f != fid]
    np.testing.assert_allclose(after.loc[others, "value_c0"], before.loc[others, "value_c0"])
    # a feature on the edge with all of its mask inside the data: dropped only if the BSD cannot resolve it
    only_cov = t.copy(); only_cov.loc[i, "bsd_coverage"] = 0.63
    assert P.bsd_edge_truncated(only_cov)[i]
    on_edge = t.copy(); on_edge.loc[i, "bsd_edge_dist_um"] = 0.0
    on_edge["resolvable_bsd"] = 1.0
    assert not P.bsd_edge_truncated(on_edge).any()                                  # resolved: its values stand
    assert P.find(spec, on_edge, sample="brass").table.feature_id.iloc[0] == fid
    on_edge.loc[i, "resolvable_bsd"] = 0.0
    assert P.bsd_edge_truncated(on_edge)[i] and P.bsd_edge_truncated(on_edge).sum() == 1
    tiny = P.find(spec, on_edge, sample="brass").table.set_index("feature_id")
    assert tiny.index[0] != fid and "too small for the BSD to resolve" in tiny.loc[fid, "flags"]
    inside = t.copy(); inside["resolvable_bsd"] = 0.0                               # small but away from the edge
    assert not P.bsd_edge_truncated(inside).any()
    # regions run to the border by nature and keep their BSD value
    reg = cut.copy(); reg.loc[i, "tier"] = "region"
    assert not P.bsd_edge_truncated(reg).any()
    assert not P.bsd_edge_truncated(table).any()                                    # tables without the columns
    # an AFM measurement of the same feature is still used
    cut.loc[i, ["in_afm", "afm_sq_nm", "afm_sq_sigma_nm"]] = [1.0, 500.0, 1.0]
    assert P.find(spec, cut, sample="brass").table.set_index("feature_id").loc[fid, "source_c0"] == "AFM"


def test_sq_label_names_the_window_the_values_were_computed_with(im):
    """The plan said "Sq (2 um windows)" (the requested window) next to the table's 1 um-window Sq."""
    t = _no_afm(P.synthetic_features("polymer", "fine", n=40, seed=3))
    spec = parse("On the polymer fine field find the roughest areas outside the existing AFM scan and plan "
                 "AFM roughness measurements with 2 um windows, 15 minutes")
    assert spec.goal.measurement == "roughness" and spec.goal.scale_um == 2.0
    fr = P.find(spec, t, sample="polymer", field="fine")
    assert fr.info["sq_window_um"] == 1.0
    plan = P.recommend(spec, fr, model=P.default_instrument_model("polymer"))
    whys = [a.why for a in plan.actions if "Sq (" in a.why]
    assert whys and all("Sq (1 um windows)" in w and "2 um windows" not in w for w in whys)
    lookup = fr.table.set_index("feature_id")
    a = next(a for a in plan.actions if "Sq (1 um windows) = " in a.why)
    quoted = float(a.why.split("Sq (1 um windows) = ")[1].split()[0])
    assert any(abs(quoted - lookup.loc[f, "bsd_sq_nm"]) < 0.51 for f in a.features)   # the table's 1 um value
    note = [n for n in plan.notes if "Sq in 1 um windows" in n]
    assert note and "requested 2 um" in note[0]
    assert "Sq in 1 um windows" in P.report_markdown(plan, fr) and "2 um windows) =" not in P.report_markdown(plan, fr)
    # no window asked for, or the table's own: no note
    spec1 = parse("Find the roughest areas on the polymer fine field and measure roughness with 1 um windows")
    assert not [n for n in P.recommend(spec1, P.find(spec1, t, sample="polymer", field="fine")).notes if "Sq in" in n]
    # a site table carries its own window
    t3 = t.copy(); t3.attrs["window_um"] = 3.0
    fr3 = P.find(spec, t3, sample="polymer", field="fine")
    assert fr3.info["sq_window_um"] == 3.0
    plan3 = P.recommend(spec, fr3)
    assert any("Sq (3 um windows)" in a.why for a in plan3.actions)


def test_max_sites_are_given_out_in_rank_order():
    """Wire, "SE of the 4 most certain filaments": the 4 frames went to features ranked 9, 11, ... and none
    of the other top-10 matches got one."""
    t = P.synthetic_features("wire", "60um", n=60, seed=2)
    spec = parse("Nb-rich filaments in the superconducting wire, take high-resolution SE of the 4 most certain ones")
    assert spec.constraints.max_sites == 4 and spec.goal.measurement == "high_res_imaging"
    fr = P.find(spec, t, sample="wire", field="60um")
    plan = P.recommend(spec, fr, model=P.default_instrument_model("wire"))
    assert 1 <= len(plan.actions) <= 4 and all(a.kind == "se_frame" for a in plan.actions)
    assert "rank order" in plan.method
    rank = {f: i for i, f in enumerate(fr.table["feature_id"])}
    served = {f for a in plan.actions for f in a.features}
    top = list(fr.table["feature_id"][:len(plan.actions)])
    assert set(top) <= served                                   # the top matches get the frames
    # each action was chosen for the best-ranked feature not yet served: those targets are in rank order
    done, targets = set(), []
    for a in plan.actions:
        targets.append(min((f for f in a.features if f not in done), key=rank.get))
        done.update(a.features)
    assert targets == sorted(targets, key=rank.get) and rank[targets[0]] == 0
    first_unserved = next(f for f in fr.table["feature_id"] if f not in served)
    assert all(rank[tg] < rank[first_unserved] for tg in targets)
    for u in plan.unserved:
        assert "went to higher-ranked features" in u["reason"]
    # without a site limit the cost-benefit greedy is unchanged
    spec2 = parse("Nb-rich filaments in the superconducting wire, take high-resolution SE images, 10 minutes")
    plan2 = P.recommend(spec2, P.find(spec2, t, sample="wire", field="60um"), model=P.default_instrument_model("wire"))
    assert "rank order" not in plan2.method


def test_rank_order_skips_features_no_action_can_inform(table, im):
    spec = parse("Find rough Cu-rich areas on brass and measure roughness at the top 3 sites")
    assert spec.constraints.max_sites == 3
    fr = P.find(spec, table, sample="brass")
    plan = P.recommend(spec, fr, model=im)
    assert 1 <= len(plan.actions) <= 3
    lookup = fr.table.set_index("feature_id")
    rank = {f: i for i, f in enumerate(fr.table["feature_id"])}
    served = {f for a in plan.actions for f in a.features}
    worst = max(rank[min((f for f in a.features), key=rank.get)] for a in plan.actions)
    for f, k in rank.items():                                   # every better-ranked feature left out is already in AFM
        if k < worst and f not in served and lookup.loc[f, "p_match"] >= 0.1:
            assert lookup.loc[f, "in_afm"] >= 0.5 or lookup.loc[f, "resolvable_afm"] == 0, f


def test_actions_use_the_site_point_not_the_centroid(im):
    """A ring or a branched scratch has its centroid off the feature: a line profile, a point spectrum or a
    frame centered there measures the neighbor."""
    t = _no_afm(P.synthetic_features("brass", "main", n=30, seed=4))
    cen = t[["cx_um", "cy_um"]].to_numpy().copy()
    np.testing.assert_allclose(P.site_xy(t), cen)               # no site columns: the centroid
    t["site_x_um"] = t["cx_um"] + 0.3 * (t["bbox_x1_um"] - t["cx_um"])
    t["site_y_um"] = t["cy_um"] - 0.3 * (t["cy_um"] - t["bbox_y0_um"])
    t.loc[0, ["site_x_um", "site_y_um"]] = np.nan               # missing for one row: its centroid
    site = P.site_xy(t)
    np.testing.assert_allclose(site[0], cen[0])
    np.testing.assert_allclose(site[1:], t[["site_x_um", "site_y_um"]].to_numpy()[1:])
    np.testing.assert_allclose(t[["cx_um", "cy_um"]].to_numpy(), cen)          # the centroid columns are untouched
    by_id = dict(zip(t["feature_id"], map(tuple, site)))
    cen_id = dict(zip(t["feature_id"], map(tuple, cen)))
    for text, kinds in (("Plan AFM line profiles to measure the step height of brass areas with notable relief, 20 minutes", {"afm_line"}),
                        ("Where are the Zn-rich beta areas in brass? Confirm with EDS, 10 minutes", {"eds_point", "eds_map"}),
                        ("Take high-resolution SE images of the pits on brass, 10 minutes", {"se_frame"})):
        spec = parse(text)
        if "afm_line" in kinds:
            spec.constraints.exclude_instruments = ["eds"]
        plan = P.recommend(spec, P.find(spec, t, sample="brass"), model=im)
        acts = [a for a in plan.actions if a.kind in kinds]
        assert acts, text
        for a in acts:
            d_site = min(math.hypot(a.center_um[0] - by_id[f][0], a.center_um[1] - by_id[f][1]) for f in a.features)
            assert d_site < 1e-6, (text, a.kind)
            if "S000" not in a.features:
                assert min(math.hypot(a.center_um[0] - cen_id[f][0], a.center_um[1] - cen_id[f][1]) for f in a.features) > 1e-3


def test_raised_region_request_matches_raised_features(table):
    """ "the raised region" parses to kind step; the feature tables call such features raised_region / raised_area."""
    t = table.copy()
    t.loc[0, "kind"], t.loc[1, "kind"] = "raised_region", "raised_area"
    spec = parse("Plan AFM line profiles to measure the step height of the raised region on brass")
    assert [(c.quantity, c.kind) for c in spec.criteria] == [("kind", "step")]
    fr = P.find(spec, t, sample="brass")
    hit = fr.table[fr.table["p_match"] > 0]
    assert set(hit["feature_id"]) == {"S000", "S001"} and (hit["p_match"] == 1.0).all()


def _inside(a, ext, tol=1e-6):
    (cx, cy), (w, h) = a.center_um, a.size_um
    if a.kind == "eds_point":
        w = h = 0.0
    return (cx - w / 2 >= ext[0] - tol and cx + w / 2 <= ext[1] + tol
            and cy - h / 2 >= ext[2] - tol and cy + h / 2 <= ext[3] + tol)


def test_fit_to_field():
    ext = (0.0, 28.0, -10.0, 18.0)
    assert P.fit_to_field(14, 4, 6, 6, ext) == (14, 4, 6, 6)                    # inside: untouched
    assert P.fit_to_field(1.0, 17.5, 6, 2, ext) == (3.0, 17.0, 6, 2)            # moved the shortest way
    assert P.fit_to_field(27.9, -9.9, 4, 4, ext) == (26.0, -8.0, 4, 4)
    assert P.fit_to_field(3, 3, 40, 2, ext) == (14.0, 3, 28.0, 2)               # larger than the field: clipped
    assert P.fit_to_field(-5, 3, 6, 6, None) == (-5, 3, 6, 6)                   # field unknown: unchanged
    # a feature on the left border: the box centered on it with 0.5 um padding starts at x = -0.5
    fb, pad = (0.0, 2.0, 4.0, 6.0), 0.5
    cx, cy, W, H = P.fit_to_field(1.0, 5.0, 3.0, 3.0, ext)
    box = (cx - W / 2, cx + W / 2, cy - H / 2, cy + H / 2)
    assert box == (0.0, 3.0, 3.5, 6.5)
    assert P._covers(box, fb, pad) == 0.0                 # padded on every side it no longer contains the feature
    assert P._covers(box, fb, pad, ext) == 1.0            # no padding is possible past the border of the field
    assert P._covers(box, (0.0, 2.8, 4.2, 5.8), pad, ext) == 0.0     # the other sides keep their padding
    assert P._covers((5.0, 8.0, 3.5, 6.5), (5.2, 7.0, 4.0, 6.0), pad, ext) == 0.0


@pytest.mark.parametrize("text,sample", [
    ("Plan AFM line profiles to measure the step height of brass areas with notable relief, 30 minutes", "brass"),
    ("Find the roughest areas on brass and measure their roughness, 30 minutes", "brass"),
    ("Where are the Zn-rich beta areas in brass? Confirm with EDS, 10 minutes", "brass"),
    ("Take high-resolution SE images of the pits on brass, 10 minutes", "brass"),
])
def test_every_planned_footprint_lies_inside_the_field(text, sample, im):
    """Line profiles (and boxes) centered on a feature near the border started outside the field of view."""
    ext = (0.0, 28.0, 0.0, 28.0)
    t = _no_afm(P.synthetic_features(sample, "main", n=40, seed=5, extent=ext))
    # put a third of the features on the border, like the features the field cuts off
    k = np.arange(len(t)) % 3 == 0
    w = (t["bbox_x1_um"] - t["bbox_x0_um"]).to_numpy()
    shift = np.where(k, t["bbox_x0_um"].to_numpy() - ext[0], 0.0)
    for c in ("cx_um", "bbox_x0_um", "bbox_x1_um"):
        t[c] = t[c] - shift
    for c, lo, hi in (("bbox_x0_um", ext[0], None), ("bbox_x1_um", None, ext[1]), ("bbox_y0_um", ext[2], None),
                      ("bbox_y1_um", None, ext[3])):
        t[c] = t[c].clip(lower=lo, upper=hi)                     # a real feature ends where the field ends
    assert (t.loc[k, "bbox_x0_um"].abs() < 1e-9).all() and (w > 0).all()
    spec = parse(text)
    free = P.recommend(spec, P.find(spec, t, sample=sample), model=im)              # field unknown: as before
    if "EDS" not in text:                                        # (point spectra have no footprint)
        assert any(not _inside(a, ext) for a in free.actions), "the fixture does not reproduce the defect"
    t.attrs["extent_um"] = ext
    fr = P.find(spec, t, sample=sample)
    assert fr.info["extent_um"] == list(ext)
    plan = P.recommend(spec, fr, model=im)
    assert plan.actions
    for a in plan.actions:
        assert _inside(a, ext), (a.kind, a.center_um, a.size_um)
    # features on the border are still measured, and keeping the boxes inside the field costs no information
    border = set(t.loc[k, "feature_id"])
    served, served_free = ({f for a in pl.actions for f in a.features} for pl in (plan, free))
    assert served & border and served >= served_free
    assert plan.objective_bits >= free.objective_bits - 1e-9
    lookup = t.set_index("feature_id")
    for a in plan.actions:
        if a.kind == "afm_line":                                 # a moved profile still crosses its feature
            (cx, cy), (L, strip) = a.center_um, a.size_um
            assert any(cx - L / 2 - 1e-9 <= lookup.loc[f, "cx_um"] <= cx + L / 2 + 1e-9
                       and abs(lookup.loc[f, "cy_um"] - cy) <= strip / 2 + 1e-9 for f in a.features)


_REAL_REQ = [
    ("Plan AFM line profiles to measure the step height of the raised region in the broad polymer field, 30 minutes", "polymer", "broad"),
    # these two planned line profiles and fused frames up to 4.3 um outside the field before the fix
    ("Plan AFM line profiles to measure step heights in the broad polymer field, 30 minutes", "polymer", "broad"),
    ("Plan AFM line profiles to measure the step height of the tallest particles on the polymer fine field, 20 minutes", "polymer", "fine"),
    ("On the polymer fine field find the roughest areas outside the existing AFM scan and plan AFM roughness measurements with 2 um windows, 15 minutes", "polymer", "fine"),
    ("Find Cu-rich regions with notable surface relief and recommend where to measure roughness, 20 minutes", "brass", "main"),
    ("Nb-rich filaments in the superconducting wire, take high-resolution SE of the 4 most certain ones", "wire", "60um"),
]


@pytest.mark.skipif(not (P.ROOT / "data").exists() or not (P.ROOT / "outputs" / "features" / "polymer_broad.csv").exists(),
                    reason="sponsor data or feature tables missing")
@pytest.mark.parametrize("text,sample,field", _REAL_REQ)
def test_real_plans_lie_inside_the_field(text, sample, field):
    spec = parse(text)
    table, info = P.load_feature_table(sample, field)
    if info["source"] != "features" or "site_x_um" not in table:
        pytest.skip("feature tables predate the site-point columns: run scripts/run_features.py")
    ext = table.attrs["extent_um"]
    assert ext == P.field_extent_um(sample, field)
    assert (table["site_x_um"].between(ext[0], ext[1]) & table["site_y_um"].between(ext[2], ext[3])).all()
    fr = P.find(spec, table, sample=sample, field=field)
    plan = P.recommend(spec, fr)
    for a in plan.actions:
        assert _inside(a, ext, tol=1e-6), (a.kind, a.center_um, a.size_um, ext)
    if "step heights in the broad" in text or "tallest particles" in text:
        assert sum(a.kind == "afm_line" for a in plan.actions) >= 3
    top = fr.table.iloc[0]
    if "roughest" in text:                                       # the border sliver no longer leads the ranking
        assert top.feature_id != "polymer_fine_0009" and float(top.equiv_diam_um) > 0.5
        sliver = fr.table.set_index("feature_id").loc["polymer_fine_0009"]
        assert sliver["p_match"] < 0.5 and "cut off by the edge of the BSD data (63 % of it covered)" in sliver["flags"]
        assert all("Sq (1 um windows)" in a.why for a in plan.actions if "Sq (" in a.why)
    if sample == "wire":                                         # the top matches get the frames
        served = {f for a in plan.actions for f in a.features}
        assert len(plan.actions) == 4 and set(fr.table["feature_id"][:4]) <= served
    if "raised region" in text:
        assert top.kind == "raised_region"
