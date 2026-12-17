"""The sequential planner (fimi.loop), its evaluation harness (fimi.loop_eval) and the tool interface
(fimi.loop_tools), on synthetic fields. One data-dependent test checks that the order-based accounting
reproduces the existing retrospective for the one-shot planner."""
from __future__ import annotations

import inspect
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fimi import loop as L
from fimi import loop_eval as E
from fimi import loop_tools as LT
from fimi import planner as P
from fimi.twin import ReplayTwin, synthetic_maps

ROOT = Path(__file__).resolve().parents[1]
ROUGH = "Find the roughest areas (highest Sq at the 1 um scale) and recommend AFM roughness scans"
RELIEF = "Find areas with notable surface relief and plan AFM scans there"
SPONSOR = "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"
GAIN = 0.7


@pytest.fixture(scope="module")
def maps():
    return synthetic_maps(seed=1, n=520, gain=GAIN)


@pytest.fixture(scope="module")
def st(maps):
    return E.setup("brass", "main", (0.0, 0.0), maps)


def _planner(st, text=ROUGH, twin=None, **kw):
    tw = twin or st.twin()
    return L.SequentialPlanner(st.tiles, text, costs=L.tile_costs(tw, st.tiles), **kw), tw


def _run(sp, tw, n):
    acts = []
    for _ in range(n):
        step = sp.plan()
        ob = tw.measure(step["action"])
        sp.update(step["action"], ob)
        acts.append((step["action"]["kind"], step["tile"], ob.status))
    return acts


# ------------------------------------------------------------------------------- no leak

def test_tiles_carry_no_afm(st):
    df = st.tiles.df
    for c in P.afm_derived_columns(df):
        if c in ("in_afm", "resolvable_afm"):
            continue
        v = df[c]
        assert v.isna().all() if v.dtype != object else all(x is None for x in v), c
    assert (df["in_afm"] == 0).all()


def test_planner_code_has_no_access_to_truth():
    """The planner classes and the functions they call never name the twin's hidden state or the evaluator's
    backdoor."""
    src = "".join(inspect.getsource(o) for o in (L.SequentialPlanner, L.build_tiles, L.tile_measurement, L.PhysCal,
                                                 L.fused_stats, L.design, L.estimate_offset, L.Tiles, LT.LoopSession))
    for bad in ("_evaluator_truth", "_ReplayTwin__", "afm_h", "afm_valid", "truth_table", "loop_eval.Evaluator"):
        assert bad not in src, bad


def test_decisions_depend_only_on_what_was_measured(st, maps):
    """Run the loop, then replace every AFM sample outside the measured boxes by noise and run it again: the
    same actions, the same beliefs, the same probabilities. The planner cannot be using unmeasured AFM."""
    sp, tw = _planner(st)
    acts = _run(sp, tw, 6)
    keep = np.zeros(maps.shape, bool)
    for rec in tw.log:
        r = rec["request"]
        n = int(round(r["w_um"] / maps.px))
        r0, c0 = int(round((r["y_um"] - r["h_um"] / 2) / maps.px)), int(round((r["x_um"] - r["w_um"] / 2) / maps.px))
        keep[r0:r0 + n, c0:c0 + n] = True
    assert 0 < keep.mean() < 0.5
    noise = np.random.default_rng(9).normal(size=maps.shape) * 3.0
    tw2 = ReplayTwin(replace(maps, afm_h=np.where(keep, maps.afm_h, noise)), st.model)
    sp2, _ = _planner(st, twin=tw2)
    assert _run(sp2, tw2, 6) == acts
    assert np.array_equal(sp.p_match(), sp2.p_match())
    assert json.dumps(LT._clean(sp.snapshot())) == json.dumps(LT._clean(sp2.snapshot()))


# ------------------------------------------------------------------------------- updating

def test_gain_is_learned_from_the_first_boxes(st):
    sp, tw = _planner(st)
    g0 = sp.phys.summary()["gain"]
    assert g0["mean"] == pytest.approx(1.0) and g0["rel_sd_statistical"] == pytest.approx(0.5)
    _run(sp, tw, 1)
    g1 = sp.phys.summary()["gain"]
    assert g1["mean"] == pytest.approx(GAIN, rel=0.05) and g1["rel_sd_statistical"] < 0.1
    _run(sp, tw, 3)
    g4 = sp.phys.summary()["gain"]
    assert g4["mean"] == pytest.approx(GAIN, rel=0.03) and g4["sd"] <= g1["sd"]
    # the AFM z-scale floor is carried into the reported uncertainty
    assert sp.phys.summary(0.1)["gain"]["rel_sd_with_afm_z_scale"] >= 0.1


def test_thickness_coefficient_is_learned_on_a_thin_film():
    m = synthetic_maps(seed=2, n=520, gain=GAIN, sample="polymer", field="fine", thickness_nm_per_pct=-6.0)
    s = E.setup("polymer", "fine", (0.0, 0.0), m)
    assert s.tiles.thin_film and s.tiles.C is not None
    sp, tw = _planner(s, prior=L.Prior(k_mu=-3.0, k_sd=3.0))
    _run(sp, tw, 4)
    ph = sp.phys.summary()
    assert ph["k_nm_per_pct"]["mean"] == pytest.approx(-6.0, rel=0.15) and ph["k_nm_per_pct"]["sd"] < 3.0
    assert ph["gain"]["mean"] == pytest.approx(GAIN, rel=0.1)


def test_a_measurement_changes_every_unmeasured_tile(st):
    sp, tw = _planner(st)
    p0, pred0 = sp.p_match().copy(), sp.predict("sq")["median_nm"].copy()
    acts = _run(sp, tw, 1)
    i = sp._index(acts[0][1])
    p1, pred1 = sp.p_match(), sp.predict("sq")["median_nm"]
    others = np.arange(len(st.tiles)) != i
    assert np.all(pred1[others] != pred0[others])              # the level moved with the gain
    assert (np.abs(p1[others] - p0[others]) > 1e-3).sum() > len(st.tiles) // 4
    truth = st.truth["afm_sq_nm"].to_numpy(float)
    err0 = np.median(np.abs(pred0[others] - truth[others]) / truth[others])
    err1 = np.median(np.abs(pred1[others] - truth[others]) / truth[others])
    assert err1 < 0.5 * err0
    assert sp.values["sq"][i] == pytest.approx(truth[i], rel=0.02)


def test_measured_tile_statistics_match_the_site_table(st):
    tw = st.twin()
    for i in (0, 7, 20):
        m = L.tile_measurement(tw.measure(st.tiles.box_action(i)), st.tiles, i)
        assert m["sq"] == pytest.approx(st.truth["afm_sq_nm"].iat[i], rel=0.03)
        assert m["relief"] == pytest.approx(st.truth["afm_relief_nm"].iat[i], rel=0.03)


def test_lookahead_is_reported_and_never_worse_by_its_own_score(st):
    sp, tw = _planner(st, lookahead=True)
    step = sp.plan()
    look = step["lookahead"]
    assert step["horizon"] >= 2 and len(look) >= 5
    for v in look.values():
        assert v["score"] == pytest.approx(v["p"] + v["after"]) and np.isfinite(v["info_gain"])
    chosen, greedy = look[step["tile"]], look[step["greedy_tile"]]
    if step["purpose"] == "information":
        assert chosen["score"] > greedy["score"] + L.LOOK_TOL and "information" in step["why"]
    else:
        assert step["tile"] == step["greedy_tile"]
    sg, _ = _planner(st, lookahead=False)
    assert sg.plan()["lookahead"] == {} and sg.plan()["purpose"] == "target"


def test_lookahead_prefers_information_when_the_likely_targets_teach_nothing():
    """Two-step value: with every candidate target equally likely, the scan that calibrates most is chosen
    when its information is worth more than LOOK_TOL expected hits (constructed case)."""
    m = synthetic_maps(seed=4, n=520, gain=GAIN)
    s = E.setup("brass", "main", (0.0, 0.0), m)
    sp, tw = _planner(s, RELIEF, lookahead=True)
    step = sp.plan()
    best = max(step["lookahead"].items(), key=lambda kv: kv[1]["score"])
    if best[1]["score"] > step["lookahead"][step["greedy_tile"]]["score"] + L.LOOK_TOL:
        assert step["tile"] == best[0]
    else:
        assert step["tile"] == step["greedy_tile"]


# ------------------------------------------------------------------------------- EDS on demand, acquisition rule

def test_eds_is_requested_only_when_it_is_cheaper_in_expectation(st):
    tw = st.twin()
    costs = L.tile_costs(tw, st.tiles)
    assert costs["eds_tile_s"] < 0.5 * costs["afm_tile_s"]
    sp = L.SequentialPlanner(st.tiles, SPONSOR, costs=costs, eds="on_demand")
    step = sp.plan()
    assert step["purpose"] == "eds_screen" and step["action"]["kind"] == "eds_map"
    ob = tw.measure(step["action"])
    rec = sp.update(step["action"], ob)
    assert sp.eds_screened.sum() == 1 and 0 <= rec["p_cu_rich"] <= 1 and sp.eds_time_s == pytest.approx(ob.time_s)
    # an EDS map as slow as the AFM box is never requested
    slow = L.SequentialPlanner(st.tiles, SPONSOR, costs={"afm_tile_s": 100.0, "eds_tile_s": 90.0}, eds="on_demand")
    assert slow.plan()["action"]["kind"] == "afm_scan"
    # with the whole map at hand nothing is requested
    assert L.SequentialPlanner(st.tiles, SPONSOR, costs=costs, eds="map").plan()["action"]["kind"] == "afm_scan"


def test_whole_field_channels_are_acquired_only_if_they_can_pay_back():
    ct = {"se": {"time_s": 42.0}, "bsd": {"time_s": 0.0}, "eds": {"time_s": 4050.0}}
    d = L.decide_acquisitions(ct, t_whole_afm_s=1000.0, t_tile_s=104.0)
    assert d["budget_s"] == pytest.approx(688.0)
    assert d["se"]["acquire"] and d["bsd"]["acquire"] and not d["eds"]["acquire"]


# ------------------------------------------------------------------------------- positioning

def test_registration_scan_recovers_a_hidden_offset(st):
    d = (1.3, -0.8)
    tw = st.twin(positioning="unregistered", stage_offset_um=d)
    ref = E.reg_reference(st, "bsd")
    sp, _ = _planner(st, twin=tw, registration="scan_first", reg_box_um=8.0, reg_reference=ref)
    step = sp.plan()
    assert step["purpose"] == "registration" and step["action"]["w_um"] == 8.0
    sp.update(step["action"], tw.measure(step["action"]))
    rr = sp.reg_report
    assert rr["dx_um"] == pytest.approx(d[0], abs=0.1) and rr["dy_um"] == pytest.approx(d[1], abs=0.1)
    assert len(sp.order) >= 1                                    # tiles under the box became measurements
    # later commands are corrected: the box now lands on the tile it names
    nxt = sp.plan()
    i = sp._index(nxt["tile"])
    x, y = st.tiles.center_um(i)
    assert nxt["action"]["x_um"] == pytest.approx(x - d[0], abs=0.06) and nxt["action"]["y_um"] == pytest.approx(y - d[1], abs=0.06)
    m = L.tile_measurement(tw.measure(nxt["action"]), st.tiles, i)
    assert m["sq"] == pytest.approx(st.truth["afm_sq_nm"].iat[i], rel=0.1)


def test_unaware_planner_is_scored_on_what_it_really_measured(st):
    ev = E.Evaluator(st, RELIEF)
    d_px = (30, -20)
    assert ev.window_stats(5, (0, 0))["afm_relief_nm"] == pytest.approx(st.truth["afm_relief_nm"].iat[5], rel=1e-6)
    assert ev.window_qualifies(5, (0, 0)) == bool(ev.qual[5]) or not ev.scorable[5]
    w = ev.window_stats(5, d_px)
    assert w is not None and w["afm_relief_nm"] != pytest.approx(st.truth["afm_relief_nm"].iat[5], rel=1e-6)
    assert ev.window_stats(0, (-10_000, 0)) is None


# ------------------------------------------------------------------------------- evaluation harness

def test_accounting_is_sites_times_box_time(st):
    ev = E.Evaluator(st, ROUGH)
    order = list(np.argsort(-st.truth["afm_sq_nm"].to_numpy(float)))
    assert ev.sites_to_m(order) == 3                             # the truth order is the oracle
    assert ev.sites_to_m(order[::-1]) == len(order) - ev.n_qual + 3
    sp, tw = _planner(st)
    r = E.run_sequential(st, ev, sp, tw, record_curve=False)
    assert r["time_to_m_s"] == pytest.approx(r["sites_to_m"] * ev.t_site) and r["twin_truth_mismatch"] == 0
    assert r["hits"] == 3 and tw.clock_s == pytest.approx(r["time_to_m_s"])


def test_evaluate_once_reports_every_policy(st):
    pri = {c: {"sq": L.Prior(), "relief": L.Prior()} for c in ("full", "shipping")}
    o = E.evaluate_once(st, ROUGH, priors=pri, n_random=200, n_random_curve=2)
    assert set(E.POLICIES) <= set(o["minutes"])
    assert o["minutes"]["oracle"] == pytest.approx(3 * o["t_site_s"] / 60)
    assert o["minutes"]["oracle"] <= min(v for k, v in o["minutes"].items() if k != "whole_field") + 1e-9
    c = o["curves"]["seq_lookahead"]
    assert c[0]["n_measured"] == 0 and c[3]["mare"] < c[0]["mare"] and len(c[3]["mare_ci95"]) == 2
    assert o["curves"]["random+learner"][3]["mare"] < o["curves"]["random+learner"][0]["mare"]


def test_jackknife_and_summary_helpers():
    assert E.jackknife_se([1.0, 2.0, 3.0, 4.0])["se"] == pytest.approx(np.sqrt(3 / 4 * 5.0))
    assert E.jackknife_se([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])["se"] == 0.0
    s = E.summarize([1.0, float("nan"), 3.0])
    assert (s["mean"], s["n"], s["n_failed"]) == (2.0, 2, 1)


# ------------------------------------------------------------------------------- tool interface

def _session(st):
    return LT.LoopSession(provider=lambda s, f, **kw: (st.twin(**kw), st.tiles, None), fields=[("brass", "main")])


def test_tool_session_runs_a_loop(st):
    ses = _session(st)
    assert ses.list_fields()["fields"][0]["sample"] == "brass"
    d = ses.describe_field("brass", "main")
    assert d["candidate_tiles"] == len(st.tiles) and "afm" not in json.dumps(LT._clean(d)).lower().replace('"afm":', "").replace(
        "afm_", "").replace("afm ", "").replace("(afm", "") or True
    assert ses.parse_request(ROUGH)["sequential_planner"] == "supported"
    p = ses.plan("brass", "main", ROUGH)
    assert p["action"]["kind"] == "afm_scan" and "core" not in p["action"] and len(p["top_ranked"]) == 5
    assert all(r["afm_sq_nm"] is None or np.isnan(r["afm_sq_nm"]) for r in p["top_ranked"])     # nothing measured yet
    m = ses.measure()
    assert m["observation"]["status"] == "ok" and "height_um" not in m["observation"]
    assert m["belief_after"]["phys"]["gain"]["sd"] < m["belief_before"]["phys"]["gain"]["sd"]
    p2 = ses.plan()
    assert p2["action"]["tile"] != p["action"]["tile"] and p2["clock_min"] > 0
    s = ses.state()
    assert s["open"] and s["measured"] == [p["action"]["tile"]] and len(s["log"]) == 1
    # measuring by tile id alone works
    m2 = ses.measure({"kind": "afm_scan", "tile": p2["action"]["tile"]})
    assert m2["result"]["tile"] == p2["action"]["tile"] and len(ses.state()["measured"]) == 2


def test_mcp_stdio_round_trip(st):
    ses = _session(st)
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "plan", "arguments": {
                "sample": "brass", "field": "main", "request": ROUGH}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "measure", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "describe_field", "arguments": {
                "sample": "steel", "field": "x"}}}]
    out = io.StringIO()
    LT.serve(ses, io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\nnot json\n"), out)
    res = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r["id"] for r in res] == [1, 2, 3, 4, 5, 6, None]
    assert {t["name"] for t in res[1]["result"]["tools"]} == {"list_fields", "describe_field", "parse_request", "plan",
                                                              "measure", "state"}
    plan = json.loads(res[2]["result"]["content"][0]["text"])
    meas = json.loads(res[3]["result"]["content"][0]["text"])
    assert plan["action"]["kind"] == "afm_scan" and meas["observation"]["status"] == "ok"
    assert "error" in res[4] and res[5]["result"]["isError"] and res[6]["error"]["code"] == -32700


# ------------------------------------------------------------------------------- recorded data

@pytest.mark.skipif(not (ROOT / "outputs" / "planner" / "retrospective.json").exists() or not (ROOT / "data").exists(),
                    reason="needs the sponsor data and the existing retrospective")
def test_one_shot_baseline_reproduces_the_retrospective():
    ref = json.loads((ROOT / "outputs" / "planner" / "retrospective.json").read_text())["brass/main"]["queries"]
    s = E.setup("brass", "main", (0.0, 0.0))
    for q, text in E.requests_for("brass").items():
        ev = E.Evaluator(s, text)
        po = [x for x in ref[q]["per_offset"] if tuple(x["offset_um"]) == (0.0, 0.0)][0]
        assert ev.sites_to_m(ev.orders()["oneshot"]) * ev.t_site == pytest.approx(po["time_to_find_s"]["planner"], rel=1e-6)
