"""JSON endpoints of the local demo server (scripts/demo/serve.py), without a browser.

Starts the real server on an ephemeral 127.0.0.1 port in a thread and calls it over HTTP. Needs the
feature tables (outputs/features/) and the pre-rendered demo assets (outputs/demo/, written by
scripts/demo/build_assets.py); skipped when either is missing, so a fresh clone without the sponsor
data still passes.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "scripts" / "demo"
KEYS = ["brass_main", "polymer_fine", "polymer_broad", "wire_60um"]
SPONSOR = "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"

_missing = [k for k in KEYS if not (ROOT / "outputs" / "demo" / k / "meta.json").exists()
            or not (ROOT / "outputs" / "features" / f"{k}.csv").exists()]
pytestmark = pytest.mark.skipif(bool(_missing), reason=f"demo assets or feature tables missing for {_missing}")


def _strict(text: str):
    def bad(c):
        raise ValueError(f"non-strict JSON constant {c}")
    return json.loads(text, parse_constant=bad)


@pytest.fixture(scope="module")
def server():
    sys.path.insert(0, str(DEMO))
    import serve  # noqa: E402  (scripts/demo/serve.py)
    srv = serve.make_server(0, quiet=True)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    host, port = srv.server_address[:2]
    yield {"base": f"http://{host}:{port}", "host": host, "core": serve.D}
    srv.shutdown()
    srv.server_close()


def get(server, path, status=200):
    try:
        with urllib.request.urlopen(server["base"] + path, timeout=60) as r:
            assert r.status == status
            body = r.read().decode()
            return _strict(body) if r.headers.get_content_type() == "application/json" else body
    except urllib.error.HTTPError as e:
        assert e.code == status, (path, e.code)
        return _strict(e.read().decode())


def post(server, path, payload, status=200):
    req = urllib.request.Request(server["base"] + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            assert r.status == status
            return _strict(r.read().decode())
    except urllib.error.HTTPError as e:
        assert e.code == status, (path, e.code)
        return _strict(e.read().decode())


def test_binds_localhost_only(server):
    assert server["host"] == "127.0.0.1"


def test_fields_and_examples(server):
    d = get(server, "/api/fields")
    assert [f["key"] for f in d["fields"]] == KEYS
    assert all(f["assets"] for f in d["fields"])
    wire = next(f for f in d["fields"] if f["key"] == "wire_60um")
    assert not wire["reveal_available"] and "BSD" in wire["reveal_reason"]
    ex = d["examples"]
    assert ex[0]["text"] == SPONSOR
    # one example per sample, plus one the parser refuses
    assert {e["field"] for e in ex if e["field"]} == set(KEYS)
    assert any(e["field"] is None for e in ex)


def test_field_channels_explain_what_is_missing(server):
    for key in KEYS:
        m = get(server, f"/api/field?key={key}")
        assert m["grid"]["nx"] > 0 and m["grid"]["px_um"] > 0
        assert len(m["channels"]) == 7
        for c in m["channels"]:
            if c["available"]:
                assert (ROOT / "outputs" / "demo" / key / c["png"]).exists()
            else:
                assert len(c["reason"]) > 20   # shown disabled, with a reason
    wire = {c["id"]: c for c in get(server, "/api/field?key=wire_60um")["channels"]}
    assert not wire["bsd_sum"]["available"] and not wire["bsd_height"]["available"]
    assert wire["afm_height"]["available"] and wire["eds"]["available"]
    fine = get(server, "/api/field?key=polymer_fine")
    assert fine["gauge"]["fit"]["nm_per_percent"] == pytest.approx(-5.79, abs=0.01)
    assert get(server, "/api/field?key=brass_main")["gauge"] is None


def test_parse(server):
    d = post(server, "/api/parse", {"text": SPONSOR})
    assert d["clarification"] is None
    vals = " ".join(i["value"] for i in d["items"])
    assert "cu_rich" in vals and "roughness" in vals
    assert d["spec_json"]["goal"]["measurement"] == "roughness"


def test_plan_sponsor_on_brass(server):
    d = post(server, "/api/plan", {"text": SPONSOR, "field": "brass_main", "budget_min": 20, "afm_mode": "use"})
    assert d["field"] == "brass_main" and d["clarification"] is None
    r = d["readout"]
    assert r["budget_min"] == 20 and 0 < r["used_min"] <= 20
    assert r["n_actions"] == len(d["actions"]) >= 1 and r["bits"] > 0
    assert len(d["ranked"]) == 10 and 0 <= r["covered_by_afm"] <= 10
    assert [x["rank"] for x in d["ranked"]] == sorted(x["rank"] for x in d["ranked"])
    for a in d["actions"]:
        assert a["time_min"] > 0 and a["features"]
    # markers sit on the label-mask centroid of each feature (work-grid pixel center = index + 0.5)
    checks = {c["id"]: c for c in json.loads((ROOT / "outputs/demo/brass_main/checks.json").read_text())}
    for x in d["ranked"] + d["served_extra"]:
        ck = checks[x["id"]]
        assert math.hypot(x["u"] - 0.5 - ck["mask_col"], x["v"] - 0.5 - ck["mask_row"]) < 1e-6
    again = post(server, "/api/plan", {"text": SPONSOR, "field": "brass_main", "budget_min": 20, "afm_mode": "use"})
    assert again["cached"] and again["readout"] == r


def test_plan_retrospective_mode(server):
    d = post(server, "/api/plan", {"text": SPONSOR, "field": "brass_main", "budget_min": 20, "afm_mode": "hidden"})
    assert d["afm_mode"] == "hidden" and d["reveal"] is not None
    assert "detection itself also used the AFM" in d["reveal"]["caveat"]
    # with the AFM hidden, every ranked best estimate comes from something other than the AFM
    for x in d["ranked"]:
        for q, v in x["values"].items():
            assert v["best_src"] != "AFM"
    assert get(server, "/api/field?key=brass_main")["retrospective"]


def test_clarification(server):
    d = post(server, "/api/plan", {"text": "Measure the grain orientation of the beta phase with EBSD", "field": "brass_main"})
    assert d["clarification"]["reason"] == "unsupported_measurement"
    assert d["clarification"]["question"].endswith("?")
    assert "actions" not in d and "ranked" not in d
    p = post(server, "/api/parse", {"text": "Find me some steel grains"})
    assert p["clarification"] and p["items"] == []


def test_field_resolution(server):
    # names no sample: stays on the field on screen when the criteria allow it
    d = post(server, "/api/plan", {"text": SPONSOR, "field": "wire_60um", "budget_min": 10})
    assert d["field"] == "wire_60um" and "field on screen" in d["resolved_how"]
    # names a field: goes there
    d = post(server, "/api/plan", {"text": "Plan AFM line profiles to measure the step height of the raised region "
                                           "in the broad polymer field", "field": "brass_main"})
    assert d["field"] == "polymer_broad"


def test_wire_has_no_bsd_so_no_retrospective(server):
    d = post(server, "/api/plan", {"text": "Nb-rich filaments in the superconducting wire", "field": "wire_60um",
                                   "afm_mode": "hidden"})
    assert d["field"] == "wire_60um" and "BSD" in d["error"] and "actions" not in d
    ok = post(server, "/api/plan", {"text": "Nb-rich filaments in the superconducting wire", "field": "wire_60um"})
    assert ok["ranked"] and all(v["bsd"] is None for x in ok["ranked"] for v in x["values"].values())


def test_feature_card(server):
    c = get(server, "/api/feature?field=brass_main&id=brass_main_0057&text=" + urllib.request.quote(SPONSOR)
            + "&budget_min=20&current=brass_main")
    v = c["verdict"]
    assert v["cause"] in ("topography", "composition", "both", "undetermined")
    assert sum(p["p"] for p in v["probs"]) == pytest.approx(1.0, abs=1e-6)
    assert c["evidence"] and all(e["text"] for e in c["evidence"])
    tiles = {t["id"]: t for t in c["tiles"]}
    assert len(tiles) == 7 and tiles["se"]["state"] == "ok" and tiles["fire"]["state"] == "not acquired"
    with urllib.request.urlopen(server["base"] + tiles["se"]["url"], timeout=30) as r:
        assert r.headers.get_content_type() == "image/png" and r.read(4) == b"\x89PNG"
    paired = {p["label"]: p for p in c["paired"]}
    pk = paired["Peak height (2nd/98th pct.)"]
    assert pk["bsd"] is not None and pk["afm"] is not None and pk["bsd_sigma"] > 0
    assert c["next"] is not None


def test_feature_card_outside_afm(server):
    # brass_main_0135 lies outside the existing AFM scan: no AFM values, a plain flag, AFM tile "not covered"
    c = get(server, "/api/feature?field=brass_main&id=brass_main_0135")
    assert all(p["afm"] is None for p in c["paired"])
    assert any("Outside the existing AFM scan" in f for f in c["flags"])
    assert {t["id"]: t["state"] for t in c["tiles"]}["afm_height"] == "not covered"


def test_bad_requests(server):
    assert "error" in post(server, "/api/plan", {"text": ""}, status=400)
    assert "error" in post(server, "/api/plan", {"text": SPONSOR, "afm_mode": "sideways"}, status=400)
    assert "error" in get(server, "/api/feature?field=brass_main&id=nope", status=404)
    assert "error" in get(server, "/api/field?key=../../etc", status=404)
    # no path traversal out of the static or asset folders
    assert "error" in get(server, "/static/../serve.py", status=404)
    assert "error" in get(server, "/assets/brass_main/../../../README.md", status=404)
    assert "error" in get(server, "/assets/brass_main/%2e%2e/%2e%2e/%2e%2e/README.md", status=404)


def test_page_is_offline_and_locked_down(server):
    with urllib.request.urlopen(server["base"] + "/", timeout=30) as r:
        csp = r.headers["Content-Security-Policy"]
        html = r.read().decode()
    assert "default-src 'self'" in csp and "connect-src 'self'" in csp
    js = get(server, "/static/app.js") + get(server, "/static/app.css")
    for s in (html, js):
        assert "http://" not in s.replace("http://www.w3.org/2000/svg", "") and "https://" not in s


# ----------------------------------------------------------------------------- the worked examples

def _example(server, eid, **kw):
    ex = next(e for e in server["core"].EXAMPLES if e["id"] == eid)
    body = {"text": ex["text"], "field": ex["field"] or "brass_main"}
    if ex["budget_min"]:
        body["budget_min"] = ex["budget_min"]
    body.update(kw)
    return post(server, "/api/plan", body)


def _labels(key):
    from fimi import features as F
    s, f = key.split("_", 1)
    return F.load_features(s, f)


@pytest.mark.parametrize("eid", ["sponsor", "brass_pits", "fine_rough", "broad_step", "wire_nb"])
def test_markers_sit_on_their_feature_and_actions_inside_the_image(server, eid):
    d = _example(server, eid)
    key = d["field"]
    df, lab = _labels(key)
    if "site_x_um" not in df:
        pytest.skip("feature tables predate the site-point columns: run scripts/run_features.py")
    g = get(server, f"/api/field?key={key}")["grid"]
    ny, nx = g["ny"], g["nx"]                                # the page's grid (the wire's labels are 4 x finer)
    ly, lx = lab.shape

    def label_at(u, v):                                      # page coordinates: pixel center = index + 0.5
        return lab[min(ly - 1, int(v / ny * ly)), min(lx - 1, int(u / nx * lx))]
    value = df.set_index("feature_id")["label_value"]
    rows = d["ranked"] + d["served_extra"]
    assert rows
    for x in rows:
        assert label_at(x["mu"], x["mv"]) == value[x["id"]], x["id"]        # the marker is on the feature's own mask
        assert (label_at(x["u"], x["v"]) == value[x["id"]]) == x["centroid_in_mask"]
        c = get(server, f"/api/feature?field={key}&id={x['id']}")
        assert (c["mu"], c["mv"]) == (x["mu"], x["mv"])
        assert any("centroid lies outside" in f for f in c["flags"]) == (not x["centroid_in_mask"])
    for a in d["actions"]:                                   # the image spans 0 .. nx by 0 .. ny (pixel edges)
        w, h = (0.0, 0.0) if a["kind"] == "eds_point" else (a["w_px"], a["h_px"])
        assert a["u"] - w / 2 >= -1e-3 and a["u"] + w / 2 <= nx + 1e-3, (a["n"], a["label"])
        assert a["v"] - h / 2 >= -1e-3 and a["v"] + h / 2 <= ny + 1e-3, (a["n"], a["label"])


def test_example_roughest_is_not_the_border_sliver(server):
    d = _example(server, "fine_rough")
    ids = [x["id"] for x in d["ranked"]]
    assert "polymer_fine_0009" not in ids and "polymer_fine_0006" not in ids     # the two slivers on the left border
    assert all(x["p_match"] < 0.995 for x in d["ranked"])
    # the label of every quoted roughness is the window it was computed with
    whys = [a["why"] for a in d["actions"] if "Sq (" in a["why"]]
    assert whys and all("Sq (1 um windows)" in w and "2 um windows" not in w for w in whys)
    assert any("Sq in 1 um windows" in n for n in d["notes"])


def test_example_most_certain_filaments_get_the_frames(server):
    d = _example(server, "wire_nb")
    assert d["readout"]["n_actions"] == 4 and all(a["kind"] == "se_frame" for a in d["actions"])
    assert all(x["served_by"] for x in d["ranked"][:4])
    assert "rank order" in d["readout"]["method"]
    for u in d["unserved"]:
        assert "lower information per minute" not in u["reason"]


def test_example_step_height_keeps_the_raised_region(server):
    d = _example(server, "broad_step")
    assert d["field"] == "polymer_broad"
    assert any("step" in c["desc"] for c in d["criteria"])
    assert d["ranked"][0]["kind"] == "raised_region"
    p = post(server, "/api/parse", {"text": next(e for e in server["core"].EXAMPLES if e["id"] == "broad_step")["text"]})
    assert {"quantity": "kind", "relation": "is", "kind": "step"}.items() <= {
        k: v for c in p["spec_json"]["criteria"] for k, v in c.items() if c["quantity"] == "kind"}.items()


def test_example_refusal_is_vendor_neutral(server):
    d = _example(server, "refuse")
    q = d["clarification"]["question"]
    assert d["clarification"]["reason"] == "unsupported_measurement" and q.endswith("?")
    assert "fusionscope" not in q.lower() and "quantum design" not in q.lower() and "instrument" in q
