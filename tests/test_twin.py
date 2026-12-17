"""The replay twin: it answers inside the requested footprint, from the recording, and nowhere else.

Synthetic fields only (no sponsor data), so these run anywhere."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fimi import planner as P
from fimi.twin import FieldMaps, Observation, ReplayTwin, synthetic_maps


@pytest.fixture(scope="module")
def maps() -> FieldMaps:
    return synthetic_maps(seed=3)


def _box(x, y, w=3.0):
    return {"kind": "afm_scan", "x_um": x, "y_um": y, "w_um": w, "h_um": w}


def _footprint(maps, act):
    px = maps.px
    nc = int(round(act["w_um"] / px))
    c0, r0 = int(round((act["x_um"] - act["w_um"] / 2) / px)), int(round((act["y_um"] - act["h_um"] / 2) / px))
    return r0, c0, nc


def test_measure_returns_the_recording_inside_the_footprint(maps):
    tw = ReplayTwin(maps)
    act = _box(6.0, 9.0)
    ob = tw.measure(act)
    r0, c0, n = _footprint(maps, act)
    assert ob.status == "ok" and ob.height_um.shape == (n, n) and ob.origin_px == (r0, c0)
    assert np.array_equal(ob.height_um, maps.afm_h[r0:r0 + n, c0:c0 + n])
    assert ob.valid.all()


def test_no_afm_leaks_outside_measured_footprints(maps):
    """Scramble every AFM sample outside the union of the requested footprints: every observation, the
    description and the fast channels are bit-identical. What the twin returns depends on the AFM inside the
    footprints only."""
    acts = [_box(6.0, 9.0), _box(12.0, 5.0, 2.0), _box(9.5, 13.0, 4.0),
            {"kind": "afm_line", "x_um": 8.0, "y_um": 8.0, "length_um": 5.0, "width_um": 0.5, "axis": "x"}]
    keep = np.zeros(maps.shape, bool)
    for a in acts[:3]:
        r0, c0, n = _footprint(maps, a)
        keep[r0:r0 + n, c0:c0 + n] = True
    r0, c0 = int(round((8.0 - 0.25) / maps.px)), int(round((8.0 - 2.5) / maps.px))
    keep[r0:r0 + int(round(0.5 / maps.px)), c0:c0 + int(round(5.0 / maps.px))] = True
    rng = np.random.default_rng(0)
    scrambled = np.where(keep, maps.afm_h, rng.normal(size=maps.shape) * 5.0)
    a, b = ReplayTwin(maps), ReplayTwin(replace(maps, afm_h=scrambled))
    assert a.describe() == b.describe()
    fa, fb = a.fast_channels(), b.fast_channels()
    assert fa.keys() == fb.keys()
    for k in fa:
        if isinstance(fa[k], np.ndarray):
            assert np.array_equal(fa[k], fb[k], equal_nan=True)
    for act in acts:
        oa, ob = a.measure(act), b.measure(act)
        assert oa.status == ob.status == "ok"
        assert np.array_equal(oa.height_um, ob.height_um, equal_nan=True) and np.array_equal(oa.valid, ob.valid)
        assert oa.summary() == ob.summary()
    assert a.log == b.log and a.clock_s == b.clock_s


def test_description_and_fast_channels_do_not_depend_on_afm_at_all(maps):
    other = replace(maps, afm_h=np.random.default_rng(1).normal(size=maps.shape), afm_valid=np.ones(maps.shape, bool))
    a, b = ReplayTwin(maps), ReplayTwin(other)
    assert a.describe() == b.describe()
    assert "afm" not in " ".join(a.fast_channels().keys())


def test_twin_exposes_no_afm_array(maps):
    """No public attribute of the twin (or of the maps it keeps) holds the AFM; the only way in is measure()."""
    tw = ReplayTwin(maps)
    assert tw._maps.afm_h is None and tw._maps.afm_valid is None and tw._maps.exclude is None

    def arrays(o, depth=0):
        if isinstance(o, np.ndarray):
            yield o
        elif isinstance(o, dict) and depth < 3:
            for v in o.values():
                yield from arrays(v, depth + 1)
        elif hasattr(o, "__dict__") and depth < 3:
            for k, v in vars(o).items():
                if not k.startswith("_ReplayTwin__"):          # the name-mangled hidden state
                    yield from arrays(v, depth + 1)

    for a in arrays(tw):
        assert not (a.shape == maps.afm_h.shape and np.array_equal(a, maps.afm_h))
    hidden = [k for k in vars(tw) if k.startswith("_ReplayTwin__")]
    assert sorted(hidden) == ["_ReplayTwin__afm", "_ReplayTwin__exclude", "_ReplayTwin__offset_px", "_ReplayTwin__valid"]


def test_time_is_charged_by_the_instrument_model(maps):
    tw = ReplayTwin(maps)
    m = tw.model
    ob = tw.measure(_box(6.0, 9.0, 3.2))
    assert ob.time_s == pytest.approx(m.afm_scan(3.2, 3.2, tw.mode)["time_s"])
    assert tw.cost(_box(6.0, 9.0, 3.2))["time_s"] == pytest.approx(ob.time_s)
    line = {"kind": "afm_line", "x_um": 8.0, "y_um": 8.0, "length_um": 5.0, "width_um": 0.5}
    ol = tw.measure(line)
    assert ol.time_s == pytest.approx(m.afm_line(5.0, 0.5, tw.mode)["time_s"])
    assert tw.clock_s == pytest.approx(ob.time_s + ol.time_s)
    assert [r["n"] for r in tw.log] == [1, 2]


def test_outside_the_recorded_frame_is_no_data_and_free(maps):
    tw = ReplayTwin(maps)
    ob = tw.measure(_box(0.2, 0.2, 3.0))                 # mostly outside the frame and its valid footprint
    assert ob.status == "no_data" and ob.time_s == 0 and ob.height_um is None and tw.clock_s == 0
    assert tw.log[-1]["status"] == "no_data"


def test_eds_map_is_charged_and_returns_fast_channel_only(maps):
    tw = ReplayTwin(maps)
    ob = tw.measure({"kind": "eds_map", "x_um": 6.0, "y_um": 9.0, "w_um": 3.0, "h_um": 3.0})
    assert ob.status == "ok" and ob.height_um is None and set(ob.eds) == {"cu_rich", "zn_rich"}
    assert ob.time_s == pytest.approx(tw.cost({"kind": "eds_map", "w_um": 3.0, "h_um": 3.0})["time_s"]) and ob.time_s > 0


def test_unregistered_twin_lands_at_a_hidden_offset(maps):
    """The box is answered from commanded + offset; the observation still reports the commanded origin."""
    d = (1.5, -1.0)
    tw = ReplayTwin(maps, positioning="unregistered", stage_offset_um=d)
    act = _box(8.0, 9.0)
    ob = tw.measure(act)
    r0, c0, n = _footprint(maps, act)
    dr, dc = int(round(d[1] / maps.px)), int(round(d[0] / maps.px))
    assert ob.origin_px == (r0, c0)
    assert np.array_equal(ob.height_um, maps.afm_h[r0 + dr:r0 + dr + n, c0 + dc:c0 + dc + n])
    assert "stage_offset" not in str(tw.describe()) and "1.5" not in str(ob.summary()["request"].get("note", ""))
    # a registered twin ignores the offset argument
    assert np.array_equal(ReplayTwin(maps, stage_offset_um=d).measure(act).height_um, maps.afm_h[r0:r0 + n, c0:c0 + n])


def test_dominant_feature_can_be_excluded(maps):
    ys, xs = np.nonzero(maps.exclude)
    act = _box(float(xs.mean() * maps.px), float(ys.mean() * maps.px))
    assert ReplayTwin(maps).measure(act).status == "ok"
    tw = ReplayTwin(maps, exclude_dominant=True)
    ob = tw.measure(act)
    assert ob.status == "declined" and ob.time_s == 0 and ob.height_um is None


def test_core_decides_data_availability(maps):
    """The padding of a box may hang over the edge of the recorded frame; the target (core) decides."""
    px = maps.px
    edge = 20 * px                                           # the synthetic frame starts at pixel 20
    act = {"kind": "afm_scan", "x_um": edge + 1.5 - 0.1, "y_um": 9.0, "w_um": 3.4, "h_um": 3.4,
           "core": [edge + 1.5, 9.0, 3.0, 3.0]}
    assert ReplayTwin(maps).measure(act).status == "ok"


def test_synthetic_instrument_model_is_the_default():
    m = synthetic_maps(seed=0)
    tw = ReplayTwin(m)
    assert isinstance(tw.model, P.InstrumentModel) and isinstance(tw.measure(_box(6.0, 9.0)), Observation)
