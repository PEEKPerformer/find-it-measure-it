"""Thin tool interface to the closed loop: six tools over a replay twin, as a Python API (LoopSession) and
as a local MCP server over stdio.

    .venv/bin/python -I -m fimi.loop_tools            # MCP server: JSON-RPC 2.0, one JSON object per line,
                                                      # on stdin / stdout. No socket is opened.

Tools: list_fields, describe_field, parse_request, plan, measure, state.

The server holds the twin; a client sees fast-channel summaries, the planner's reasoning, and the summary of
each measurement it asked for. No tool returns AFM data that was not measured in the session, and no tool
returns raw arrays (the sponsor data stay in this process). The MCP layer is written out by hand (the `mcp`
package is not a dependency of this project): initialize, tools/list, tools/call and ping are implemented,
which is what a tool-calling client needs.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from fimi import planner as P
from fimi.loop import SequentialPlanner, build_tiles, decide_acquisitions, tile_costs
from fimi.query import parse
from fimi.twin import OBSERVED_OFFSETS_UM, ReplayTwin

FIELDS = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "60um")]
TILE_UM, WINDOW_UM = 3.0, 1.0


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return round(float(o), 4) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class LoopSession:
    """One planning session on one field at a time. `provider(sample, field) -> (twin, site table or None,
    priors or None)` lets tests run it on a synthetic field; the default loads the recorded fields."""

    def __init__(self, provider=None, fields=None):
        self.fields = list(fields or FIELDS)
        self._provider = provider or self._default_provider
        self.twin = self.tiles = self.planner = None
        self.key = None
        self.pending = None
        self.acquired: list = []

    @staticmethod
    def _default_provider(sample, field, **twin_kw):
        from fimi import loop_eval as E
        st = E.setup(sample, field)
        tw = st.twin(**twin_kw)
        return tw, st.tiles, {c: E.lofo_prior(sample, field, c) for c in ("full", "shipping")}

    # ---- tools
    def list_fields(self) -> dict:
        out = []
        for s, f in self.fields:
            ch = ["se"] + (["bsd_quadrants"] if (s, f) in P.BSD_FIELDS else []) + \
                (["eds"] if P.EDS_KEY.get((s, f)) else [])
            out.append({"sample": s, "field": f, "fast_channels": ch,
                        "afm": "recorded frame, replayed on request (hidden until measured)"})
        return {"fields": out, "note": "A replay twin: AFM requests are answered from the recorded frame inside the "
                                       "requested footprint, and charged by the instrument model. Not a simulation."}

    def _open(self, sample, field, **twin_kw):
        key = (sample, field, tuple(sorted(twin_kw.items())))
        if self.key != key:
            if (sample, field) not in self.fields:
                raise ValueError(f"unknown field {sample}/{field}; list_fields gives the choices")
            got = self._provider(sample, field, **twin_kw)
            self.twin, tiles, self.priors = got
            self.tiles = tiles if hasattr(tiles, "box_action") else build_tiles(self.twin, tiles, tile_um=TILE_UM,
                                                                              window_um=WINDOW_UM)
            self.key, self.planner, self.pending, self.acquired = key, None, None, []
        return self.twin

    def describe_field(self, sample: str, field: str) -> dict:
        """Fast-channel summary. No AFM value."""
        tw = self._open(sample, field) if self.key is None or self.key[:2] != (sample, field) else self.twin
        d = tw.describe()
        t = self.tiles
        costs = tile_costs(tw, t)
        whole = float(tw.model.afm_scan(max(d["size_um"]))["time_s"])
        fr = d["afm"]["recorded_frame_field_um"]
        if fr:
            whole = float(tw.model.afm_scan(max(fr[1] - fr[0], fr[3] - fr[2]))["time_s"])
        df = t.df
        d.update(candidate_tiles=len(t), tile_um=t.tile_um, afm_box_um=round(t.box_um, 3),
                 cost_s={"afm_tile_box": round(costs["afm_tile_s"], 1), "eds_tile_map": round(costs["eds_tile_s"], 1),
                         "afm_whole_frame": round(whole, 1)},
                 acquisition_rule=decide_acquisitions(tw.channel_times(), whole, costs["afm_tile_s"]),
                 tile_se_texture_p10_p50_p90=[round(float(x), 4) for x in np.nanpercentile(df["se_texture"], [10, 50, 90])],
                 observed_stage_offsets_um=[round(r[1], 2) for r in OBSERVED_OFFSETS_UM],
                 positioning_note="commands land where asked only in the 'registered' twin; see plan(registration=...)")
        if "bsd_sq_nm" in df and np.isfinite(df["bsd_sq_nm"].to_numpy(float)).any():
            d["tile_bsd_sq_prior_gain_nm_p10_p50_p90"] = [round(float(x), 2) for x in np.nanpercentile(df["bsd_sq_nm"], [10, 50, 90])]
        return d

    def parse_request(self, text: str) -> dict:
        spec = parse(text)
        crit = [{"quantity": c.quantity, "relation": c.relation, "value": c.value, "unit": c.unit,
                 "strength": c.strength, "material": getattr(c, "material", None)} for c in spec.criteria]
        ok = any(c.quantity in ("roughness", "relief") for c in spec.criteria)
        return {"text": text, "summary": spec.summary(), "criteria": crit,
                "sequential_planner": "supported" if ok else "needs a roughness or relief criterion"}

    def plan(self, sample: str | None = None, field: str | None = None, request: str | None = None,
             config: str = "full", lookahead: bool = True, eds: str = "map", positioning: str = "registered",
             stage_offset_um=(0.0, 0.0), registration: str = "assumed", reg_box_um: float = 8.0, top: int = 5) -> dict:
        """Next action and why. Giving sample, field and request starts a new loop; with none of them the
        current loop continues."""
        if request is not None:
            kw = {} if positioning == "registered" else {"positioning": positioning, "stage_offset_um": tuple(stage_offset_um)}
            self._open(sample, field, **kw)
            self.twin.clock_s, self.twin.log = 0.0, []
            cfg = "shipping" if (config == "shipping" or self.tiles.B is None) else "full"
            ref = None
            if registration == "scan_first":
                fast = self.twin.fast_channels()
                ref = ({"kind": "bsd", "map": fast["bsd_h"], "valid": fast["bsd_valid"]} if (cfg == "full" and "bsd_h" in fast)
                       else {"kind": "se", "map": np.asarray(fast["se_image"], float)})
            pri = (self.priors or {}).get(cfg) if isinstance(self.priors, dict) else None
            self.planner = SequentialPlanner(self.tiles, request, prior=pri, config=cfg, lookahead=lookahead, eds=eds,
                                             costs=tile_costs(self.twin, self.tiles), registration=registration,
                                             reg_box_um=reg_box_um, reg_reference=ref)
        if self.planner is None:
            raise ValueError("no loop is open: call plan with sample, field and request")
        step = self.planner.plan()
        if step is None:
            self.pending = None
            return {"action": None, "why": "no candidate tile is left"}
        self.pending = step["action"]
        rk = self.planner.ranking(top)
        look = step.get("lookahead") or {}
        best = sorted(look.items(), key=lambda kv: -kv[1]["score"])[:3]
        return {"action": {k: v for k, v in step["action"].items() if k != "core"}, "purpose": step.get("purpose"),
                "why": step["why"], "cost_s": self.twin.cost(step["action"])["time_s"],
                "lookahead_top": [{"tile": k, "p_match": v["p"], "expected_hits_in_horizon": v["score"],
                                   "information_gain": v["info_gain"]} for k, v in best],
                "top_ranked": rk.to_dict("records"), "clock_min": self.twin.clock_s / 60}

    def measure(self, action: dict | None = None) -> dict:
        """Run an action on the twin (default: the one plan() just proposed) and update the belief."""
        if self.planner is None:
            raise ValueError("no loop is open: call plan first")
        act = dict(action) if action else self.pending
        if act is None:
            raise ValueError("nothing to measure: call plan first or pass an action")
        if "tile" in act and "x_um" not in act:          # a tile id is enough
            i = self.planner._index(act["tile"])
            act = self.tiles.eds_action(i) if act.get("kind") == "eds_map" else self.tiles.box_action(i)
        elif act.get("kind") == "afm_scan" and "tile" in act and "core" not in act:
            act["core"] = self.tiles.box_action(self.planner._index(act["tile"]))["core"]
        if "tile" not in act and act.get("purpose") != "registration":
            ob = self.twin.measure(act)                    # a free-form box or line: returned, not folded into the belief
            self.pending = None
            return {"observation": ob.summary(), "note": "free-form request: measured and charged, not used by the planner",
                    "clock_min": self.twin.clock_s / 60}
        ob = self.twin.measure(act)
        rec = self.planner.update(act, ob)
        self.pending = None
        b0, b1 = rec.pop("belief_before"), rec.pop("belief")
        return {"observation": ob.summary(), "result": rec, "belief_before": b0, "belief_after": b1,
                "clock_min": self.twin.clock_s / 60}

    def state(self) -> dict:
        if self.planner is None:
            return {"open": False, "note": "no loop is open"}
        d = self.planner.state()
        d.update(open=True, sample=self.twin.sample, field=self.twin.field, clock_min=self.twin.clock_s / 60,
                 log=self.twin.log, ranking=self.planner.ranking(8).to_dict("records"))
        return d


# =============================================================================== MCP over stdio (hand-written)

TOOLS = [
    {"name": "list_fields", "description": "Fields of the replay twin and their fast channels.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "describe_field", "description": "Fast-channel summary of one field (SE, BSD, EDS); no AFM values. "
                                              "Includes acquisition and measurement times.",
     "inputSchema": {"type": "object", "properties": {"sample": {"type": "string"}, "field": {"type": "string"}},
                     "required": ["sample", "field"]}},
    {"name": "parse_request", "description": "Parse a natural-language measurement request into criteria.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "plan", "description": "Next measurement and the reason. Pass sample, field and request to start a loop; "
                                    "call with no arguments to continue after measure.",
     "inputSchema": {"type": "object", "properties": {
         "sample": {"type": "string"}, "field": {"type": "string"}, "request": {"type": "string"},
         "config": {"type": "string", "enum": ["full", "shipping"]}, "lookahead": {"type": "boolean"},
         "eds": {"type": "string", "enum": ["map", "on_demand", "none"]},
         "positioning": {"type": "string", "enum": ["registered", "unregistered"]},
         "stage_offset_um": {"type": "array", "items": {"type": "number"}},
         "registration": {"type": "string", "enum": ["assumed", "scan_first"]}, "reg_box_um": {"type": "number"},
         "top": {"type": "integer"}}}},
    {"name": "measure", "description": "Run a measurement on the twin (default: the action plan proposed), charge its "
                                       "time and update the calibration and the ranking. Returns statistics, not arrays.",
     "inputSchema": {"type": "object", "properties": {"action": {"type": "object"}}}},
    {"name": "state", "description": "Current belief: gain, thickness coefficient, proxy weights, measured tiles, "
                                     "ranking, clock, log.",
     "inputSchema": {"type": "object", "properties": {}}},
]


def handle(session: LoopSession, msg: dict) -> dict | None:
    """One JSON-RPC message -> response (None for notifications)."""
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": params.get("protocolVersion", "2024-11-05"), "capabilities": {"tools": {}},
            "serverInfo": {"name": "fimi-loop", "version": "0.1"},
            "instructions": "Replay twin of recorded correlative fields. plan -> measure -> plan ... ; state at any time."}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if name not in {t["name"] for t in TOOLS}:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {name!r}"}}
        try:
            res = _clean(getattr(session, name)(**args))
            return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": json.dumps(res)}],
                                                            "isError": False}}
        except Exception as e:  # noqa: BLE001  (a tool error is a result, not a transport failure)
            return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}],
                                                            "isError": True}}
    if mid is None:
        return None                                        # notifications (e.g. notifications/initialized)
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method {method!r} not found"}}


def serve(session: LoopSession | None = None, stdin=None, stdout=None) -> None:
    session = session or LoopSession()
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            out = handle(session, msg)
        if out is not None:
            stdout.write(json.dumps(out) + "\n")
            stdout.flush()


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore")
    serve()
