"""One full plan -> measure -> update -> re-plan loop, driven through the MCP tool interface.

    .venv/bin/python -I scripts/loop_session.py [--sample brass --field main --request "..."] [--budget-min 20]

Starts `python -I -m fimi.loop_tools` as a child process and talks to it over stdin / stdout only (JSON-RPC,
one object per line; no socket). Writes a readable transcript to outputs/loop/session_transcript.md and the
raw messages to outputs/loop/session_messages.jsonl. The client stops when the planner's own expected number
of targets found reaches 2.5, or at the AFM budget. It never sees AFM that was not measured; the last section
of the transcript ("reveal") is written by the evaluator after the session, outside the tool interface.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "loop"
SPONSOR = "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"


class Client:
    def __init__(self, raw_path: Path):
        self.p = subprocess.Popen([sys.executable, "-I", "-W", "ignore", "-m", "fimi.loop_tools"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=str(ROOT))
        self.n = 0
        self.raw = raw_path.open("w")

    def rpc(self, method, params=None, notify=False):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self.n += 1
            msg["id"] = self.n
        self.raw.write(json.dumps({"->": msg}) + "\n")
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()
        if notify:
            return None
        out = json.loads(self.p.stdout.readline())
        self.raw.write(json.dumps({"<-": out}) + "\n")
        return out

    def tool(self, name, **args):
        r = self.rpc("tools/call", {"name": name, "arguments": args})["result"]
        text = r["content"][0]["text"]
        if r.get("isError"):
            raise RuntimeError(text)
        return json.loads(text)

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)
        self.raw.close()


def _g(belief):
    ph = belief.get("phys")
    if not ph:
        return "no BSD on this field"
    g = ph["gain"]
    s = f"gain {g['mean']:.2f} +- {100 * g['rel_sd_statistical']:.0f} %"
    if "k_nm_per_pct" in ph:
        k = ph["k_nm_per_pct"]
        s += f", thickness coefficient {k['mean']:.1f} +- {k['sd']:.1f} nm per 1 %"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="brass")
    ap.add_argument("--field", default="main")
    ap.add_argument("--request", default=SPONSOR)
    ap.add_argument("--budget-min", type=float, default=20.0)
    ap.add_argument("--config", default="full")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    c = Client(OUT / "session_messages.jsonl")
    L = ["# One closed loop through the tool interface", "",
         "Client: `scripts/loop_session.py`. Server: `python -I -m fimi.loop_tools` (MCP over stdio, child process, "
         "no socket). The server holds a replay twin of the recorded field; the client sees what is printed here.", ""]
    init = c.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "loop_session", "version": "0.1"}})
    c.rpc("notifications/initialized", notify=True)
    tools = c.rpc("tools/list")["result"]["tools"]
    L += [f"**initialize** -> server `{init['result']['serverInfo']['name']}`, protocol {init['result']['protocolVersion']}", "",
          "**tools/list** -> " + ", ".join(f"`{t['name']}`" for t in tools), ""]
    lf = c.tool("list_fields")
    L += ["## list_fields", ""] + [f"- {f['sample']}/{f['field']}: {', '.join(f['fast_channels'])}" for f in lf["fields"]] + ["", lf["note"], ""]
    d = c.tool("describe_field", sample=a.sample, field=a.field)
    L += [f"## describe_field({a.sample}, {a.field})", "",
          f"- size {d['size_um'][0]} x {d['size_um'][1]} um, pixel {d['pixel_um']:.4f} um; channels: {', '.join(d['channels'])}",
          f"- {d['candidate_tiles']} candidate tiles of {d['tile_um']:g} um; AFM box {d['afm_box_um']} um",
          f"- time: AFM tile box {d['cost_s']['afm_tile_box']} s, EDS tile map {d['cost_s']['eds_tile_map']} s, "
          f"whole AFM frame {d['cost_s']['afm_whole_frame']} s",
          f"- fast-channel acquisition (s): {d['channel_acquisition_s']}"]
    for ch, r in d["acquisition_rule"].items():
        if isinstance(r, dict):
            L.append(f"- acquisition rule, {r['why']}")
    if "bsd_height_prior_gain_p2_p98_nm" in d:
        L.append(f"- BSD height at the prior gain, p2 to p98: {d['bsd_height_prior_gain_p2_p98_nm']} nm; "
                 f"tile BSD Sq p10 / p50 / p90: {d.get('tile_bsd_sq_prior_gain_nm_p10_p50_p90')} nm")
    if "eds_class_area_fraction" in d:
        L.append(f"- EDS class area fractions: {d['eds_class_area_fraction']}")
    L += [f"- AFM: {d['afm']['note']}; mode {d['afm']['mode']}", ""]
    pr = c.tool("parse_request", text=a.request)
    L += ["## parse_request", "", f"> {a.request}", "", f"- {pr['summary']}", f"- sequential planner: {pr['sequential_planner']}", ""]
    L += ["## The loop", ""]
    step = c.tool("plan", sample=a.sample, field=a.field, request=a.request, config=a.config)
    k = 0
    measured = []
    while step.get("action"):
        k += 1
        act = step["action"]
        L += [f"### Step {k}", "",
              f"**plan** -> {act['kind']} on `{act.get('tile')}` at ({act['x_um']:.1f}, {act['y_um']:.1f}) um, "
              f"{act['w_um']:.2f} um box, {step['cost_s']:.0f} s. Purpose: {step['purpose']}.", "", f"- why: {step['why']}"]
        if step.get("lookahead_top"):
            L.append("- lookahead (expected targets in the horizon): " + "; ".join(
                f"{x['tile']} {x['expected_hits_in_horizon']:.2f} (P {x['p_match']:.2f}, information {x['information_gain']:+.3f})"
                for x in step["lookahead_top"]))
        L.append("- top of the ranking: " + ", ".join(f"{r['tile']} P={r['p_match']:.2f}" for r in step["top_ranked"] if r["status"] == "open"))
        m = c.tool("measure")
        ob, res = m["observation"], m.get("result", {})
        if ob["status"] != "ok":
            L += ["", f"**measure** -> {ob['status']}: {ob.get('note', '')}", ""]
        else:
            measured.append(act.get("tile"))
            L += ["", f"**measure** -> ok, {ob['time_s']:.0f} s; clock {m['clock_min']:.1f} min. "
                  f"Tile Sq {res.get('afm_sq_nm', float('nan')):.2f} nm, relief {res.get('afm_relief_nm', float('nan')):.1f} nm "
                  f"(box p2 to p98 {ob.get('height_p2_p98_nm')} nm).", "",
                  f"- calibration before: {_g(m['belief_before'])}", f"- calibration after:  {_g(m['belief_after'])}",
                  f"- proxy weights after: " + ", ".join(f"{n} {w:+.2f}" for n, w in m["belief_after"]["proxy"]["weights"].items())
                  + f"; residual sd {m['belief_after']['proxy']['noise_sd']:.2f} (log)", ""]
        st = c.tool("state")
        L += [f"**state** -> measured {len(st['measured'])}, expected targets found {st['expected_targets_found']:.2f}, "
              f"AFM {st['afm_min']:.1f} min, open tiles {st['open_tiles']}.", ""]
        if st["expected_targets_found"] >= 2.5:
            L += [f"Stop: the planner's expected number of targets found is {st['expected_targets_found']:.2f} (>= 2.5).", ""]
            break
        if st["afm_min"] >= a.budget_min:
            L += [f"Stop: AFM budget of {a.budget_min:g} min reached.", ""]
            break
        step = c.tool("plan")
    st = c.tool("state")
    L += ["## Final state", "", f"- AFM time {st['afm_min']:.1f} min in {len(st['measured'])} boxes: {', '.join(st['measured'])}",
          f"- {_g(st)}", "- ranking (measured tiles carry their AFM value):", "",
          "| tile | status | P(match) | predicted (nm) | 68 % interval | AFM (nm) |", "|---|---|---|---|---|---|"]
    for r in st["ranking"]:
        pk = next(x for x in r if x.startswith("pred_"))
        ak = next(x for x in r if x.startswith("afm_"))
        L.append(f"| {r['tile']} | {r['status']} | {r['p_match']:.2f} | {r[pk]:.1f} | {r['lo_nm']:.1f} to {r['hi_nm']:.1f} | "
                 f"{'' if r[ak] is None else format(r[ak], '.1f')} |")
    L.append("")
    c.close()
    # ---- reveal (evaluator, outside the tool interface)
    sys.path.insert(0, str(ROOT / "src"))
    from fimi import loop_eval as E
    ev = E.Evaluator(E.setup(a.sample, a.field), a.request)
    ids = [str(x) for x in ev.st.tiles.df["feature_id"]]
    q = [bool(ev.qual[ids.index(t)]) for t in measured]
    order = ev.orders()
    L += ["## Reveal (written by the evaluator after the session; not available through the tools)", "",
          f"- {ev.n_qual} of {int(ev.scorable.sum())} scored tiles qualify under the request evaluated on the AFM.",
          f"- of the {len(measured)} tiles measured, {sum(q)} qualify: " + ", ".join(f"{t} {'yes' if x else 'no'}" for t, x in zip(measured, q)),
          f"- third qualifying tile reached after {q.index(True, q.index(True, q.index(True) + 1) + 1) + 1 if sum(q) >= 3 else 'more than ' + str(len(q))} boxes; "
          f"one-shot planner order: {ev.sites_to_m(order['oneshot']):.0f} boxes; SE-texture order: {ev.sites_to_m(order['se_texture']):.0f} boxes; "
          f"oracle 3.", ""]
    (OUT / "session_transcript.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'session_transcript.md'} ({k} steps, {len(measured)} boxes, {sum(q)} qualifying)")


if __name__ == "__main__":
    main()
