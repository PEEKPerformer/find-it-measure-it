"""A Claude agent drives the replay twin through the MCP tool interface, and the evaluator scores it afterward.

    .venv/bin/python -I scripts/agent_loop.py run   [--only brass/main/sponsor] [--workers 4]
    .venv/bin/python -I scripts/agent_loop.py score

`run` starts one headless Claude Code session per cell (`claude -p`). The session has no built-in tools at all:
its only tools are the six MCP tools of `fimi.loop_tools` (list_fields, describe_field, parse_request, plan,
measure, state), so it cannot read files, run code or see AFM data it has not measured. The raw event stream of
each session is kept in outputs/agent_loop/<cell>.jsonl.

`score` reads those streams, takes the measurements in the order the agent made them, and asks the evaluator
(the only code that sees the AFM truth) which measured tiles satisfy the request. It writes
outputs/agent_loop/results.json and results.md.

Protocol, fixed before the first session was run (December 17, 2026):
- Cells: the 13 requests of the replay test (`fimi.loop_eval.requests_for`), each on its field, tile offset (0, 0),
  registered positioning. One session per cell, no retries for a bad score; a session that crashes is rerun once.
- The pilot session (brass, sponsor request) used the same prompt as the rest and is included, not rerun.
- Score: AFM minutes charged by the twin up to and including the third measured tile that satisfies the request
  (every measurement the agent made is charged, including any it made in a restarted loop). If the agent stops
  with fewer than three, the cell is reported as "stopped at k of 3" with the minutes it spent.
- Comparison on the same 13 cells: the one-shot ranking (`oneshot`), SE texture, and one scan of the whole area,
  all from the same evaluator. No tuning of the prompt on these cells after the first full run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "agent_loop"
TOOLS = ["list_fields", "describe_field", "parse_request", "plan", "measure", "state"]
BUDGET_MIN = 40

SYSTEM = ("You operate the AFM of a combined SEM and AFM instrument (a FusionScope) through six tools. The fast SEM "
          "images of the field already exist. AFM scans are slow, and each one is charged to a clock. The AFM data "
          "is hidden from you until you measure a tile.")

PROMPT = """Field: {sample}/{field}.
Request from the microscope user: "{text}"

Goal: measure three places that satisfy the request, using as little AFM time as possible. You are scored on the
AFM minutes spent when your third satisfying scan completes, so every scan that misses costs you.

Use the tools to look at the field, plan, measure and update. Start the loop once with plan(sample, field,
request); after that call plan with no arguments. You may measure the planner's proposal, or a different tile
from its ranking if you have a reason: measure(action={{"tile": "<id>"}}). Stop when you are confident that three
measured tiles satisfy the request, or after {budget} minutes of AFM time.

Finish with three lines: the tiles you believe satisfy the request, the AFM minutes used, and why you chose and
stopped as you did."""


def cells():
    sys.path.insert(0, str(ROOT / "src"))
    from fimi import loop_eval as E
    return [(s, f, k, t) for s, f in E.FIELDS for k, t in E.requests_for(s).items()]


def run_cell(cell, model=None):
    s, f, k, t = cell
    tag = f"{s}_{f}_{k}"
    out = OUT / f"{tag}.jsonl"
    cfg = OUT / "mcp.json"
    cmd = ["claude", "-p", PROMPT.format(sample=s, field=f, text=t, budget=BUDGET_MIN), "--mcp-config", str(cfg),
           "--strict-mcp-config", "--tools", "", "--allowedTools", *[f"mcp__fimi__{x}" for x in TOOLS],
           "--system-prompt", SYSTEM, "--output-format", "stream-json", "--verbose", "--no-session-persistence"]
    if model:
        cmd += ["--model", model]
    t0 = time.time()
    for attempt in (1, 2):
        with out.open("w") as fh:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.PIPE, text=True, timeout=1500)
        if p.returncode == 0 and out.stat().st_size > 0:
            break
    print(f"  {tag}: exit {p.returncode}, {time.time() - t0:.0f} s", flush=True)
    return tag, p.returncode


def parse_stream(path: Path) -> dict:
    """Tool calls and results of one session, in order."""
    calls, pending, final, model = [], {}, "", None
    for line in path.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "system" and e.get("subtype") == "init":
            model, tools = e.get("model"), e.get("tools")
            assert all(x.startswith("mcp__fimi__") for x in tools), f"{path.name}: session had other tools: {tools}"
        elif e.get("type") == "assistant":
            for c in e["message"]["content"]:
                if c["type"] == "tool_use":
                    pending[c["id"]] = dict(tool=c["name"].replace("mcp__fimi__", ""), args=c["input"])
                elif c["type"] == "text":
                    final = c["text"]
        elif e.get("type") == "user":
            for c in e["message"]["content"]:
                if isinstance(c, dict) and c.get("type") == "tool_result" and c.get("tool_use_id") in pending:
                    rec = pending.pop(c["tool_use_id"])
                    txt = c.get("content")
                    txt = txt[0].get("text", "") if isinstance(txt, list) and txt else str(txt)
                    try:
                        rec["result"] = json.loads(txt)
                    except json.JSONDecodeError:
                        rec["result"], rec["error"] = None, txt[:300]
                    calls.append(rec)
    return dict(calls=calls, final=final, model=model)


def score_cell(cell) -> dict | None:
    s, f, k, t = cell
    path = OUT / f"{s}_{f}_{k}.jsonl"
    if not path.exists() or path.stat().st_size == 0:
        return None
    from fimi import loop_eval as E
    S = parse_stream(path)
    ev = E.Evaluator(E.setup(s, f), t)
    ids = [str(x) for x in ev.st.tiles.df["feature_id"]]
    clock, hits, seq, to3, seen = 0.0, 0, [], None, set()
    for c in S["calls"]:
        if c["tool"] != "measure" or not c.get("result"):
            continue
        ob, res = c["result"].get("observation", {}), c["result"].get("result", {}) or {}
        clock += float(ob.get("time_s") or 0.0)
        tile = res.get("tile")
        kind = res.get("kind") or (c["args"].get("action") or {}).get("kind")
        ok = ob.get("status") == "ok" and tile in ids and tile not in seen and kind == "afm_scan"
        seen.add(tile)
        q = bool(ok and ev.qual[ids.index(tile)])
        hits += q
        seq.append(dict(kind=res.get("kind") or (c["args"].get("action") or {}).get("kind"), tile=tile,
                        status=ob.get("status"), qualifies=q, clock_min=round(clock / 60, 2)))
        if hits == 3 and to3 is None:
            to3 = clock / 60
    order = ev.orders()
    n = {x: sum(1 for c in S["calls"] if c["tool"] == x) for x in TOOLS}
    planned = [c for c in S["calls"] if c["tool"] == "measure"]
    own_choice = sum(1 for c in planned if (c["args"].get("action") or {}).get("tile"))
    return dict(cell=f"{s}/{f}|{k}", request=t, model=S["model"], calls=n, n_measure=len(seq), sequence=seq,
                hits=int(hits), agent_min_to_3=to3, agent_min_total=clock / 60, own_tile_choices=own_choice,
                oneshot_min=ev.sites_to_m(order["oneshot"]) * ev.t_site / 60,
                se_texture_min=ev.sites_to_m(order["se_texture"]) * ev.t_site / 60,
                whole_field_min=ev.t_whole / 60, n_qualifying=int(ev.n_qual), final=S["final"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "score"])
    ap.add_argument("--only", help="one cell as sample/field/key, e.g. brass/main/sponsor")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model")
    ap.add_argument("--skip-existing", action="store_true", help="do not rerun a cell that already has a session")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    C = cells()
    if a.only:
        C = [c for c in C if f"{c[0]}/{c[1]}/{c[2]}" == a.only]
    if a.mode == "run":
        if a.skip_existing:
            C = [c for c in C if not ((OUT / f"{c[0]}_{c[1]}_{c[2]}.jsonl").exists() and (OUT / f"{c[0]}_{c[1]}_{c[2]}.jsonl").stat().st_size)]
        (OUT / "mcp.json").write_text(json.dumps({"mcpServers": {"fimi": {"command": "sh", "args": [
            "-c", f"cd '{ROOT}' && exec .venv/bin/python -I -W ignore -m fimi.loop_tools"]}}}))
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda c: run_cell(c, a.model), C))
        return
    import warnings
    warnings.simplefilter("ignore")
    rows = [r for r in (score_cell(c) for c in C) if r]
    (OUT / "results.json").write_text(json.dumps(dict(protocol=__doc__, budget_min=BUDGET_MIN, cells=rows), indent=1))
    L = ["| field, request | agent: scans, of which satisfy | agent min to 3 | agent min in all | one-shot ranking | SE texture | whole area |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        a3 = f"{r['agent_min_to_3']:.1f}" if r["agent_min_to_3"] is not None else f"stopped at {r['hits']} of 3 ({r['agent_min_total']:.1f} min)"
        L.append(f"| {r['cell'].replace('|', ', ')} | {r['n_measure']}, {r['hits']} | {a3} | {r['agent_min_total']:.1f} | {r['oneshot_min']:.1f} | {r['se_texture_min']:.1f} | "
                 f"{r['whole_field_min']:.1f} |")
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
