"""List and count the remaining errors of scored runs (for the error categories in docs/findings/parser_llm.md).

    .venv/bin/python -I scripts/parser_llm/errors.py --split heldout --runs rules,ft_con_ho,... [--show]

Prints, per run, how often each scored field is wrong among the non-exact items, the overlap of failures between
runs, and (with --show) every failure with the predicted and gold summaries. Category labels are then assigned by
hand from this listing and recorded in outputs/parser_llm/error_categories.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import MET  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--by", choices=["family", "tag", "gold_clar_reason"], default=None,
                    help="exact match per val family / held-out tag / gold clarification reason")
    ap.add_argument("--categories", action="store_true",
                    help="count the hand-assigned categories in outputs/parser_llm/error_categories.json")
    a = ap.parse_args()
    if a.categories:
        cats = json.loads((MET.parent / "error_categories.json").read_text())
        out = {}
        for r in a.runs.split(","):
            items = json.loads((MET / a.split / f"{r}.json").read_text())["items"]
            bad = {i["id"] for i in items if not i["exact"]}
            ids = [x for v in cats[r].values() for x in v]
            assert len(ids) == len(set(ids)), f"{r}: an id is in two categories"
            assert set(ids) == bad, f"{r}: categories {sorted(set(ids) ^ bad)} do not match the failures"
            out[r] = {"n_items": len(items), "n_fail": len(bad),
                      "categories": {k: len(v) for k, v in sorted(cats[r].items(), key=lambda kv: -len(kv[1]))}}
            print(f"== {r}: {len(bad)} failures")
            for k, n in out[r]["categories"].items():
                print(f"   {n:3d}  {k}")
        both = set.intersection(*[{i["id"] for i in json.loads((MET / a.split / f"{r}.json").read_text())["items"]
                                   if not i["exact"]} for r in a.runs.split(",")])
        out["failed_by_all"] = sorted(both)
        (MET.parent / "error_categories_counts.json").write_text(json.dumps(out, indent=1))
        print(f"== failed by all runs: {len(both)}")
        return
    if a.by:
        from score import gold_rows
        gold = gold_rows(a.split)

        def keys(g):
            if a.by == "family":
                return [g.get("family", "?")]
            if a.by == "tag":
                return g.get("tags", []) or ["?"]
            sp = g["spec"]
            return [sp["clarification_reason"] if sp["clarification_needed"] else "(no clarification)"]
        table = {}
        for r in a.runs.split(","):
            items = json.loads((MET / a.split / f"{r}.json").read_text())["items"]
            for i in items:
                for k in keys(gold[i["id"]]):
                    table.setdefault(k, {}).setdefault(r, []).append(i["exact"])
        runs = a.runs.split(",")
        print("| " + a.by + " | n | " + " | ".join(runs) + " |")
        print("|---|---|" + "---|" * len(runs))
        for k in sorted(table, key=lambda k: -len(next(iter(table[k].values())))):
            n = len(next(iter(table[k].values())))
            print(f"| {k} | {n} | " + " | ".join(f"{sum(table[k][r]) / len(table[k][r]):.2f}" if r in table[k] else "-" for r in runs) + " |")
        return
    runs = a.runs.split(",")
    fails = {}
    for r in runs:
        d = json.loads((MET / a.split / f"{r}.json").read_text())
        items = d["items"]
        bad = [i for i in items if not i["exact"]]
        fails[r] = {i["id"] for i in bad}
        c = Counter(f for i in bad for f, ok in i["fields"].items() if not ok)
        print(f"== {r}: {len(bad)} / {len(items)} not exact; wrong fields among them: {dict(c.most_common())}")
        if a.show:
            for i in bad:
                wrong = [f for f, ok in i["fields"].items() if not ok]
                print(f"  {i['id']} {i['text']}\n     wrong: {', '.join(wrong)}\n     pred: {i['pred_summary'][:300]}\n     gold: {i['gold_summary']}")
    if len(runs) > 1:
        allf = set.intersection(*fails.values())
        print(f"== failed by every run ({len(allf)}): {sorted(allf)}")
        for r in runs:
            others = set.union(*(fails[o] for o in runs if o != r)) if len(runs) > 1 else set()
            print(f"   only {r} fails: {sorted(fails[r] - others)}")


if __name__ == "__main__":
    main()
