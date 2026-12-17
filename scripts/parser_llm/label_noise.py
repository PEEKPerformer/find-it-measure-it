"""Label-noise audit of the hand-written held-out benchmark (run only after the held-out numbers are frozen).

    .venv/bin/python -I scripts/parser_llm/label_noise.py --show          # print the 40 sampled items for judging
    .venv/bin/python -I scripts/parser_llm/label_noise.py --summarize     # rate from the judgment file

The sample is 40 of the 100 held-out ids drawn with random.Random(2026). Each item's gold spec is judged against
the request text and the conventions written in the schema / system prompt (the gold must be *the* reading of the
request under those conventions). Judgments are written by hand into
outputs/parser_llm/label_noise_judgments.json as {id: {"verdict": "ok" | "wrong" | "debatable", "note": "..."}}.
"wrong" = the gold contradicts the request or a stated convention; "debatable" = the request admits two readings
and the conventions do not settle which one is gold. The summary gives both rates with Clopper-Pearson intervals.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import BENCH, ROOT, QuerySpec, clopper_pearson, load_jsonl  # noqa: E402

JUDG = ROOT / "outputs" / "parser_llm" / "label_noise_judgments.json"


def sample() -> list[dict]:
    rows = load_jsonl(BENCH / "heldout_test.jsonl")
    ids = sorted(random.Random(2026).sample([r["id"] for r in rows], 40))
    return [r for r in rows if r["id"] in ids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    rows = sample()
    if a.show:
        for r in rows:
            print(f"{r['id']} [{','.join(r['tags'])}] {r['text']}\n    gold: {QuerySpec.from_dict(r['spec']).summary()}\n")
    if a.summarize:
        j = {k: v for k, v in json.loads(JUDG.read_text()).items() if not k.startswith("_")}   # "_method" note
        assert set(j) == {r["id"] for r in rows}, "judgments must cover exactly the 40 sampled ids"
        n = len(j)
        wrong = sorted(k for k, v in j.items() if v["verdict"] == "wrong")
        deb = sorted(k for k, v in j.items() if v["verdict"] == "debatable")
        out = {"n": n, "seed": 2026, "wrong": len(wrong), "wrong_rate": round(len(wrong) / n, 4),
               "wrong_rate_ci95": clopper_pearson(len(wrong), n), "debatable": len(deb),
               "debatable_rate": round(len(deb) / n, 4), "debatable_rate_ci95": clopper_pearson(len(deb), n),
               "wrong_or_debatable_rate": round((len(wrong) + len(deb)) / n, 4),
               "wrong_or_debatable_ci95": clopper_pearson(len(wrong) + len(deb), n),
               "wrong_ids": wrong, "debatable_ids": deb}
        (ROOT / "outputs" / "parser_llm" / "label_noise_summary.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
