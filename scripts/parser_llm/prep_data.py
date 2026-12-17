"""Prepare the LLM-parser experiment data from the repo's query benchmark (runs on the Mac, no model).

    .venv/bin/python -I scripts/parser_llm/prep_data.py

Writes outputs/parser_llm/data/:
    train.jsonl, val.jsonl            {id, family, tags, text, target}; target = the canonical compact JSON
                                      exactly as fimi.query.render_llm_messages writes few-shot answers
    heldout.jsonl                     {id, text} only (no gold on the cluster; scored on the Mac at the end)
    val_sel200.jsonl                  200 val rows, stratified by family (seed 0): prompt/checkpoint selection
    train_500.jsonl, train_1500.jsonl nested random subsets of train (seed 0) for the data-scaling point
    train_plus_val600.jsonl           train + the val rows not in val_sel200 (all families and clarification
                                      reasons), minus the one val row whose text is a held-out request (599 rows)
    val_think32.jsonl                 32 rows of val_sel200 (seed 1) for the thinking-on vs off comparison
    prompts.json                      chat prefixes (system [+ few-shot turns]); the request is appended as
                                      the last user turn:
                                        zs  = render_llm_messages(n_shots=0)                 system + schema
                                        fs8 = render_llm_messages(n_shots=8)                 system + schema + 8 shots
                                        ft  = render_llm_messages(n_shots=0, include_schema=False)  system only
    schema.json                       fimi.query.json_schema(), the grammar for constrained decoding
    manifest.json                     counts, seeds, sha256 of the frozen query.py and schema
Prompts, schema and targets come from the frozen copy of src/fimi/query.py (scripts/parser_llm/frozen.py).
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen import fingerprint, load_query  # noqa: E402

_Q = load_query()   # the frozen src/fimi/query.py (scripts/parser_llm/frozen.py)
QuerySpec, json_schema, render_llm_messages = _Q.QuerySpec, _Q.json_schema, _Q.render_llm_messages

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks" / "queries"
OUT = ROOT / "outputs" / "parser_llm" / "data"


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def target_of(spec: dict) -> str:
    # identical to the assistant turns in render_llm_messages
    return json.dumps(QuerySpec.from_dict(spec).to_dict(), separators=(",", ":"))


def write(p: Path, rows: list[dict]) -> None:
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = load(BENCH / "train.jsonl"), load(BENCH / "val.jsonl"), load(BENCH / "heldout_test.jsonl")
    for r in train + val:
        assert json.loads(target_of(r["spec"])) == r["spec"], r["id"]
    tr = [{"id": r["id"], "family": r["family"], "tags": r["tags"], "text": r["text"], "target": target_of(r["spec"])} for r in train]
    va = [{"id": r["id"], "family": r["family"], "tags": r["tags"], "text": r["text"], "target": target_of(r["spec"])} for r in val]
    te = [{"id": r["id"], "text": r["text"]} for r in test]
    write(OUT / "train.jsonl", tr)
    write(OUT / "val.jsonl", va)
    write(OUT / "heldout.jsonl", te)

    # stratified 200-row selection subset of val (by family, proportional, seed 0)
    rng = random.Random(0)
    by_fam = defaultdict(list)
    for r in va:
        by_fam[r["family"]].append(r)
    sel = []
    for fam, rows in sorted(by_fam.items()):
        k = max(1, round(200 * len(rows) / len(va)))
        sel += rng.sample(rows, min(k, len(rows)))
    rng.shuffle(sel)
    sel = sel[:200]
    sel_ids = {r["id"] for r in sel}
    write(OUT / "val_sel200.jsonl", [r for r in va if r["id"] in sel_ids])
    # train + the 600 val rows outside the selection subset: the families (and clarification reasons
    # unknown_sample / property_not_available / ambiguous) that train.jsonl never contains
    # (minus any val row whose text is also a held-out request: v00110 == h092)
    ho_texts = {r["text"].strip().lower() for r in te}
    extra = [r for r in va if r["id"] not in sel_ids and r["text"].strip().lower() not in ho_texts]
    write(OUT / "train_plus_val600.jsonl", tr + extra)
    # 32 rows of val_sel200 (seed 1) for the thinking-on comparison, which is too slow for all 200
    think_ids = set(random.Random(1).sample(sorted(sel_ids), 32))
    write(OUT / "val_think32.jsonl", [r for r in va if r["id"] in think_ids])

    # nested train subsets for the scaling point
    rng = random.Random(0)
    order = list(range(len(tr)))
    rng.shuffle(order)
    for n in (500, 1500):
        idx = sorted(order[:n])
        write(OUT / f"train_{n}.jsonl", [tr[i] for i in idx])

    prompts = {
        "zs": render_llm_messages("", n_shots=0)[:-1],
        "fs8": render_llm_messages("", n_shots=8)[:-1],
        "ft": render_llm_messages("", n_shots=0, include_schema=False)[:-1],
    }
    (OUT / "prompts.json").write_text(json.dumps(prompts, indent=1, ensure_ascii=False))
    (OUT / "schema.json").write_text(json.dumps(json_schema(), indent=1))
    man = {"frozen_sha256": fingerprint(), "n_train": len(tr), "n_val": len(va), "n_heldout": len(te), "n_val_sel": len(sel_ids), "n_train_plus_val600": len(tr) + len(extra),
           "val_sel_families": {f: sum(1 for r in va if r["id"] in sel_ids and r["family"] == f) for f in sorted(by_fam)},
           "seeds": {"val_sel200": 0, "train_subsets": 0, "val_think32": 1},
           "prompt_chars": {k: sum(len(m["content"]) for m in v) for k, v in prompts.items()},
           "note": "few-shot example FEW_SHOT[0] is verbatim held-out h001 (the sponsor request)"}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
