"""Batch inference for the LLM parser on one GPU: base model or base + LoRA adapter, free or constrained.

    python scripts/parser_llm/infer.py --data-dir $PARSER_ROOT/data --out-dir $PARSER_ROOT/runs/base_sel \
        --run zs_free:zs:val_sel200.jsonl:0:0:512 --run zs_con:zs:val_sel200.jsonl:1:0:512 \
        [--adapter-dir $PARSER_ROOT/runs/ft3000/epoch2/adapter --adapter-run ft_con:ft:val.jsonl:1:0:512]

Each --run is name:variant:data_file:constrained:thinking:max_new_tokens
    variant      key of prompts.json (zs, fs8, ft)
    constrained  1 = xgrammar JSON-schema constrained decoding, 0 = free generation
    thinking     1 = chat template with enable_thinking=True (the answer is what follows </think>)
Outputs per run in <out-dir>/<name>/: predictions.jsonl (id, raw, thinking, prompt_tokens, gen_tokens, stopped,
batch_s, batch_n) and meta.json (config, wall time, s/request, GPU memory, versions, batch-1 latency).
No scoring here: scripts/parser_llm/score.py does that on the Mac with fimi.query.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plm_common import Grammar, generate, gpu_info, load_jsonl, load_tokenizer, render_prompt, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run", action="append", default=[], help="runs on the base model")
    ap.add_argument("--adapter-run", action="append", default=[],
                    help="runs after --adapter-dir is merged into the base (executed after all --run)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--latency-n", type=int, default=8, help="also time the first N rows one at a time (batch 1)")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText

    tok = load_tokenizer(a.model_id)
    prompts = json.loads((a.data_dir / "prompts.json").read_text())
    frozen = {n: hashlib.sha256((a.data_dir / "frozen" / n).read_bytes()).hexdigest()
              for n in ("query.py", "query_spec.schema.json")}
    assert json.loads((a.data_dir / "manifest.json").read_text())["frozen_sha256"] == frozen, "prompts not from frozen copy"
    schema = json.loads((a.data_dir / "schema.json").read_text())
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(a.model_id, dtype=torch.bfloat16, use_kernels=False)
    model.to("cuda").eval()
    versions = {"torch": torch.__version__, "transformers": transformers.__version__}
    load_s = round(time.time() - t0, 1)
    vocab = model.get_output_embeddings().weight.shape[0]
    grammar = None
    print(f"[load] {load_s}s vocab={vocab}", flush=True)
    if a.adapter_run and a.adapter_dir is None:
        raise SystemExit("--adapter-run needs --adapter-dir")

    adapter = None
    for spec, with_adapter in [(r, False) for r in a.run] + [(r, True) for r in a.adapter_run]:
        if with_adapter and adapter is None:
            import peft
            from peft import PeftModel
            t0 = time.time()
            model = PeftModel.from_pretrained(model, str(a.adapter_dir)).merge_and_unload().eval()
            versions["peft"] = peft.__version__
            adapter = a.adapter_dir
            print(f"[adapter] merged {'/'.join(adapter.parts[-3:])} in {time.time() - t0:.1f}s", flush=True)
        parts = spec.split(":")   # name:variant:file:constrained:thinking:max_new[:latency_n]
        name, variant, data_file, con, think, max_new = parts[:6]
        con, think, max_new = con == "1", think == "1", int(max_new)
        lat_n = int(parts[6]) if len(parts) > 6 else a.latency_n
        if con and grammar is None:
            grammar = Grammar(tok, vocab, schema)
            versions["xgrammar"] = grammar.version
            print(f"[grammar] compiled in {grammar.compile_s}s", flush=True)
        rows = load_jsonl(a.data_dir / data_file)[: a.limit]
        texts = [render_prompt(tok, prompts[variant], r["text"], thinking=think) for r in rows]
        od = a.out_dir / name
        od.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        res = generate(model, tok, texts, a.batch_size, max_new, grammar if con else None, log_prefix=f"[{name}] ")
        wall = time.time() - t1
        mem = gpu_info()
        write_jsonl(od / "predictions.jsonl", [{"id": r["id"], **o} for r, o in zip(rows, res)])
        lat = None
        if lat_n:
            lr = generate(model, tok, texts[: lat_n], 1, max_new, grammar if con else None, log_prefix=f"[{name} b1] ")
            secs = [o["batch_s"] for o in lr]
            lat = {"n": len(secs), "median_s": round(st.median(secs), 3), "max_s": round(max(secs), 3),
                   "gen_tokens_median": st.median(o["gen_tokens"] for o in lr),
                   "prompt_tokens_median": st.median(o["prompt_tokens"] for o in lr)}
        meta = {"name": name, "variant": variant, "data": data_file, "constrained": con, "thinking": think,
                "max_new_tokens": max_new, "n": len(rows), "batch_size": a.batch_size, "wall_s": round(wall, 1),
                "s_per_request_batched": round(wall / len(rows), 3), "latency_batch1": lat,
                "gen_tokens_mean": round(st.mean(o["gen_tokens"] for o in res), 1),
                "prompt_tokens_mean": round(st.mean(o["prompt_tokens"] for o in res), 1),
                "stopped_rate": round(sum(o["stopped"] for o in res) / len(res), 4),
                "model_id": a.model_id, "adapter_path_tail": "/".join(adapter.parts[-3:]) if with_adapter else None,
                "frozen_sha256": frozen, "load_s": load_s, "grammar_compile_s": grammar.compile_s if (con and grammar) else None,
                **mem, **versions}
        (od / "meta.json").write_text(json.dumps(meta, indent=1))
        print("[meta]", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
