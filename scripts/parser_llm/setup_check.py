"""CPU-only checks before any GPU job (no model weights loaded).

    python scripts/parser_llm/setup_check.py --data-dir $PARSER_ROOT/data --out $PARSER_ROOT/runs/setup_check.json

* xgrammar imports and compiles the QuerySpec JSON schema for the Qwen3.5 tokenizer;
* every train/val gold target (and every few-shot answer) is accepted by that grammar as tokenized, i.e. the
  constraint never excludes a correct answer;
* prompt token counts per prompt variant, target token counts, special-token ids;
* one rendered prompt (ft variant) for eyeballing the chat template.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plm_common import Grammar, load_jsonl, load_tokenizer, render_prompt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import transformers
    import importlib.metadata as md
    from transformers import AutoConfig

    tok = load_tokenizer(a.model_id)
    cfg = AutoConfig.from_pretrained(a.model_id)
    vocab = getattr(getattr(cfg, "text_config", cfg), "vocab_size")
    rep = {"xgrammar": md.version("xgrammar"), "apache-tvm-ffi": md.version("apache-tvm-ffi"), "transformers": transformers.__version__, "model_vocab_size": vocab,
           "tokenizer_len": len(tok)}
    schema = json.loads((a.data_dir / "schema.json").read_text())
    g = Grammar(tok, vocab, schema)
    rep["grammar_compile_s"] = g.compile_s
    prompts = json.loads((a.data_dir / "prompts.json").read_text())

    t0 = time.time()
    bad = []
    n = 0
    tgt_tokens = []
    for split in ("train", "val"):
        for r in load_jsonl(a.data_dir / f"{split}.jsonl"):
            n += 1
            tgt_tokens.append(len(tok(r["target"], add_special_tokens=False).input_ids))
            if not g.accepts(tok, r["target"]):
                bad.append(r["id"])
    for m in prompts["fs8"]:
        if m["role"] == "assistant":
            n += 1
            if not g.accepts(tok, m["content"]):
                bad.append("fewshot:" + m["content"][:60])
    rep["grammar_gold_check"] = {"n": n, "rejected": len(bad), "rejected_ids": bad[:20], "seconds": round(time.time() - t0, 1)}
    rep["target_tokens"] = {"median": st.median(tgt_tokens), "max": max(tgt_tokens), "mean": round(st.mean(tgt_tokens), 1)}
    ex = load_jsonl(a.data_dir / "val.jsonl")[0]
    rep["prompt_tokens"] = {}
    for k, pre in prompts.items():
        s = render_prompt(tok, pre, ex["text"])
        rep["prompt_tokens"][k] = len(tok(s, add_special_tokens=False).input_ids)
    s_think = render_prompt(tok, prompts["ft"], ex["text"], thinking=True)
    rep["thinking_prompt_tail"] = s_think[-60:]
    rep["special_ids"] = {t: tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<think>", "</think>", "<|endoftext|>")}
    rep["pad_token"] = tok.pad_token
    rep["eos_token"] = tok.eos_token
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    s = render_prompt(tok, prompts["ft"], ex["text"])
    print("----- ft prompt (head/tail) -----")
    print(s[:300], "\n...\n", s[-400:])


if __name__ == "__main__":
    main()
