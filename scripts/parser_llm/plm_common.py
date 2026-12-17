"""Shared helpers for the LLM-parser experiments on the cluster (torch / transformers / xgrammar imported lazily).

Prompt contract (same for every experiment): chat = prompts.json[variant] + [{"role": "user", "content": text}],
rendered with the model's chat template, add_generation_prompt=True and enable_thinking=False (the prompt then
ends with an empty <think></think> block) unless thinking is switched on. The answer is the compact canonical
QuerySpec JSON followed by <|im_end|>.

Constrained decoding: xgrammar compiles schemas/query_spec.schema.json (via outputs/parser_llm/data/schema.json)
into a token-level grammar with no free whitespace and "," / ":" separators (the same layout as the few-shot
answers and the fine-tune targets); a LogitsProcessor masks every token the grammar forbids at each step.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


def load_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def write_jsonl(p, rows) -> None:
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def render_prompt(tokenizer, prefix: list[dict], text: str, thinking: bool = False) -> str:
    msgs = list(prefix) + [{"role": "user", "content": text}]
    s = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    if not thinking and not s.rstrip("\n").endswith("</think>"):
        raise RuntimeError(f"chat template did not close the think block; tail={s[-80:]!r}")
    return s


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if getattr(tok, "chat_template", None) is None:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id)
        tok.chat_template = proc.chat_template
    return tok


def stop_ids(tok) -> list[int]:
    ids = [tok.convert_tokens_to_ids("<|im_end|>")]
    if tok.eos_token_id is not None and tok.eos_token_id not in ids:
        ids.append(tok.eos_token_id)
    return ids


# ----------------------------------------------------------------------------- constrained decoding

class Grammar:
    """xgrammar JSON-schema grammar compiled once for a tokenizer + vocabulary size."""

    def __init__(self, tok, vocab_size: int, schema: dict):
        import xgrammar as xgr
        self.xgr = xgr
        self.vocab_size = vocab_size
        info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab_size, stop_token_ids=stop_ids(tok)[:1])
        comp = xgr.GrammarCompiler(info)
        t0 = time.time()
        self.compiled = comp.compile_json_schema(json.dumps(schema), any_whitespace=False, separators=(",", ":"),
                                                 strict_mode=True)
        self.compile_s = round(time.time() - t0, 2)
        import importlib.metadata as md
        self.version = md.version("xgrammar")

    def matcher(self):
        return self.xgr.GrammarMatcher(self.compiled)

    def accepts(self, tok, text: str) -> bool:
        """Does the grammar accept `text` + <|im_end|> as a token sequence (the tokenizer's own split)?"""
        m = self.matcher()
        for t in tok(text, add_special_tokens=False).input_ids + stop_ids(tok)[:1]:
            if not m.accept_token(int(t)):
                return False
        return m.is_terminated()


def make_logits_processor(grammar: Grammar, batch_size: int):
    import torch
    from transformers import LogitsProcessor

    class XGrammarLP(LogitsProcessor):
        def __init__(self):
            self.matchers = [grammar.matcher() for _ in range(batch_size)]
            self.bitmask = grammar.xgr.allocate_token_bitmask(batch_size, grammar.vocab_size)
            self.started = False
            self.rejected = [0] * batch_size
            self._bits = None

        def __call__(self, input_ids, scores):
            if self.started:
                for i, m in enumerate(self.matchers):
                    if not m.is_terminated():
                        if not m.accept_token(int(input_ids[i, -1])):
                            self.rejected[i] += 1
            self.started = True
            self.bitmask.fill_(-1)
            for i, m in enumerate(self.matchers):
                if not m.is_terminated():
                    m.fill_next_token_bitmask(self.bitmask, i)
            # unpack the int32 bitmask in torch (no triton / JIT kernel needed)
            dev = scores.device
            if self._bits is None:
                self._bits = torch.arange(32, device=dev, dtype=torch.int32)
            bm = self.bitmask.to(dev, non_blocking=True)
            allowed = ((bm.unsqueeze(-1) >> self._bits) & 1).bool().view(bm.shape[0], -1)
            V = scores.shape[-1]
            allowed = allowed[:, :V]
            if allowed.shape[1] < V:
                pad = torch.zeros(allowed.shape[0], V - allowed.shape[1], dtype=torch.bool, device=dev)
                allowed = torch.cat([allowed, pad], 1)
            return scores.masked_fill(~allowed, float("-inf"))

    return XGrammarLP()


# ----------------------------------------------------------------------------- generation

def generate(model, tok, prompts: list[str], batch_size: int, max_new_tokens: int, grammar: Grammar | None = None,
             think_end: str | None = "</think>", log_prefix: str = "") -> list[dict]:
    """Greedy batched generation, prompts sorted by length (left padding), results in input order.

    Each result: raw (answer text; after </think> when the model thinks), thinking (text before </think> or ""),
    prompt_tokens, gen_tokens, stopped (ended with a stop token), batch_s (wall time of its batch) and
    batch_n (its batch size)."""
    import torch
    from transformers import LogitsProcessorList

    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stops = stop_ids(tok)
    think_end_id = tok.convert_tokens_to_ids(think_end) if think_end else None
    enc_lens = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -enc_lens[i])
    out: list[dict | None] = [None] * len(prompts)
    t_all = time.time()
    for b0 in range(0, len(order), batch_size):
        idx = order[b0:b0 + batch_size]
        batch = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        lp = LogitsProcessorList([make_logits_processor(grammar, len(idx))]) if grammar is not None else None
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, eos_token_id=stops, pad_token_id=pad_id, use_cache=True,
                                 logits_processor=lp)
        torch.cuda.synchronize()
        dt = time.time() - t0
        new = gen[:, batch["input_ids"].shape[1]:].tolist()
        for j, i in enumerate(idx):
            ids = new[j]
            stopped = False
            for k, t in enumerate(ids):
                if t in stops:
                    ids, stopped = ids[:k], True
                    break
            ids = [t for t in ids if t != pad_id]
            thinking = ""
            if think_end_id is not None and think_end_id in ids:
                k = ids.index(think_end_id)
                thinking = tok.decode(ids[:k], skip_special_tokens=True)
                ans_ids = ids[k + 1:]
            else:
                ans_ids = ids
            out[i] = {"raw": tok.decode(ans_ids, skip_special_tokens=True).strip(), "thinking": thinking,
                      "prompt_tokens": enc_lens[i], "gen_tokens": len(ids) + (1 if stopped else 0), "stopped": stopped,
                      "batch_s": round(dt, 3), "batch_n": len(idx)}
        done = min(b0 + batch_size, len(order))
        print(f"{log_prefix}{done}/{len(order)} {time.time() - t_all:.0f}s (batch {dt:.1f}s)", flush=True)
    return out


def gpu_info() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {}
    return {"gpu": torch.cuda.get_device_name(0),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
