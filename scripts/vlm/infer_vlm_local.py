#!/usr/bin/env python3
"""Run an exported VLM on contract-format examples, locally, and score it.

Backend "llama-server" (default): starts llama-server with the GGUF + mmproj,
sends each example as one OpenAI-style chat message whose content interleaves
"<label>:" text parts and image_url parts in the same order as training, with
thinking switched off through chat_template_kwargs, then stops the server.
Standard library only, so it runs from any Python 3.10+.

Backend "mlx": the same prompt through mlx-vlm (needs `pip install mlx-vlm`),
for an MLX conversion of the merged model.

Example (Mac):
    .venv-vlm/bin/python scripts/vlm/infer_vlm_local.py \
        --model outputs/vlm/qwen35-4b-dummy-lora-Q4_K_M.gguf \
        --mmproj outputs/vlm/mmproj-Qwen3.5-4B-F16.gguf \
        --data-dir outputs/vlm/dummy_data --split val --limit 50 \
        --out outputs/vlm/predictions_mac_tuned.jsonl \
        --compare outputs/vlm/predictions_cluster_after.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_common import gold_cause, load_jsonl, parse_answer, score, user_parts  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="llama-server", choices=["llama-server", "mlx"])
    p.add_argument("--model", required=True, help="GGUF file (llama-server) or MLX model dir (mlx)")
    p.add_argument("--mmproj", help="mmproj GGUF (llama-server backend)")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=192)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path, default=None, help="cluster predictions JSONL to compare per example")
    p.add_argument("--server-bin", default=shutil.which("llama-server") or "llama-server")
    p.add_argument("--port", type=int, default=8089)
    p.add_argument("--ngl", default="99", help="layers on GPU (Metal); 0 for CPU-only")
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--server-log", type=Path, default=None)
    p.add_argument("--extra-server-args", default="", help="extra llama-server args, space separated")
    p.add_argument("--resume", action="store_true",
                   help="keep rows already in --out (appended one per example) and skip their ids")
    return p.parse_args()


# --------------------------------------------------------------------------- llama-server


def openai_content(rec: dict, data_dir: Path) -> list[dict]:
    parts = []
    for kind, val in user_parts(rec):
        if kind == "text":
            parts.append({"type": "text", "text": val})
        else:
            b64 = base64.b64encode((data_dir / val).read_bytes()).decode()
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    return parts


def http_json(url: str, payload: dict | None = None, timeout: float = 600) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


class LlamaServer:
    def __init__(self, args):
        self.args = args
        self.base = f"http://127.0.0.1:{args.port}"
        cmd = [args.server_bin, "-m", args.model, "--mmproj", args.mmproj, "-c", str(args.ctx),
               "-ngl", str(args.ngl), "--host", "127.0.0.1", "--port", str(args.port),
               "-np", "1", "--jinja", "--reasoning-format", "none", "--temp", "0", "--seed", "0"]
        if args.threads:
            cmd += ["-t", str(args.threads)]
        cmd += [a for a in args.extra_server_args.split() if a]
        log = open(args.server_log, "w") if args.server_log else subprocess.DEVNULL
        print("[server]", " ".join(cmd), flush=True)
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}; see --server-log")
            try:
                if http_json(self.base + "/health", timeout=5).get("status") == "ok":
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            if time.time() - t0 > 600:
                raise TimeoutError("llama-server did not become healthy in 600 s")
            time.sleep(1)
        self.load_s = round(time.time() - t0, 1)

    def ask(self, rec: dict, data_dir: Path, max_tokens: int) -> tuple[str, dict]:
        payload = {
            "messages": [{"role": "user", "content": openai_content(rec, data_dir)}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r = http_json(self.base + "/v1/chat/completions", payload)
        msg = r["choices"][0]["message"]
        text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
        return text, r.get("timings", {}) | {"usage": r.get("usage", {})}

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# --------------------------------------------------------------------------- mlx


class MlxRunner:
    def __init__(self, args):
        from mlx_vlm import load  # type: ignore

        t0 = time.time()
        self.model, self.processor = load(args.model)
        self.load_s = round(time.time() - t0, 1)

    def ask(self, rec: dict, data_dir: Path, max_tokens: int) -> tuple[str, dict]:
        from mlx_vlm import generate  # type: ignore

        content, images = [], []
        for kind, val in user_parts(rec):
            if kind == "text":
                content.append({"type": "text", "text": val})
            else:
                content.append({"type": "image"})
                images.append(str(data_dir / val))
        tmpl = getattr(self.processor, "apply_chat_template", None) or self.processor.tokenizer.apply_chat_template
        prompt = tmpl([{"role": "user", "content": content}], tokenize=False,
                      add_generation_prompt=True, enable_thinking=False)
        t0 = time.time()
        res = generate(self.model, self.processor, prompt, image=images, max_tokens=max_tokens,
                       temperature=0.0, verbose=False)
        text = res.text if hasattr(res, "text") else str(res)
        return text, {"seconds": round(time.time() - t0, 2)}

    def close(self):
        pass


# --------------------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    recs = load_jsonl(args.data_dir / f"{args.split}.jsonl")
    if args.limit:
        recs = recs[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if args.resume and args.out.exists():
        done = {r["id"]: r for r in load_jsonl(args.out)}
        print(f"[resume] {len(done)} rows already in {args.out}", flush=True)
    todo = [r for r in recs if r["id"] not in done]
    runner = LlamaServer(args) if (args.backend == "llama-server" and todo) else (MlxRunner(args) if todo else None)
    rows, t0 = [], time.time()
    # one row appended (and flushed) per example, so an interrupted run loses nothing
    with open(args.out, "a" if args.resume else "w", encoding="utf-8") as fh:
        try:
            for i, rec in enumerate(todo):
                text, timings = runner.ask(rec, args.data_dir, args.max_tokens)
                parsed = parse_answer(text)
                pred = parsed.get("contrast_cause") if parsed else None
                row = {"id": rec["id"], "gold": gold_cause(rec), "pred": pred, "raw": text, "timings": timings}
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if i == 0:
                    print("[first reply]", text, flush=True)
                print(f"[{i + 1}/{len(todo)}] {rec['id']} gold={row['gold']} pred={pred}", flush=True)
        finally:
            if runner is not None:
                runner.close()
    rows = [done[r["id"]] for r in recs if r["id"] in done] + rows
    summary = score(rows)
    summary.update(backend=args.backend, model=os.path.basename(args.model), load_s=getattr(runner, "load_s", None),
                   total_s=round(time.time() - t0, 1), n_new=len(todo),
                   s_per_example=round((time.time() - t0) / max(len(todo), 1), 2))
    tim = [r["timings"] for r in rows if "prompt_per_second" in r["timings"]]
    if tim:
        summary["median_prompt_tok_s"] = sorted(t["prompt_per_second"] for t in tim)[len(tim) // 2]
        summary["median_gen_tok_s"] = sorted(t["predicted_per_second"] for t in tim)[len(tim) // 2]
        summary["median_prompt_tokens"] = sorted(t["prompt_n"] for t in tim)[len(tim) // 2]
    if args.compare and args.compare.exists():
        # accepts trainer output ("pred") and infer_vlm.py output ("pred_cause")
        ref = {r["id"]: {**r, "pred": r.get("pred", r.get("pred_cause"))} for r in load_jsonl(args.compare)}
        both = [r for r in rows if r["id"] in ref]
        summary["compare_n"] = len(both)
        summary["agreement_with_reference"] = round(
            sum(r["pred"] == ref[r["id"]]["pred"] for r in both) / max(len(both), 1), 4)
        summary["reference_exact_match_same_ids"] = score(
            [{"id": r["id"], "gold": r["gold"], "pred": ref[r["id"]]["pred"]} for r in both])["exact_match"]
    print("[summary]", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
