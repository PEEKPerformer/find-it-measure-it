# VLM LoRA pipeline dry run: Storrs SLURM -> cluster inference (-> Mac)

Date: 2026-12-14. Scope: plumbing only, on fabricated data. We proved that we can LoRA-fine-tune
`Qwen/Qwen3.5-4B` on the Storrs cluster with multi-image prompts and run the tuned model for
inference on the cluster. We also tried one export route to the Mac (section 6). Model and toolchain
choices follow `docs/model_recon.md`.

**Result.** The whole loop works end to end on the first export attempt:

- **Cluster.** Train on the cluster, then batch inference on the cluster. On the 50-example dummy val
  set, exact match on `contrast_cause` rose from **0.12 (base) to 1.00 (LoRA)**. Total A30 time was
  **18 min**, including one failed attempt.
- **Mac.** Merge, then GGUF Q4_K_M plus the *public* mmproj, then llama.cpp on the M2: also **1.00**,
  agreeing with the cluster on 50/50 examples.

`$SCR` below means `/scratch/YOUR_ACCOUNT/$USER/mic_hackathon` (scripts compute it, never hard-code the
NetID). Code is copied there with `tar` over `ssh` (use `COPYFILE_DISABLE=1 tar --no-xattrs`, or macOS
adds `._*` files).

## 1. Files

| Path | What |
|---|---|
| `scripts/vlm/vlm_common.py` | dataset contract, prompt parts, answer parser, scoring (no dependencies) |
| `scripts/vlm/make_dummy_vlm_data.py` | 400 train / 50 val fabricated examples, 5 channels, 256 px |
| `scripts/vlm/train_vlm_lora.py` | LoRA trainer (custom loop, PEFT); `--check-only` renders one prompt without loading weights |
| `scripts/vlm/infer_vlm.py` | **cluster batch inference**: base and/or base+adapter over any contract JSONL |
| `scripts/vlm/export_vlm_gguf.py` | merge adapter into the safetensors shards, `convert_hf_to_gguf.py`, `llama-quantize` |
| `scripts/vlm/infer_vlm_local.py` | Mac client: starts `llama-server` (or mlx-vlm), same prompt, scores |
| `hpc/vlm_env.sh` | sourced by every job: all caches in `$SCR`, `USE_HUB_KERNELS=NO`, module load |
| `hpc/vlm_env_setup.sbatch` | venv, pinned packages, model download, prompt check, llama.cpp build, converter test |
| `hpc/vlm_lora.sbatch` | training job (GPU) |
| `hpc/vlm_infer.sbatch` | inference job (GPU) |
| `hpc/vlm_export.sbatch` | merge + GGUF job (CPU) |

Local copies of the small cluster outputs, with the NetID masked, are in `outputs/vlm/cluster_dry_r16/`
(metrics, predictions, `env_freeze.txt`). The dummy data is in `outputs/vlm/dummy_data/`.

## 2. Dataset contract (keep exactly)

One JSON object per line in `train.jsonl` and `val.jsonl`. Image paths are relative to the JSONL's
directory.

```json
{"id": "val_00000",
 "images": [{"label": "SE", "path": "images/val_00000_se.png"},
            {"label": "BSD sum", "path": "..."}, {"label": "BSD slope x", "path": "..."},
            {"label": "BSD slope y", "path": "..."}, {"label": "EDS", "path": "..."}],
 "question": "... Reply with only a JSON object ...",
 "answer": "{\"contrast_cause\":\"composition\",\"evidence\":[\"...\"],\"next_measurement\":\"...\"}"}
```

The prompt is one user turn. Each channel is its own image, preceded by `"<label>:\n"`, with `"\n"`
between channels and the question last. Thinking is off: the chat template is rendered with
`enable_thinking=False`, so the prompt ends `<|im_start|>assistant\n<think>\n\n</think>\n\n`. Loss is
computed on the answer plus `<|im_end|>` only. `infer_vlm.py` also accepts records without `answer`
(real, unlabeled data).

The dummy task works as follows:

- **composition**: a bright or dark disk in BSD sum, enrichment in EDS, flat slopes.
- **topography**: an opposite-signed lobe pair in slope x and in slope y, plus an SE rim; BSD sum and
  EDS are flat.
- **both**: both signatures.
- **undetermined**: nothing at all, or an SE-only blob.

Classes are balanced (val: 13/13/12/12).

**Image size matters for the Mac route.** At 256x256 each channel is exactly 64 visual tokens (16x16
patches, 2x2 merge), 320 for five channels. Sequences are 483 tokens with a 61-token answer. HF's
processor upscales anything under 65,536 px (256²) to that minimum. llama.cpp does not: its floor is 8
tokens, and the public mmproj carries no min-pixels key. So **render the real channels at 256, 288 or
320 px** (multiples of 32, at least 256), not 224, or train and serve will see different token grids.

## 3. Environment (job 35301462, debug partition, CPU, 5 min 10 s)

The venv is at `$SCR/env`, built from `module load python/3.12.14` with `python3.12 -m venv` and
`uv pip`. `pip freeze` is in `$SCR/env_freeze.txt` (copy in `outputs/vlm/cluster_dry_r16/`). Key
versions as installed:

| package | version | note |
|---|---|---|
| torch / torchvision | 2.14.1+cu126 / 0.29.1+cu126 | from the cu126 index. The PyPI default (2.15.0) is CUDA 13; the node driver is 620.70 and would also run it |
| transformers | 5.27.1 | as recon |
| peft | 0.22.0 | as recon |
| accelerate | 1.16.0 | installed; the custom loop does not use it |
| flash-linear-attention / fla-core | 0.6.1 | Gated DeltaNet Triton kernels: used |
| triton | 3.8.0 | |
| causal-conv1d | **not installed** | 1.7.0 is sdist-only on PyPI and has no prebuilt wheel for torch 2.14. transformers falls back to its PyTorch conv1d ("correct but slower") |
| trl, unsloth | **not used** | plain PyTorch loop + PEFT: transparent masking, fewer version traps |
| llama.cpp | tag **b11669**, the same build as the Mac's Homebrew `llama.cpp 0.7.0` | source tarball; `llama-quantize` and `llama-mtmd-cli` built with cmake, gcc 15.3 (CPU) |

Model `Qwen/Qwen3.5-4B` is at snapshot `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, 9.34 GB, ungated,
Apache-2.0.

The job also ran three checks:

- `train_vlm_lora.py --check-only` renders the template correctly: 320 `<|image_pad|>`, grid `[1,16,16]`
  ×5, and no token merge at the prompt/answer boundary.
- `convert_hf_to_gguf.py --vocab-only` at b11669 runs under transformers 5.27.1, although llama.cpp
  pins 4.57.6.
- `--mmproj` gives a 672 MB f16 vision projector.

## 4. Training (A30 24 GB)

```bash
# from the Mac
COPYFILE_DISABLE=1 tar --no-xattrs -cf - scripts/vlm hpc | ssh hpc 'tar -C /scratch/YOUR_ACCOUNT/$USER/mic_hackathon/code -xf -'
# on a login node, from $SCR/code
sbatch hpc/vlm_env_setup.sbatch
sbatch --partition=general-gpu --constraint=a30 --time=00:45:00 \
  --export=ALL,RUN_NAME=dry_r16,MAX_STEPS=100,LORA_RANK=16,LR=2e-4 hpc/vlm_lora.sbatch
```

**Settings:**

- LoRA r=16, alpha=32, dropout 0.05 on 200 language-model linear layers: q/k/v/o, Gated-DeltaNet
  `in_proj_qkv`/`in_proj_z`/`out_proj`, and MLP gate/up/down. That is 30.5 M trainable parameters
  (0.67 %).
- The vision tower and merger are frozen (asserted in the trainer).
- bf16 base weights, fp32 adapter, AdamW, lr 2e-4 with 10 warm-up steps and cosine decay.
- Micro-batch 4 × accumulation 2 = 8 examples per step; 100 steps is 2 epochs.
- Gradient checkpointing on; checkpoints saved every 50 steps.

| | job 35301477 (failed) | job 35301535 |
|---|---|---|
| what | zero-shot eval, then crashed at `model.train()` | training + eval after (zero-shot skipped, reused) |
| wall | 5 min 39 s | 10 min 20 s |
| model load | 8.9 s | 4.6 s |
| first step | n/a | 143 s (fla Triton kernels compiling) |
| steady step | n/a | 2.78 s median per 8 examples (~0.35 s per example) |
| 100 steps | n/a | 430 s |
| peak GPU memory (torch) | eval: 13.8 GB alloc, 21.7 GB reserved | train: **15.2 GB alloc, 16.4 GB reserved** |

Loss fell from 2.11 (step 1) to 0.18 (step 10), 0.046 (step 25) and about 0.03 (steps 75–100). Val
loss was 0.0395 at step 50.

The adapter is 116 MB (fp32 safetensors). The run directory is 117 MB.

## 5. Inference on the cluster (primary path): before / after

```bash
sbatch --partition=general-gpu --constraint=a30 --time=00:20:00 \
  --export=ALL,RUN_NAME=dry_r16,ALSO_BASE=1,BATCH_SIZE=8 hpc/vlm_infer.sbatch
```

`infer_vlm.py` does the following:

- Loads the base model, wraps it with `PeftModel.from_pretrained(adapter)`, and runs the base with
  `disable_adapter()` on the same batches.
- Uses greedy decoding, left padding, batch 8, and at most 192 new tokens.
- Writes `predictions_{base,adapter}.jsonl` (`id, raw, parsed, parse_ok, schema_ok, pred_cause,
  gold_cause, correct`) and `metrics_{base,adapter}.json`.

Job 35301791 on an A30 took 2 min 21 s wall.

| 50 dummy val examples | exact match | strict JSON parse | schema valid | time (batch 8) | peak GPU |
|---|---|---|---|---|---|
| base `Qwen/Qwen3.5-4B` | **0.12** | 0.50 | 0.46 | 68 s (1.36 s/ex) | 9.6 GB |
| base + LoRA `dry_r16` | **1.00** (every class 1.00) | 1.00 | 1.00 | 45 s (0.89 s/ex) | 9.6 GB |

The trainer's own evaluation (batch 1, val loss) gives the same picture:

- Before training: exact match 0.10, val loss 2.148.
- After training: exact match 1.00, val loss 0.035.

Batch-8 and batch-1 adapter outputs agree on `contrast_cause` for 50/50 examples and are identical byte
for byte for 41/50. bf16 batching changes some evidence wording. The base model mostly writes prose
(28/50 replies have no JSON at all). When it does answer, it nearly always says "both".

## 6. Export to the Mac (one time-boxed attempt, GGUF route)

The route is the one `model_recon.md` §4.4 rates most likely to work:

1. Merge the adapter into the bf16 shards.
2. Convert with `convert_hf_to_gguf.py` at b11669 to q8_0.
3. Quantize with `llama-quantize --allow-requantize` to Q4_K_M.
4. Serve with the Mac's existing `llama-server` (Homebrew 0.7.0, b11669) and the **public** mmproj
   (`unsloth/Qwen3.5-4B-GGUF/mmproj-F16.gguf`, 672 MB). The public mmproj is valid because the vision
   tower was frozen.

```bash
sbatch --partition=debug --time=00:30:00 --export=ALL,RUN_NAME=dry_r16 hpc/vlm_export.sbatch
```

Export job 35301861 (debug partition, CPU):

- `export_vlm_gguf.py` merged by hand at the safetensors level: W' = W + 2.0·B·A on 200 modules.
  Tensor names and shard layout are unchanged and config/tokenizer files are copied byte for byte, so
  the converter sees the public checkpoint layout. The mean relative update ‖ΔW‖/‖W‖ was 0.011.
- Timings: merge 50 s, convert 60 s, quantize 39 s, total 152 s.
- Output: `qwen35-4b-dry_r16-Q4_K_M.gguf`, 2.78 GB, sha256 `4368400d…7400c`.
- The job is then recorded as FAILED. My sbatch built `llama-server` for an optional CPU smoke test,
  and at b11669 that target downloads its web-UI assets for version "b0", because the tarball has no
  git metadata. The download failed. The GGUF was already written; the build now only runs if
  `SMOKE_N>0` (default 0).

**It works on the first attempt; no second route was tried.** Steps on the Mac (M2, 16 GB, macOS 27.2):

```bash
uv venv --python 3.12 .venv-vlm && uv pip install --python .venv-vlm/bin/python numpy pillow gguf
R=$(ssh hpc 'echo /scratch/YOUR_ACCOUNT/$USER/mic_hackathon')      # never echoed
rsync --partial --protect-args "hpc:$R/export/dry_r16/qwen35-4b-dry_r16-Q4_K_M.gguf" outputs/vlm/
curl -L -o outputs/vlm/mmproj-Qwen3.5-4B-F16.unsloth.gguf \
  https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf
.venv-vlm/bin/python scripts/vlm/infer_vlm_local.py \
  --model outputs/vlm/qwen35-4b-dry_r16-Q4_K_M.gguf --mmproj outputs/vlm/mmproj-Qwen3.5-4B-F16.unsloth.gguf \
  --data-dir outputs/vlm/dummy_data --split val --limit 50 --out outputs/vlm/predictions_mac_tuned.jsonl \
  --compare outputs/vlm/cluster_dry_r16/infer/predictions_adapter.jsonl --server-log outputs/vlm/mac_llama_server.log
```

- **Transfer.** 2.78 GB in 5.5 min (about 8–12 MB/s over ssh). The sha256 matches the cluster manifest.
- **Runtime.** `llama-server` from Homebrew `llama.cpp 0.7.0` (b11669), Metal, `-c 4096 -np 1 --jinja
  --reasoning-format none`. The request sends `chat_template_kwargs: {"enable_thinking": false}`. The
  mmproj is the public unsloth F16 (projector `qwen3vl_merger`, sha256 `cd88edcf…1f864`). It loads with
  the default image-token limits, so 64 tokens per 256 px channel, the same as training. llama.cpp
  warns "Qwen-VL models require at minimum 1024 image tokens ... on grounding tasks"; ignore that here,
  because raising the minimum would change the token grid the model was trained on.
- **Prompt check.** `/apply-template` with `enable_thinking:false` renders
  `...<|im_start|>assistant\n<think>\n\n</think>\n\n`, identical to training. Median prompt length is
  422 tokens; HF counts 421.
- **Result.** Exact match **1.00** on all 50 (every class 1.00) and parse rate 1.00. `contrast_cause`
  agrees with the cluster adapter run on **50/50**. The JSON text is identical byte for byte for 37/50
  versus the cluster batch-8 run and 38/50 versus the batch-1 run. The rest differ only in evidence
  wording or numbers, from Q4_K_M versus bf16.
- **Speed and memory.** Median 7.5 s per example: 422-token prompt at 126 tok/s, about 66 generated
  tokens at 16.5 tok/s. 50 examples took 6.1 min in one llama-server process, about 4 GB resident
  (2.6 GB weights + 0.64 GB mmproj + context). Load time was about 10 s.
- **Caveat.** With `--reasoning-format none`, llama-server returns `content` starting with the empty
  `<think>\n\n</think>` block from the prompt. The model does not generate it: `predicted_n` equals the
  JSON tokens plus `<|im_end|>` (checked with `/tokenize` on 8 examples). `vlm_common.parse_answer`
  strips it.
- **Not measured on the Mac.** The zero-shot base model; the coordinator made the Mac step optional.
  The base GGUF can be produced with `EXPORT_BASE=1`.
- **Fallback if this route breaks later.** Run inference on the cluster (`hpc/vlm_infer.sbatch`,
  section 5). The MLX route (`mlx_vlm.convert` of the merged checkpoint) is coded in
  `infer_vlm_local.py --backend mlx` but was **not tried**.

Mac footprint: `outputs/vlm/` is 3.3 GB (Q4_K_M 2.6 GiB, mmproj 0.64 GiB, dummy data 99 MB, small
JSON/logs), and `.venv-vlm` is 42 MB (numpy 2.5.5, pillow 13.0.0, gguf 0.19.0). The project `.venv`
was not touched, and nothing was brew-installed. Note: `.venv-vlm` and the public mmproj were created
before the coordinator re-prioritized the Mac step as optional.

## 7. What broke and how it was fixed

| # | job | symptom | cause | fix |
|---|---|---|---|---|
| 1 | 35301454 | env job failed at 0 s: `Module cannot be loaded due to a conflict` | `python/3.12.14` already loads `gcc/15.3.0`; I also loaded `gcc/13.4.0` | load only `python/3.12.14` |
| 2 | 35301460 | `torch==2.14.1+cu126 has no wheels ... cp39` | on the nodes `python` is the system 3.9; the module provides `python3.12` | `python3.12 -m venv`; removed the 3.9 env |
| 3 | 35301477 | training crashed at `model.train()`: `Version 2 of 'kernels-community/activation' is not available ... offline mode` | transformers 5.27 enables Hugging Face hub kernels by default (`use_kernels=None -> True`) and kernelizes on `train()`, downloading binaries; jobs run with `HF_HUB_OFFLINE=1` | `USE_HUB_KERNELS=NO` in `hpc/vlm_env.sh` and `use_kernels=False` in `from_pretrained` (`--hub-kernels` to opt back in) |
| 4 | 35301535 | `nvidia-smi` log showed 9.6 GB while torch reported 16.4 GB reserved | nvidia-smi sees every GPU on the node, and index 0 was not ours | log per-process memory (`--query-compute-apps`); report torch peaks |
| 5 | 35301861 | export job FAILED after the GGUF was written | optional `llama-server` build needs to download web-UI assets | build only when `SMOKE_N>0` |
| – | – | `._*` files on the cluster | macOS `tar` adds AppleDouble files | `COPYFILE_DISABLE=1 tar --no-xattrs`; deleted the 2,260 `._*` files I had created |

None of these failures left a held (SE) job; each ended FAILED and dropped out of the queue. No other
job on the account was touched.

## 8. Scratch usage

| item | size |
|---|---|
| `$SCR/env` (venv incl. CUDA 12.6 libraries) | 6.5 GB |
| `$SCR/hf_home` (Qwen3.5-4B) | 8.8 GB |
| `$SCR/tools/llama.cpp` (source + CPU build) | 0.24 GB |
| `$SCR/export` (mmproj f16 0.67 GB + Q4_K_M 2.78 GB) | 3.4 GB |
| `$SCR/runs/dry_r16` (adapter, metrics, predictions) | 0.12 GB |
| `$SCR/data/dummy_vlm` | 0.10 GB |
| `$SCR/cache` (Triton kernel cache, kept to skip the 2 min compile next time) | 0.16 GB |
| **total** | **20 GB** (cap 35 GB) |

- Installer caches were emptied after the env build.
- Peak during export was about 20 GB: the merged bf16 copy (9.3 GB) and the q8_0 intermediate
  (4.5 GB) are deleted by the script.
- Group scratch free space went from about 72 GB at the start to 53 GB at the end (other users
  share it).

## 9. Recipe for the real fine-tune

1. **Data.** Write `train.jsonl`/`val.jsonl` in the contract above, with PNGs at 256–320 px (multiples
   of 32). Hold out whole simulator settings for val, not random rows. 20k examples at about 220 KB
   each (five noisy 256 px PNGs) is about 4.4 GB on scratch. Copy with
   `tar ... | ssh hpc 'tar -C $SCR/data/<name> -xf -'`. No sponsor data.
2. **Check the prompt** without a GPU:
   `train_vlm_lora.py --check-only --data-dir $SCR/data/<name> ...` (or let `vlm_env_setup.sbatch`
   run it). Confirm the image-token count you expect: 64 per 256 px image, 100 per 320 px image.
3. **Train**, from `$SCR/code` on a login node:
   ```bash
   sbatch --partition=general-gpu --constraint=a100 --time=04:00:00 \
     --export=ALL,RUN_NAME=real_r16,DATA_DIR=$SCR/data/<name>,MAX_STEPS=2500,LORA_RANK=16,LR=2e-4,MAX_EVAL_GEN=200,EXTRA_ARGS="--save-every 250 --eval-every 250" \
     hpc/vlm_lora.sbatch
   ```
   2,500 steps × 8 = 20k examples = 1 epoch.
   - **Time (measured rate, scaled).** 0.35 s per example on an A30 at 483 tokens, so 20k examples at
     256 px is about **2 h on an A30**. At 320 px (≈650 tokens) it is about 2.7 h. An A100 should be
     roughly 1.5–2× faster (not measured). Add about 2.5 min for kernel compile and about 3 min per
     200-example generation eval.
   - Everything fits well inside the 12 h limit. If you exceed it, rerun with `EXTRA_ARGS="--resume"`;
     the resume path is written but **untested**.
   - **Memory.** 15 GB at batch 4 × 483 tokens fits an A30. Longer answers or 320 px raise this; drop
     to `BATCH_SIZE=2 GRAD_ACCUM=4` on a 24 GB card if needed. Qwen3.5-9B needs an A100 40 GB or L40.
4. **Evaluate / run** on the cluster:
   `sbatch --export=ALL,RUN_NAME=real_r16,DATA_JSONL=<jsonl>,ALSO_BASE=1 hpc/vlm_infer.sbatch`.
   That is about 0.9 s per example at batch 8 on an A30, so 1,000 examples take about 15 min.
5. **Storage for the real run.** Fixed cost is env + model, 15.3 GB. Add data (~4.4 GB), one run
   (adapter 116 MB + one rolling checkpoint ~350 MB) and logs: about **21 GB** in total. The optional
   GGUF export adds about 14 GB transiently and leaves 2.8 GB. The 9B model adds about 10 GB of
   weights.
6. **Mac (optional).** `hpc/vlm_export.sbatch`, then `rsync` the Q4_K_M file, then
   `infer_vlm_local.py` (section 6).
