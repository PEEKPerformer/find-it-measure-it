# Model reconnaissance: fine-tune on SLURM, run on Apple silicon

Checked 2026-12-14. Every release, license or version claim has a link and one mark:

- **VERIFIED**: the primary source (HF model card or HF API, official GitHub repo or release, PyPI JSON, official docs or blog, arXiv) was opened and showed the claim.
- **UNVERIFIED**: the claim comes from secondary coverage or a search snippet, or the primary source did not state it.
- **ESTIMATE**: my own arithmetic. The assumptions are written next to it.

Dates are HF repo `createdAt` unless marked otherwise. Repos are often created privately before launch, so `createdAt` can be weeks earlier than the public announcement.

---

## 0. Answer in brief

- **"Qwen 4" exists, but as one open model.** `Qwen/Qwen4-35B-A3B` (and an FP8 copy) was released 3–4 Dec 2026 under Apache-2.0. It is a natively multimodal MoE: 35B main parameters, ~3–3.8B active per token, plus a 20.5B n-gram/per-layer embedding table, for **56.8B parameters on disk**. There is no small dense Qwen4 yet. [HF API](https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B), [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [QwenLM/Qwen4](https://github.com/QwenLM/Qwen4), [HF blog](https://huggingface.co/blog/qwen4). VERIFIED
- **There is no separate "Qwen-VL" line any more.** From Qwen3.5 (Feb 2026) on, every Qwen model is natively multimodal ("early fusion"). The last separate VL line was Qwen3-VL (Oct 2025). [QwenLM/Qwen3.5](https://github.com/QwenLM/Qwen3.5). VERIFIED
- **Picks** (§7):
  - (A), vision: **`Qwen/Qwen3.5-4B`**, scaling to `Qwen/Qwen3.5-9B` if time allows. Fallback: **`google/gemma-4-E4B-it`**.
  - (B), text to JSON: **`Qwen/Qwen3.5-4B` zero-shot with JSON-schema-constrained decoding first**, then a LoRA only if accuracy demands it. Fallback: **`mistralai/Ministral-3-8B-Instruct-2512`**.
  - All four are Apache-2.0.
- **Qwen4-35B-A3B** is a good zero-shot baseline or teacher on the 64 GB Mac (~35–37 GB at 4-bit). It is a poor fine-tuning target this week. Its architecture is 11 days old, vision fine-tuning is beta or undocumented, a BF16 LoRA peaks at 84 GB, and GGUF export after QLoRA has an open bug.
- **Riskiest step:** exporting the fine-tuned VLM to a Mac runtime (merge → GGUF + mmproj, or MLX). Prove the whole pipeline end to end on a 50-step toy run before the real run (§7).

---

## 1. The Qwen family as of 2026-12-14

### 1.1 Generations (open weights)

| Generation | Open releases | Modality | License | Source |
|---|---|---|---|---|
| Qwen3 (Apr 2025; "2507" refresh Aug 2025) | 0.6B–235B text; e.g. `Qwen/Qwen3-8B`, `Qwen/Qwen3-4B-Instruct-2507` | text | Apache-2.0 | [HF API](https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507). VERIFIED |
| Qwen3-VL (Sep–Oct 2025) | 2B, 4B, 8B, 32B dense; 30B-A3B, 235B-A22B; Instruct and Thinking | image+video+text | Apache-2.0 | [HF API](https://huggingface.co/api/models/Qwen/Qwen3-VL-8B-Instruct). VERIFIED |
| Qwen3.5 (16 Feb 2026: 397B-A17B; 24 Feb: 122B-A10B, 35B-A3B, 27B; 2 Mar: 9B, 4B, 2B, 0.8B) | all sizes, plus `-Base` | **native multimodal** (image+video+text) | Apache-2.0 | [QwenLM/Qwen3.5 news](https://github.com/QwenLM/Qwen3.5), [HF API](https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1&limit=100). VERIFIED |
| Qwen3.6 (16 Apr 2026: 35B-A3B; 22 Apr: 27B) | 27B, 35B-A3B only | native multimodal | Apache-2.0 | same. VERIFIED |
| Qwen3.8 (Aug 2026) | 27B dense (Apache-2.0); 2.4T-A95B, text-only (custom "qwen3.8-max" license); Flash-Next 180B (custom "Qwen Community License 1.0") | 27B and Flash-Next: multimodal | mixed | [Qwen3.8-27B card](https://huggingface.co/Qwen/Qwen3.8-27B), [Flash-Next LICENSE](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE). VERIFIED |
| **Qwen4** (3–4 Dec 2026) | **`Qwen/Qwen4-35B-A3B` only** (+ `-FP8`) | native multimodal (image+video+text) | Apache-2.0 | [card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [QwenLM/Qwen4](https://github.com/QwenLM/Qwen4). VERIFIED |
| Qwen4-Max (16 Nov 2026) | API only, no weights | n/a | n/a | secondary only, e.g. [Wikipedia](https://en.wikipedia.org/wiki/Qwen). UNVERIFIED |

Qwen3.6-27B and Qwen3.8-27B reuse the Qwen3.5 architecture (`model_type: qwen3_5`). Anything that supports Qwen3.5 therefore supports them too. Qwen4 is a new architecture (`qwen4_moe`). [HF API configs](https://huggingface.co/api/models/Qwen/Qwen3.8-27B). VERIFIED

### 1.2 Sizes relevant to a laptop (0.8–35B)

Parameter counts are from HF safetensors totals, including the vision tower.

| Repo id | Params | Arch | Native ctx | Tool calling | Thinking | Source |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3.5-0.8B` / `-2B` | 0.87B / 2.27B | Gated DeltaNet + gated attention hybrid, dense | 262,144 | `qwen3_coder` parser | on by default | [API](https://huggingface.co/api/models/Qwen/Qwen3.5-2B). VERIFIED |
| `Qwen/Qwen3.5-4B` | 4.66B | same; 32 layers, hidden 2560 | 262,144 (YaRN to ~1.01M) | `qwen3_coder` | on by default; `enable_thinking: False` | [card](https://huggingface.co/Qwen/Qwen3.5-4B). VERIFIED |
| `Qwen/Qwen3.5-9B` | 9.65B | same; 32 layers, hidden 4096 | 262,144 (YaRN to ~1.01M) | `qwen3_coder` | same | [card](https://huggingface.co/Qwen/Qwen3.5-9B). VERIFIED |
| `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.8-27B` | 27.8B | same; 64 layers | 262,144 (YaRN to ~1M) | `qwen3_coder` (3.5/3.6 repo README); 3.8 card names no parser | 3.8 adds `reasoning_effort` | [3.8 card](https://huggingface.co/Qwen/Qwen3.8-27B), [Qwen3.5 repo](https://github.com/QwenLM/Qwen3.5). VERIFIED |
| `Qwen/Qwen3.5-35B-A3B`, `Qwen/Qwen3.6-35B-A3B` | 35.95B (3B active) | hybrid MoE | 262,144 | `qwen3_coder` | on | [API](https://huggingface.co/api/models/Qwen/Qwen3.6-35B-A3B). VERIFIED |
| `Qwen/Qwen4-35B-A3B` | **56.8B on disk** (35B main + 20.5B n-gram/PLE + MTP; ~3–3.8B active) | 40 layers: 3× Gated DeltaNet + 1× "Qwen Sparse Attention" ×10; 256 experts (8+1 active) | **1,048,576** | yes; `--tool-call-parser qwen4` (vLLM/SGLang) | `reasoning_effort` xhigh/high/low/off; default high | [card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [HF blog](https://huggingface.co/blog/qwen4). VERIFIED |

More details, all VERIFIED:

- **Vision input.** The Qwen3.5 and Qwen4 vision encoders use patch 16 with a 2×2 merge, so one visual token covers 32×32 px. A 448×448 channel image costs about 196 tokens. [Qwen3.5-9B config.json](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json), [Qwen4 config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
- **Multi-image input.** The Qwen3.5 chat template loops over any number of images per message, with optional `Picture N:` labels (`add_vision_id`). [chat_template.jinja](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/chat_template.jinja). The Qwen4 template also accepts any number of image parts, without labels. [Qwen4 template](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenizer-compat/chat_template.jinja)
- **Qwen4 tokenizer.** It needs `tiktoken` and `trust_remote_code=True`. [card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Benchmarks (self-reported).** MMMU is 77.6 for Qwen3.5-4B and 78.4 for 9B; OCRBench is 85.0 and 89.2. The 9B beats Qwen3-VL-30B-A3B on MMMU (76.0). So 4B → 9B is a small gain on general vision benchmarks. [4B card](https://huggingface.co/Qwen/Qwen3.5-4B), [9B card](https://huggingface.co/Qwen/Qwen3.5-9B)

### 1.3 Official vs community GGUF/MLX conversions

- **Official Qwen GGUFs stop before Qwen3.5.** The Qwen org's newest GGUF repos are Qwen3-VL (2B–235B, 31 Oct 2025) and `Qwen/Qwen3-Coder-Next-GGUF` (Feb 2026). There are **no official Qwen-org GGUFs for Qwen3.5, 3.6, 3.8 or 4**. [HF API search](https://huggingface.co/api/models?author=Qwen&search=GGUF&sort=createdAt&direction=-1). VERIFIED
- **Official Qwen MLX repos exist only for Qwen3 text** (May–Jun 2025), e.g. `Qwen/Qwen3-8B-MLX-4bit`. [HF API search](https://huggingface.co/api/models?author=Qwen&search=MLX). VERIFIED
- **Mac runtimes support the new models.** The Qwen READMEs state that llama.cpp supports Qwen3.5 and Qwen4 (text and vision) and that mlx-vlm supports both. [Qwen3.5 repo](https://github.com/QwenLM/Qwen3.5), [Qwen4 repo](https://github.com/QwenLM/Qwen4). VERIFIED

Community conversions that exist (HF API, VERIFIED):

| Model | GGUF (size of Q4_K_M + mmproj F16) | MLX 4-bit (size) | Ollama |
|---|---|---|---|
| Qwen3.5-4B | `unsloth/Qwen3.5-4B-GGUF` (2.74 + 0.67 GB); `ggml-org/Qwen3.5-4B-GGUF` (3.03 + 0.37 GB Q8 mmproj) | `mlx-community/Qwen3.5-4B-4bit` (3.0 GB) | `qwen3.5:4b`, 3.3–4.0 GB, vision+tools+thinking ([library](https://ollama.com/library/qwen3.5)) |
| Qwen3.5-9B | `unsloth/Qwen3.5-9B-GGUF` (5.68 + 0.92 GB); `lmstudio-community/Qwen3.5-9B-GGUF` | `mlx-community/Qwen3.5-9B-4bit` (5.95 GB), `lmstudio-community/Qwen3.5-9B-MLX-4bit` | `qwen3.5:9b`, 6.6–7.6 GB |
| Qwen3.8-27B | `unsloth/Qwen3.8-27B-GGUF` (UD-Q4_K_M 16.6 + 0.93 GB) | `mlx-community/Qwen3.8-27B-4bit` (16.1 GB) | not checked |
| Qwen4-35B-A3B | `ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M 32.9 GB + 0.61 GB Q8 mmproj); `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_M 35.2 + 0.9 GB) | `mlx-community/Qwen4-35B-A3B-4bit` (32.2 GB), `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` | `qwen4:35b-a3b`, 36–37 GB, vision+tools+thinking ([library](https://ollama.com/library/qwen4)) |

---

## 2. Alternatives outside Qwen

| Repo id | Size | Vision | License | Ctx | Tools | Mac support | Source |
|---|---|---|---|---|---|---|---|
| `google/gemma-4-E4B-it` (Gemma 4, launched 2 Apr 2026) | 8.0B total, ~4.5B effective | yes (+audio) | **Apache-2.0** (not the old Gemma terms) | 128K | native function calling + JSON | official QAT GGUF `google/gemma-4-E4B-it-qat-q4_0-gguf`; `ggml-org/gemma-4-E4B-it-GGUF`; `mlx-community/gemma-4-e4b-it-4bit`; Ollama `gemma4:e4b` 6.6–9.5 GB; listed in llama.cpp multimodal.md; mlx-vlm `gemma4` | [blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/), [HF API](https://huggingface.co/api/models/google/gemma-4-E4B-it), [Ollama](https://ollama.com/library/gemma4). VERIFIED |
| `google/gemma-4-12B-it` (repo created May 23, 2026) | 11.96B dense, no separate vision encoder | yes; images in any order; 70–1120 tokens per image | Apache-2.0 | 256K | yes | `ggml-org/gemma-4-12B-it-GGUF`, `mlx-community/gemma-4-12B-it-4bit`, Ollama `gemma4:12b` 7.7–8.0 GB. **Not listed in llama.cpp multimodal.md.** | [card](https://huggingface.co/google/gemma-4-12B-it), [multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md). VERIFIED |
| `mistralai/Ministral-3-8B-Instruct-2512` (Dec 2025) | 8.9B (8.4B LM + 0.4B encoder) | yes | Apache-2.0 | 256K | native function calling + JSON | official `mistralai/Ministral-3-8B-Instruct-2512-GGUF` with mmproj; mlx-vlm `ministral3`; Ollama `ministral-3` | [card](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512). VERIFIED |
| `ibm-granite/granite-4.2-8b` | 8.8B | text only | Apache-2.0 | 128K | yes (`qwen3_coder` parser) | official GGUF + MLX | [card](https://huggingface.co/ibm-granite/granite-4.2-8b). VERIFIED |
| `ibm-granite/granite-vision-5.0-4b` | 4.0B | yes, document-focused | Apache-2.0 | n/a | n/a | official GGUF with mmproj; no Ollama entry | [card](https://huggingface.co/ibm-granite/granite-vision-5.0-4b). VERIFIED |
| `microsoft/Phi-4-reasoning-vision-15B` | 15.1B | yes | MIT | **16K** | not stated | mlx-vlm `phi4_siglip`; no ggml-org GGUF found | [card](https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B). VERIFIED |
| `openbmb/MiniCPM-V-4.7-1B` (Oct 2026) | 1.55B; Qwen3.5/3.6 backbone + SigLIP2 | yes, multi-image | Apache-2.0 | n/a | n/a | official GGUF + mmproj; mlx-vlm `minicpmv4_7`; Ollama's `minicpm-v` is still the old 2.6 | [card](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B). VERIFIED |
| `LiquidAI/LFM3-VL-2B` | 1.9B | yes | **LFM Open License v1.0** (commercial use only below $10M revenue) | 128K | yes | GGUF (llama.cpp ≥ b11960), MLX | [LICENSE](https://huggingface.co/LiquidAI/LFM3-VL-2B/raw/main/LICENSE). VERIFIED |

Stale or out of range, all VERIFIED via the HF API for each org:

- Meta has released nothing new since Llama 4 (Apr 2025), which is too large for a laptop. [HF API](https://huggingface.co/api/models?author=meta-llama)
- InternVL's newest small model is InternVL3.5 (Aug–Sep 2025). [HF API](https://huggingface.co/api/models?author=OpenGVLab)
- SmolVLM2's newest release is from Apr 2025. [HF API](https://huggingface.co/api/models?author=HuggingFaceTB)
- Mistral Small 4 is 119B. [HF API](https://huggingface.co/api/models?author=mistralai)

**Why Gemma 4 E4B is the cross-family fallback** (VERIFIED by the sources above and §4): it is Apache-2.0, has an official GGUF with mmproj, is in llama.cpp's multimodal list, has an Ollama vision+tools tag, and has an Unsloth vision notebook.

---

## 3. Memory and time

### 3.1 Training memory (LoRA on one GPU)

| Model | bf16 LoRA peak | Fits | QLoRA | Source |
|---|---|---|---|---|
| Qwen3.5-4B | **10 GB** | 24 GB card | Unsloth: QLoRA "not recommended" for any Qwen3.5 because of larger quantization error | [Unsloth Qwen3.5 fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune). VERIFIED |
| Qwen3.5-9B | **22 GB** | 24 GB is tight; 40/48 GB comfortable | same | same. VERIFIED |
| Qwen3.5/3.6/3.8-27B | **56 GB** | 80 GB | same | same. VERIFIED |
| Qwen3.5/3.6-35B-A3B | 74 GB | 80 GB | same; MoE QLoRA limited by bitsandbytes | same. VERIFIED |
| Qwen4-35B-A3B | BF16 **84 GB**, FP8 57 GB, NF4 41–42 GB, GGUF Q4 44 GB; measured at 1024 tokens, r=16, on a 96 GB card | 80 GB card only with FP8/NF4 at short sequence length; image sequences are longer | Axolotl: QLoRA ~47 GiB, vision QLoRA ~34 GiB with offload (beta); LLaMA-Factory: 1-GPU LoRA peaked at 104.7 GiB | [Unsloth Qwen4 train](https://unsloth.ai/docs/models/qwen4/train), [Axolotl Qwen4](https://docs.axolotl.ai/docs/models/qwen4.html). VERIFIED |
| Gemma 4 E4B | ~16–20 GB | 24 GB | supported | ESTIMATE (2 B/param × 8B + activations) |
| Ministral 3 8B | ~20–22 GB | 24 GB tight, 40/48 GB comfortable | supported | ESTIMATE |

Image sequences cost more activation memory than the 1k-token text runs in vendor tables. Budget +20–50 % over the numbers above, or turn on gradient checkpointing (Unsloth does this by default). ESTIMATE

### 3.2 Wall time for one epoch (ESTIMATE)

**Method.** LoRA with gradient checkpointing costs about 6 × N FLOPs per token (forward 2N, recompute 2N, backward to activations 2N; no weight gradients for frozen weights). Effective throughput is taken as about 25–30 % of nominal dense bf16 peak: A100 ~90, L40S ~80, H100 ~250 TFLOP/s. The nominal peaks (A100 312, L40S 362, H100 SXM 989 TFLOP/s) are from memory, UNVERIFIED. Real VLM runs with padding, small batches and Triton linear-attention kernels can be slower, so read these as ±50 %.

| Job | Tokens | Qwen3.5-4B | Qwen3.5-9B | Qwen4-35B-A3B |
|---|---|---|---|---|
| (A) 20k image+answer pairs, ~1.5k tokens each (6 channel images at 448² ≈ 1.2k visual tokens + ~300 text) | 30M | A100 **~2.5 h**, L40S ~3 h, H100 **~1 h** | A100 **~5 h**, L40S ~6 h, H100 **~2 h** | compute is like a ~4B dense model, but MoE routing, offload and immature kernels make it 2–6 h on an 80–96 GB card. Not recommended this week |
| (B) 30k text examples, ~500 tokens each (system prompt with API spec + request + JSON) | 15M | A100 ~1.3 h, H100 ~0.5 h | A100 ~2.5 h, H100 ~1 h | n/a |

Sequence packing for (B) and a shorter system prompt during training would cut these further. A useful (B) adapter will probably need far fewer than 30k examples; 5–10k is a sensible first run. ESTIMATE

Fine-tuning on the Mac itself with `mlx-vlm[train]` LoRA works (§4) but is about 30–80× slower than an H100. 20k pairs on a 4B model would take days on an M1 Max. Use it only for smoke tests. ESTIMATE

### 3.3 Inference on Apple silicon at 4-bit

**Measured baseline.** llama.cpp's Apple-silicon table for LLaMA-7B Q4_0 (3.56 GB) gives: [llama.cpp discussion #4167](https://github.com/ggml-org/llama.cpp/discussions/4167). VERIFIED

| Chip | Generation | Prompt processing |
|---|---|---|
| M2 base, 10-core GPU, 100 GB/s | 21.9 tok/s | 180 tok/s |
| M1 Max, 32-core GPU, 400 GB/s | 61.2 tok/s | 530 tok/s |
| M1 Max, 24-core GPU | 54.6 tok/s | 400 tok/s |

**Scaled estimates.** Generation is scaled by weight bytes and prompt processing by parameter count. The hybrid DeltaNet architecture behaves differently from LLaMA, so treat these as ±40 %. ESTIMATE

| Model (Q4_K_M + mmproj) | RAM needed | M2 16 GB: generation / ~1.5k-token prompt | M1 Max 64 GB: generation / ~1.5k-token prompt |
|---|---|---|---|
| Qwen3.5-4B (~3.4 GB) | ~5 GB with context | ~25–30 tok/s / ~5–8 s | ~70 tok/s / ~2–3 s |
| Qwen3.5-9B (~6.6 GB) | ~8–9 GB | ~13–15 tok/s / ~10–15 s | ~38 tok/s / ~4 s |
| Gemma 4 E4B (Ollama 6.6–9.5 GB) | ~8–10 GB | ~15–25 tok/s / ~8–12 s | ~50 tok/s / ~3 s |
| Qwen3.8-27B (~17.5 GB) | ~20 GB | does not fit usefully | ~12–14 tok/s / ~12 s |
| Qwen4-35B-A3B (~34–37 GB) | ~40 GB | **does not fit** | ~30–50 tok/s (3.8B active) / ~5–10 s |

- **macOS caps GPU-wired memory below physical RAM.** mlx-lm documents raising the cap with `sudo sysctl iogpu.wired_limit_mb=N`. On the 16 GB M2, the 9B plus the OS and an IDE will be tight; the 4B is comfortable. [mlx-lm README](https://github.com/ml-explore/mlx-lm). VERIFIED
- **The vision variants have working Mac paths today.** Qwen3.5 and Qwen4 vision run in llama.cpp (with mmproj) and mlx-vlm. Gemma 4 E2B/E4B/26B/31B are in llama.cpp's multimodal list; Gemma 4 12B is not listed but has a ggml-org GGUF. Ollama tags `qwen3.5`, `qwen4` and `gemma4` as vision. [multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md), [Qwen4 repo](https://github.com/QwenLM/Qwen4), [Ollama qwen3.5](https://ollama.com/library/qwen3.5). VERIFIED
- **mlx-lm (text-only) does not yet have `qwen4_moe`.** Use mlx-vlm for Qwen4 on MLX. [Neywa-Labs/mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm), [HF blog](https://huggingface.co/blog/qwen4) ("mlx-lm support … on its way"). VERIFIED

---

## 4. Fine-tuning toolchains

### 4.1 Versions today

All from PyPI JSON or GitHub releases, VERIFIED (e.g. `https://pypi.org/pypi/<pkg>/json`):

| Package (pip name) | Latest | Date | Notes |
|---|---|---|---|
| `transformers` | 5.27.1 | 2026-12-11 | `qwen3_5` added in 5.2.0 (2026-02-16); `qwen4_moe` in 5.26.0 (2026-12-04); use ≥5.27.0 for Qwen4 (offload and MTP fixes). [releases](https://github.com/huggingface/transformers/releases). VERIFIED |
| `peft` | 0.22.0 | 2026-11-19 | |
| `trl` | 1.20.0 | 2026-12-09 | |
| `accelerate` | 1.16.0 | 2026-11-16 | |
| `bitsandbytes` | 0.51.0 | 2026-12-11 | |
| `unsloth` / `unsloth_zoo` | 2026.12.8 / 2026.12.6 | 2026-12-12 | Python 3.9–3.14 |
| `llamafactory` | 0.9.5 | 2026-05-30 | covers Qwen3.5/3.6 and Gemma 4; **Qwen4 only on git main** (PR #11064, merged 2026-12-11); repo now `hiyouga/LlamaFactory` |
| `axolotl` | 0.22.0 | 2026-12-14 | adds Qwen4; Python ≥3.12 |
| `mlx` / `mlx-lm` / `mlx-vlm` | 0.32.5 / 0.32.2 / 0.8.4 | 11-25 / 10-16 / 12-07 | mlx-vlm repo moved to [Neywa-Labs/mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) (GitHub redirect, VERIFIED) |
| `flash-linear-attention` / `causal-conv1d` | 0.6.1 / 1.7.0 | 12-03 / 08-20 | kernels for Gated DeltaNet layers |
| `vllm` | 0.35.0 | 2026-12-08 | |
| llama.cpp | build **b13267** | 2026-12-14 | [releases](https://github.com/ggml-org/llama.cpp/releases). VERIFIED |
| Ollama app | v0.40.22 | 2026-12-05 | Qwen4 supported since v0.40.21. [releases](https://github.com/ollama/ollama/releases). VERIFIED |

### 4.2 Who supports VLM fine-tuning of the newest Qwen models with several images per sample

| Toolchain | Qwen3.5 (and 3.6/3.8-27B) vision | Qwen4-35B-A3B | Multi-image per sample | Source |
|---|---|---|---|---|
| **TRL `SFTTrainer`** + PEFT | yes, generic VLM path via transformers | via transformers ≥5.26 | **yes**: an `images` column holding a list; set `max_length=None`; assistant-only loss on vision data needs transformers ≥5.18 | [TRL SFT docs](https://huggingface.co/docs/trl/main/en/sft_trainer). VERIFIED |
| **Unsloth** | vision notebooks for Qwen3.5 0.8B/2B/**4B** (9B listed without a notebook); can tune vision, language, attention and MLP separately; **needs transformers v5** | Qwen4 recipe is **text-only**: "keep the vision layers, routed experts and engram frozen" | multi-image section exists, but the data format is not spelled out | [notebooks README](https://raw.githubusercontent.com/unslothai/notebooks/main/README.md), [Qwen3.5 fine-tune](https://unsloth.ai/docs/models/qwen3.5/fine-tune), [Qwen4 train](https://unsloth.ai/docs/models/qwen4/train), [vision guide](https://unsloth.ai/docs/basics/vision-fine-tuning). VERIFIED |
| **LLaMA-Factory** | templates `qwen3_5`, `qwen3_6`, `qwen3_8` | git main only; LoRA validated on Ascend NPUs, not GPUs | **yes**: `images` list + matching `<image>` tokens | [data/README.md](https://github.com/hiyouga/LlamaFactory/blob/main/data/README.md), PR #11064. VERIFIED |
| **Axolotl** 0.22.0 | yes | QLoRA on one 96 GB GPU; vision+text QLoRA labeled **beta**; needs `trust_remote_code`, `tiktoken`, `xgrammar` | not documented | [Axolotl Qwen4](https://docs.axolotl.ai/docs/models/qwen4.html), [multimodal](https://docs.axolotl.ai/docs/multimodal.html). VERIFIED |
| **mlx-vlm** (on the Mac) | LoRA, QLoRA, DoRA, full SFT, DPO, GRPO via `pip install "mlx-vlm[train]"`; has `qwen3_5` and `qwen4_moe` code | yes (inference and training code present) | **yes**: JSONL with an `images` list | [training.md](https://github.com/Neywa-Labs/mlx-vlm/blob/main/docs/training.md). VERIFIED |
| **mlx-lm** (on the Mac, text only) | text LoRA, with a `tools` JSONL format, for (B) | no `qwen4_moe` | n/a | [LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md). VERIFIED |

### 4.3 Known breakages (all open issues VERIFIED by opening them)

- **Unsloth #22973:** merged GGUF export of Qwen4 fails on the PLE/n-gram tensors after QLoRA. [issue](https://github.com/unslothai/unsloth/issues/22973)
- **PEFT #4247:** `target_modules="all-linear"` silently skips the experts on `qwen3_5_moe`. [issue](https://github.com/huggingface/peft/issues/4247)
- **transformers #51927:** Qwen4 PLE layers push the residual stream to fp32 under autocast, costing memory and speed. [issue](https://github.com/huggingface/transformers/issues/51927)
- **transformers #52020:** the Gated DeltaNet pure-PyTorch fallback loses precision. Installing `flash-linear-attention` and `causal-conv1d` avoids that path; that this is the fix is my inference, UNVERIFIED. [issue](https://github.com/huggingface/transformers/issues/52020)
- **Axolotl:** `lora_target_linear` is broken for Qwen4, and merged checkpoints drop the MTP head. [Axolotl Qwen4](https://docs.axolotl.ai/docs/models/qwen4.html)
- **vLLM and transformers can't share an environment.** vLLM 0.34 needs transformers <5.23, so keep vLLM in a separate venv from training. (Axolotl notes.) VERIFIED
- **Qwen3.5 training starts slowly.** It uses custom Triton (Mamba-style) kernels, so the first step compiles for a while. [Unsloth Qwen3.5](https://unsloth.ai/docs/models/qwen3.5/fine-tune). VERIFIED
- **Wrong chat template or EOS is the usual cause when an exported model behaves worse than in training.** [Unsloth Qwen3.5](https://unsloth.ai/docs/models/qwen3.5/fine-tune). VERIFIED

### 4.4 Export path to the Mac

1. **GGUF (llama.cpp, Ollama, LM Studio).** This is the recommended path.
   - Merge the LoRA into the HF checkpoint with PEFT `merge_and_unload()` in bf16.
   - Run `convert_hf_to_gguf.py` for the language model, then `convert_hf_to_gguf.py --mmproj` for the vision projector. The converter registers Qwen3_5, Qwen4Moe and Gemma4 vision classes. [llama.cpp](https://github.com/ggml-org/llama.cpp). VERIFIED
   - Quantize with `llama-quantize … Q4_K_M`.
   - Run with `llama-server -m model.gguf --mmproj mmproj.gguf`.
   - **Do not rely on `convert_lora_to_gguf.py` for multimodal Qwen3.5/3.8 adapters.** The PR that would fix the tensor prefix (#27995) was closed unmerged. VERIFIED
2. **MLX.** Run `mlx_vlm.convert --hf-path <merged> -q` (4-bit).
   - mlx-vlm documents loading only its own adapter format (`--adapter-path`), so merge first. Whether a PEFT adapter can be loaded directly is UNVERIFIED.
   - `mlx_lm.fuse --export-gguf` only handles Llama, Mistral and Mixtral. VERIFIED
3. **Unsloth.** `save_pretrained_merged(..., "merged_16bit")` and `save_pretrained_gguf` are documented for text. The GGUF docs never mention mmproj. VERIFIED (absence)
   - For Qwen4 text LoRA, Unsloth can save the adapter as a Q8_0 GGUF and run it with `llama-cli --lora` on the base GGUF, without merging. [Unsloth Qwen4 train](https://unsloth.ai/docs/models/qwen4/train). VERIFIED

**Practical de-risking.** In the first run, freeze the vision tower and train LoRA on the language model only (Unsloth `finetune_vision_layers=False`, or limit PEFT `target_modules` to the language model). Then the public mmproj (e.g. from `unsloth/Qwen3.5-4B-GGUF`) stays valid, and only the language-model GGUF needs converting. Unfreeze vision in a second run if the grayscale microscopy domain needs it. ESTIMATE/opinion

---

## 5. Multi-channel scientific images into a VLM

### 5.1 What the evidence says

| Claim | Source | Mark |
|---|---|---|
| Tiling 2–4 images into one composite **hurt** most multi-image-trained models; LLaVA models trained on single images were the exception. Giving the same information as text instead of an image often did better. | MIRB, Zhao et al. 2024, [arXiv:2406.12742](https://arxiv.org/abs/2406.12742) | VERIFIED |
| Concatenating BLINK multi-image inputs into one image lowered scores (GPT-4o −3.94, LLaVA-OneVision-7B −3.29). | VipAct, Zhang et al. 2024, [arXiv:2410.16400](https://arxiv.org/abs/2410.16400) | VERIFIED |
| **Closest precedent.** Co-registered multispectral and SAR channels were rendered as six three-channel views, each named physically in the prompt, and passed through Qwen3-VL's native multi-image input with LoRA on both vision and language. Micro-F1 rose from 0.59 to 0.85. | Liu et al. 2026, [arXiv:2609.02187](https://arxiv.org/abs/2609.02187) | VERIFIED |
| Zero-shot: false-color and index pseudo-images alongside RGB, each with a text description of the band mapping. | [arXiv:2604.21032](https://arxiv.org/abs/2604.21032) | VERIFIED |
| A controlled head-to-head of tile vs multi-image vs false color for microscopy. | none found | UNVERIFIED (may not exist) |

### 5.2 VLMs on microscopy and materials images

| Paper | One-line finding | Mark |
|---|---|---|
| Li et al., "Synthetic Vasculature and Pathology Enhance VLM Reasoning", [arXiv:2512.11060](https://arxiv.org/abs/2512.11060) | Qwen3-VL-8B trained on 100k **synthetic** image+reasoning pairs reached 89.67 % zero-shot balanced accuracy on real OCTA scans. The best sim-to-real precedent for this plan. | VERIFIED |
| Liu et al., "Fine-tuning a VLM for fracture-surface morphology recognition", [arXiv:2605.07145](https://arxiv.org/abs/2605.07145) | Fine-tuned Qwen3-VL-32B on fractography (SEM-type images): precision 0.92 vs 0.35 for the base model. | VERIFIED |
| Choudhary, "MicroscopyGPT", J. Phys. Chem. Lett. 2025, doi:10.1021/acs.jpclett.5c01257 ([NIST page](https://www.nist.gov/node/1887951)) | Fine-tuned an 11B Llama vision model on **simulated** STEM images to predict atomic structure. | VERIFIED (that it used QLoRA: UNVERIFIED) |
| Burgess et al., MicroVQA, [arXiv:2503.13399](https://arxiv.org/abs/2503.13399) | Microscopy research VQA: best model 53 %; perception errors most common. | VERIFIED |
| Alampara et al., MaCBench, [arXiv:2411.16955](https://arxiv.org/abs/2411.16955) | MLLMs fail at spatial reasoning and at combining information across modalities in chemistry and materials. | VERIFIED (journal venue UNVERIFIED) |
| MatCha [arXiv:2509.09307](https://arxiv.org/abs/2509.09307); MatQnA [arXiv:2509.11335](https://arxiv.org/abs/2509.11335) | Materials-characterization MLLM benchmarks. | VERIFIED |
| SPM-Bench, [arXiv:2602.22971](https://arxiv.org/abs/2602.22971) | Scanning-probe benchmark with an AFM subset. | VERIFIED (subset size UNVERIFIED) |
| Mandal et al., AILA / AFMBench, [arXiv:2501.10385](https://arxiv.org/abs/2501.10385) | LLM agents running AFM experiments; multi-agent beats single-agent. | VERIFIED |
| Srinivas et al., sLAVA / MAEMI, [arXiv:2408.15305](https://arxiv.org/abs/2408.15305), [arXiv:2408.13248](https://arxiv.org/abs/2408.13248) | Small SEM VQA models trained on GPT-4-generated data. | VERIFIED |
| GlassLLaVA, [arXiv:2309.12460](https://arxiv.org/abs/2309.12460) | VLM on SEM images of glass. | VERIFIED |
| Cai et al., SEM-VLM, Nanoscale 2025, doi:10.1039/d5nr03027g | Contrastive SEM image–text model (retrieval, not generation). | VERIFIED via Crossref only |
| TEM Agent, [arXiv:2511.08819](https://arxiv.org/abs/2511.08819); EAA beamline agents, [arXiv:2602.15294](https://arxiv.org/abs/2602.15294) | LLM/VLM control of microscopes through tool calls. Relevant to (B). | VERIFIED |
| Konecny et al., **UnMix-SEM**, [arXiv:2612.13210](https://arxiv.org/abs/2612.13210) (8 Dec 2026) | Not a VLM. Separates multi-detector SEM signals into surface normals and material contrast, and releases 168 real triplets. **A possible non-VLM baseline and extra real test data for the compositional-vs-topographic question.** | VERIFIED |

No paper was found that tests a VLM on SE/BSE compositional-vs-topographic contrast with segmented-detector slope images. UNVERIFIED that none exists; it looks like an open niche.

### 5.3 Recommended input format for (A) (opinion)

- **One image per channel, in a fixed order, each preceded by a text label you write yourself.** For example: `"Image 2: BSE A+B+C+D sum (composition)"`. Don't rely on the template's `add_vision_id`; runtimes differ in whether they pass it.
- **Grayscale is fine.** Processors replicate it to three channels. Use the same pixel size and field of view for every channel.
- **Add one or two physics-derived views as their own images.** For example, the slope pair as a diverging-colormap difference image, and EDS with a fixed perceptual colormap.
- **Add scalar statistics as text.** For example, SE–BSE correlation, slope asymmetry, EDS fraction. MIRB found text usually beats pixels for this kind of information.
- **Token cost.** About 6 × 196 ≈ 1.2k visual tokens at 448² per channel. A 3×2 tiled panel at 384² per tile is about 0.86k.
- **Fallback to a labeled tiled panel** only if a Mac runtime mishandles several images per turn. **Whichever format you choose, train and test on exactly that format and resolution** (fix `min_pixels`/`max_pixels`).

---

## 6. Structured output for (B)

| Option | State today | Works with vision? | Source / mark |
|---|---|---|---|
| llama.cpp | GBNF grammars; `json_schema` on `/completion`; `response_format` `{type: json_schema}` on `/v1/chat/completions`. The schema is **not** injected into the prompt, so describe it yourself. Unsupported keywords (`prefixItems`, `if/then`, `not`, `uniqueItems`) are skipped silently. | same chat endpoint takes `--mmproj` images; combining the two is UNVERIFIED but expected | [grammars/README.md](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md). VERIFIED |
| Ollama (v0.40.22) | `format=<JSON schema>` | yes, with an explicit vision example in the docs; not available on Ollama cloud | [docs](https://docs.ollama.com/capabilities/structured-outputs). VERIFIED |
| vLLM 0.35.0 | `structured_outputs` / `response_format`; the `guided_*` fields were removed in v0.12; backends xgrammar (0.2.9) and guidance/llguidance (1.9.1) | yes | [docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html). VERIFIED |
| Outlines 1.3.3 | backends `from_mlxlm`, llama.cpp, transformers (`TransformersMultiModal` for VLMs), vLLM, Ollama, LM Studio | yes (transformers) | [dottxt-ai/outlines](https://github.com/dottxt-ai/outlines). VERIFIED |
| mlx-vlm 0.8.4 server | `response_format` json_schema on text and multimodal requests, enforced by llguidance; not compatible with speculative decoding | yes | [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm). VERIFIED |
| mlx-lm 0.32.2 server | no `response_format`; use Outlines `from_mlxlm` | n/a | VERIFIED |
| LM Studio | llama.cpp grammars for GGUF, Outlines for MLX; warns that models under 7B may struggle | n/a | [docs](https://lmstudio.ai/docs/developer/openai-compat/structured-output). VERIFIED |

Caveats from the literature:

- Strict format constraints can lower reasoning quality. Tam et al., [arXiv:2408.02442](https://arxiv.org/abs/2408.02442). VERIFIED
- Constrained-decoding engines differ in which schema features they support. JSONSchemaBench, [arXiv:2501.10868](https://arxiv.org/abs/2501.10868). VERIFIED

### Does (B) need fine-tuning? (opinion)

**Probably not at first.** A 4–9B instruct model, given the following, will produce 100 % parseable JSON with no training:

- the API spec in the system prompt,
- 5–10 worked examples,
- grammar or JSON-schema constrained decoding,
- thinking switched off.

Constrained decoding guarantees **syntax, not semantics**, so the real question is whether it picks the right element, operation and threshold. Make the schema do as much of that work as possible:

- Use enums for element symbols, channel names and operation names.
- Give numeric fields bounds.
- Put a short `rationale` string field first, to soften the reasoning penalty.
- Validate with Pydantic, and let the Python API reject anything impossible.

Generate 300–500 held-out paraphrases with your generator and measure field-level exact match. **Fine-tune only if it stays below about 90–95 %.** A text-only LoRA on 5–10k paraphrases is a ~1 h job on an A100 (§3.2), so it is a cheap second step, not a first one. The real risk is over-fitting the generator's phrasing. Hold out entire paraphrase templates, not just random rows.

---

## 7. Recommendation

| Use | Primary | Fallback |
|---|---|---|
| (A) channel panel → compositional / topographic / both + evidence + next measurement | **`Qwen/Qwen3.5-4B`** (Apache-2.0). Same code scales to `Qwen/Qwen3.5-9B` (Apache-2.0) for run 2 if time allows. | **`google/gemma-4-E4B-it`** (Apache-2.0) |
| (B) natural-language request → strict JSON tool call | **`Qwen/Qwen3.5-4B`** zero-shot + JSON-schema decoding (Ollama `format=` or llama-server `response_format`); text LoRA only if accuracy is short | **`mistralai/Ministral-3-8B-Instruct-2512`** (Apache-2.0; native function calling, official GGUF, Ollama `ministral-3`) |

**Why Qwen3.5-4B over 9B for run 1:**

- It has the only verified Unsloth **vision** notebook in the Qwen3.5 family. The 9B has none.
- bf16 LoRA needs 10 GB vs 22 GB, so it fits any 24 GB+ card.
- It runs comfortably on the 16 GB M2 (Q4_K_M + mmproj ≈ 3.4 GB).
- Its general-vision benchmarks are within ~1 MMMU point of the 9B.

Move to 9B (40/48 GB card) once the pipeline works. The 64 GB M1 Max runs either easily.

**Why not Qwen4-35B-A3B as the target:**

- It needs ≥80 GB even for low-precision LoRA.
- Vision fine-tuning is text-only (Unsloth) or beta (Axolotl).
- GGUF export after QLoRA has an open bug.
- It will not run on the 16 GB M2.

Use it on the 64 GB Mac as a **zero-shot comparison** (`mlx-community/Qwen4-35B-A3B-4bit`, `ggml-org/Qwen4-35B-A3B-GGUF`, or Ollama `qwen4:35b-a3b`). It can also serve as a teacher to rephrase simulator ground truth into fluent explanations.

**Toolchain:**

- **Cluster:** Unsloth 2026.12.x, following the Qwen3.5-4B vision notebook pattern, or TRL `SFTTrainer` with an `images` list if Unsloth fights the SLURM environment.
  - Python 3.11–3.12.
  - Pins: `transformers==5.27.1`, `peft==0.22.0`, `trl==1.20.0`, `unsloth==2026.12.8`, `flash-linear-attention==0.6.1`, `causal-conv1d==1.7.0`.
  - Keep vLLM in a separate venv.
- **Mac:** llama.cpp ≥ b13267 or Ollama ≥ 0.40.22 for GGUF+mmproj; mlx-vlm 0.8.4 for MLX and for schema-constrained output on MLX.
- **Training format:** train with thinking off (empty think block) and serve with `enable_thinking=false`. Qwen3.5 thinks by default.

### Time budget for a first (A) run (ESTIMATE, excluding queue time)

| Step | Time |
|---|---|
| Cluster env: venv, CUDA-matched torch, kernels (causal-conv1d may compile), model download (~10 GB) | 1.5–3 h |
| Render panels and write JSONL (`messages` + `images` list); hold out 5 % of the synthetic data plus all real features | 2–4 h |
| **Smoke test:** 200 samples, 50 steps → merge → `convert_hf_to_gguf` (+ reuse the public mmproj) → `llama-server` on the Mac answers one real panel | 1–2 h |
| Full run: Qwen3.5-4B, 20k pairs, 1 epoch, bf16 LoRA r=16 | A100 ~2–3 h; H100 ~1 h (9B: A100 ~5 h, H100 ~2 h) |
| Export, quantize, evaluate on held-out synthetic + real features | 1–2 h |
| **Total** | **about 1 working day** for the 4B, plus queue time |

(B), zero-shot with a schema, is half a day including the evaluation harness. A LoRA, if needed, adds about 2–3 h.

### Riskiest step

**Getting the fine-tuned VLM out of the training stack and into a Mac runtime with identical behavior.** Three things are unsettled:

- multimodal LoRA→GGUF conversion is unmerged upstream,
- Unsloth's GGUF export does not document mmproj,
- a template or EOS mismatch after export is the most common silent failure.

Mitigations:

- Run the smoke test **before** spending GPU hours.
- Freeze the vision tower in run 1 so the public mmproj is reused unchanged.
- Keep `mlx_vlm.convert` of the merged checkpoint as a second route.
- Compare one prediction from the merged HF model and the GGUF on the same panel, byte for byte.

The **scientific** risk is the sim-to-real gap with only a handful of real features. Mitigate it with detector noise, drift, charging and edge-effect augmentation in the simulator, and by passing channel statistics as text.
