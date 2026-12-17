# Task 3 parser: does a small local LLM beat the rules?

No. On the 100 hand-written held-out requests the rule parser gets 67 exactly right. The planned LLM
configuration gets 58: Qwen3.5-4B, LoRA-fine-tuned on the 3000 training pairs and decoded under the JSON
Schema. That is a paired difference of −0.09 (95 % CI −0.20 to +0.02, McNemar p = 0.15). The best LLM, the
same recipe on 3599 pairs, gets 62 (−0.05, CI −0.15 to +0.06). The zero-shot and 8-shot prompts reach
0.07–0.37, and no confidence-gated hybrid beats the rules on validation or held-out.

The fine-tune fails differently from the rules. It is right on 11 held-out items the rules miss and wrong
on 20 they get. Its largest error class is not asking for clarification when it should: an unknown
sample, a property the sample lacks, or a vague request. The training set contains none of these three
reasons. A pre-registered run that adds 599 val rows covering them (3599 pairs) raises held-out exact
match to 0.62 (vs rules −0.05, 95 % CI −0.15 to +0.06, p = 0.46). The whole gain is on clarification:
unavailable property goes from 0/4 to 3/4 and unknown sample from 0/2 to 1/2, with no false alarms. On the
82 ordinary requests, both fine-tunes score 0.59 and the rules 0.61.

Every number below comes from `scripts/parser_llm/` (`score.py`, `report.py`, `hybrid.py`,
`errors.py`, `label_noise.py`). The full tables are in `outputs/parser_llm/results.md`. All rows use
one frozen copy of `src/fimi/query.py` and the schema (see Method).

## Results

### Headline (held-out n = 100; val = all 800 items where run, else the 200-item selection subset)

| parser | val exact | held-out exact (95 % CI) | held-out field acc. | held-out criteria F1 | held-out clarif. P / R | valid before repair (strict / schema) | Δ exact vs rules, held-out (paired 95 % CI; McNemar p) | s/request, GPU batch 1 | laptop s/request (est.) |
|---|---|---|---|---|---|---|---|---|---|
| **Rules** (frozen `query.py`) | 0.979 (800) | **0.67 (0.57–0.76)** | 0.960 | 0.913 | 0.90 / 1.00 | n/a | – | 0.0007 (CPU) | 0.0007 |
| Zero-shot, free | 0.010 (200) | 0.07 (0.03–0.14) | 0.733 | 0.521 | 0.46 / 0.67 | 0.92 / 0.83 | −0.60 (−0.69 to −0.50; p<0.0001) | 10.9 (A30) | 20 (first 42) |
| Zero-shot, constrained | 0.020 (200) | 0.11 (0.06–0.19) | 0.726 | 0.400 | 0.34 / 1.00 | 1.00 / 1.00 | −0.56 (−0.65 to −0.46; p<0.0001) | 5.2 (A30) | 11 (first 33) |
| 8-shot, free | 0.190 (200) | 0.37 (0.28–0.47) | 0.871 | 0.745 | 0.53 / 1.00 | 1.00 / 0.95 | −0.30 (−0.40 to −0.19; p<0.0001) | 6.0 (A30) | 12 (first 46) |
| 8-shot, constrained | 0.188 (800) | 0.37 (0.28–0.47) | 0.877 | 0.748 | 0.56 / 1.00 | 1.00 / 1.00 | −0.30 (−0.40 to −0.19; p<0.0001) | 6.1 (A30) | 11 (first 46) |
| Fine-tuned, free | 0.395 (800) | 0.55 (0.45–0.65) | 0.909 | 0.759 | 0.48 / 0.72 | 0.99 / 0.83 | −0.12 (−0.23 to −0.01; p=0.05) | 9.6 (L40) | 12 (first 17) |
| **Fine-tuned, constrained** | 0.459 (800) | **0.58 (0.48–0.68)** | 0.936 | 0.808 | 0.72 / 0.72 | 1.00 / 1.00 | −0.09 (−0.20 to +0.02; p=0.15) | 10.0 (L40) | 12 (first 17) |
| Hybrid, t chosen on val (t = ∞, so rules only) | 0.979 (800) | 0.67 (0.57–0.76) | 0.960 | 0.913 | 0.90 / 1.00 | n/a | +0.00 | 0.0007 | 0.0007 |
| Fine-tuned on 500 pairs, constrained (scaling) | 0.465 (200) | 0.50 (0.40–0.60) | 0.929 | 0.788 | 0.92 / 0.61 | 1.00 / 1.00 | −0.17 (−0.29 to −0.04; p=0.019) | – | 12 (first 17) |
| Fine-tuned on 1500 pairs, constrained (scaling) | 0.595 (200) | 0.55 (0.45–0.65) | 0.927 | 0.781 | 0.73 / 0.61 | 1.00 / 1.00 | −0.12 (−0.24 to +0.01; p=0.081) | – | 12 (first 17) |
| Fine-tuned on 3599 pairs (train + 599 val rows), constrained | 0.980 (200)\* | **0.62 (0.52–0.72)** | 0.953 | 0.829 | 1.00 / 0.78 | 1.00 / 1.00 | −0.05 (−0.15 to +0.06; p=0.46) | – | 12 (first 17) |

\* In-distribution: its training rows come from the same val families as the 200 it is scored on, so this
number is not comparable with the other val numbers.

How to read the columns:

* **Model and fine-tune.** The model is `Qwen/Qwen3.5-4B` in bf16, greedy, thinking off. The fine-tune
  is LoRA r = 16, epoch 3 of 3, which validation chose over epochs 1–2.
* **Constrained** means decoded under the JSON Schema with xgrammar 0.2.9.
* **Clarification P / R** is the clarification-flag precision and recall over 18 gold clarification
  items. Raw counts are in `results.md`.
* **Laptop.** Estimated from the Qwen3.5-4B Q4_K_M rates measured on the M2 in `vlm_pipeline.md` §6:
  126 prompt tok/s and 16.5 generated tok/s. The first figure is for later requests, once llama-server has
  cached the fixed prompt prefix; the figure in parentheses is for the first request.
* **Rules: two held-out numbers.** The frozen rules score 0.67 on held-out. The first held-out run of the
  rules, before later rule edits by another agent, scored 0.64
  (`benchmarks/queries/baseline_rules_heldout_firstrun.json`). The fine-tune is below both.

**Validation is not a fair contest.** The rules were developed against these val families: 0.979 on all
800, against 0.67 on held-out. Validation therefore ranks the LLM configurations against each other. It
cannot rank them against the rules.

**Decoding.** Constrained decoding makes every output parse and schema-valid. Measured by exact match
it is worth +0.06 for the fine-tune on val (0.459 vs 0.395) and +0.03 on held-out (0.58 vs 0.55). It is
worth nothing for the 8-shot prompt (0.37 vs 0.37). Its larger effect is on clarification precision:
the free fine-tune asks for clarification on 27 held-out items (13 correct); the constrained one on 18
(13 correct).

**Fine-tune training cost.** One NVIDIA L40 (46 GB). 3 epochs × 187 steps of 16 examples, 6.9 s median
per step. That is 64.5 min of training compute, or 79 min wall time including the per-epoch val loss and
the 200-item val generation. Peak GPU memory was 20.4 GB allocated (22.5 GB reserved). LoRA trains
30.5 M parameters (0.67 %), and the adapter is 122 MB (fp32 safetensors).

**Inference cost on the GPU.** Measured in HF transformers, bf16, 16 requests per batch:

| prompt | peak memory | s/request (batched) | s/request (batch 1) |
|---|---|---|---|
| fine-tune, 722-token prompt | 11.0 GB | 0.87 | 10.0 |
| 8-shot, 4400-token prompt | 19.6 GB | 1.15 | 6.1 |

Batch-1 latency is dominated by generating about 190 tokens of complete JSON. These GPU times were
measured without the `causal_conv1d` kernel, on two different GPU types (L40 and A30), so the laptop
estimate is the more useful cost.

### Choices made on validation

| choice | options (val_sel200 exact match unless stated) | chosen |
|---|---|---|
| prompt | zero-shot 0.010 / 0.020; 8-shot 0.190 / 0.180 (free / constrained) | 8-shot |
| fine-tune epoch | 1: 0.27, 2: 0.40, 3: 0.42 (free); val loss 0.0715 / 0.0687 / 0.0686 | epoch 3 |
| fine-tune decoding | free 0.395, constrained 0.459 (all 800 val) | constrained |
| hybrid threshold t | every t ≤ 99 is worse than rules alone on all 800 val (ft_con at t = 3: 0.975 vs 0.979; fs8_con ties at t ≥ 3) | t = ∞ (rules only) |

The prompt was chosen on the pre-freeze prompt text, where 8-shot scored 0.22 and zero-shot 0.01. The
re-run on the frozen text, shown in the table, keeps the same order.

### Hybrid: held-out sensitivity (declared before scoring, post hoc, not used for the recommendation)

| rules if u ≤ t, else fine-tuned constrained | share sent to the model | held-out exact | Δ vs rules (paired 95 % CI) |
|---|---|---|---|
| t = 0 | 0.22 | 0.64 | −0.03 (−0.09 to +0.03) |
| t = 1 | 0.09 | 0.64 | −0.03 (−0.08 to +0.01) |
| t = 2 | 0.06 | 0.65 | −0.02 (−0.06 to +0.02) |
| t = 3 | 0.05 | 0.64 | −0.03 (−0.07 to +0.00) |
| t = ∞ (val choice) | 0 | 0.67 | – |

The confidence score cannot find the 11 items the fine-tune gets and the rules miss. 8 of them have
u = 0: every word is in the rule vocabulary and no typo was fixed. The rules simply misread the goal or a
criterion, so nothing in the surface text warns that they are wrong.

### Thinking on vs off (8-shot, free, 32 val items, A30)

| thinking | exact (95 % CI) | Δ (paired 95 % CI; McNemar p) | generated tokens (mean) | s/request batch 1 |
|---|---|---|---|---|
| off | 0.12 (0.04–0.29) | – | 186 | 6.0 |
| on (max 3072 new tokens; 2/32 hit the cap) | 0.31 (0.16–0.50) | +0.19 (+0.00 to +0.38; p=0.11) | 970 | 18.9 |

Thinking may help, but the sample is small and the cost is about 5× the tokens: an estimated 59 s per
request on the laptop instead of 12 (`outputs/parser_llm/results_thinking.md`). It was not carried to
held-out (see `outputs/parser_llm/heldout_plan.json`).

### Scaling (constrained, 3 epochs, same recipe; `outputs/parser_llm/results_scaling.md`)

| training pairs | val_sel200 exact (n = 200) | held-out exact (95 % CI) | held-out field acc. | held-out clarif. P / R | Δ vs rules, held-out (paired 95 % CI; p) |
|---|---|---|---|---|---|
| 500 (random subset, seed 0) | 0.465 | 0.50 (0.40–0.60) | 0.929 | 0.92 / 0.61 | −0.17 (−0.29 to −0.04; p=0.019) |
| 1500 (superset of the 500) | 0.595 | 0.55 (0.45–0.65) | 0.927 | 0.73 / 0.61 | −0.12 (−0.24 to +0.01; p=0.081) |
| 3000 (all of train; the main fine-tune) | 0.495 | 0.58 (0.48–0.68) | 0.936 | 0.72 / 0.72 | −0.09 (−0.20 to +0.02; p=0.15) |
| 3599 (train + 599 val rows: all families and clarification reasons; 2 epochs) | 0.980\* | 0.62 (0.52–0.72) | 0.953 | 1.00 / 0.78 | −0.05 (−0.15 to +0.06; p=0.46) |

Held-out exact match rises steadily with more template data (0.50, 0.55, 0.58), but each step is within
the noise of 100 items, and val does not even rise steadily: the 1500-pair model is the best of the three
there (0.595). Six times more template data buys +0.08 on held-out. More of the same templates is
therefore a weak lever; the constructs the model never saw matter more (next section).

The runs differ in two small ways. The 500- and 1500-pair runs used micro-batch 2 × 8 on an A30, the
3000-pair run 4 × 4 on an L40; all three take 16 examples per step. The 500-pair run trained 93 steps
(15 min) and the 1500-pair run 279 steps (45 min); both peaked at 14.6 GB. The 3599-pair run trained 448
steps in 72 min (14.7 GB peak), all on one A30.

Adding *new kinds* of data does more than adding more of the same. The 599 val rows lift held-out from 0.58
to 0.62, with 4 more of the 18 clarification items right; on the other 82 items nothing changes (0.59).
That moves the fine-tune to within noise of the rules (17 items only the rules get, 12 only the fine-tune
gets). It is still not ahead. \* marks the in-distribution val number (see the headline footnote).

## Method

**Task and data.** A request in English becomes a strict `QuerySpec` JSON (`src/fimi/query.py`,
`schemas/query_spec.schema.json`). The data come from `benchmarks/queries/`:

* train: 3000 programmatic pairs from 10 template families;
* val: 800 pairs from 8 *other* families, with their own synonym banks;
* held-out: 100 hand-written requests.

`scripts/parser_llm/prep_data.py` writes the model inputs to `outputs/parser_llm/data/`. A training
target is the canonical compact JSON, exactly as `render_llm_messages` writes a few-shot answer (median
177 Qwen tokens). Prompt, epoch and decoding choices use a fixed, family-stratified 200-item subset of val
(`val_sel200`, seed 0). Expensive rows (zero-shot, 8-shot free) were run only on that subset. The
finalists were run on all 800.

**One frozen version of the parser module.** Other agents edited `src/fimi/query.py` and the schema while
this ran; the polymer description, for example, lost "LDPE-like". The first fine-tune, started on the
older prompt text, was canceled after one epoch. `scripts/parser_llm/frozen.py` then copied both files to
`outputs/parser_llm/data/frozen/`, and every row here uses that copy:

* every prompt, the schema and the grammar;
* every training target;
* the rule baseline;
* every scoring function.

The copy's fingerprints are sha256 `b9264410…` for `query.py` and `4c959779…` for the schema. They are
recorded in `data/manifest.json` and in every `meta.json` and metrics JSON. The edit changed no data
file, and the schema changed only in description strings, so the grammar is identical.

**Model and runtime.** `Qwen/Qwen3.5-4B`, the base model already cached for the VLM pipeline. It runs in
the shared cluster venv: torch 2.14.1+cu126, transformers 5.27.1, peft 0.22.0. Decoding is greedy with
thinking off; the chat template ends in an empty `<think></think>` block. Every raw output then goes
through the repo's `validate_llm_output`. A rejected output becomes the clarification spec that
`parse(..., fallback=None)` returns, which counts as wrong unless the gold is itself "ambiguous".

**Constrained decoding.** We used **xgrammar 0.2.9** (with apache-tvm-ffi 0.1.16), installed with
`pip --target` into the experiment's own directory on scratch.

* It compiles the schema into a token-level grammar in 0.05 s. The grammar allows no free whitespace.
* A 40-line transformers `LogitsProcessor` (`plm_common.make_logits_processor`) masks every forbidden
  token at each step.
* `setup_check.py` confirmed that the grammar accepts all 3800 train/val gold targets and the few-shot
  answers.
* Two gaps remain. xgrammar does not enforce `uniqueItems`: 5 of 800 val outputs repeat an instrument,
  which the validator removes. The schema cannot express the cross-field rules either (a numeric
  criterion needs a value; units depend on the quantity). On held-out, 5 grammar-valid fine-tune
  outputs were rejected for these rules.

**Prompts** (`data/prompts.json`, all rendered by the repo's `render_llm_messages`):

| variant | content | tokens |
|---|---|---|
| zero-shot | system prompt + schema | 2810 |
| 8-shot | the same + the 8 default hand-written few-shot pairs | 4400 |
| fine-tune | system prompt only | 722 |

`FEW_SHOT[0]` is held-out item h001 verbatim, so the 8-shot prompt contains one held-out answer.

**Fine-tune** (`train_lora.py`, adapted from `scripts/vlm/train_vlm_lora.py`):

* LoRA with r = 16, α = 32 and dropout 0.05 on the 200 language-model projections;
* AdamW, learning rate 2e-4, 10 warm-up steps, cosine decay over 3 epochs;
* 16 examples per step (4 × 4 accumulation);
* loss on the JSON answer and `<|im_end|>` only.

An adapter is saved after each epoch and scored on `val_sel200`. The chosen adapter is in
`outputs/parser_llm/adapter_ft3000_ep3/`. The scaling runs use micro-batch 2 × 8 accumulation, so still
16 examples per step, because they ran on a 24 GB A30. They also skip the per-epoch generations.

**Hybrid** (`hybrid.py`). A rule-confidence score is computed from the rule parser alone:

> u = (content words the rule grammar has never seen) + (typo corrections the rules made) + 100 if the
> rules gave up

The rules answer when u ≤ t; otherwise the model answers. t is chosen on all 800 val items by exact match
(ties → larger t). On val, rule exact match is 0.996 at u = 0, 0.96 at u = 1, 0.89 at u = 2 and 0.75 at
u = 3, so u does track risk. The model, however, is right far less often than the rules even at u ≥ 1.

**Metrics** (`score.py`, identical for every row):

* exact match, mean field accuracy over the 16 `SCORED_FIELDS`, and micro criteria F1, all from the
  frozen `compare_specs`;
* `clarification_needed` precision and recall;
* validity before repair: strict `json.loads` and schema-valid;
* seconds per request: batched (16 per batch) and batch 1 (median of 8).

Exact match and the clarification rates carry Clopper–Pearson 95 % intervals; field accuracy and F1 carry
bootstrap intervals. `report.py` adds the exact McNemar test and a paired-bootstrap interval for the
difference against the rules.

**Discipline.** `score.py` seals held-out behind a `--heldout` flag. `outputs/parser_llm/heldout_plan.json`
lists every configuration scored on held-out. It was written before any held-out item was scored and was
amended only to add the scaling runs and to record one compute-driven change (the planned 3599-pair run
would use 2 epochs). Each configuration was scored on held-out once. Nothing was changed after the held-out errors
were read.

## What still fails on held-out

The categories are assigned by hand in `outputs/parser_llm/error_categories.json`. `errors.py
--categories` checks that they cover exactly the failures and counts them.

**Rules: 33 failures.** Almost all are phrasings outside the rule vocabulary.

| failures | category |
|---|---|
| 8 | goal phrasing not recognized; the request stays `locate_only` ("where to put the AFM for roughness", "roughness please", "Plan AFM", "scan them with AFM") |
| 7 | criterion dropped ("regions rich in copper", "copper" in the wire, "area above 2 µm²", "depth of 20-50 nm", "excluding the Pb ones") |
| 6 | count, coverage or ranking missed ("max 5", "3 of them", "already covered by AFM", "the 5 deepest") |
| 5 | spurious criterion ("near the inclusion" kept, "flat" → roughness) |
| 4 | negation or polarity ("isn't flat", "not elongated", "not deeper than") |
| 3 | valid request refused, or wrong clarification reason |

**Fine-tuned, constrained: 42 failures.** These are mostly constructs it never saw in training, plus
over-specification.

| failures | category |
|---|---|
| 8 | clarification not handled. Unknown sample (graphene, steel), unavailable property (soft domains in brass, β-phase in the wire) and vague requests ("Find stuff") are answered or get the wrong reason. Training contains only 3 of the 6 reasons. |
| 8 | spurious criterion (an extra material, contrast cause or quantile) |
| 6 | wrong quantity or category value ("bumpy" → roughness, "ambiguous contrast" → `both`, "round" → roughness) |
| 5 | grammar-valid but rejected by the validator (numeric criterion without a value, unit not allowed for the quantity) |
| 5 | quantile level ("most"/"tallest" → 0.75 instead of 0.9) |
| 4 | count, ranking or re-measure detail |
| 3 | wrong goal (`step_height` over-used) |
| 3 | criterion dropped or mangled |

22 items fail under both parsers. They include the two debatable labels (below) and the conventions that
neither parser applies reliably:

* "the N deepest X" is a ranking, not a quantile;
* spatial relations are dropped;
* "polymer matrix" means `stiff_phase`.

On validation the picture is sharper (`errors.py --by family`). The fine-tune scores **0.00** on every val
family absent from training: shape words (elongated, round, needle-like), unknown sample, unavailable
property and ambiguous. It reaches 0.79–0.81 on the formal and numeric-question families.

## Label-noise check on the held-out set

`label_noise.py` drew 40 of the 100 held-out items (seed 2026). I judged each gold spec against the request
and the conventions stated in the frozen system prompt and schema. The judging happened before any
held-out item was scored, so it was blind to every parser's output (`label_noise_judgments.json`,
`label_noise_summary.json`).

| verdict | n / 40 | rate (95 % CI) |
|---|---|---|
| gold wrong | 0 | 0.00 (0.00–0.09) |
| debatable: another reading equally defensible | 2 | 0.05 (0.01–0.17) |

The two debatable items:

* **h033.** "sticky regions with low stiffness" is labeled `material is soft_phase`. Rule 4 would give
  `stiffness_ratio lt 0.25 quantile`, and the same gold *does* turn "sticky" into an `adhesion_ratio`
  quantile.
* **h076.** "rough spots ..., top 4" is labeled `roughness gt 0.75` + `max_sites 4`. Rule 8 ("the N
  roughest X" becomes a `property_value` ranking with no threshold) fits equally well.

Label noise caps held-out exact match at about 0.95 (0.83 at the lower confidence bound), so it is not
what holds back the rules (0.67) or the fine-tune (0.58).

## Recommendation

**Ship the rule parser as the default.** It is the most accurate parser on held-out (0.67, or 0.64 for the
first-run rules). Its clarification behavior is the best: recall 1.00 and precision 0.90 on held-out.
It costs under a millisecond and no memory.

**Do not ship an LLM parser now.** The best LLM is fine-tuned on train + 599 val rows and constrained.
It is 0.05 behind the rules on held-out (−0.15 to +0.06): within the noise of 100 items, but not ahead.
It still answers 4 of the 18 gold-clarification requests (recall 0.78). The main pre-specified fine-tune,
on train only, answers 5 (recall 0.72). Those answers would reach the planner as confident, wrong specs.

On the laptop (M2, llama.cpp Metal, Q4_K_M) it would cost:

* about 2.6 GB of weights, about 3–4 GB resident (`vlm_pipeline.md` measured 4 GB with the 0.64 GB vision
  projector);
* about 12 s per request, 17 s for the first, because each answer is about 190 generated tokens at
  16.5 tok/s;
* a one-time GGUF conversion with about 14 GB transient on the cluster (the VLM route). That was not done
  here because of the 6 GB scratch cap.

Zero-shot and 8-shot cost about the same per request but score 0.07–0.37.

**Constrained zero-shot is not enough.** Its score is 0.11.

**A hybrid is not worth it either.** No rule-confidence threshold helped on validation, and none helped in
the post-hoc held-out check (0.64–0.65 vs 0.67).

**If an LLM path is wanted later.** It must be trained to ask for clarification:

* add training pairs for unknown sample, unavailable property and ambiguous requests, and for shape
  words. The 3599-pair run shows that this works for clarification: held-out 0.58 → 0.62, unavailable
  property 0/4 → 3/4. Ambiguous requests stay at 1/3; that training set has a single ambiguous row;
* tighten the schema so that the grammar enforces the cross-field rules;
* emit sparse JSON. The validator already fills missing keys with defaults, which would cut the
  ~190 generated tokens, and with them most of the laptop latency.

On ordinary (non-clarification) requests the fine-tunes and the rules are already level (0.59 vs 0.61),
and they fail on different items. A fine-tune with full clarification coverage is therefore a credible
future default. It still costs about 12 s per request on the laptop against under a millisecond. Until
it is ahead on a fresh hand-written set, the rules' own failure list is the cheaper route to more
held-out accuracy: 8 goal phrasings, 7 dropped criteria and 6 count phrases account for 21 of the 33
misses.

### Proposed integration (not applied; `src/fimi/` was not edited)

1. Keep `parse(text)` on the rules. Add an optional `backend="llm"` that calls a local llama-server
   (`/v1/chat/completions`) with:
   * the messages from `render_llm_messages(text, n_shots=0, include_schema=False)`, which is the
     fine-tune prompt;
   * `temperature 0` and `chat_template_kwargs {"enable_thinking": false}`;
   * `response_format {"type": "json_schema", "schema": json_schema()}`, which llama.cpp turns into a
     grammar. It is untested here; the xgrammar route is what was measured.

   The output then goes through `validate_llm_output`. On rejection it should return the rule parse, not
   a clarification (untested).
2. In `json_schema()`, make `criteria.items` a `oneOf` of a categorical variant (`relation` is/is_not,
   `unit` none, value null) and a numeric variant (`relation` gt/lt/between, `value` required). Constrain
   `unit` per quantity with `if/then` or one variant per quantity group. This closes the 5
   grammar-valid-but-invalid outputs and changes no stored spec.
3. Add a `--parser {rules,llm}` CLI flag. Leave the hybrid out.

## Caveats

* Held-out has n = 100. The interval on the main comparison (−0.20 to +0.02) does not exclude a small
  LLM advantage, but nothing here suggests one.
* The 8-shot prompt contains held-out h001. That item counts in the 8-shot rows; it changes them by at
  most 0.01.
* Latency rows come from two GPU types (L40 for the fine-tune, A30 for the base prompts). They are HF
  eager numbers without the `causal_conv1d` kernel and are not production estimates.
* Thinking was tested on 32 val items only.
* Scratch used on the cluster: 1.4 GB (limit 6 GB); 46 GB of group scratch free.

## Files

* Code: `scripts/parser_llm/` (`prep_data.py`, `frozen.py`, `plm_common.py`, `setup_check.py`,
  `infer.py`, `train_lora.py`, `score.py`, `hybrid.py`, `report.py`, `errors.py`, `label_noise.py`,
  `pull.sh`) and `hpc/parser_{env.sh,setup,infer,train}.sbatch`.
* Data, prompts and the frozen module: `outputs/parser_llm/data/`.
* Predictions and run metadata: `outputs/parser_llm/runs/` (`base_sel`, `ft3000`, `final_ft`,
  `final_base`, `ft500`, `ft1500`, `ft3599`).
* Metrics: `outputs/parser_llm/metrics/{val_sel200,val,val_think32,heldout}/`.
* Tables: `outputs/parser_llm/results*.md` and `.json`.
* Adapters (fp32 LoRA, 122 MB each): `outputs/parser_llm/adapter_ft3000_ep3/` (the main fine-tune) and
  `outputs/parser_llm/adapter_ft3599_ep2/` (train + 599 val rows, the best LLM on held-out).
* Audit files: `heldout_plan.json`, `label_noise_*.json`, `error_categories*.json`.

## Status

All registered configurations were run and scored once on held-out (`heldout_plan.json` has the log). At
about 17:00 on 2026-12-14, `ssh hpc` was down for roughly half an hour (VPN). The running scaling job
finished on its own and was pulled afterward; the 3599-pair run was submitted when access returned
(job 35319573, 1:20 on an A30). No job of this study is queued or running.
