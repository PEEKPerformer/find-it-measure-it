# Contrast explainer: a LoRA-tuned 4B VLM, trained on simulated scenes, tested on real features

Date: 2026-12-14. **Question.** The fast electron channels of one feature are SE, BSD sum and the BSD
slopes (plus EDS where it is registered). Can a small, locally runnable VLM fine-tuned on
simulator scenes recover, from those channels alone, the contrast verdict the feature tables reached
with AFM and EDS? Can it do so better than simple rules?

**Answer: no.** The fine-tuned 4B model learned the simulated task well, held up under out-of-range
nuisances, and transferred badly to real features.

**On simulation:**

| set | tuned accuracy | best rule | untuned base |
|---|---|---|---|
| sim val | **0.80** [0.77, 0.82] | 0.58 | 0.24 |
| shifted val (blur / noise / detector rotation outside training) | **0.83** [0.80, 0.85] | 0.55 | 0.28 |

**On the real features** (reference = AFM/EDS-backed verdict):

| set | tuned | majority | `features.infer` with AFM/EDS withheld | simple rule fit on sim | untuned base |
|---|---|---|---|---|---|
| A (fast channels, n = 431) | **0.30** [0.25, 0.34] | 0.37 | 0.47 | 0.26 | 0.27 [0.23, 0.31] |
| B (+EDS, n = 189) | **0.42** [0.35, 0.49] | 0.42 | 0.69 | 0.31 | not run |

- **Verdicts that needed AFM/EDS.** On these features the tuned model is right 13 % (A) and 17 % (B)
  of the time. That is at or above every rule, but the cost on easy features is larger than the gain.
  The untuned base scores 33 % there in A only because it answers `topography` for 382 of 431
  features.
- **Tuned vs untuned on real A.** No significant difference: 0.297 vs 0.267, McNemar p = 0.40.
  Fine-tuning taught the simulated task, not the real one.
- **Dominant failure.** A dark BSD sum on small real pits and particles is read as composition. The
  simulator under-produces sum darkening from small relief (section 8).
- **Confidence does not track correctness** on real features.

Overall, "simple rules" (the project's own fast-only `features.infer`) win.

`$SCR` = `/scratch/YOUR_ACCOUNT/$USER/mic_hackathon`. Every number below is printed by a script in this repo.
The scripts are listed in section 9. Most numbers come from `outputs/vlm/eval/eval_tables.md`, written by
`scripts/vlm/eval_vlm.py`.

## 1. One rendering function for both worlds

`fimi.vlm_data.render_feature(channels, mask, pixel_um, noise=None)` is the only path from arrays to
images, for simulated and real features alike.

- **Crop.** It takes a square crop centered on the feature's bounding box. The side is max(2.5 × the
  longer bbox side, 64 native px), capped at the field. Padding and NaN pixels are filled with the
  crop median.
- **Resampling.** It resamples to **256 × 256**: an anti-alias Gaussian, then bilinear. That gives 64
  visual tokens per image.
- **Gray mapping.** Gray levels are symmetric about the crop median. The half-range is
  max(P99.5 |x − median|, 8 × display noise), so a pure-noise crop stays low-contrast.

Channels, always in this order:

| channel | source |
|---|---|
| `SE` | the SE image |
| `BSD sum`, `BSD slope x`, `BSD slope y` | `fimi.bsd.reconstruct` with its defaults: fitted geometry, no leak correction, uncalibrated slopes. Simulated quadrants go through the same call (`bsd_result_from_quadrants`), not the simulator's true slopes |
| `EDS` | one composition coordinate, upsampled from its native grid with its native noise passed in. Simulation: B/(A+B); brass: Zn K fraction; wire: Nb/(Nb+Cu) |
| `AFM height` | simulation only |

The prompt names the sample type, the field of view and the feature size. It lists the channels
shown and the channels missing. The wording is varied: 8 leads, 3 channel-line forms and 2 context
forms. The answer is compact JSON:
`{"contrast_cause", "confidence", "evidence": [≤4 short strings naming channels], "next_measurement"}`.

## 2. Labeling rule (sim only; `fimi.vlm_data.label_feature`, unit-tested)

The label is what can be inferred **from the channels shown**, judged against the simulator's known
maps. It is not what the simulator put there.

**Relief** counts as visible in either of two cases:

- **BSD slopes.** The true-relief slope signal is at least 3σ of the reconstruction's own slope noise
  when the feature is 0.25–8 µm wide (the BSD height band, `task2_geometry.md`). Outside that band it
  must reach 6σ. The signal is K × the PSF- and display-blurred |∇h| excess inside the feature over a
  ring around it, or the edge step.
- **AFM.** The relief is at least max(3 × noise, 2 nm, 2 × ring roughness).

SE alone gives only *weak* relief, which yields a low-confidence call. SE never establishes
composition.

**Composition** counts as visible in either of two cases:

- **BSD sum.** The intrinsic material contrast is at least 3σ **and** exceeds the confounds the
  simulator knows about: polymer film thickness, and tilt, shadowing or edge terms. When the
  confounds dominate, composition is "confounded", not "composition".
- **EDS.** The fraction change is at least 3σ of the Poisson noise.

A cause is "tested absent" only when its channel is shown, flat within 1σ, and the feature is large
enough to resolve.

**Verdict, confidence and next measurement:**

- **Verdict.** both / topography / composition / undetermined, from the two cause states.
- **Confidence.**
  - undetermined or weak → low;
  - high only if every positive cause is at least 2× its threshold and, for a single-cause call, the
    other cause was tested absent;
  - otherwise medium.
- **Next measurement** follows a fixed decision list, documented in the module docstring:
  - none_needed when confidence is high;
  - higher_mag_bsd for features under 4 px;
  - afm_scan when film thickness confounds the sum;
  - AFM lines or an AFM scan when relief is open;
  - an EDS point or map when composition is open.

Channel subsets shown during training, with sampling weights:

| subset | weight |
|---|---|
| SE+sum+slopes | .26 |
| +EDS | .18 |
| SE+EDS | .12 |
| SE | .08 |
| SE+sum | .06 |
| sum+slopes | .05 |
| SE+slopes | .04 |
| SE+sum+EDS | .05 |
| SE+sum+slopes+AFM | .06 |
| SE+AFM | .03 |
| all six | .04 |
| sum+slopes+EDS | .03 |

These cover the two real test cases: SE+sum+slopes, and SE+EDS for the wire.

## 3. Simulated data

The script is `scripts/vlm/make_sim_vlm_data.py`. It ran as the CPU job `hpc/vlm_gen_data.sbatch` (30
workers, 16 min wall) and wrote 2.2 GB to `$SCR/data/vlm_real`. Each scene goes through
`fimi.vlm_data.simulate_for_vlm`:

1. `fimi.sim` parameters, scene, quadrants, SE, EDS and AFM;
2. `bsd.reconstruct` on the simulated quadrants;
3. every table feature, plus 0–4 pseudo-features, becomes a candidate. Pseudo-features are "ghost"
   ellipses on bare background and bumps of the rough scenes.

**Sampling.**

- **Scene kinds** are drawn with weights metal .30, polymer .22, composite .18, rough .10 and mixture
  .20.
- **Domain randomization** is the `fimi.sim` defaults widened:
  - PSF 0.3–4 px and pixel 0.02–0.08 µm;
  - EDS pixel 0.06–0.6 µm, X-ray range 0.25–1 µm, 50–2000 counts;
  - detector rotation, leak, noise and SE parameters as in `sim.sample_params`.
- **Balance.** Per-worker quotas set the class balance. A cap on each (channel subset, class) pair
  keeps every subset balanced too. Further caps stop any feature type from exceeding 22 % of a split,
  or any kind its weight × 1.4.

**Splits.**

- train: seeds 10 M + …;
- val: held-out seeds 20 M + …;
- shifted: held-out seeds 30 M + …. Each shifted scene draws at least one nuisance from outside the
  training ranges, and each nuisance with probability 0.5:
  - PSF 4–6 px (blur);
  - BSD SNR 3–8 and SE SNR 4–10 (noise);
  - detector rotation ±60–90° (rotation).

| split | examples | scenes | topography | composition | both | undetermined | minor axis <0.25 / 0.25–8 / >8 µm |
|---|---|---|---|---|---|---|---|
| train | 20 000 | 4 728 | 5 000 | 4 410 | 4 590 | 6 000 | 2 909 / 16 909 / 182 |
| val | 1 000 | 241 | 240 | 210 | 240 | 310 | 156 / 840 / 4 |
| shifted | 1 000 | 366 | 240 | 210 | 240 | 310 | 128 / 861 / 11 |

**Train composition.**

- **Kinds.** metal 6 717, composite 4 433, polymer 4 203, mixture 3 348, rough 1 299.
- **Confidence.** high 3 058, medium 8 646, low 8 296.
- **Next measurement.**

  | next_measurement | examples |
  |---|---|
  | afm_lines_fused_with_bsd | 7 391 |
  | higher_mag_bsd | 4 055 |
  | eds_point | 3 481 |
  | none_needed | 3 058 |
  | afm_scan | 1 484 |
  | eds_map | 531 |

- **Feature size.** Median minor axis 0.62 µm, 5–95 % range 0.16–3.6 µm.

**Coverage gap.** Above the 8 µm band, coverage is thin: 0.9 % of train. Below the band it is 15 %.

**The label is not the simulator's cause.**

- Of the training features the simulator built as `both` (mostly polymer domains and composite
  plateaus), 2 642 are labeled undetermined, 2 758 topography and 3 918 composition. In each case
  one cause is invisible in the channels shown.
- Of the 884 "ghost" ellipses drawn on background, 843 are labeled undetermined. The 36 labeled
  topography pick up the scene's background relief.

**Known wording glitch.** When every channel is shown (the `all` subset, 5 %), one of the three
channel-line templates reads "…; none were not acquired." The real prompts never hit this branch.

## 4. Real test set (Mac only)

`scripts/vlm/make_real_vlm_data.py` renders every non-matrix feature of the four feature tables
(`fimi.features.load_features`). It uses `render_feature` on the feature module's work grid: the
reference SE raster, with the wire binned 4 × 4 to 60 nm.

- **Variant A**, fast channels only:
  - brass and polymer: SE, BSD sum and both slopes. These come from `bsd.reconstruct(sample, field)` with
    its defaults, registered to the work grid by `fimi.registration.registered(local=True)`.
  - wire: SE only, because the wire has no quadrant BSD.
- **Variant B**: variant A plus EDS, where EDS is registered:
  - brass: the Zn K fraction from `fimi.eds.classify`, 0.45 µm pixels;
  - wire: Nb/(Nb+Cu), 0.06 µm pixels.

  Polymer EDS has no registration transform, so it is not used.

The reference label is the table's all-modality `contrast_cause`. Nothing sponsor-derived went to the
cluster. Rendering took 98 s on the Mac.

**Subsample.** llama.cpp takes about 8 s per example, so the real set is subsampled deterministically.
Within each (field, reference class), features are sorted by sha1(feature_id) and the first 40 are
kept. This rule was fixed from the class counts alone, before any model output existed.

**Weighting.** The subsample over-weights rare strata. Section 7 therefore also gives a
population-weighted accuracy, and both rule baselines on every feature.

| set | fields | features (all) | subsample | topography | composition | both | undetermined (subsample; all) |
|---|---|---|---|---|---|---|---|
| A (fast) | brass, polymer fine, polymer broad, wire (SE only) | 921 | 431 | 121; 195 | 56; 276 | 94; 111 | 160; 339 |
| B (+EDS) | brass, wire | 458 | 189 | 41; 47 | 46; 266 | 22; 22 | 80; 123 |

**Class balance.**

- **All features.** The set is not tiny, but it is lopsided by field:
  - 260 of the 276 composition features are wire filaments;
  - in variant A the wire is shown SE-only. From SE alone the honest answer for them is
    "undetermined".
- **Subsample.** It caps every (field, class) stratum at 40. Several strata are tiny and come with
  wide per-class intervals:
  - brass composition: 6;
  - brass both: 1;
  - polymer composition: 5 per field;
  - wire topography: 1.

**Real features are small.** Median minor axis:

| field | median minor axis | below the 0.25 µm band edge |
|---|---|---|
| brass | 0.19 µm | 68 % |
| polymer fine | 0.72 µm | 7 % |
| polymer broad | 0.29 µm | 38 % |
| wire | 1.95 µm | 2 % |

## 5. Baselines, all scored on the same examples

| baseline | what it is |
|---|---|
| majority | the training majority class (`undetermined`; on the real sets it is also the test majority) |
| `features.infer` fast-only | the project's deterministic verdict rule (`fimi.features.infer`) with the slow modalities withheld: `drop=("afm","eds")` for variant A, `drop=("afm",)` for B. Real set only, because it needs the feature-table columns |
| simple rule | three statistics measured on the rendered crops (`vlm_data.measured_stats`: slope excess, sum contrast, EDS contrast in display-noise units) with four thresholds. The thresholds were grid-searched on **sim train only** (`scripts/vlm/fit_rule_baseline.py`, `outputs/vlm/rule_thresholds.json`) and then frozen |
| base zero-shot | untuned Qwen3.5-4B, same prompt. bf16 on the cluster for sim (both 1 000-example sets). On the Mac, the same-pipeline Q4_K_M GGUF (sha256 `8edce1d0…`) for real: all 431 variant-A examples; **not run on B**. See below |

**The real base run was stopped.** About 70 minutes into it, the Mac came under memory pressure from
other processes:

- swap 19.8 of 20.5 GB in use;
- load average above 250;
- single examples taking up to 500 s.

The run was stopped at 133 of 431 examples to free memory. Variant A was later completed with
`--resume`: same GGUF, same command, and one row appended per example, so no example ran twice. All
431 are scored below. The base run on variant B was not done.

To run B, use the section 9 command with `--model outputs/vlm/qwen35-4b-base-Q4_K_M.gguf --split
real_B --out outputs/vlm/real_pred/base_B.jsonl --resume`, then rerun `eval_vlm.py`.

**The 9B model was skipped.** Its zero-shot run would need about 6 GB more download and roughly twice
the 4B's Mac time: more than 2.5 h for the 620 real examples, on a Mac that was already
memory-bound. "Cheap" did not hold.

## 6. Training, inference and export

| stage | job | hardware | wall time |
|---|---|---|---|
| generation | 35303319 | 32 CPUs, `general` | 16 min |
| LoRA training | 35304676 | one **A30** (gpu48) | **2 h 11 min of training** (7 876 s, median 3.07 s/step); 2 h 23 min job |
| export | 35309554 | CPU | 2.5 min (tuned + base GGUF, Q4_K_M, 2.78 GB each) |
| sim inference | 35309880 | A30 | 40 min (val + shifted, tuned + base, bf16, batch 8) |

Training details:

- **Recipe.** As in `vlm_pipeline.md`:
  - Qwen/Qwen3.5-4B in bf16;
  - LoRA r 16 / α 32 on the language model's attention, linear-attention and MLP projections
    (30.5 M trainable parameters, 0.67 %);
  - vision encoder frozen;
  - lr 2e-4 cosine with 10 warm-up steps;
  - micro-batch 4 × accumulation 2;
  - 2 500 steps = **one epoch over the 20 000 examples**.
- **Memory.** Peak 17.0 GB allocated.
- **Val loss** (first 200 val examples): 0.0765 at step 250, falling steadily to 0.0362 at step 2 250
  and 0.0363 at the end.
- **Checkpoint.** The final adapter was used. The rule was fixed before looking: final, unless its
  val loss is more than 5 % above the minimum.
- **Mac check.** On the Mac, Q4_K_M with llama.cpp scored 25/30 on the first 30 sim val examples,
  against 0.85 exact match for the bf16 model on the first 200. Only then was it run on the real set,
  once.
- **Mac run time.** Tuned real runs took 46 min for A (6.4 s/example) and 25 min for B
  (7.9 s/example).

## 7. Results

### 7.1 Simulated val (held-out seeds) and shifted val (nuisances outside the training ranges)

| predictor | sim val (n = 1 000) | shifted (n = 1 000) |
|---|---|---|
| majority (`undetermined`) | 0.310 [0.281, 0.340] | 0.310 [0.281, 0.340] |
| simple rule (sim-train thresholds) | 0.583 [0.552, 0.614] | 0.545 [0.514, 0.576] |
| base 4B zero-shot (bf16) | 0.243 [0.217, 0.271] | 0.277 [0.249, 0.306] |
| **tuned 4B (bf16)** | **0.795 [0.769, 0.820]** | **0.828 [0.803, 0.851]** |

- **Tuned per-class recall** (val / shifted):

  | class | val | shifted |
  |---|---|---|
  | topography | 0.75 | 0.87 |
  | composition | 0.77 | 0.83 |
  | both | 0.82 | 0.69 |
  | undetermined | 0.82 | 0.91 |

- **By shift.**
  - blur: 0.836 [0.802, 0.866];
  - noise: 0.845 [0.809, 0.876];
  - rotation: 0.819 [0.786, 0.850].

  The shifted set is not harder for the tuned model. Its labels are recomputed under the shifted
  conditions, so a blurrier scene simply has more `undetermined` and single-cause answers. The model
  learned the rule's dependence on noise and blur, not a fixed look.
- **Channel subsets.** SE-only reaches 0.94 / 0.98; it is almost always "undetermined, or weak
  topography". SE+EDS reaches 0.86 / 0.81. SE+sum+slopes reaches 0.76 / 0.82.
- **Other answer fields.** The other fields match the rule's answer at 0.81 (confidence) and 0.76
  (next measurement). All three fields match at 0.64.
- **Evidence faithfulness.** No evidence string ever names a channel that was not shown.
- **Base model.** It answers `topography` for most features: 78 % recall on topography, ≤ 0.12 on
  every other class. It also parses only 92 % of the time.
- **Significance.** Every tuned-vs-baseline McNemar test has p < 0.001.

### 7.2 Real features: the test that matters

The reference is the feature table's all-modality verdict. Accuracy is on the deterministic
subsample, with exact 95 % intervals. "pop" re-weights each (field, class) stratum to its share of
all features. "macro" is the mean per-class recall.

**Variant A** (fast channels; n = 431: brass 87, polymer fine 125, polymer broad 117, wire SE-only
102). Reference classes: topography 121, composition 56, both 94, undetermined 160.

| predictor | accuracy [95% CI] | pop | macro | topo | comp | both | undet |
|---|---|---|---|---|---|---|---|
| majority (`undetermined`) | 0.371 [0.325, 0.419] | 0.368 | 0.25 | 0/121 | 0/56 | 0/94 | 160/160 |
| `features.infer`, AFM+EDS withheld | **0.471 [0.423, 0.519]** | 0.430 | 0.34 | 46/121 | 0/56 | 0/94 | 157/160 |
| simple rule | 0.258 [0.217, 0.302] | 0.207 | 0.21 | 1/121 | 4/56 | 21/94 | 85/160 |
| base 4B zero-shot | 0.267 [0.226, 0.311] | 0.201 | 0.24 | 103/121 | 0/56 | 11/94 | 1/160 |
| **tuned 4B** | 0.297 [0.254, 0.343] | 0.242 | 0.23 | 19/121 | 1/56 | 16/94 | 92/160 |

**Variant B** (+ registered EDS; n = 189: brass 87, wire 102). Reference classes: topography 41,
composition 46, both 22, undetermined 80.

| predictor | accuracy [95% CI] | pop | macro | topo | comp | both | undet |
|---|---|---|---|---|---|---|---|
| majority (`undetermined`) | 0.423 [0.352, 0.497] | 0.269 | 0.25 | 0/41 | 0/46 | 0/22 | 80/80 |
| `features.infer`, AFM withheld | **0.688 [0.617, 0.753]** | 0.859 | 0.54 | 9/41 | 44/46 | 1/22 | 76/80 |
| simple rule | 0.307 [0.242, 0.378] | 0.600 | 0.29 | 0/41 | 43/46 | 1/22 | 14/80 |
| **tuned 4B** | 0.418 [0.347, 0.492] | 0.679 | 0.40 | 15/41 | 42/46 | 1/22 | 21/80 |

**Per-class intervals for the tuned model.**

| class | variant A | variant B |
|---|---|---|
| topography | 0.16 [0.10, 0.23] | 0.37 [0.22, 0.53] |
| composition | 0.02 [0.00, 0.10] | 0.91 [0.79, 0.98] |
| both | 0.17 [0.10, 0.26] | 0.05 [0.00, 0.23] |
| undetermined | 0.57 [0.49, 0.65] | 0.26 [0.17, 0.37] |

**Per field, tuned vs `features.infer` fast-only.**

| field | tuned | `features.infer` fast-only |
|---|---|---|
| brass A | 0.33 | 0.55 |
| polymer fine | 0.19 | 0.59 |
| polymer broad | 0.34 | 0.35 |
| wire A | 0.34 | 0.39 |
| brass B | 0.37 | 0.61 |
| wire B | 0.46 | 0.75 |

**Paired tests (exact McNemar), tuned vs each baseline:**

| comparison | A | B |
|---|---|---|
| vs `features.infer` | worse: 29 vs 104 discordant, p < 0.001 | worse: 10 vs 61, p < 0.001 |
| vs majority | worse: 36 vs 68, p = 0.002 | tied: 58 vs 59, p = 1.0 |
| vs simple rule | better: 36 vs 19, p = 0.03 | better: 32 vs 11, p = 0.002 |
| vs untuned base | no difference: 110 vs 97, p = 0.40 | not run |

**Rule baselines on all features** (no model needed):

| rule | A (n = 921) | B (n = 458) |
|---|---|---|
| `features.infer` fast-only | 0.436 [0.404, 0.469] | 0.860 [0.825, 0.891] |
| simple rule | 0.205 [0.180, 0.233] | 0.609 [0.563, 0.654] |

**Features whose verdict needed AFM/EDS.** These are the features where the fast-only
`features.infer` verdict differs from the reference, so that rule scores 0 on them by construction.

| set | n | tuned | simple rule | majority | untuned base |
|---|---|---|---|---|---|
| A | 228 | 0.127 [0.087, 0.178] | 0.110 | 0.013 | 0.333 [0.272, 0.399] |
| B | 59 | 0.170 [0.084, 0.290] | 0.017 | 0.068 | — |

The tuned model does recover a slow-modality verdict about one time in eight. But it pays for this by
getting far more of the fast-decidable features wrong.

**Untuned base on real A** (all 431). It answers `topography` 382 times, `both` 45, `composition` 1
and `undetermined` 3. Its per-field accuracy:

| field | base accuracy |
|---|---|
| brass | 0.38 |
| polymer fine | 0.32 |
| polymer broad | 0.34 |
| wire | 0.02 |

Wire is shown SE-only, and its references are almost never topography. The base model is in effect a
constant predictor. Its high score on the slow-needed subset comes from those features being mostly
topography and both references, not from any reasoning.

## 8. Failure analysis on the real features

`outputs/vlm/eval/worst_misses.png` shows the tuned model's misses. The most confident misses come
first, ties go to the most confident references, and each field contributes at most three. The panels
are exactly what the model saw, printed with its own evidence strings.

![worst misses](../../outputs/vlm/eval/worst_misses.png)

Three patterns account for most misses.

**1. A dark BSD sum is read as composition. This is the dominant failure.**

- Polymer tall particles and lines, referenced as `topography`, are called `both (high)`. The model's
  evidence reads "BSD slope x/y: relief signal, strong; BSD sum: darker, strong".
- Brass small pits and particles, referenced as `topography` or `undetermined`, are called `both` or
  `composition`. The evidence reads "BSD sum: darker, strong".

The model is applying exactly what the simulator taught it. The measured crop statistics show why
(`eval_tables.md`; |z| is the inside−ring contrast in display-noise units):

| class | real: sum_z < −3 | sim train: sum_z < −3 | real median slope_z | sim median slope_z |
|---|---|---|---|---|
| topography (A) | 42 % | 21 % | 0.14 | 1.15 |
| undetermined (A) | 43.5 % | 2 % | — | — |
| undetermined (brass) | 90 % | — | — | — |
| composition (A, n = 16) | 6 % | 53 % | — | — |

- **Undetermined.** In simulation, an undetermined feature almost never has a strongly dark sum. In
  the real tables, nearly half do.
- **Topography.** Real topographic features have strong dark sums and weak slope signals. Simulated
  topographic features have the opposite balance.
- **Composition.** The few real composition references with BSD have *flat* sums: a median sum_z of
  0.15.

So the simulator under-produces sum darkening from small relief. That covers shadowing and edge loss
at 0.2 µm pits, and the polymer tall particles. Over-reading the sum is therefore the learned
behavior, not noise.

**A labeling caveat.** Part of this is a difference in what the labels mean:

- Many real `topography` references carry the basis "composition not testable at this size/coverage".
  The reference therefore does not assert that composition is absent. A "both" call on those
  features is not provably wrong.
- Many `undetermined` references are features the slow modalities could not resolve. On these the fast
  channels show strong contrast that a sim-trained model attributes.

**2. Context dominates small centered features.**

- **Wire (variant B).** Crops hold many Nb filaments. The EDS panel is high-contrast almost
  everywhere, and the real |eds_z| median is 31, against 0.9 in sim val. The model answers
  `composition` for 46 of the 80 `undetermined` wire and brass features in B, and for 20 of the 22
  `both`.
- **Wire voids.** A 0.47 µm void (`wire_60um_0320`) is called composition, with the evidence "EDS:
  depleted". The EDS dip at a void is real, but it is caused by missing material.

**3. "Both" needs relief that SE+EDS cannot show.**

- The wire's `both` references were decided with AFM, which saw relief on the filaments.
- From SE + EDS alone the honest answer is composition. The tuned model says so: 20 of 22.
- The fast-only `features.infer` rule says the same: 21 of 22.

These count as misses against the all-modality reference. They are not reasoning errors.

**Confidence does not track correctness on real data.**

| stated confidence | variant A accuracy | variant B accuracy |
|---|---|---|
| high | 0.29 [0.14, 0.48] (n = 31) | — (never stated) |
| medium | 0.19 [0.13, 0.27] (n = 140) | 0.38 [0.30, 0.47] (n = 149) |
| low | 0.35 [0.30, 0.42] (n = 260) | 0.55 [0.39, 0.71] (n = 40) |

On sim val the ordering was already non-monotone: high 0.86, medium 0.72, low 0.84. "Low" there
mostly accompanies `undetermined`, which is easy. The stated confidence should not be used as a
reliability score.

**Faithfulness of the evidence.** The tuned model never cited a channel it was not shown: 0 of 859
evidence strings in A and 0 of 421 in B. The untuned base did so in 42 of 1 000 sim val examples,
and in 35 of 431 real A examples (100 of 1 206 strings). It also states `high` confidence for 398 of
431 real A features, at 0.27 accuracy.

**The recommended next measurement is plausible, but it was not checked against what the reference
actually used.**

- For `topography` references in A, the tuned model most often asks for:
  - higher_mag_bsd: 36;
  - afm_lines_fused_with_bsd: 25;
  - afm_scan: 23.
- For `composition` references it mostly asks for afm_scan (41 of 56). In variant A, 40 of the 56
  composition references are wire features shown SE-only.

**The plain sim-to-real gap.**

- **Size.** On simulated features of the same channels and size range the model is right 80 % of
  the time. On real features it is right 30 % (A) and 42 % (B).
- **Baselines.** It is no better than the untuned base on A (p = 0.40). It loses to the majority
  class on A, ties it on B, and loses clearly to the
  project's own fast-channel rule on both.
- **Main cause.** The simulator's BSD sum for small relief is too weak relative to its slopes, so
  the model learns "dark sum + weak slope = composition". On real pits, particles and polymer tall
  particles, that rule fires on the wrong features.
- **Second cause.** The real reference labels encode a stricter evidential standard than the sim
  labels. Sum contrast alone never makes a reference composition call. The sim labels do allow it,
  whenever the simulator *knows* the confounds are smaller than the material term. A real analysis
  can never know that.

## 9. Files and reproduction

| Path | What |
|---|---|
| `src/fimi/vlm_data.py` | renderer, labeling rule, prompt/answer builders, `simulate_for_vlm`, measured-statistics rule |
| `tests/test_vlm_data.py` | 21 synthetic tests (<1 s): rendering, every rule branch, enums, prompts, film term, shared renderer |
| `scripts/vlm/make_sim_vlm_data.py` | simulated train/val/shifted sets (multiprocess, quotas) |
| `scripts/vlm/make_real_vlm_data.py` | real test set, variants A/B, deterministic subsample (Mac only) |
| `scripts/vlm/fit_rule_baseline.py` | thresholds of the simple rule from sim train meta |
| `scripts/vlm/eval_vlm.py` | all metrics, intervals, confusion tables, worst-misses figure |
| `scripts/vlm/plot_vlm_examples.py` | sim-vs-real example figure |
| `scripts/vlm/infer_vlm_local.py` | (extended) one row appended per example, `--resume` |
| `scripts/vlm/train_vlm_lora.py` | (extended) `--max-val-loss-examples` |
| `hpc/vlm_gen_data.sbatch` | CPU generation job (installs scipy into `vlm_real/deps`) |
| `hpc/vlm_{lora,infer,export}.sbatch` | (extended) `CODE=` override; infer takes `DATA_JSONLS` |
| `outputs/vlm/sim_meta/` | per-example label states, evidence quantities and measured statistics (synthetic) |
| `outputs/vlm/sim_data/` | val and shifted sets with images (synthetic) |
| `outputs/vlm/real_data/` | real renders and prompts (sponsor-derived; gitignored, never copied off the Mac) |
| `outputs/vlm/real_pred/` | llama.cpp predictions on the real set (`tuned_{A,B}`, `base_A`; no `base_B`) |
| `outputs/vlm/cluster_real_r16/` | training metrics, sim val/shifted predictions (tuned + base), job logs (NetID masked) |
| `outputs/vlm/qwen35-4b-real_r16-Q4_K_M.gguf`, `qwen35-4b-base-Q4_K_M.gguf` | tuned and base GGUFs (+ `.manifest.json`, sha256 checked after copy) |
| `outputs/vlm/rule_thresholds.json` | frozen simple-rule thresholds (t 0.75, c 2.5, r 1.0, e 2.0; sim-train accuracy 0.617) |
| `outputs/vlm/eval/` | `eval.json`, `eval_tables.md`, `worst_misses.png`, `examples_sim_vs_real.png` |

```bash
# cluster (code copied to $SCR/vlm_real with COPYFILE_DISABLE=1 tar | ssh)
sbatch --export=ALL,CODE=$SCR/vlm_real hpc/vlm_gen_data.sbatch
EXTRA_ARGS="--save-every 250 --eval-every 250 --max-val-loss-examples 200 --skip-zero-shot" \
sbatch --partition=general-gpu --constraint="a100|a30" --time=04:00:00 \
  --export=ALL,CODE=$SCR/vlm_real,RUN_NAME=real_r16,DATA_DIR=$SCR/data/vlm_real,MAX_STEPS=2500,LORA_RANK=16,LR=2e-4,MAX_EVAL_GEN=200 \
  hpc/vlm_lora.sbatch
sbatch --export=ALL,CODE=$SCR/vlm_real,RUN_NAME=real_r16,EXPORT_BASE=1 hpc/vlm_export.sbatch
export DATA_JSONLS="$SCR/data/vlm_real/val.jsonl $SCR/data/vlm_real/shifted.jsonl"
sbatch --partition=general-gpu --constraint="a100|a30" --time=03:00:00 \
  --export=ALL,CODE=$SCR/vlm_real,RUN_NAME=real_r16,ALSO_BASE=1 hpc/vlm_infer.sbatch
# Mac
.venv/bin/python -I scripts/vlm/make_real_vlm_data.py
.venv/bin/python -I scripts/vlm/fit_rule_baseline.py
.venv-vlm/bin/python scripts/vlm/infer_vlm_local.py --model outputs/vlm/qwen35-4b-real_r16-Q4_K_M.gguf \
  --mmproj outputs/vlm/mmproj-Qwen3.5-4B-F16.unsloth.gguf --data-dir outputs/vlm/real_data --split real_A \
  --out outputs/vlm/real_pred/tuned_A.jsonl --resume        # likewise real_B, and base_{A,B} with the base GGUF
.venv/bin/python -I scripts/vlm/eval_vlm.py
.venv/bin/python -I scripts/vlm/plot_vlm_examples.py
```

## 10. Storage left behind

**Cluster** (`$SCR`, chmod 700, about 21 GB in total; this work added about 7.7 GB). Group scratch had
43 GB free at the end. No jobs of mine are queued.

| path | size | contents |
|---|---|---|
| `data/vlm_real/` | 2.2 GB | synthetic only |
| `export/real_r16/`, `export/base/` | 2.6 GB each | GGUFs, already copied to the Mac and checksum-verified; can be deleted |
| `runs/real_r16/` | 120 MB | adapter, metrics, sim predictions |
| `vlm_real/` | 139 MB | code copy + scipy in `deps/` |

The dry run's `export/dry_r16` (2.6 GB) was left untouched.

**Mac** (`outputs/vlm/`, gitignored):

| file | size | notes |
|---|---|---|
| tuned GGUF | 2.6 GB | |
| base GGUF | 2.6 GB | |
| mmproj | 0.64 GB | already present |
| dry-run GGUF | 2.6 GB | already present; can be deleted |
| `sim_data` | 204 MB | |
| `real_data` | 124 MB | sponsor-derived; must stay local |
| `sim_meta` | 25 MB | |
| predictions and eval | under 10 MB | |

![what the model sees](../../outputs/vlm/eval/examples_sim_vs_real.png)
