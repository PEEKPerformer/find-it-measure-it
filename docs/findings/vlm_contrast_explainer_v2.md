# Contrast explainer, round two: retraining on simulator v2

Round one (`vlm_contrast_explainer.md`) tuned Qwen3.5-4B with LoRA on 20 000 simulated SEM scenes.
It scored 0.795 on simulated validation but 0.297 and 0.418 on the two real sets, below the
fast-only rule (0.471, 0.688) and the majority class. The diagnosis was that real topographic and
undetermined features often have a strongly dark BSD sum with weak slopes. The v1 simulator rarely
produced that pattern, and the model read such sums as composition.

Simulator v2 adds terms meant to produce the pattern. Round two regenerated the training data with
v2 and retrained with round one's settings unchanged. It then scored the new model on the same
fixed real sets, with round one's scorer, baselines and paired tests.

**Design caveat.** Round two was designed after round one's errors on these same real sets had
been inspected, and v2 targets exactly the pattern found there. Neither the model nor any
threshold saw a real label, but the choice of what to add to the simulator did. The real-set
scores below are therefore not held-out numbers, and a gain on them would overstate how well the
approach transfers. The clean comparisons are simulated validation, shifted validation, and the
cross scores: the v1 model on v2 data and the v2 model on v1 data.

## Result in brief

- **The training data moved only part of the way.** The share of topographic features with a
  strongly dark sum rose from 0.21 to 0.33 (real: 0.42). For undetermined features it rose from
  0.02 to 0.05 (real: 0.44). The joint pattern "dark sum and weak slopes" barely moved in either
  class (section 3).
- **Simulated sets: no gain where v2 should help, a small loss elsewhere.** On v2 validation the
  v2 model scores 0.760 against 0.749 for the v1 model (p = 0.29). On v1 validation it loses
  0.023 (0.772 against 0.795, p = 0.024).
- **Real sets: unchanged.** The v2 model scores 0.299 on A (v1 0.297, paired p = 1.0) and 0.386
  on B (v1 0.418, p = 0.21). Both stay below the fast-only rule (p < 0.001 on each set) and the
  majority class. On A the gap to the majority class is significant (p = 0.005).
- **The targeted error fell a little on A.** "Dark sum read as composition" errors fell from 85
  to 77 on A (paired 10 against 2, p = 0.039, uncorrected). They did not fall on B (30 to 32).
  Overall accuracy did not change, because v2 lost about as many answers elsewhere.
- **The 50/50 v1 + v2 mix did not help either.** This was the one permitted second run. It scored
  0.290 on A and 0.413 on B, no different from the v1 model (paired p = 0.72 and 1.0). On
  simulated sets it matched v1 on v1 data and fell slightly below v2 on v2 data (0.743 against
  0.760, p = 0.086). It also lost the v2 model's dark-sum gain, with 82 such errors on A
  (section 12).

## 1. What changed between the rounds, and what did not

Only the simulator changed. Round two loads `configs/sim_v2.json`
(md5 `bf43cde9866a5b19a6f5dc623f60d01e`, frozen; described in `overnight_sim_v2.md`) instead of
`configs/sim_default.json`. Two differences reach the training scenes.

**The v2 block.** It adds seven terms. Four of them can darken the BSD sum with no change of
material:

- relief darkening: all four quadrants are multiplied by exp(−a G_r(|∇h|)), with a drawn from
  0–1.2 and r from 0.05–0.6 µm, in 85 % of scenes;
- tall polymer particles count as film, so the film thickness gauge darkens them;
- long-wavelength relief (wavelength 8–40 µm, 5–120 nm rms) in half the scenes;
- a broad step 20–300 nm high in a quarter of the scenes. On polymer, the long waves and the step
  are film too.

The other three terms change only the measured quadrants: composition leaking into the quadrupole
mode, curl-only charging, and per-quadrant gain fields with small line artifacts.

**The film gauge range.** `film_eta_per_um` is 0.6–2.2 per µm in v2, against 0–2.5 in v1.

Everything else is round one's setup, unchanged:

- the training overrides, kind weights, class quotas and type caps;
- the scene seeds (train from 10 000 000, val from 20 000 000, shifted from 30 000 000) and the
  30 workers. v2 draws its extra random numbers from child generators, so a v2 scene is the v1
  scene of the same seed plus the v2 terms;
- the renderer, the prompts and the answer format;
- the training recipe;
- the real test sets. `outputs/vlm/real_data` was not rebuilt or resampled. The 431 + 189
  examples are the ones round one fixed before any model ran.

## 2. The labeling rule under v2

The rule did not change. It still decides from the simulator's known maps which cause the shown
channels reveal (round-one findings, section 2). What needed checking is where each new darkening
term enters the evidence. A term booked as intrinsic material contrast would teach the model the
round-one failure directly.

- **Relief darkening is booked as relief.** The simulator multiplies its noise-free common-mode
  factor by the darkening before it computes `contrast_true`. The rule's topographic sum term c_T
  is `contrast_true` with the composition factor divided out, so the darkening lands in c_T. A
  sum darkened this way is "confounded by relief" and never counts as composition.
- **Film darkening is booked as film.** v1 recovers the gauge k by regression on background
  pixels (`film_coefficient`). Under v2 the film also holds tall particles, long waves and broad
  steps, so that regression is no longer exact. The new `film_coefficient_v2` reads the gauge the
  simulator stores (`Scene.film_k`). The film darkening of tall particles and polymer long waves
  then lands in c_K.
- **Broad steps** are ordinary topographic candidates (`type = broad_step`, simulator cause
  topography). Bands covering more than half the field are dropped by the existing area cap.
- **Quadrupole crosstalk, charging, gain fields and line artifacts** change only the measured
  quadrants. The rule's slope signal is still the true-relief signal, so the model has to learn
  to ignore these terms.

`simulate_for_vlm` picks the v2 path only when the config has a `v2` block. With a v1 config it
still calls `film_coefficient` and writes the same meta keys. A cluster job regenerated round
one's val worker 0 (34 examples) with the modified code and matched it byte for byte: 34/34
records, 34/34 meta rows and 113/113 PNGs. The full test suite passes (section 15).

Four new tests in `tests/test_vlm_data.py` pin these properties:

| test | what it asserts |
|---|---|
| `test_v2_film_coefficient_is_the_stored_gauge` | `film_coefficient_v2` returns `Scene.film_k` on polymer with film, and 0 elsewhere |
| `test_v2_tall_particles_and_long_waves_darken_through_film_not_material` | in a v2 polymer scene with no intrinsic contrast, eta_intr is flat (peak-to-peak < 1e-9) while film_eta darkens the tall particles; the same seed under v1 does not darken them |
| `test_v2_relief_darkening_is_counted_as_a_relief_confound` | a 150 nm pit with darkening a = 1.2 has c_I = 0 and a lower c_T than with a = 0; its SE + sum label is confounded by relief, not composition |
| `test_v2_broad_step_is_a_topographic_candidate` | a v2 broad step appears among the candidates with cause topography |

The data generator gained a `--config` flag (`scripts/vlm/make_sim_vlm_data.py`). Without it the
generator behaves exactly as in round one. With it, the run summary records the config path and
md5.

## 3. Did v2 fix the statistic that exposed the gap?

Only partly, and hardly at all for undetermined features. The statistic is round one's
(`eval_vlm.py`, `stat_by_class`): among examples that show both the BSD sum and the slopes, the
fraction whose measured sum contrast is strongly dark (sum_z < −3, inside−ring median in
display-noise units). The second column adds weak slopes (slope_z < 1). Sim rows are training
examples grouped by label. The real row is every variant-A feature with BSD (brass and both
polymer fields), grouped by reference class. Brackets are exact 95 % intervals.

| class | set | n | sum_z < −3 | sum_z < −3 and slope_z < 1 | median slope_z |
|---|---|---|---|---|---|
| topography | v1 train | 2 781 | 0.21 [0.20, 0.23] | 0.03 [0.03, 0.04] | 1.15 |
| | v2 train | 2 850 | 0.33 [0.31, 0.34] | 0.05 [0.05, 0.06] | 1.20 |
| | real A | 194 | 0.42 [0.35, 0.50] | 0.15 [0.10, 0.21] | 0.14 |
| undetermined | v1 train | 3 418 | 0.020 [0.015, 0.025] | 0.017 [0.013, 0.022] | 0.08 |
| | v2 train | 3 440 | 0.048 [0.041, 0.056] | 0.031 [0.025, 0.037] | 0.08 |
| | real A | 299 | 0.44 [0.38, 0.49] | 0.37 [0.31, 0.43] | 0.14 |
| composition | v1 train | 3 004 | 0.53 | 0.45 | 0.24 |
| | v2 train | 3 024 | 0.53 | 0.43 | 0.23 |
| | real A | 16 | 0.06 | 0.06 | −0.08 |

v2 closed about half of the topography gap in the plain dark-sum fraction (12 of 21 points) but
only 3 of 42 points of the undetermined gap. The joint "dark and flat" pattern, which the round-one
model misread as composition, moved by 2 points in topography and 1.4 in undetermined, against
real values of 15 % and 37 %. Relief darkening in v2 needs a steep height gradient. A steep
gradient also shows in the slope images, so v2 mostly adds dark sums that come with visible
slopes. The real undetermined features are dark and flat. On the statistic that matters most, v2
is still far from the real set; the run went ahead as instructed, and the simulator was not
retuned.

**No reweighting or resampling.** Every training example has weight 1. To raise the undetermined
dark fraction to the real 0.44 by weighting alone, each dark undetermined example would need a
weight of about 15 (w = p(1 − q) / (q(1 − p)) with p = 0.435, q = 0.048). The 166 such examples
would then carry the weight of about 2 500. That would add a second change besides the simulator,
lean on very few scenes, and take its target from the real test set. This was decided before any
v2 model existed.

Two smaller observations from the v2 training labels:

- The rule booked many more sums as confounded. "BSD sum: relief (tilt/shadow)" evidence lines
  rose from 1 044 to 2 030 of 20 000, and film lines from 105 to 185.
- Features whose simulator cause is topography but whose label is composition or both rose from
  63 to 101 (0.3 % to 0.5 %). 44 of them are broad steps, 35 of those in composite scenes. The
  band is wide enough to cover other inclusions, so the mean composition inside it really does
  differ from the ring. The same mechanism labels a few long scratches composition in v1.

## 4. Data, training and compute

Generation used round one's script with `--config configs/sim_v2.json`: one 32-core CPU job,
30 worker processes (`hpc/vlm_gen_data.sbatch`, new `GEN_ARGS` variable). The class quotas came
out exactly as in round one: 5 000 topography, 4 410 composition, 4 590 both and 6 000
undetermined in train, and 240 / 210 / 240 / 310 in each of val and shifted val. Images are
256 px PNGs, as before. The train split used 5 118 scenes and took 16 min wall (22 500 CPU-s);
the whole job took 19 min. The dataset is 2.2 GB on scratch.

The 50/50 mix training set takes v1 workers 0–14 and v2 workers 15–29, so the two halves share no
scenes: 10 000 v1 and 10 000 v2 examples with the same class quotas (to within 10 examples,
because each worker meets its own quota). Its validation file interleaves v1 and v2 val and is
used only for the training loss.

Both runs used round one's `hpc/vlm_lora.sbatch`, `train_vlm_lora.py` and environment,
byte-identical to round one's copies:

- LoRA rank 16, alpha 32, on attention, linear-attention and MLP projections; vision encoder
  frozen;
- lr 2e-4 cosine, micro-batch 4 × accumulation 2, 2 500 steps (one epoch), bf16, final adapter.

The v2 run took 2 h 25 min on one A30 (median 3.1 s per step). Its final validation loss was
0.042 on v2 val, against 0.036 for round one on v1 val. On the first 200 validation examples it
reached 0.75 exact match, against round one's 0.85 on its own first 200.

| job | resources | wall |
|---|---|---|
| v1-reproduction and v2 label checks | debug, 3–4 CPU | 1 min |
| v2 data generation | 32 CPU | 19 min |
| mix data assembly | debug, 1 CPU | < 1 min |
| v2 LoRA training | 1 × A30 | 2 h 25 min |
| LoRA to GGUF conversions | debug, 4 CPU | < 1 min each |
| sim inference, 6 × 1 000 examples | 1 × A30 | 1 h 13 min |
| mix LoRA training | 1 × A30 | 2 h 24 min |
| mix sim inference, 4 × 1 000 | 1 × A30 | 48 min |
| Mac inference (llama.cpp, Q4_K_M + LoRA), all runs | shared Mac lock | 2 h 51 min |

At most one GPU was in use at any time. The total is 6 h 50 min of A30 time, about 10 CPU-hours
for generation, and 2 h 51 min of Mac model time. The Mac figure sums the per-chunk inference
times: three adapter verification runs (section 5), real A and B for the v2 model and the mix, and
the rest of the base run.

## 5. Running the adapters on the Mac without pulling a merged model

Round one pulled a 2.6 GB merged GGUF; the link was too slow for that tonight. Round two pulled
only the LoRA adapter, converted on the cluster with llama.cpp's `convert_lora_to_gguf.py` to a
61 MB f16 GGUF LoRA (llama.cpp b11669, the same release as the Mac's `llama-server`). The Mac runs
the round-one base Q4_K_M GGUF with `llama-server --lora <adapter>.gguf`.

The route was checked against the cluster's bf16 adapter outputs before any real example ran. The
gate was set beforehand: real inference would not start below 0.9 agreement.

| check | examples | same verdict as cluster bf16 | exact match, Mac | exact match, cluster |
|---|---|---|---|---|
| round-one adapter on v1 val | first 30 | 30/30 | 26/30 | 26/30 |
| v2 adapter on v2 val | first 50 | 49/50 | 0.74 | 0.72 |
| mix adapter on v2 val | first 50 | 50/50 | 0.72 | 0.72 |

Round one's merged Q4 model agreed with bf16 on 29 of the same 30 examples, so the runtime LoRA is
at least as faithful as the merged model.

## 6. Simulated sets and cross scores (the clean comparison)

Exact match on 1 000 examples per set. Cluster bf16 inference with batch 8 and the same script as
round one; the v1-tuned scores on v1 sets are round one's. Exact 95 % intervals are about ±0.025.

| predictor | v1 val | v1 shifted | v2 val | v2 shifted |
|---|---|---|---|---|
| v1-tuned | **0.795** | **0.828** | 0.749 | 0.796 |
| v2-tuned | 0.772 | 0.820 | **0.760** | **0.800** |
| mix-tuned (50/50) | 0.789 | 0.823 | 0.743 | 0.783 |
| simple rule (round-one thresholds) | 0.583 | 0.545 | 0.578 | 0.551 |
| majority (undetermined) | 0.310 | 0.310 | 0.310 | 0.310 |

Exact McNemar tests, v2-tuned against v1-tuned on the same examples (b: only v2 right; c: only v1
right):

| set | b | c | p |
|---|---|---|---|
| v1 val | 36 | 59 | 0.024 |
| v1 shifted | 36 | 44 | 0.43 |
| v2 val | 50 | 39 | 0.29 |
| v2 shifted | 46 | 42 | 0.75 |

- **v2 data is only slightly harder for the v1 model.** The v1 model loses 0.046 on v2 val
  compared with its own val, and 0.032 on v2 shifted.
- **Training on v2 bought nothing measurable on v2 data** (+0.011 and +0.004, both inside noise)
  and cost 0.023 on v1 val.
- Per class on v2 val, v2 training moved topography recall from 0.67 to 0.73 and composition from
  0.77 to 0.74. That is the intended direction: fewer composition calls on relief.
- Neither model's sim accuracy changes much under blur, noise or rotation shifts (all between
  0.79 and 0.85).
- The mix row is not a cross score, since the mix trained on both simulators. Its paired tests
  are in section 12.
- The simple rule scores 0.58 on both v1 and v2 val. A rule refit on v2 train
  (`rule_thresholds_v2fit.json`: t 1.0, c 2.5, r 0.5, e 2.0) is no better on any set (0.587,
  0.542, 0.579, 0.552). The tables keep round one's thresholds.

## 7. Real sets

Same examples, scorer, reply parser and population weights as round one. "pop" weights each
(field, class) stratum by its share of all features, as in round one. The v1-tuned column is
round one's run; the v2-tuned run used the runtime-LoRA route of section 5.

**Variant A** (SE + BSD; 431 features: brass, two polymer fields, wire):

| predictor | accuracy [95 % CI] | pop | macro recall |
|---|---|---|---|
| v1-tuned | 0.297 [0.254, 0.343] | 0.242 | 0.230 |
| v2-tuned | 0.299 [0.256, 0.345] | 0.241 | 0.235 |
| mix-tuned | 0.290 [0.248, 0.335] | 0.248 | 0.220 |
| fast-only rule | 0.471 [0.423, 0.519] | 0.430 | 0.340 |
| simple rule | 0.258 [0.217, 0.302] | 0.207 | 0.209 |
| majority | 0.371 [0.325, 0.419] | 0.368 | 0.250 |

**Variant B** (+ EDS; 189 features: brass and wire):

| predictor | accuracy [95 % CI] | pop | macro recall |
|---|---|---|---|
| v1-tuned | 0.418 [0.347, 0.492] | 0.679 | 0.397 |
| v2-tuned | 0.386 [0.316, 0.460] | 0.636 | 0.387 |
| mix-tuned | 0.413 [0.342, 0.486] | 0.630 | 0.385 |
| fast-only rule | 0.688 [0.617, 0.753] | 0.859 | 0.543 |
| simple rule | 0.307 [0.242, 0.378] | 0.600 | 0.289 |
| majority | 0.423 [0.352, 0.497] | 0.269 | 0.250 |

Exact McNemar tests for v2-tuned (b: only v2-tuned right; c: only the other right):

| v2-tuned against | A: b / c | A: p | B: b / c | B: p |
|---|---|---|---|---|
| v1-tuned | 15 / 14 | 1.0 | 5 / 11 | 0.21 |
| fast-only rule | 31 / 105 | < 0.001 | 11 / 68 | < 0.001 |
| simple rule | 39 / 21 | 0.027 | 30 / 15 | 0.036 |
| majority | 41 / 72 | 0.005 | 57 / 64 | 0.59 |

The two models give the same verdict on 86 % of examples in both variants. Per field, no
v2-against-v1 difference exceeds 0.035. On A: brass 0.333 to 0.345, polymer broad 0.342 to 0.333,
polymer fine 0.192 to 0.208, wire 0.343 to 0.333. On B: brass 0.368 to 0.333, wire 0.461 to
0.431.

**Verdicts that needed AFM or EDS** (the reference used a slow modality the model does not see):

| predictor | A (n = 228) | B (n = 59) |
|---|---|---|
| v1-tuned | 0.127 [0.087, 0.178] | 0.170 [0.084, 0.290] |
| v2-tuned | 0.136 [0.094, 0.187] | 0.186 [0.097, 0.309] |
| mix-tuned | 0.083 [0.051, 0.127] | 0.119 [0.049, 0.229] |
| fast-only rule | 0.000 | 0.000 |
| simple rule | 0.110 | 0.017 |
| majority | 0.013 | 0.068 |

The v1 and v2 models get about one in seven of these right and the mix about one in ten. The
fast-only rule gets none of them, and the simple rule gets 0.11 on A and 0.02 on B.

## 8. Did the "dark sum read as composition" errors fall?

Round one named this failure (section 8 there) but did not count it. The count here follows round
one's description and was fixed before any v2 prediction existed: the reference is topography or
undetermined, the model says composition or both, and one of its evidence lines reads "BSD sum:
darker" without "explained by relief/film". A second count uses the measured crop (sum_z < −3)
instead of the model's words.

| | A: eligible | A: model's words | A: measured | B: eligible | B: model's words | B: measured |
|---|---|---|---|---|---|---|
| v1-tuned | 121 | 85 | 83 | 66 | 30 | 31 |
| v2-tuned | 121 | 77 | 76 | 66 | 32 | 30 |
| mix-tuned | 121 | 82 | 80 | 66 | 32 | 32 |

"Eligible" counts reference topography or undetermined features whose measured sum is strongly
dark; it is context, not the denominator of the word-based count. Paired over the same features, v2 removed the error on 10 features where v1 made it and
added it on 2 (A, exact p = 0.039, not corrected for the several tests in this report). On B the
pairs are 2 and 4 (p = 0.69). B's BSD examples are the brass field only, which A also contains.

Of the 10 features fixed on A, 7 are now correct (4 undetermined, 3 topography) and 3 are
undetermined features now called topography. The v2 model writes "BSD sum: darker, explained by
relief (tilt/shadow)" on 17 real-A features (v1: 3). Twelve of them are topography references
that it calls topography. So the targeted mechanism does work on real images, but on few features,
and the net accuracy gain is canceled elsewhere: more composition references called topography
(10 against 4) and more undetermined ones called topography (20 against 12).

## 9. Confusion matrices

Rows are reference classes, columns predictions (topography, composition, both, undetermined).
No reply failed to parse in any tuned model.

| A | v1-tuned | v2-tuned | mix-tuned | fast-only rule |
|---|---|---|---|---|
| topography (121) | 19 / 11 / 38 / 53 | 23 / 13 / 34 / 51 | 8 / 10 / 42 / 61 | 46 / 0 / 0 / 75 |
| composition (56) | 4 / 1 / 0 / 51 | 10 / 1 / 0 / 45 | 2 / 1 / 0 / 53 | 0 / 0 / 0 / 56 |
| both (94) | 4 / 18 / 16 / 56 | 8 / 16 / 17 / 53 | 6 / 12 / 16 / 60 | 15 / 0 / 0 / 79 |
| undetermined (160) | 12 / 43 / 13 / 92 | 20 / 45 / 7 / 88 | 11 / 37 / 12 / 100 | 3 / 0 / 0 / 157 |

| B | v1-tuned | v2-tuned | mix-tuned | fast-only rule |
|---|---|---|---|---|
| topography (41) | 15 / 5 / 7 / 14 | 14 / 6 / 7 / 14 | 7 / 6 / 9 / 19 | 9 / 0 / 0 / 32 |
| composition (46) | 1 / 42 / 1 / 2 | 1 / 40 / 3 / 2 | 1 / 38 / 3 / 4 | 0 / 44 / 0 / 2 |
| both (22) | 1 / 20 / 1 / 0 | 1 / 18 / 3 / 0 | 1 / 17 / 4 / 0 | 0 / 21 / 1 / 0 |
| undetermined (80) | 6 / 46 / 7 / 21 | 10 / 51 / 3 / 16 | 5 / 36 / 10 / 29 | 1 / 3 / 0 / 76 |

The largest single error cell is unchanged: undetermined features called composition (A: 43 and
45; B: 46 and 51). On B, where EDS is shown, the v2 model makes this error more often. The mix
makes it less often (37 on A, 36 on B) because it calls more features undetermined, but it then
finds fewer topographic features (8 of 121 on A, against 19 and 23).

## 10. Does stated confidence track correctness?

No, on either real set. Accuracy by stated confidence:

| | A high | A medium | A low | B medium | B low |
|---|---|---|---|---|---|
| v1-tuned | 0.29 (n = 31) | 0.19 (140) | 0.35 (260) | 0.38 (149) | 0.55 (40) |
| v2-tuned | 0.27 (26) | 0.23 (146) | 0.34 (259) | 0.37 (147) | 0.45 (42) |
| mix-tuned | 0.23 (31) | 0.15 (117) | 0.35 (283) | 0.35 (127) | 0.54 (61) |

The v1 and v2 models never said "high" on B; the mix said it once, wrongly. Low-confidence answers are the most accurate on real data because
most of them are "undetermined", the commonest reference class. In simulation the ordering is
also not monotone (v2 on v2 val: high 0.84, medium 0.67, low 0.84), for the same reason.

## 11. Evidence faithfulness

- **No unshown channel cited.** No tuned model named a channel that was not in the prompt:
  0 of 862 evidence lines (v2, A) and 0 of 428 (v2, B); v1 and the mix likewise. The untuned
  base model did so in 100 of 1 206 lines on A.
- **Sum statements agree with the measured crop.** Of the v2 model's real-A statements, "BSD sum:
  darker" agrees with a measured sum_z ≤ −1 in 126 of 129, "brighter" in 23 of 24, and "no
  contrast" with |sum_z| < 3 in 96 of 100. On B, "darker" agrees in 42 of 46. The mix's
  "darker" agrees in 109 of 109 on A.
- **Slope statements are the weak point.** "BSD slope x/y: relief signal" matches a measured
  slope_z ≥ 1 in only 60 of 97 real-A statements (v1: 59 of 98). The same holds in simulation
  (v2 on v2 val: 164 of 282), where the label comes from the true relief rather than the measured
  crop. So the shortfall reflects a weak crop statistic, not invented relief.

The model reports the BSD sum faithfully. Its error is the cause it assigns to a dark sum.

## 12. The 50/50 v1 + v2 mix

The mix was the one permitted second run. Its design was fixed before any real result existed:
round one's recipe on 10 000 v1 and 10 000 v2 training examples (section 4). Training took
2 h 24 min on one A30. The final validation loss was 0.037 on the interleaved v1 + v2 val, and the
model reached 0.785 exact match on the first 200 of those examples.

**Simulated sets.** Exact McNemar tests on the same 1 000 examples (b: only the mix right; c: only
the other model right):

| set | mix-tuned | against v1-tuned: b / c, p | against v2-tuned: b / c, p |
|---|---|---|---|
| v1 val | 0.789 | 36 / 42, 0.57 | 44 / 27, 0.057 |
| v1 shifted | 0.823 | 29 / 34, 0.61 | 40 / 37, 0.82 |
| v2 val | 0.743 | 31 / 37, 0.54 | 35 / 52, 0.086 |
| v2 shifted | 0.783 | 30 / 43, 0.16 | 29 / 46, 0.064 |

On v1 data the mix matches the v1 model. On v2 data it does not keep the v2 model's small edge: it
is the lowest of the three on both v2 sets, though no difference reaches p < 0.05. Its topography
recall on v2 val is 0.64, against 0.67 for v1 and 0.73 for v2.

**Real sets.** The mix scores 0.290 [0.248, 0.335] on A and 0.413 [0.342, 0.486] on B. It does
not differ from the v1 model (A 14 / 17, p = 0.72; B 11 / 12, p = 1.0) or the v2 model (A 17 / 21,
p = 0.63; B 17 / 12, p = 0.46). It stays below the fast-only rule on both sets (A 19 / 97, B 7 / 59,
both p < 0.001) and below the majority class on A (25 / 60, p < 0.001). On B it ties the majority
class (49 / 51, p = 0.92).

The mix answers "undetermined" more often than either single-simulator model: 274 of 431 on A
(v1 252, v2 237) and 52 of 189 on B (v1 37, v2 32). It answers "topography" less often (27 on A,
against 39 and 61). It never wrote "BSD sum: darker, explained by relief" on A (v2: 17) and wrote
it twice on B. Its count of dark sums read as composition is 82 on A (v1 85; paired 9 against 6,
p = 0.61) and 32 on B. The mix therefore lost the one targeted gain the v2 model showed. On
verdicts that needed AFM or EDS it is the weakest tuned model (0.083 on A, 0.119 on B), because
few of those references are undetermined.

Per field on A, the mix scores 0.253 on brass, 0.342 on polymer broad, 0.216 on polymer fine and
0.353 on wire. On B it gains on wire (0.510, against 0.461 for v1) and loses on brass (0.299,
against 0.368).

## 13. Untuned base model on the real sets (round one's paused run, finished)

Round one paused this run at 133 of 431 examples on A. It was resumed with `--resume` in idle Mac
time and finished on A (431) and B (189), using round one's command (findings section 5 there).

| | accuracy [95 % CI] | pop | needing AFM/EDS | cites an unshown channel |
|---|---|---|---|---|
| A | 0.267 [0.226, 0.311] | 0.201 | 0.333 [0.272, 0.399] | 100 of 1 206 lines |
| B | 0.233 [0.175, 0.300] | 0.143 | 0.542 [0.408, 0.673] | 26 of 508 lines |

The untuned model calls almost everything topography (382 of 431 on A, 142 of 189 on B) and
never or almost never undetermined (3 on A, 0 on B). Its high score on the AFM/EDS subset comes
from that bias, since those references are mostly topography or both. Its overall accuracy is
below the majority class on both sets. It says "high" confidence on 398 of 431 A answers, which
are right 27 % of the time.

## 14. Conclusion

Training on simulator v2 left real-set accuracy where round one had it: 0.299 against 0.297 on A
and 0.386 against 0.418 on B, both below the fast-only rule and the majority class. v2 added dark
sums mostly together with visible slopes. The real failure is dark and flat, so it remains
under-represented in training (5 % of undetermined training features against 44 % in the real
set). The new term does what it was built for on the few real features where it applies: the v2
model attributes 17 dark sums to relief on A, 12 of them correctly. That is too few to move the
total. Since round two was designed with round one's real errors in view, even this narrow gain
is an upper bound on what the change would do on unseen data. The 50/50 mix of v1 and v2 data,
the one permitted second run, also left real accuracy unchanged (0.290 and 0.413) and lost the
narrow gain.

**One-sentence summary for the public write-up:** Retraining the VLM on a revised simulator that
adds relief darkening did not improve its accuracy on real SEM features (0.30 and 0.39 on the two
real sets, against 0.47 and 0.69 for a simple fast-channel rule), because the revised simulator
still rarely produces the dark, flat features that dominate the real errors.

## 15. Reproduction, files and storage

Commands (cluster paths relative to `$SCR = /scratch/YOUR_ACCOUNT/$USER/mic_hackathon`; the code copy
is `$SCR/vlm_v2`):

```bash
# data (synthetic only)
sbatch --export=ALL,CODE=$SCR/vlm_v2,DATA=$SCR/data/vlm_v2,GEN_ARGS="--config $SCR/vlm_v2/configs/sim_v2.json" \
    hpc/vlm_gen_data.sbatch
# training: round one's command with DATA_DIR and RUN_NAME changed
EXTRA_ARGS="--save-every 250 --eval-every 250 --max-val-loss-examples 200 --skip-zero-shot" \
  sbatch --partition=general-gpu --constraint="a100|a30" --time=04:00:00 \
    --export=ALL,CODE=$SCR/vlm_v2,RUN_NAME=sim2_r16,DATA_DIR=$SCR/data/vlm_v2,MAX_STEPS=2500,LORA_RANK=16,LR=2e-4,MAX_EVAL_GEN=200 \
    hpc/vlm_lora.sbatch
# mix: assemble the 50/50 set in a debug-partition job, then the same training command with
# RUN_NAME=mix_r16,DATA_DIR=$SCR/data/vlm_mix
python scripts/vlm/make_mix_vlm_data.py $SCR/data
# adapter to GGUF LoRA (llama.cpp b11669 convert_lora_to_gguf.py, debug partition)
sbatch --export=ALL,CODE=$SCR/vlm_v2,RUN_NAME=sim2_r16 hpc/vlm_lora2gguf.sbatch
# bf16 sim inference, one task per model and set (model|adapter|data)
sbatch --export=ALL,CODE=$SCR/vlm_v2,TASKS="v2|$SCR/runs/sim2_r16/adapter|$SCR/data/vlm_v2/val.jsonl" \
    hpc/vlm_siminfer.sbatch
# on the Mac, per model (v2: sim2_r16, mix: mix_r16) and variant (real_A, real_B):
.venv-vlm/bin/python scripts/vlm/infer_vlm_local.py --model outputs/vlm/qwen35-4b-base-Q4_K_M.gguf \
    --mmproj outputs/vlm/mmproj-Qwen3.5-4B-F16.unsloth.gguf --data-dir outputs/vlm/real_data \
    --split real_A --out outputs/vlm/real_pred_r2/v2_A.jsonl --resume \
    --extra-server-args="--lora outputs/vlm/lora_r2/sim2_r16-lora-f16.gguf"
# scoring
.venv/bin/python -I scripts/vlm/eval_vlm_r2.py
```

Code changed or added:

- `src/fimi/vlm_data.py`: `film_coefficient_v2`, the v2 branch in `simulate_for_vlm` (v2 meta
  extras under `extra`), docstring;
- `scripts/vlm/make_sim_vlm_data.py`: `--config`;
- `hpc/vlm_gen_data.sbatch`: `GEN_ARGS`;
- `tests/test_vlm_data.py`: four v2 tests;
- `scripts/vlm/eval_vlm_r2.py`: round-two scorer. It imports round one's scoring functions and
  adds the gap statistic, cross scores, the dark-sum error count with its paired test, and the
  evidence-against-crop check;
- `scripts/vlm/make_mix_vlm_data.py`: the 50/50 mix set;
- `hpc/vlm_lora2gguf.sbatch`, `hpc/vlm_siminfer.sbatch`: adapter conversion and bf16 sim inference.

The full test suite passes after all changes: `.venv/bin/python -m pytest tests -q` gives 180
passed, 1 skipped.

Outputs on the Mac (all under `outputs/vlm/`):

- `eval_r2/eval_r2_tables.md`, `eval_r2/eval_r2.json`: every number in this report;
- `sim2_meta/`, `sim2_data/`: v2 train, val and shifted meta and text, plus images of the first
  50 v2 val examples; `sim2_data/v1_train.jsonl`: round one's train text, for the gap table;
- `cluster_sim2/sim_pred/<model>_on_<sim>_<split>.jsonl`: cluster bf16 predictions;
- `cluster_sim2/<run>/`: training metrics and the verification reference;
- `lora_r2/*.gguf`: the f16 GGUF LoRAs (61 MB each);
- `sim_pred_mac_r2/`: Mac verification runs;
- `real_pred_r2/v2_{A,B}.jsonl`, `mix_{A,B}.jsonl`: real-set predictions;
  `real_pred/base_{A,B}.jsonl`: the finished base run;
- `rule_thresholds_v2fit.json`: the side-row rule refit on v2.

Sponsor data and everything derived from the real images stayed on the Mac. The cluster received
synthetic data, code and adapters only.

Storage at the end of the night: the cluster scratch directory holds 26 GB, under the 40 GB limit.
Of that, the round-one and v2 data take 2.2 GB each, the v2 and mix training runs 117 MB each, and
the three GGUF LoRAs (round one, v2, mix) 175 MB together; the rest is the environment, the model cache and other
projects' files. On the Mac,
`outputs/vlm` holds 9.1 GB and the data volume has 69 GiB free (93 % used).
