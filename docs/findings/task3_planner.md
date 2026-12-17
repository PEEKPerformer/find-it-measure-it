# Task 3: from a request in plain English to a measurement plan

**Problem 1.22, Task 3.** Given a request such as the sponsor's *"Find Cu-rich regions with notable surface
relief and recommend where to measure roughness"*, find the matching features, rank them, and say where to
put the AFM tip (or the EDS beam, or a higher-magnification SEM frame), how long it will take, and why.

Code: `src/fimi/query.py` (request -> structured spec), `src/fimi/planner.py` (spec -> ranked features ->
plan, retrospective test), `scripts/run_planner.py` (CLI), `scripts/make_query_benchmark.py` (parser
benchmark). Schema: `schemas/query_spec.schema.json`. Tests: `tests/test_query.py`, `tests/test_planner.py`
(synthetic data only, about 5 s). Every number below is printed by one of those scripts. The source file is
named next to each table.

## Verification status (docs/findings/verification.md rows 44-48, 39; response in verification_response.md)

- **Refuted, now fixed:** "nothing leaks". Tiles are chosen by scan geometry, every AFM-derived column (incl. `afm_frac`)
  is hidden, the leak setting follows an AFM-free rule, and a test fails if AFM moves a hidden ranking (§5, rerun).
- **Changed:** "2.2-6.4× less AFM time" → 1.9-7.1× fewer sites than random (2.2-3.9× without the dominant feature);
  brass fused lines withdrawn (no independent benefit without the pit); gain σ from Task 2 (21 / 21 / 39 %), not 0.30.
- **Confirmed:** ρ ≈ 0.6-0.9; on brass, SE texture ranks roughness at least as well as BSD.

## 0. Summary

* **Parsing.** A rule-based parser turns a request into a strict JSON `QuerySpec`. On 100 hand-written
  requests that were never used for tuning, it gets **64 %** of specs exactly right on the first run (95 % CI 54–73 %).
  Mean per-field accuracy is **0.958**, and the F1 on individual criteria is **0.913**. The parser was tuned on
  3800 template-generated paraphrases, where it reaches 99.8 % (train) and 97.9 % (validation): the
  templates are easier than real wording. Its weak spots are the requested measurement (89 % correct) and
  the criteria list (80 %). An LLM backend (prompt, schema, few-shot examples, and a validator that repairs
  or rejects output) is ready and makes no network call.
* **Retrospective test.** We hid the AFM, ranked sites using only SEM evidence (SE, BSD, EDS),
  then revealed the AFM. Tiles are chosen by geometry (inside the scan rectangle, valid BSD), not
  by AFM validity. **BSD-predicted relief and roughness rank sites above chance on all three fields
  with AFM.** Spearman ρ between BSD-predicted and AFM values is +0.65 to +0.90 (block-bootstrap
  95 % intervals from +0.27 to +0.96). To find 3 qualifying sites, the planner visited **1.9–7.1×
  fewer sites than random order** (3 µm tiles; minutes scale the same way at a fixed, assumed
  per-site time), and fewer than one AFM scan of the whole area would take in 10 of 10 cases.
  **Without each field's dominant feature** (brass pit, polymer-fine tall particles, polymer-broad
  raised region; tiles touching it dropped after ranking) the factor is **2.2–3.9×** and ρ +0.61 to
  +0.85.
* **Where it fails.**
  1. On brass, the plain SE image texture ranks roughness at least as well as BSD (ρ +0.69 vs
     +0.65; +0.65 vs +0.61 without the pit).
  2. P@3 is unstable. On polymer fine, "roughest" P@3 is 0.25 against 0.11 random (0.83 in the
     previous run, with AFM-selected tiles and leak correction on); without the tall particles it
     is 0.58. Rank correlation is the stable measure.
  3. The ±1σ bounds that BSD states at the vendor's prior gain are over-confident on the polymer
     even with the Task 2 prior-gain sigmas (fine 39 %, broad 57 %). BSD under-reads relief there
     (median BSD/AFM 0.49 on broad), so the stated bounds cover 26-27 % of broad and 32 % of fine
     AFM relief values, against 68 % nominal. Rankings are unaffected, but absolute thresholds
     ("more than 30 nm") are not trustworthy without an AFM calibration.
* **Band limits and sparse lines.** Following Task 2:
  * Every BSD-based number in a plan is labeled band-limited (0.5–8 µm).
  * "A few AFM lines across the target, fused with BSD" is offered **only where Task 2 measured a
    benefit of at least 1.15× without the field's dominant feature, and no independent check
    contradicts it** (`fimi.calibrate.fusion_lookup`, `FUSION_MIN_BENEFIT`,
    `FUSION_INDEPENDENT_CHECKS`). Polymer fine: 8 fused lines, 3.9 nm vs 5.8 nm BSD-only and 6.7 nm
    for the same lines alone. Polymer broad: 12 lines, 6.7 vs 18.5 and 8.7 nm. **Brass: not
    offered**; the plan offers 6 plain sparse lines (5.0 nm) and says why. The plan text states
    the measured benefit and the threshold in each case.
  * Against full-band AFM truth, BSD ranking weakens (ρ for Sq +0.49 to +0.59 instead of +0.65 to
    +0.79) but stays above chance.
* **Sponsor request, 20-minute budget, real brass feature table.** The planner returns **two AFM
  boxes taking 3.7 min**. Both are in the strip that the existing AFM scan does not cover.
  The other high-ranking Cu-rich features with high relief were already measured by AFM, so they are reported, not re-scanned.

## 1. The structured request (`QuerySpec`)

A request becomes a small JSON object. The published JSON Schema (draft 2020-12) holds the enumerations
and the conventions used to resolve vague words. Fields:

| field | meaning | values |
|---|---|---|
| `scope.sample`, `scope.field` | where to look | brass/polymer/wire/any; main/fine/broad/60um/any |
| `criteria[]` | what the features must satisfy (AND) | `quantity` ∈ material, kind, contrast_cause, relief, height, depth, roughness, slope, size, area, elongation, zn_fraction, stiffness_ratio, adhesion_ratio; `relation` ∈ gt, lt, between, is, is_not; numeric `value` in a canonical unit (nm for heights and roughness, um for sizes) or a field **quantile**; `strength` required/preferred |
| `goal.measurement`, `goal.scale_um` | what to measure | roughness, step_height, composition, stiffness, high_res_imaging, registration, locate_only; roughness window or scan size |
| `constraints` | budget and rules | time_budget_min, max_sites, min_confidence, coverage (within/outside existing AFM), exclude_instruments, avoid_remeasure |
| `ranking` | ordering | match_probability, property_value (+quantity), information_per_time, size |
| `clarification_needed`, `_reason`, `_question` | the parser declines | out_of_scope, unknown_sample, unsupported_measurement, property_not_available, contradictory, ambiguous |

Vague words get fixed, documented meanings, written into the schema descriptions. "Notable / high /
pronounced relief" means above the field's 75th percentile. "Highest / most" means above the 90th. "Low" and
"lowest" mean below the 25th and 10th. "Elongated" means aspect ratio above 2. "The 5 deepest pits" is a
ranking plus `max_sites = 5`, not a threshold. A request that names a sample property the data cannot
provide (e.g. "Ta-rich regions in brass") returns `clarification_needed`. So does a contradiction
("Cu-rich and Zn-rich"), an unknown sample ("steel"), or a request outside microscopy. Each comes with a
question for the user.

The sponsor example parses to: `material is cu_rich`; `relief > field 75th percentile`;
`goal = roughness`. Exact JSON: `FEW_SHOT[0]` in `query.py`.

## 2. Parser and benchmark

**Benchmark (`benchmarks/queries/`, format in its README.md).**
* `train.jsonl` holds 3000 requests and `val.jsonl` 800. Both are generated from templates with varied
  vocabulary, typos (15 %), nm/µm units, negations, multiple criteria, budgets, and requests that should be
  declined. The split is **by template family**, so validation wording was never seen in training.
* `heldout_test.jsonl` holds 100 requests that I wrote by hand, with gold specs, before tuning the parser.
  They include terse, chatty and typo-ridden requests, and hard cases (double negations, spatial
  relations, unit traps, unsupported elements).
* Each line has `{"id", "text", "spec", "family"|"tags"}`, which also makes it usable as training data
  for a fine-tuned model. Request texts contain only element names and sample types, no sponsor data
  values.

**Rule baseline** (`.venv/bin/python -I scripts/make_query_benchmark.py --eval` -> `baseline_rules.json/.md`):

| split | n | exact match | mean field accuracy | criteria F1 |
|---|---|---|---|---|
| train (tuned on) | 3000 | 0.998 | 1.000 | 1.000 |
| val (used during development) | 800 | 0.979 | 0.998 | 0.995 |
| **held-out, first run** (`baseline_rules_heldout_firstrun.json`) | 100 | **0.64** (95 % CI 0.54–0.73) | **0.958** | **0.913** |
| held-out after 4 later fixes | 100 | 0.67 (0.57–0.75) | 0.960 | 0.913 |

The later fixes are "broad polymer field" as a field name, "a 5 um reference roughness scan" as a scale,
"the 4 most certain ones" as max_sites, and "stick up" being mis-corrected to "sticky". They were
prompted by the planner's demonstration requests, but three of them also fix held-out items (h024, h029,
h045). The second row is therefore not a clean test score; quote the first.

Per-field accuracy on the held-out run (first run):
* sample 0.98, field 0.98, criteria 0.80, measurement goal 0.89, scale 0.98;
* budget 1.00, max_sites 0.96, coverage 0.99;
* clarification flag 0.98, clarification reason 0.97.

The typical failures are:
* a goal phrased elliptically ("roughness please", "-> where to put the AFM for roughness?");
* compositional phrasing the regexes miss ("regions rich in copper");
* negations of comparatives ("not deeper than 50 nm" read as "deeper than");
* "the alpha/beta boundary" read as a contradiction.

The LLM backend is designed for exactly these failures: `render_llm_messages` (system prompt, schema
and 8 few-shot examples) -> any chat model -> `validate_llm_output`. The validator strips code fences,
maps enum synonyms, converts units, drops unknown keys and rejects anything still invalid. No model was
called; no API key is configured.

## 3. Finding features (`fimi.planner.find`)

**Evidence.** The planner reads the cross-modal feature table (`fimi.features.load_features`, one row per
physical feature) when it exists. All four tables (brass main, polymer fine, polymer broad, wire 60 µm)
were integrated, and the planner uses them automatically. Their kind names are mapped to the QuerySpec
kinds, e.g. small_pit -> pit, soft_spot -> domain, raised_region -> step, tall_particle -> protrusion.
The retrospective test does not use them: feature detection, contrast inference and the per-feature BSD
values may have used the AFM, which would leak the answer. Otherwise it falls back to a **site grid**: the field cut into 3 µm tiles, each
measured directly from the maps. This is also what the retrospective test uses. A tile carries:
* BSD-derived height statistics. These use `fimi.calibrate.calibrated_bsd_height(gain="prior")`: the
  vendor's Lambertian detector gain, so **no AFM information**.
* Registered EDS class probabilities, blurred by the EDS registration error.
* SE texture.
* AFM values where the existing scan covers the tile.

**Score.** Each criterion gets a probability for each feature:
* **Numbers** (relief, roughness, size, …): P = Φ((x − t)/σ), where x is the best available value (AFM
  if measured, otherwise BSD) and σ its stated uncertainty. Φ is the standard normal cumulative
  distribution. Quantile thresholds t are taken over the field.
* **No measurement at all:** the probability is the prior (e.g. 0.25 for "above the 75th percentile") and
  the feature is flagged.
* **Material:** the EDS class probability. Features smaller than the EDS resolvable size (brass 0.9 µm,
  i.e. 2 × 2 EDS pixels for a 2σ phase call) have their material call shrunk halfway to the field base
  rate and are flagged. Tiles that straddle a phase boundary within the EDS registration error (0.58 µm)
  get intermediate probabilities and an "ambiguous" flag.

P(match) is the product over required criteria (independence is assumed). Every flag, threshold and
evidence source is printed in the report.

## 4. Planning measurements (`fimi.planner.recommend`)

**Actions.**
* AFM scan boxes, in topography mode for roughness and in FIRE (stiffness) mode for stiffness.
* **A few AFM lines across the target, fused with the BSD height** (`afm_fused`, on the three fields with
  BSD). This is the cheapest height measurement found in Task 2 (`docs/findings/task2_geometry.md`,
  `fimi.calibrate.fusion_curve`): sparse uniform AFM lines both calibrate the BSD gain and correct its
  long-wavelength error.
  * N is taken at the knee of the field's measured fusion curve (`fimi.calibrate.fusion_lookup`): the
    smallest N ≥ 3 within 15 % of the best error reached with ≤ 16 lines. Fewer than 3 lines can be worse
    than none.
  * The curve is the one measured **without the field's dominant feature** (Task 2 §2.7), because a
    plan is usually made away from the one pit or step that dominated the calibration.
  * **Benefit gate.** The action is offered as "fused with BSD" only if the same lines fused with BSD
    beat the lines alone by a median of at least 1.15× over 3-16 lines, using the smaller of the Task 2
    value and any independent check (`FUSION_INDEPENDENT_CHECKS`). Polymer fine passes (1.59×),
    polymer broad passes (1.27×), brass fails (Task 2 1.24×, independent implementation 1.00×,
    verification.md row 39). Where it fails, the plan offers plain sparse lines, interpolated, with
    the lines-alone error, and its "why" text and notes say "no measured benefit on this field".
  * The result is polymer fine 8 lines (expected 3.9 nm rms vs 5.8 nm BSD-only and 6.7 nm for the
    lines alone); polymer broad 12 lines (6.7 vs 18.5 and 8.7 nm); brass 6 plain lines (5.0 nm; BSD
    fusion not offered).
  * Time: N + 1 lines at the line rate for the frame width, plus the site overhead: about 1.1-1.6 min
    per frame.
  * The expected error applies to heights at wavelengths ≥ 0.5 µm. Fused lines therefore settle relief
    and step criteria but are worth little for 1 µm roughness: BSD has no skill below 0.5 µm. For Sq
    the planner keeps choosing full boxes.
* AFM line profiles (narrow strips) for step heights.
* EDS point spectra, or small EDS maps for features below the EDS resolvable size.
* SE frames for higher-magnification imaging.

**Band limits and calibration, stated in every plan.**
* Every "BSD predicts …" statement carries "[BSD band 0.5–8 µm only: no skill below 0.5 µm]".
* Each report notes the field-specific BSD gains fitted with AFM in Task 2: brass 1.75, polymer fine
  3.82, polymer broad 1.69, against vendor priors of 2.30 / 2.23 / 2.23, with 21 / 21 / 39 %
  uncertainty, and the gain without the dominant feature (1.42 / 3.43 / 2.39). These, and the
  prior-gain sigma used at the vendor gain (from the other fields' calibrations: brass 62 %, fine
  39 %, broad 57 %; `fimi.calibrate.prior_gain_rel_sigma`), are read from the Task 2 record
  through `fimi.calibrate.gain_record`; the planner raises `CalibrationMissing` if it is absent.
  The AFM's own value sigma is the half-width of its z-scale bracket (brass 18 %, fine 4 %, broad
  13 %) plus the single-pass noise (brass 4.2, polymer fine 2.0, broad 3.2 nm).
* When a request uses absolute thresholds (e.g. "relief > 30 nm") on a field or sample without AFM,
  the report recommends a short fused-lines calibration scan first.
* The per-pixel BSD error model of Task 2 ranks pixels only weakly (Spearman 0.1–0.2), so the planner
  does not use it to rank sites. Site sigmas are a relative gain term plus a field-level noise floor
  (section 3), and the retrospective test checks how well they are calibrated.

Candidates are single-feature boxes and boxes covering a feature plus its 1–4 nearest neighbors (up to
12 µm). Every box is padded by **2 registration σ** of the instrument that will execute it. Its center is
converted from the SEM reference frame to the instrument's own stage coordinates with the inverse of the
measured registration. On brass the AFM's nominal stage coordinates are offset by about 12 µm from the SEM
frame, so a box commanded at the SEM coordinates would miss its target.

**Time model** (`InstrumentModel`, read from the `.meta` files):
* **AFM.** Line rate and tip speed are the recorded `afm_lineFrequency` and `afm_surfaceSpeed`; pixel
  size is the recorded one.
  * brass contact 0.5 Hz, 24 µm/s;
  * polymer FIRE 0.25 Hz, 11 µm/s;
  * polymer contact 1 Hz, 44 µm/s;
  * wire tapping 0.5 Hz, 20 µm/s (from `outputs/afm/summary.json`; the wire `.meta` lacks it).

  A smaller scan runs at a higher line rate at the same tip speed, capped at 2 Hz. A 3 µm brass box thus
  takes 64 + 21 lines at 2 Hz plus overhead = 1.7 min, against 16.7 min for the recorded 24 µm frame.
* **EDS.** Point spectrum 25.0 s real time (recorded); map dwell 0.5 s per pixel (recorded `dwell_time`).
* **Assumptions not in the metadata.** These are printed at the end of every report: 60 s AFM approach and
  move per site; 1 µm extra lines at the start of each frame to discard the settling transient (the AFM
  analysis measured 0.3–1.8 µm); 10 s per EDS point; an SE dwell of 1 µs.

**Objective.** The plan maximizes the information it buys about the request, in bits, under the time
budget:

F(S) = Σ_features Σ_channels max_{a ∈ S} v(a, f, c)

There are two kinds of value.
* **The requested quantity.** For example, "BSD predicts Sq = 7.0 ± 3.9 nm here; a 4.9 µm AFM box
  measures it to ± 0.8 nm" is worth P(match) × ½ log2(σ_before² / σ_after²).
* **Each yes/no criterion the action settles.** This is worth r × H(P_c) × P(other criteria), where
  H(P) is the binary entropy and r is the fraction of the uncertainty the instrument removes.

A feature counts once per channel, so overlapping boxes are not double counted, and one box covering
several features collects all of them. **A value the existing AFM already measured is worth nothing to a
new AFM action** unless the request says to re-measure, because the same instrument cannot do better.
This is the "expected information gain per instrument minute" formulation recommended in
`docs/literature.md` §7.1. The closest published analog is deep-kernel active learning, which learns
which cheap channel predicts an expensive measurement [Ziatdinov2022]. Here the cheap predictor is fixed
and physical (BSD height, EDS class) rather than learned.
F is monotone submodular. Selection is the cost-benefit greedy method (best gain per second that fits the
remaining budget), compared with the best single action. This pair is guaranteed to reach at least
(1 − 1/e)/2 ≈ 32 % of the optimum. `max_sites` caps the number of actions.

**Example: the sponsor request** (`scripts/run_planner.py "<sponsor text>" --budget-min 20 --name
sponsor_20min`, real brass feature table, `outputs/planner/sponsor_20min/plan.md` and `plan.png`):

| # | action | center, SEM frame (µm) | AFM stage command (µm) | time | serves |
|---|---|---|---|---|---|
| 1 | AFM contact box 4.9 × 4.9 µm | 527.82, −264.01 | 517.17, −257.68 | 2.0 min | 3 Cu-rich features with high relief (e.g. brass_main_0135: BSD Sq 7.0 ± 3.9 nm -> ±0.8 nm) |
| 2 | AFM contact box 3.0 × 3.0 µm | 534.02, −263.98 | 523.27, −257.64 | 1.7 min | 2 features with uncertain relief (P = 0.36, 0.26) |

Total 3.7 of 20 min. The report explains the unused budget: the remaining matching features are inside
the existing AFM scan and are listed as "already measured by AFM (Sq 4.8 ± 2.8 nm …)". The same request on
the site grid without the feature table (`sponsor_20min_sitegrid`) plans 11 actions in 19.8 min:
* 7 AFM boxes (6 of 6.2 µm at 2.3 min, one of 3.2 µm at 1.7 min) for the Sq goal;
* 4 sparse-line frames (6 plain lines, 1.1 min each; no BSD fusion on brass) that settle the
  "notable relief" criterion on tiles where roughness value is low.

They sit mostly in the uncovered top strip, plus tiles where only 27–41 % of the existing AFM data are
valid (for example around the large pit).

**Fused lines vs boxes in practice** (batch below):
* For the step height of the raised region on polymer broad, the plan is empty: the parser maps "the
  raised region" to kind `step`, that region lies inside the existing AFM scan, and the report lists it
  as already measured (relief 216.4 ± 4.5 nm). With the AFM hidden the planner asks for one line
  profile across the edge (4.1 min).
* For the roughest areas outside the AFM on polymer fine, it uses nine 8-line fused frames plus one
  full FIRE box. Polymer Sq is tens of nm, so the 1.0 nm unseen sub-band matters little.
* On brass, where the sub-band roughness (2.3 nm) is as large as Sq, roughness goals get full boxes;
  the smoothest-beta request now gets six 10.2 µm boxes and no sparse-lines action.

**Demonstration requests** (`scripts/run_planner.py --batch` -> `outputs/planner/*/`, summary in
`batch_summary.json`). There are eight requests over all three samples, the sponsor's verbatim first:
* composition confirmation by EDS (brass);
* step-height line profiles across the raised region (polymer broad);
* roughness outside the AFM scan (polymer fine);
* FIRE stiffness of soft domains (polymer fine);
* Cu-rich areas with high relief (wire);
* SE images of the 4 most certain Nb-rich filaments (wire);
* the smoothest β regions for a 5 µm reference scan (brass).

| request | field | actions (fused-lines) | time / budget | bits |
|---|---|---|---|---|
| Find Cu-rich regions with notable surface relief and recommend wher... | brass main | 2 (0) | 3.7 / 30 min | 5.91 |
| Where are the Zn-rich (beta) areas in brass? Confirm their composit... | brass main | 7 (0) | 8.8 / 10 min | 7.83 |
| Plan AFM line profiles to measure the step height of the raised reg... | polymer broad | 0 (0) | 0.0 / 30 min | 0.00 |
| On the polymer fine field, find the roughest areas outside the exis... | polymer fine | 10 (9) | 14.7 / 15 min | 26.28 |
| Map the stiffness of soft domains on the polymer fine field with FI... | polymer fine | 10 (0) | 19.2 / 20 min | 1.24 |
| In the wire, find copper-rich areas with high relief and recommend ... | wire 60um | 21 (0) | 30.0 / 30 min | 12.32 |
| Nb-rich filaments in the superconducting wire: take high-magnificat... | wire 60um | 4 (0) | 0.8 / 30 min | 3.84 |
| Find the smoothest beta areas for a 5 um reference roughness scan | brass main | 6 (0) | 25.9 / 30 min | 17.54 |

The "fused-lines" count is BSD-fused frames. Bits
changed from the previous version because the BSD and AFM sigmas now come from Task 2 and the AFM
z-scale bracket, and the fused-lines gate changed which actions exist.

Each folder has a markdown plan with a table and a figure. The figure shows the SE image, the existing
AFM outline, ranked features colored by P(match), and the numbered boxes with their padding.

## 5. Retrospective test: does it actually find the right places?

The test runs on the three fields that have AFM: brass main, polymer fine and polymer broad.

**Set-up** (`scripts/run_planner.py --retrospective` -> `outputs/planner/retrospective.{md,json,png}` and
`retrospective_without_dominant_feature.json`).
* **Sites:** 3 µm tiles chosen by **geometry only**: ≥ 90 % inside the AFM scan rectangle (from the
  registration, `scan_footprint_frac`) and ≥ 80 % valid BSD. 39-49 tiles per field are ranked.
* **Hidden:** every AFM-derived column (`fimi.planner.afm_derived_columns`: heights, validity
  including `afm_frac`, FIRE mechanics and anything inferred from them). The BSD uses the vendor's
  prior gain with the prior-gain sigma from the *other* fields' calibrations, and the
  leak-correction setting comes from an AFM-free rule (off everywhere). `tests/test_planner.py`
  perturbs every AFM-derived column and fails if the hidden ranking or the evaluation-tile selection
  changes.
* **Scoring:** after ranking, the AFM is revealed. Ranked tiles without AFM truth (< 50 % valid AFM)
  are dropped and counted (brass: 4 of 49 on average, 1-2 of them in the planner's top 3, around the
  pit; polymer: 0-0.2). The previous version selected tiles by AFM validity before ranking
  (verification.md row 47).
* **Ranking:** the planner ranks sites from SE, BSD and EDS for each request.
* **Truth:** "qualifying" means the same request evaluated on the AFM values.
* **Baselines:** 2000 random visiting orders; a uniform grid order; one AFM scan of the whole evaluation
  area (whole field); and an oracle that knows the answer.
* **Repeats:** everything is repeated for 4 offsets of the tile grid. Tables show means; per-offset values
  and 95 % intervals are in `retrospective.md`. ρ intervals are a spatial block bootstrap (2 × 2-tile
  blocks); the range of the four offsets' 95 % intervals is shown.
* **Time to find 3** = AFM minutes (time model above, one padded box per site) until 3 qualifying sites
  have been measured. Because every site costs the same assumed time, the ratio to random is a ratio of
  site counts.
* **Without the dominant feature:** the same rankings, rescored after also dropping every tile that
  touches the field's dominant feature (`fimi.calibrate.dominant_feature_mask`). The mask is AFM-derived
  and is used only after ranking.

| field | request | qualifying | P@3 planner / random | ρ BSD vs AFM (95 % CI range) | ρ SE texture | min to find 3: planner / random / grid / whole field / oracle | σ coverage (68 %) |
|---|---|---|---|---|---|---|---|
| brass | roughest (Sq top 10 %) | 11 % | 0.92 / 0.11 | +0.65 (+0.27..+0.88) | **+0.69** | **5.6** / 39.9 / 39.8 / 14.4 / 5.2 | 0.91 |
| brass | highest relief (top 25 %) | 26 % | 1.00 / 0.26 | +0.73 (+0.36..+0.88) | +0.73 | **5.2** / 18.2 / 14.5 / 14.4 / 5.2 | 0.92 |
| brass | smoothest (Sq bottom 10 %) | 11 % | 0.75 / 0.11 | +0.65 (+0.27..+0.88) | +0.69 | **9.5** / 39.9 / 48.6 / 14.4 / 5.2 | 0.91 |
| brass | **sponsor** (Cu-rich and high relief) | 15 % | 0.75 / 0.15 | +0.73 (+0.35..+0.88) | +0.73 | **6.9** / 30.3 / 20.3 / 14.4 / 5.2 | 0.92 |
| polymer fine | roughest | 11 % | 0.25 / 0.11 | +0.79 (+0.60..+0.88) | +0.50 | **14.8** / 43.9 / 53.9 / 30.8 / 5.9 | 0.62 |
| polymer fine | highest relief | 26 % | 0.33 / 0.26 | +0.66 (+0.34..+0.89) | +0.37 | **10.9** / 20.2 / 23.1 / 30.8 / 5.9 | 0.32 |
| polymer fine | smoothest | 11 % | 0.42 / 0.11 | +0.79 (+0.59..+0.88) | +0.50 | **14.8** / 45.4 / 27.4 / 30.8 / 5.9 | 0.62 |
| polymer broad | roughest | 12 % | 0.67 / 0.11 | +0.72 (+0.39..+0.90) | +0.18 | **10.1** / 49.9 / 71.7 / 28.7 / 6.7 | 0.27 |
| polymer broad | highest relief | 26 % | **1.00** / 0.26 | **+0.90** (+0.74..+0.96) | +0.03 | **6.7** / 23.5 / 42.1 / 28.7 / 6.7 | 0.26 |
| polymer broad | smoothest | 12 % | 0.33 / 0.12 | +0.72 (+0.43..+0.89) | +0.18 | **17.4** / 49.3 / 55.1 / 28.7 / 6.7 | 0.27 |

P@3 is precision at 3: the fraction of the planner's first 3 scored sites that qualify.

**Without the dominant feature** (`retrospective.md`, last section):

| field (tiles scored, all → without) | request | P@3 planner / random | ρ BSD vs AFM (95 % CI range) | ρ SE texture | min to find 3: planner / random |
|---|---|---|---|---|---|
| brass, no pit (45 → 39) | roughest | 0.58 / 0.12 | +0.61 (+0.11..+0.86) | +0.65 | 11.7 / 38.1 |
| | highest relief | 0.75 / 0.26 | +0.67 (+0.22..+0.86) | +0.68 | 6.9 / 17.8 |
| | smoothest | 0.75 / 0.11 | +0.61 | +0.65 | 10.0 / 39.0 |
| | sponsor | 0.58 / 0.17 | +0.67 (+0.21..+0.86) | +0.68 | 9.5 / 27.3 |
| polymer fine, no tall particles (42 → 20) | roughest | 0.58 / 0.11 | +0.79 (+0.11..+0.97) | +0.40 | 11.8 / 39.5 |
| | highest relief | 0.67 / 0.27 | +0.73 (+0.10..+0.97) | +0.12 | 8.9 / 19.2 |
| | smoothest | 0.42 / 0.11 | +0.79 | +0.40 | 11.8 / 41.4 |
| polymer broad, no raised region (39 → 31) | roughest | 0.67 / 0.11 | +0.68 (+0.35..+0.91) | +0.51 | 13.5 / 49.9 |
| | highest relief | 1.00 / 0.26 | +0.85 (+0.62..+0.94) | +0.43 | 6.7 / 23.0 |
| | smoothest | 0.33 / 0.11 | +0.68 | +0.51 | 22.4 / 49.9 |

Without the pit, the brass ranking still beats random (2.6-3.9× fewer sites) but P@3 falls to
0.58-0.75 and the ρ intervals reach down to +0.11. Polymer fine keeps only 20 tiles, so its intervals
are wide. On polymer broad, SE texture gains (+0.43 to +0.51) once the raised region is gone, but BSD
stays ahead.

**Same band vs full band.** The tables above score against AFM smoothed like the BSD (0.1 µm Gaussian,
wavelengths ≳ 0.5 µm). That is the band where Task 2 found BSD height has skill: none below 0.5 µm, and
unreliable above 8 µm. Scored against the unsmoothed (full-band) AFM, the BSD ranking is weaker,
because sub-0.5 µm relief (brass polishing scratches, fine polymer texture) is invisible to BSD:

| field | ρ BSD Sq: same / full band | ρ BSD relief: same / full | ρ SE texture Sq: same / full | P@3 roughest: same / full (random 0.11) | median BSD/AFM Sq, full band |
|---|---|---|---|---|---|
| brass | +0.65 / +0.59 | +0.73 / +0.72 | +0.69 / **+0.70** | 0.92 / 0.75 | 0.42 |
| polymer fine | +0.79 / +0.49 | +0.66 / +0.59 | +0.50 / +0.16 | 0.25 / 0.33 | 0.60 |
| polymer broad | +0.72 / +0.55 | +0.90 / +0.84 | +0.18 / +0.32 | 0.67 / 0.42 | 0.31 |

With 2 µm tiles (`retrospective_t2.md`; 94-107 tiles per field ranked) the same-band ρ for Sq is
+0.66 / +0.77 / +0.74 and P@3 roughest 0.75 / 0.25 / 0.83 (brass / fine / broad); without the
dominant feature ρ is +0.64 / +0.86 / +0.73 and P@3 roughest 0.83 / 0.92 / 0.42.
* BSD-predicted roughness still ranks full-band roughness above chance, but every "BSD predicts Sq"
  in a plan is a band-limited number. It reads 0.3–0.6× the full-band AFM Sq at the prior gain.
* The AFM in these fields carries 2.3 nm (brass), 1.0 nm (polymer fine) and 2.4 nm (polymer broad) of
  1 µm Sq below 0.5 µm: the median over AFM tiles of √(Sq_full² − Sq_same²), from
  `planner.subband_sq_nm`. On brass that is as large as the typical Sq itself.
* The plan therefore adds this sub-band term to the expected error of a sparse-lines action used for
  roughness. A fused map cannot recover it; only an AFM box can.

**Regret** (mean AFM value of the planner's top 3 vs the 3 best sites, mean over offsets,
`retrospective.json`).
* Highest relief: oracle 49.6 / 78.8 / 100.0 nm (brass / polymer fine / polymer broad). The planner
  falls short by 3.7 / 27.1 / 6.4 nm; random by 34.1 / 47.2 / 62.8 nm.
* Roughest: the planner falls short by 0.18 / 1.77 / 0.60 nm Sq; random by 1.32 / 3.02 / 2.54 nm.

**What this says, plainly.**
* **The BSD signal ranks relief and roughness better than chance on every field**, with and without
  each field's dominant feature. To find 3 qualifying sites it needed 1.9–7.1× fewer sites than
  random order (2.2–3.9× without the dominant feature) and beat a single AFM scan of the whole area in
  all 10 cases. The earlier "2.2–6.4× less AFM time" came from the AFM-selected tile set and is
  replaced by these numbers; the verifier's own count was 3-7× in sites for roughness and 2.7-3.5×
  for relief (verification.md row 48).
* **On brass, plain SE texture predicts roughness as well as or better than BSD does** (ρ +0.69 vs
  +0.65; full band +0.70 vs +0.59). The brass roughness is dominated by polishing scratches, which SE
  edge contrast shows directly. The planner does not use SE texture as a height estimate; adding it
  would be the obvious next step for brass. On the polymer, SE texture is weaker than BSD on both
  fields (+0.03 to +0.50).
* **P@3 is the least stable number.** Polymer-fine "roughest" P@3 is 0.25 here (0.83 in the previous,
  AFM-selected run; 0.58 without the tall particles; 0.25 with 2 µm tiles), and the per-offset
  P(random ≥ planner) ranges from 0.03 to 1.00. Quote ρ and time to find 3, not P@3.
* **The stated uncertainties are not trustworthy on the polymer.** At the vendor prior gain, BSD
  under-reads relief on polymer broad (median BSD/AFM 0.49). The stated ±1σ (prior-gain sigma 57 %
  plus a noise floor) covers only 26-27 % of AFM values there, and 32 % for polymer fine relief,
  against 68 % nominal. On brass it now covers 91-92 % (over-wide, prior-gain sigma 62 %).

  Rankings and quantile criteria are unaffected, because a wrong gain scales every site equally.
  Absolute thresholds are affected: "relief > 30 nm" on the polymer would be under-called without one AFM
  calibration scan. The calibrated gain from `fimi.calibrate` (gain="afm", or "transfer" from another
  sample) would fix the scale. We did not use it here, because that would leak AFM into the test.
* **The "smoothest" queries are weak on the polymer** (P@3 0.33–0.42). The lowest-roughness sites are
  where BSD noise matters most.
* **Small samples.** There are 39–45 scored sites per field (20-39 without the dominant feature) and
  4–13 qualifying, so a single P@3 value moves in steps of 0.33.

## 6. Limitations

* **Site grid.** On the site grid (used when no feature table exists, and always in the retrospective),
  "kind" criteria (pit, particle, …) are unknown (P = 0.5, flagged).
* **Polymer materials.** Polymer EDS could not be registered, so material criteria there rely on FIRE
  stiffness, which exists only inside the existing AFM scan.
* **Fused lines** take their expected error from the field's measured fusion curve without its
  dominant feature (Task 2), assumed to hold for any sub-frame of that field. They are offered only
  where that curve shows a measured benefit (≥ 1.15×) not contradicted by an independent check; on
  brass they are not offered. For a new sample without AFM, the curve and gain are unknown, and the
  report recommends a calibration scan first rather than predicting an error.
* **Line profiles** are horizontal strips through the feature center, not perpendicular to the step edge.
* **Overlap.** Box candidates are built from nearest neighbors, so overlapping boxes can each be
  selected when they serve different features. Scan time spent on the overlap is not subtracted.
* **Independence.** P(match) treats criteria as independent; relief and roughness are correlated, so
  the product is conservative.
* **Unmeasured timings.** Overheads (AFM approach, stage moves, SE dwell) are assumptions, listed in
  every report and in `ASSUMPTIONS` in `planner.py`. Only line rates, tip speeds, pixel counts and EDS
  dwell and real times come from the metadata.

## 7. Reproduce

```
.venv/bin/python -I scripts/run_all.py --only planner          # batch, retrospective, sponsor examples, 2 um tiles
.venv/bin/python -I scripts/make_query_benchmark.py --eval     # benchmark + parser scores (~1 min)
.venv/bin/python -I scripts/run_planner.py --retrospective     # ~1-3 min (first run builds the site cache)
.venv/bin/python -I scripts/run_planner.py --batch             # 8 demonstration plans
.venv/bin/python -I scripts/run_planner.py "<request>" --sample brass --budget-min 20
.venv/bin/python -I -m pytest -q tests/test_query.py tests/test_planner.py
```
