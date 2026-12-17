# Response to the independent verification

`docs/findings/verification.md` stays as the audit record. This file answers it: one row per
problem in its §3, then every NOT REPRODUCED / REFUTED row of §1, then the other rows whose
wording or numbers changed, then the canonical numbers, then the rerun. "Before" means the numbers
in the findings files when the audit was written (snapshots in `outputs/response_before/`);
"after" means the numbers printed by the single entry point, `scripts/run_all.py`.

## Verification status

- 14 of 14 problems acted on: 12 fixed in code and documents, 1 fixed in the documents only (11,
  literature), 1 partly (13: the two `sim_and_nn.md` items are not ours to edit, see §6).
- Of the 11 NOT REPRODUCED / REFUTED rows, 10 now pass (the documents state what the verifier
  measured, or the code was fixed and the verifier's script agrees). Row 58 is in `sim_and_nn.md`
  and is left for its owner.
- Headline results that did not survive are replaced, not deleted (§1 rows 1-4, §5).

## 1. Problems (verification.md §3), one row each

| # | problem | where fixed (file / function) | before | after | status |
|---|---|---|---|---|---|
| 1 | Brass fusion headline rests on the pit | `src/fimi/calibrate.py` `fusion_curve(exclude=)`, `dominant_feature_mask`, `fusion_benefit`, `FUSION_MIN_BENEFIT` = 1.15, `FUSION_INDEPENDENT_CHECKS`, `fusion_lookup(variant="without_dominant_feature")`; `scripts/run_task2.py` q6; `src/fimi/planner.py` `afm_fused` gate and plan text; task2_geometry.md §2.7; task3_planner.md §0, §4 | "6 fused lines match 24 AFM-only lines, 4× less AFM time" (brass) | Brass benefit (AFM-only / fused, median over N 3-16): 2.04× with the pit; without it 1.24× (ours) and 1.00× (verifier). The planner takes the smaller, so **brass fusion is not offered** (plain sparse lines instead; the plan says why). The saving is stated as a polymer result: fine 1.63× (1.59× without tall particles), broad 1.57× (1.27× without the raised region) | fixed; headline replaced |
| 2 | Brass agreement and gain are pit-dominated | `run_task2.py` q2/q3 `scores_without_dominant_feature`, `EXCL_METHODS`; task2_geometry.md §1, §2.3 | 2-8 µm r 0.91; gain 1.75 | Without the pit (+1 µm): 2-8 µm r 0.75 (verifier, own FC: 0.58-0.66); >8 µm r 0.10; gain 1.42 (verifier 1.18-1.25; our mask also removes the pit walls, theirs only valid pixels). Same treatment for polymer fine (tall particles: 2-8 µm r 0.87 → 0.87, gain 3.82 → 3.43) and broad (raised region: 0.79 → 0.71, gain 1.69 → 2.39) | fixed |
| 3 | "Nothing leaks" is false | `planner.py` `grid_sites` (`scan_footprint_frac` from registration geometry), `retro_eval_sites`, `hide_afm` / `afm_derived_columns` (drops `afm_frac` too), `retro_rank`, `retrospective` (unscorable tiles dropped after ranking); `calibrate.py` `LEAK_CORRECTION_RULE`, `default_leak_correction`; `tests/test_planner.py` `test_hidden_ranking_ignores_every_afm_derived_column`, `test_retrospective_selection_and_ranking_use_no_afm`; `tests/test_calibrate.py` `test_leak_rule_uses_no_afm` | tiles by AFM validity; `afm_frac` visible; leak setting by AFM RMSE | Tiles by scan geometry (≥ 90 % in the scan rectangle, ≥ 80 % valid BSD); every AFM-derived column hidden; leak correction off everywhere by a rule with no AFM: correct only if the sum contrast is compositional **and** the fit removes ≥ 50 % of the slope curl at the 8 px reconstruction scale (curl reduction 5 % brass, 36 % fine, 10 % broad: all fail). Retrospective rerun, §5 | fixed |
| 4 | α/β CI 3-4× too narrow | `scripts/run_features.py` `brass_bsd_vs_zn` with `src/fimi/spatial_stats.py` (Clifford n_eff, block bootstrap); task1_task4_contrast.md §2 | 0.051, 95 % CI 0.044-0.057, "about twice Reuter" | 0.051, 95 % CI **0.007-0.094** (n_eff 17; block bootstrap 3-9 µm: 0.040-0.059, the wider is quoted); r 0.51 (0.05-0.79); plane nuisance 0.038. Reuter 0.024 is inside: "about twice" withdrawn | fixed |
| 5 | EDS offset wrong by ~1 µm | eds.md (inclusion section, open question 2); registration.md status note | (+2.9, +3.1) µm, from the vendor landmark | registration.md transform: (+3.98, +2.23) µm at the inclusion, σ 0.56 / ~0.3 µm; verifier centroid-to-centroid (+3.67, +2.26), within σ | fixed |
| 6 | z-scale bracket inverted | `calibrate.py` `afm_z_scale_bracket` (k = 1/ratio over all four estimators); `scripts/run_afm.py` `z_scale_check` (transient rows excluded, gradient-domain estimates); afm.md §3.2; task2_geometry.md §2.3; `tests/test_calibrate.py` `test_z_scale_bracket_direction`, `..._fails_loudly` | k ∈ 0.81-1.00 / 1.00-1.12 / 0.79-1.00; afm.md "21 %" and "15-20 %" | k ∈ [1.00, 1.37] brass, [1.00, 1.08] FIRE fine, [1.00, 1.25] broad. Topography reads 20-27 % (brass), ~20 % (broad), 3-8 % (FIRE fine) below the z-sensor; one statement in afm.md §3.2. Brass gain σ 14 % → 21 % | fixed |
| 7 | Wrong denominator; ablation denominators | task1_task4_contrast.md §4; `run_features.py` ablations (`n_covered_resolvable`, `verdict_changed_resolvable`) | "29 of the 141"; covered-only denominators | "29 of 118 (25 %)" (verifier: 11 / 58 among BSD-resolvable); ablation table gives covered and resolvable, e.g. EDS on brass 6 / 136 covered, 5 / 11 resolvable (45 %) | fixed |
| 8 | `sidak_z` underflow | `src/fimi/features.py` `_z_from_log_sf`, `sidak_z` (log space, asymptotic inverse below log p −700), `lr_from_z`; `tests/test_features.py` `test_sidak_no_underflow_at_large_z` | z ≳ 37.5 → LR floored at 0.1 (132 wire rows) | finite, monotone z up to 1e3; LR at the max clip; 0 rows at the floor (verifier rerun, §4) | fixed; regression test |
| 9 | Polymer gauge band mislabeled | `run_features.py` `pixelwise_thickness_check` (σ = 0.1874 λ: 0.094 / 1.5 µm; n_eff CI); task1_task4_contrast.md §3 | fine −7.7, broad −5.5 nm per 1 % "0.5-8 µm" (really 1.3-21 µm) | true 0.5-8 µm: fine −8.2 (−8.8 to −7.6, r −0.90), broad −5.6 (−6.9 to −4.4, r −0.86); matches the verifier's −8.2 / −5.7 | fixed |
| 10 | Ta-only wire verdicts | `features.py` `OVERLAP_LINES`, `OVERLAP_LR_CAP` = 3, `NORMALIZED_EDS_SAMPLES`, `verdict_flag`; `tests/test_features.py` `test_overlapping_line_cannot_establish_composition_alone`, `test_single_minor_line_verdict_is_flagged` | 20-22 composition/both verdicts on one minor line (10 Ta, 10 Sn by our count) | Ta LR capped at 3 (Ta Lα is 98 eV from Cu Kα): 5 verdicts → undetermined (0290, 0302, 0303, 0308, 0310), 13 rows flagged `Ta_overlap`. The 18 verdicts that rest on one line (all Sn now; support = effective LR ≥ 1.5) are flagged `single_minor_line` (low confidence), covering all 17 the verifier's rerun counts; the verdict is kept because Sn is a real constituent | fixed (cap + flags) |
| 11 | Literature misuse | afm.md §6.2 and status; task1_task4_contrast.md §3; task2_geometry.md §2.3, §2.4; bsd.md citations; `src/fimi/query.py` descriptions (+ regenerated `schemas/query_spec.schema.json`) | adhesion read as LDPE support; "10-20 % literature"; LDPE as fact; Paluszynski & Slowko | Phase assignment **undetermined** everywhere (stiffness fits LDPE, adhesion contradicts [Zhang2021]); "10-20 %" labeled as the brief's inference from [Wang2026] 5-8 % and [Bayazid2020] 0-15 %; bsd.md cites [Slowko2013], [Chen2025], [ReimerBongelerDesai1987], [FrankotChellappa1988] / [Harker2014], [Lebiedzik1979] | fixed (documents) |
| 12 | Azimuth precision overstated | bsd.md (label-pair, external AFM azimuth check, confidence bullets) | ±0.07° | ±3°; brass offset sign unresolved (AFM gives 0 to +3.6°); polymer fine agrees | fixed (documents) |
| 13 | Smaller wording fixes | task2 ("half" → ≥ 2× lower / 18-33 nm), task1_task4 (pit "lower bound" dropped), afm.md ("305 → 97" named as box medians, canonical 260 ± 30 nm; vendor removes 70-75 %) | — | as recommended | fixed, except the two `sim_and_nn.md` items (§6) |
| 14 | Order dependence of the gain σ | `calibrate.py` `gain_record`, `CalibrationMissing`, `prior_gain_rel_sigma`, `calibrated_bsd_height` (no fallback); `features.py` adapter; `planner.py` `InstrumentModel` (reads task2 sigmas, not 0.30); `scripts/run_all.py`; `tests/test_calibrate.py` `test_gain_record_single_source_fails_loudly`, `test_prior_gain_sigma_uses_other_fields_only` | silent fallback to σ 0.06-0.11 when task2 had not run; planner σ 0.30 | Missing or incomplete task2 record raises; gain σ 21 / 21 / 39 % read from one place by features and planner; planner prior-gain σ 62 / 39 / 57 % from the other fields' records; planner AFM σ = z-bracket half-width (18 / 4 / 13 %) ⊕ noise (4.2 / 2.0 / 3.2 nm) | fixed |

## 2. NOT REPRODUCED and REFUTED rows (verification.md §1)

"Passes now" means the document states what the verifier measured, or the code was fixed and the
verifier's own script, rerun unedited by `run_all.py`, agrees.

| row | claim | verdict then | action | passes now? |
|---|---|---|---|---|
| 22 | Adhesion 0.6× "suggests LDPE-rich" | REFUTED | assignment undetermined in afm.md, task1_task4, task2, planner/query text | yes (documents) |
| 28 | Vendor Si correlation r −0.105 | NOT REPRODUCED | eds.md quotes r ≈ −0.02 (own estimator −0.105, raw −0.01; sign not robust) | yes |
| 29 | EDS offset (+2.9, +3.1) µm | REFUTED | registration.md transform (problem 5) | yes: `eds_offset.py` rerun gives centroid offsets (+3.61 to +3.70, +2.26 to +2.28) µm and NCC peaks (+3.7, +1.9) / (+4.2, +1.8); the quoted transform (+3.98, +2.23) is within σx 0.56 µm |
| 39 | Brass fusion "4× less AFM time" | NOT REPRODUCED | problem 1; planner gate uses the verifier's pit-free value | yes: `v_fusion.py` rerun unchanged (pit-free brass: no benefit); documents and planner now say the same, and the planner gate uses this value |
| 43 | z-scale bracket 0.81-1.00 / 1.00-1.12 / 0.79-1.00 | REFUTED | problem 6 | yes: `v_afm.py` z ratios give k = 1.29-1.32 (brass), 1.03-1.06 (FIRE fine), 1.24-1.26 (broad); our brackets [1.00, 1.37] / [1.00, 1.08] / [1.00, 1.25] point the same way and contain them (broad upper edge 1.255 vs 1.258) |
| 47 | "Nothing leaks" | REFUTED | problem 3 | yes (statement now true): selection and ranking use no AFM, enforced by tests; `v_planner.py` rerun (own FC, own tiles) gives ρ_Sq 0.63-0.75 / 0.80-0.87 / 0.60-0.64 and 2.7-7.4× fewer sites than random for roughest, consistent with the rerun planner (ρ 0.65 / 0.79 / 0.72; 1.9-7.1×) |
| 51 | "29 of 141" | NOT REPRODUCED | problem 7 | yes: `feat_audit.py` rerun: 29 BSD-yes among 118 AFM-yes on BSD fields (11 / 58 BSD-resolvable), as the document now says |
| 56 | `sidak_z` underflow | REFUTED | problem 8 | yes: `feat_audit.py` rerun finds 0 rows with an LR at the 0.1 floor despite a huge z (was 132); its `sidak_underflow_demo` still shows the naive scipy form overflowing, which is what `fimi.features.sidak_z` no longer uses |
| 58 | "noise tell is fixed" (sim_and_nn.md:108) | NOT REPRODUCED | not ours to edit (§6) | no: left for the owner |
| 62 | "10-20 % literature expectation" | NOT REPRODUCED | relabeled as our inference | yes (documents) |
| 63 | Paluszynski & Slowko citation | NOT REPRODUCED | bsd.md citations replaced | yes (documents) |

## 3. Other rows whose numbers or wording changed

| row | before | after | where |
|---|---|---|---|
| 18 / §2 | broad step 305 → 97 nm | canonical 260 ± 30 nm; 305 nm named as box medians; vendor removes 70-75 % | afm.md |
| 20 / §2 | z-scale "21 %" / "15-20 %" | 20-27 % brass, ~20 % broad, 3-8 % FIRE fine (verifier 22-24 / 20-21 %) | afm.md §3.2 |
| 31 | brass 2-8 µm r 0.91 as a field result | with and without the pit (0.91 / 0.75) | task2 §1 |
| 37 | gauge without a contrast definition | offset-corrected only; without offset −8.6 / −9.6; CI on n_eff (fine −6.1 to −5.5, n_eff 387; broad −6.6 to −5.6, n_eff 70); without the dominant feature −5.4 / −5.7 | task2 §2.6 |
| 42 | contact "half" of FIRE | ≥ 2× lower (p95 14.2 vs 28.5 nm); 18-33 nm lower by other definitions | task2 §2.2, §2.4 |
| 44 | ρ 0.57-0.93 | ρ 0.65-0.90 (block-bootstrap CIs from +0.27); 0.61-0.85 without the dominant feature | task3 §5 |
| 45 | SE better than BSD on brass (0.74 vs 0.57) | still at least as good (0.69 vs 0.65) | task3 §5 |
| 48 | "2.2-6.4× less AFM time" | 1.9-7.1× fewer sites than random (2.2-3.9× without the dominant feature); P@3 called unstable | task3 §0, §5 |
| 49 | Ta-only verdicts | problem 10 | task1_task4 §2 |
| 50 | 29 / 30 | "29-30 of 30" (brass_0008 groove off-mask) | task1_task4 §4 |
| 52 | covered denominators | covered + resolvable | task1_task4 §4 |
| 53 | α/β | problem 4 | task1_task4 §2 |
| 54 | gauge band | problem 9 | task1_task4 §3 |
| 55 | pit "lower bound" | −365 nm is a percentile; canonical 405 ± 10 nm | task1_task4 §2 |
| §2 gains | 1.75 / 3.87 / 2.01, σ 14 / 21 / 48 % | 1.75 / 3.82 / 1.69, σ 21 / 21 / 39 %; without the dominant feature 1.42 / 3.43 / 2.39 | task2 §2.3 |
| §2 AFM noise | planner broad 2.0 nm | 3.2 nm | `planner.py` `AFM_NOISE_NM_FIELD` |

## 4. Canonical numbers (each stated once, with its definition)

| quantity | canonical value | definition | home | other definitions (where) |
|---|---|---|---|---|
| Brass pit depth | **405 ± 10 nm** | raw AFM, deepest point below the surrounding surface, transient rows excluded and leveling varied | afm.md | 388 nm ring median − smoothed minimum on the BSD grid (task2 §2.4); −365 nm 2nd-percentile relief vs a ring plane (task1_task4 §2); vendor processing removes 45-50 nm |
| Polymer broad raised-region step | **260 ± 30 nm** | raw AFM, region median inside − outside, mask and leveling varied | afm.md | 283 nm on the BSD grid (task2 §2.4); 216 ± 4 nm edge band, 1 µm inside vs ring outside (task1_task4 §2); 305 nm box medians (afm.md §3.3); vendor export 68-77 nm (removes 70-75 %) |
| FIRE soft-domain height | **≈ 25 nm (17-33 nm by definition)** | core median above a 3 µm background | afm.md | 28.5 nm per-domain p95 (task2 §2.4); 20 nm median feature relief (task1_task4 §2); 17.4 nm (afm.md §7) |
| Contact vs FIRE domain height | **contact 18-33 nm lower; ≤ ~10 nm proud in contact** | same domains, two modes | afm.md §7 | p95 14.2 vs 28.5 nm, ≥ 2× lower (task2 §2.4) |
| AFM z-scale | **topography 20-24 % below the z-sensor on brass and broad** (our four estimators: 20-27 % brass); 3-8 % FIRE fine | slope of topography vs z-sensor, height and gradient domains, transient rows excluded | afm.md §3.2 | k brackets [1.00, 1.37] / [1.00, 1.25] / [1.00, 1.08] (task2 §2.3) |
| BSD gain (topography-channel units) | **brass 1.75, fine 3.82, broad 1.69** (σ 21 / 21 / 39 %) | slope-space 0.5-8 µm band, no leak correction | task2 §2.3 (`outputs/task2/summary.json` `calibration`) | without the dominant feature 1.42 / 3.43 / 2.39; reverse regression 1.97 / 5.17 / 2.61; prior 1/K 2.30 / 2.23 |
| Prior-gain σ (no AFM on the field) | **62 / 39 / 57 %** | scatter of the other fields' gain/prior | `calibrate.prior_gain_rel_sigma` | — |
| Fusion benefit (lines alone / fused, N 3-16) | **brass 2.04 all, 1.24 / 1.00 without the pit (not established); fine 1.63 / 1.59; broad 1.57 / 1.27** | uniform lines, Task 2 harness | task2 §2.7 | verifier v_fusion (brass no-pit 0.97-1.13) |
| Polymer thickness gauge | **fine −5.8 (−6.1 to −5.5), broad −6.1 (−6.6 to −5.6) nm per 1 %** | offset-corrected BSD-sum contrast, 0.5-8 µm, BSD grid, AFM-valid mask | task2 §2.6 | −8.2 / −5.6 on the SE raster with a 4 µm edge erosion (task1_task4 §3); without offset −8.6 / −9.6 |
| Brass α/β BSD-sum slope | **0.051 per unit Zn fraction (95 % CI 0.007-0.094)** | 2046 EDS pixels, n_eff 17 | task1_task4 §2 | 0.038 with a plane nuisance; Reuter 0.024 |
| EDS → SE offset (brass) | **(+3.98, +2.23) µm, σ 0.56 / ~0.3 µm** | registration.md transform at the inclusion | registration.md, eds.md | centroid-to-centroid (+3.67, +2.26) (verifier) |
| Planner retrospective | **1.9-7.1× fewer sites than random to find 3 (2.2-3.9× without the dominant feature); ρ +0.65 to +0.90** | 3 µm tiles, geometry-selected, AFM hidden | task3 §5 | 2 µm tiles in `retrospective_t2.md` |

## 5. What replaced the headline results that did not survive

- **Brass sparse-AFM fusion "4× less AFM time"** → the saving is a polymer result (fine 1.6×,
  broad 1.3-1.6× at equal line count, about 2-4× fewer lines for the same error); on brass
  the planner offers plain sparse lines.
- **Brass 2-8 µm agreement r 0.91** → r 0.75 without the pit; the brass gain without the pit
  is 1.42 (ours) / 1.2 (verifier).
- **"About twice Reuter"** → consistent with Reuter (0.3-4× allowed by the interval).
- **"2.2-6.4× less AFM time"** → 1.9-7.1× fewer sites, 2.2-3.9× without the dominant feature.
- **"Nothing leaks"** → a test that fails if any AFM column moves a hidden ranking.

## 6. Left open, and items in files this response may not edit

**Rerun.** `.venv/bin/python -I scripts/run_all.py` ran end to end once in **32.5 min** (registration 8.6,
bsd 1.0, eds 1.4, afm 1.6, task2 8.6, features 2.7, planner 1.6, verifier scripts 6.5, tests 0.4;
every step exit 0, all 20 verifier scripts exit 0). The `single_minor_line` threshold was then
tightened and the pipeline rerun with `--from features` (11.5 min, all exit 0); the steps before
features do not depend on that change. Tests: **160 passed, 1 skipped** (143 passed before this
response). `outputs/run_all_log.json` holds the last run's per-command times.

- **`docs/findings/sim_and_nn.md` (not ours to edit).** Line 108, "The noise level was the
  strongest single tell, and it is fixed": the noise-only CNN still reaches 0.55 in round 3 (one
  seed), so it should read "reduced from 0.80 to 0.55" (verification.md row 58). Line 307,
  "similar" for broad 29.3 vs 23.6 nm: a 24 % difference, give the numbers (row 60).
- **`schemas/query_spec.schema.json`** was regenerated with `fimi.query.write_schema()` after the
  query descriptions stopped calling the soft polymer phase "LDPE-like" (the schema is generated
  from `src/fimi/query.py`; `tests/test_query.py::test_schema_file_matches_code` requires it).
- **`outputs/registration/transforms.json`** still carries the EDS σ 0.58 µm; registration.md and
  eds.md note the per-axis σ (0.56 / ~0.3 µm). Not changed, because the planner and features read
  the single value and a tighter σ would need its own check.
- **Polymer-fine gauge, two implementations disagree (−5.8 vs −8.2 nm per 1 %)** with the same
  contrast definition and band; the cause (pixel set, raster, edge erosion) was not isolated.
- **Polymer-fine gain** depends on the pixel set (verifier 4.0-4.8 on all pixels vs our 3.82
  on the AFM-valid mask); not resolved.
- **P@3 in the retrospective is unstable** (polymer-fine "roughest" 0.25 here, 0.83 before; per-offset
  P(random ≥ planner) 0.03-1.00); the documents now quote ρ and time to find 3 instead.
- **`docs/dataset_notes.md`** is outside `docs/findings/`; it has no numbers that conflict with the
  canonical table.
