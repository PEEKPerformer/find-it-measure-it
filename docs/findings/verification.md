# Independent verification of the findings

Scope: `docs/findings/{registration,bsd,eds,afm,task2_geometry,task1_task4_contrast,task3_planner,sim_and_nn}.md`,
`docs/literature.md`, `docs/dataset_notes.md`, and the code in `src/fimi/` and `scripts/`.

Rules followed:
- Every number of mine below was recomputed from `data/` by a script in `scripts/verify/`.
- Those scripts use only `fimi.io.load_sample`, numpy, scipy, skimage and cv2. They also use
  `fimi.registration.registered` where a registration was needed and was not the thing under test.
- No script calls the function that produced the number it checks.
- The exceptions are marked **probe**. A probe calls project code on purpose, to test its failure
  modes (leakage, sensitivity). A probe is not counted as an independent check.
- Outputs are in `outputs/verify/`.
- Run every script as `.venv/bin/python -I scripts/verify/<script>.py`.

Verdict counts over the 62 independently checked rows of section 1. Row 41 is a probe and is not
counted.

| verdict | rows |
|---|---|
| CONFIRMED | 22 |
| CONFIRMED WITH CAVEAT | 29 |
| NOT REPRODUCED | 6 |
| REFUTED | 5 |

---

## 1. Claims checked

Script key:

| key | script |
|---|---|
| BT | `v_bsd_task2.py` → `bsd_task2.json` and `bsd_task2_log.txt` |
| TM | `v_task2_masks.py` → `task2_masks.json` |
| BV | `v_bsd_vendor.py` |
| RG | `v_registration.py` |
| AF | `v_afm.py` |
| DM | `v_domains.py` |
| FU | `v_fusion.py` |
| FP | `v_fusion_probe.py` (probe) |
| PL | `v_planner.py` (the last block, which calls `fimi.calibrate`, is a probe) |
| RR | `rerun_chain.sh` and `v_diff_reruns.py` → `rerun_diff.json` |
| E* | `eds_*.py` → `outputs/verify/eds/` |
| F* | `feat_*.py` → `outputs/verify/features/` |
| S* | `simnn_*.py` → `outputs/verify/simnn/` |

### A1. BSD quadrant geometry (bsd.md)

| # | claim (where) | claimed | independent | verdict | safe wording |
|---|---|---|---|---|---|
| 1 | Opposite quadrant pairs are anti-correlated (bsd.md:28-31) | ≈ −0.95 to −1.0 | NW-NE / SW-SE: brass −0.990 / −0.996; fine −0.953 / −0.963; broad −0.982 / −0.991 [BT] | CONFIRMED | as stated |
| 2 | The pairs implied by the labels are near zero (bsd.md:31) | brass +0.17 / +0.17 | brass +0.08 / +0.08; broad +0.29 / +0.33 [BT] | CONFIRMED WITH CAVEAT | "near zero on brass and fine; +0.3 on broad" |
| 3 | Brass azimuths NW 42.5°, SW 132.3°; −2.6° from the vendor table; block std 0.07° (bsd.md:49, 55) | 42.5 / 132.3 | AFM-gradient regression in the 0.5-8 µm band: 45.0 / 138.6, i.e. 0 to +3.6° from the vendor table, axis 93.6° [BT] | CONFIRMED WITH CAVEAT | Pairing and quadrant order confirmed. The −2.6° offset is not supported by an AFM reference. The two methods disagree by 2.5-6°, so the stated 0.07° precision is internal only. |
| 4 | Polymer fine 59.7° / 150.4°, +15.0° from the vendor table (bsd.md:50) | 59.7 / 150.4 | 58.9 / 150.3 [BT] | CONFIRMED | as stated |
| 5 | Polymer broad 62.1° / 149.0°, +15.6° (bsd.md:51) | 62.1 / 149.0 | 60.4 / 155.0, axis 94.6° [BT] | CONFIRMED WITH CAVEAT | "≈ +15° from the vendor table". Relative to brass the polymer offset is 12-16° by AFM, against ~18° relative to the brass fit. |
| 6 | Vendor composition = mean of the 4 quadrants; vendor height = FC with the vendor azimuth table × prior 1/K, plus a quadratic (bsd.md §2, §4) | exact | max \|comp − mean4\| ≤ 7e-8. After quadratic removal, r = 0.99999 / 0.998 / 0.99997. Scale 2.293 / 2.204 / 2.228 against prior 2.296 / 2.231 / 2.231 [BV] | CONFIRMED | as stated |

### A2. Registration (registration.md)

| # | claim (where) | claimed | independent | verdict | safe wording |
|---|---|---|---|---|---|
| 7 | Brass AFM → SE affine center (registration.md:183) | (+10.291, −6.257) µm, σ 0.034 / 0.025 | Own tile `matchTemplate` with a robust affine fit: (+10.280, −6.276). Difference 0.022 µm; bootstrap σ 0.010 [RG] | CONFIRMED | as stated; σ is conservative |
| 8 | Vendor landmark overlay off by ~2.3 µm (registration.md:26, 252) | (−2.12, +0.83) | (−2.10, +0.88), \|2.28\| µm [RG] | CONFIRMED | as stated |
| 9 | Polymer SE 15 kV → 7.5 kV: offset 8.78 µm, rotation −0.81° (registration.md:188, 238, 319) | 8.78 µm, −0.81° | Shift 8.81 µm, affine center within 0.045 µm. Rotation −1.09° [RG] | CONFIRMED WITH CAVEAT | Offset as stated; rotation −0.8 to −1.1° |
| 10 | FIRE → SE through BSD composition | — | Own chain differs by (0.001, 0.011) µm [RG] | CONFIRMED | as stated |
| 11 | Wire "60um" file is the 20 µm scan at scale 0.333; "20um" offset 19.54 µm (registration.md:246, 374) | 0.333; 19.54 µm | NCC scale scan peaks at 0.333. Center (−5.57, −38.68) against (−5.63, −38.60); offset 19.6 µm [RG] | CONFIRMED | as stated. The NCC value depends on its definition: 0.345 here, 0.488 claimed. |
| 12 | EDS → SE registration σ | σx 0.56, σy 0.15 µm | σx credible; σy ≈ 0.3 µm from the threshold and NCC spread [E: `eds_offset.py`] | CONFIRMED WITH CAVEAT | quote σy ≈ 0.3 µm |

### A3. AFM (afm.md)

| # | claim (where) | claimed | independent | verdict | safe wording |
|---|---|---|---|---|---|
| 13 | Vendor "processed" export = per-line linear detrend | exact | Max difference 1.5e-5 nm on all six exports [AF] | CONFIRMED | as stated |
| 14 | Wire "60um" export = raw 20 µm retrace minus a plane | exact | r = 1.0 [AF] | CONFIRMED | as stated |
| 15 | Brass pit deepest point 415 nm; 404 nm outside the start transient (afm.md:41, 426-427) | 415 / 404 | Two-pass mean, lines-masked leveling: 406 / 399 nm [AF] | CONFIRMED | "≈ 405 ± 10 nm deep" |
| 16 | Pit depth under other levellings (afm.md:364) | plane −418, masked plane −460, vendor −362 | −412, −458, −362 [AF] | CONFIRMED | Leveling changes the depth by ~100 nm; always state the leveling. |
| 17 | Pit per pass | trace −452 / retrace −408 | −444 / −426 [AF] | CONFIRMED WITH CAVEAT | The passes differ by 20-45 nm at the floor (`tip_and_pit.png` shows the same). |
| 18 | Vendor processing removes ~⅔-¾ of the broad step, "≈305 → 97 nm" (afm.md:30, 371) | 305 → 97 | Raw region median in − out: 252-287 nm, depending on mask and leveling. Vendor export: 68-77 nm. Removal 70-75 % [AF] | CONFIRMED WITH CAVEAT | Fraction removed confirmed. 305 / 97 are box medians; quote 260 ± 30 nm raw. |
| 19 | Single-pass noise floor (afm.md:24) | FIRE 2.0, broad 3.2, brass 4.2, contact 5.4, wire 21 nm | 2.6 / 2.5 / 3.6 / 5.5 / 16.7 nm [AF] | CONFIRMED WITH CAVEAT | ±25 % depending on the definition |
| 20 | Topography vs z-sensor scale: "21 %" (afm.md:39) vs "15-20 %" (afm.md:325, 809, 827) | 15-21 % | Topography per z-sensor unit: brass 0.756-0.777; broad 0.79-0.80; FIRE 0.94-0.97; contact 1.03-1.18 [AF] | CONFIRMED WITH CAVEAT | "Topography reads 20-24 % low against the z-sensor on brass and broad; ≤ 6 % on FIRE fine". The same document gives two different values. |
| 21 | 40 domains protrude by a median 25 nm; contact mode shows them 18 nm lower (afm.md:46, 49, 594, 765-766) | 25; 18.3 | Own Otsu-stiffness domains (34 with p95 ≤ 60 nm): FIRE core median 27.5, p95 32.5 nm. Contact core −5, p95 7.8 nm. FIRE − contact 25-33 nm [DM] | CONFIRMED WITH CAVEAT | Direction confirmed; magnitudes depend on the definition (section 2) |
| 22 | Adhesion 0.6× "suggests LDPE-rich" (afm.md:47-50) | — | Zhang2021 (FULLTEXT, literature.md:341-342) reports LDPE *more* adhesive than PS | REFUTED (as support) | Drop adhesion as evidence for LDPE; keep stiffness only |

### A4. EDS (eds.md)

| # | claim (where) | claimed | independent | verdict | safe wording |
|---|---|---|---|---|---|
| 23 | Brass Zn K fraction is bimodal | ΔBIC(1−2) 1853; K = 3 worse by +24 | ΔBIC 1606. K = 3 worse by +11 to +52. Means 0.310 / 0.378, weights 0.63 / 0.37. Moran's I 0.78; no row drift [E: `eds_brass.py`] | CONFIRMED | as stated |
| 24 | Inclusion is a pit (yield drop, no new element) | — | Cu K 0.938, Zn K 0.982, Cu L 0.772, Zn L 0.843; continuum 0.82-0.95; no new element (O z +3.7) [E] | CONFIRMED | as stated |
| 25 | Vendor brass maps are L-line maps | — | Cu L r 0.989 vs Cu K 0.673; Zn L 0.982 vs Zn K 0.725 [E] | CONFIRMED | as stated |
| 26 | Polymer C and O are Poisson | — | Variance ratios: C 1.004, O 1.016. 16 C-hot pixels against ~3 expected [E: `eds_polymer.py`] | CONFIRMED WITH CAVEAT | Add "with ~16 C-hot pixels" |
| 27 | Vendor "Al" map is the Si peak | r 0.91 | r 0.98 [E] | CONFIRMED | as stated |
| 28 | Vendor Si map correlation | r −0.105 | r −0.02 [E] | NOT REPRODUCED | Minor; drop the number |
| 29 | **EDS frame offset (+2.9, +3.1) µm from SE** (eds.md:209-211, 531, 538) | (+2.9, +3.1) | Centroid to centroid (+3.67, +2.26), the same for 4 thresholds. NCC (3.7, 1.9) / (4.2, 1.8). eds.md measured from the vendor landmark, which is (−0.79, +0.91) µm off the SE inclusion centroid [E: `eds_offset.py`, `offset_overlay.png`] | **REFUTED** | Use the registration.md transform. No code uses the eds.md number. |

### A5. Task 2 (task2_geometry.md)

| # | claim (where) | claimed | independent | verdict | safe wording |
|---|---|---|---|---|---|
| 30 | BSD-height polarity is +1 against all four AFM references | +1 | +1 for brass, fine FIRE, fine contact, broad [BT] | CONFIRMED | as stated |
| 31 | Brass band skill, 0.5-2 / 2-8 µm (task2:35) | 0.69 / 0.91 | Own FC, own mask: 0.75 / 0.95. AFM-valid mask: 0.68 / 0.96. **Pit removed: 0.52-0.59 / 0.58-0.66; >8 µm 0.04-0.09** [BT, TM] | CONFIRMED WITH CAVEAT | "On brass the 2-8 µm agreement is dominated by the single 400 nm pit; elsewhere r ≈ 0.6" |
| 32 | No skill below 0.5 µm | r ≈ 0.07-0.32 | Fine: 0.35 over all pixels, 0.11 on AFM-valid pixels. Brass 0.29-0.30 [BT, TM] | CONFIRMED WITH CAVEAT | True on AFM-valid pixels. Tall (tip-limited) particles give r ≈ 0.35. |
| 33 | Brass gain 1.75 (task2:183) | 1.75 (reverse 1.97) | 1.746 (reverse 2.03; halves 1.35-1.81). **Pit removed: 1.18-1.25** [BT, TM] | CONFIRMED WITH CAVEAT | Gain is pit-dominated; quote 1.2-1.75 |
| 34 | Polymer fine gain 3.87 (task2:184) | 3.87 (5.20) | 4.04 on AFM-valid pixels; 4.5-4.8 over all pixels; reverse 5.9 [BT, TM] | CONFIRMED WITH CAVEAT | "3.9-4.8 depending on the pixel set" |
| 35 | Polymer broad gain 2.01 (task2:185) | 2.01 (2.75) | Without leak correction: 1.14-1.23 (reverse 2.44; halves 1.08-2.86) [BT, TM] | CONFIRMED WITH CAVEAT | 2.01 belongs to the leak-corrected reconstruction, not to the field |
| 36 | Vendor "µm" factor (task2:102, 210-212) | 0.78 / 1.78 / 0.50 | 0.77-0.79 / 1.85-2.22 / 0.52-0.56 [BT, TM] | CONFIRMED | Fine factor is mask-dependent |
| 37 | BSD-sum thickness gauge, polymer (task2:399-400) | fine −5.8 (rev −7.3, r −0.89); broad −6.1 (−6.8, −0.95) nm/% | With the 0.048 offset, AFM-valid mask: fine −6.0 (−9.0, −0.82); broad −6.2 (−6.9, −0.95). **Without the offset: −8.9 to −11.2** [TM] | CONFIRMED WITH CAVEAT | Define contrast as offset-corrected; the slope moves 50 % without it |
| 38 | AFM pit depth on the BSD grid 388 nm (task2:261) | 388 | Ring median − smoothed minimum: 385 nm [AF] | CONFIRMED | as stated |
| 39 | **Brass fusion: 6 fused lines (4.3 nm) match 24 AFM-only lines (4.5 nm), "4× less AFM time"** (task2:443; repeated in task3:39) | 6 fused ≈ 24 AFM-only | Own fusion (two-pass-mean truth on the AFM grid, per-column interpolation). **Pit excluded: N6 fused 7.3 vs N6 AFM-only 7.2, N24 AFM-only 5.6, so no advantage at any N.** With the pit: N6 fused 11.4 vs N16 / N24 AFM-only 13.5 / 8.6 [FU] | **NOT REPRODUCED** | "On brass the fusion gain comes from the one pit; on pit-free brass, sparse AFM lines alone do as well" |
| 40 | Polymer fusion: fine 8 fused (5.1) beat 32 AFM-only (6.2); broad 8 fused (9.0) ≈ 16 AFM-only (8.7) (task2:444-445) | 4× / 2× | Fine, AFM-valid: N8 fused 8.7 ≈ N32 AFM-only 8.8. Broad: N8 fused 14.7 ≈ N12-16 AFM-only 15.5-13.4. Absolute errors 1.4-1.7× higher than claimed [FU] | CONFIRMED WITH CAVEAT | Line-count savings confirmed; absolute nm depend on how truth is defined |
| 41 | Fusion scorer has no line leakage (probe) | — | Project scorer, scored pixels > ±4 lines from kept lines instead of ±1.5: brass N6 4.29 → 4.33 nm. Membrane grid 260 → 1000 px: 4.29 → 4.30. Fine: 5.39 → 5.50 [FP] | CONFIRMED (probe) | The gap in rows 39-40 is from the truth definition and reconstruction, not from leakage |
| 42 | Contact mode gives "half" the FIRE domain height, 14.2 vs 28.5 nm (task2:172, 294) | 14.2 / 28.5 | p95 per domain: contact 7.8, FIRE 32.5 nm (n = 34) [DM] | CONFIRMED WITH CAVEAT | "Contact mode shows domains ≥ 2× lower" (afm.md reports 2.0 vs 17.4) |
| 43 | Gain-uncertainty column "AFM z-scale bracket 0.81-1.00 / 1.00-1.12 / 0.79-1.00" (task2:183-185; `calibrate.py:222-232`) | k ∈ [0.81, 1.00] for brass | If the z-sensor is right, true = topography / 0.77-0.81, so k ∈ [1.00, 1.23-1.30]. The bracket is inverted [AF] | REFUTED (direction) | Only the symmetric half-width is used downstream, so gains barely change. Fix the text and the code. |

### A6. Task 3 planner (task3_planner.md)

| # | claim (where) | claimed | independent | verdict | safe wording |
|---|---|---|---|---|---|
| 44 | Spearman ρ, BSD-predicted vs AFM tile Sq / relief, 3 µm tiles, 4 offsets (task3:24, 286-297) | Sq: brass 0.57, fine 0.77, broad 0.71. Relief: 0.67 / 0.64 / 0.93 | Own FC and own tiles, planner-style selection (≥ 90 % AFM-valid): Sq 0.63 / 0.80 / 0.60; relief 0.65 / 0.80 / 0.78. All in-footprint tiles: Sq 0.71 / 0.87 / 0.64; relief 0.72 / 0.88 / 0.82 [PL] | CONFIRMED | "ρ ≈ 0.6-0.9". Individual values move by ±0.15 with the implementation and by ±0.1 with the grid offset (the figure's brass offset-0 ρ is 0.49). |
| 45 | On brass, SE texture ranks roughness better than BSD (task3:30, 335) | 0.74 vs 0.57 | 0.75 vs 0.63 (planner selection); 0.81 vs 0.71 (all tiles); full band 0.79 vs 0.59 [PL] | CONFIRMED | as stated |
| 46 | On the polymer, SE texture is "nearly useless" (task3:338) | −0.01 to +0.35 | Broad 0.18-0.27; fine 0.49-0.67 [PL] | CONFIRMED WITH CAVEAT | "weaker than BSD on both polymer fields" |
| 47 | **"Hidden: every AFM-derived value … nothing leaks"** (task3:275-276) | no leak | Three AFM-derived inputs reach the test: (a) evaluation sites are chosen by `afm_frac ≥ 0.9`, i.e. AFM validity (`planner.py:1828`); (b) `hide_afm` keeps `afm_frac` (`planner.py:807`); (c) the leak-correction setting is chosen by AFM held-out RMSE (`calibrate.py:852` via `default_leak_correction`). Measured effects: (a) lowers ρ by 0.07-0.08 on brass and fine, so it is conservative; (c) moves ρ by ≤ 0.04 (broad relief 0.83 → 0.87) [PL, probe] | **REFUTED (statement); results stand** | "AFM validity chose the evaluation tiles and the leak-correction setting. Both effects are ≤ 0.08 in ρ, and the first makes the test harder." |
| 48 | Planner needs 2.2-6.4× less AFM time than random to find 3 sites (task3:25, 331) | 2.2-6.4× | In sites, not minutes: roughest 3.0-7.25 sites vs 20-22 for random order (3-7×); relief 3.0-4.0 vs 10.6-10.8 (2.7-3.5×) [PL] | CONFIRMED WITH CAVEAT | Time model not checked. P@3 is noisy: brass roughest 0.50-0.83 here vs 0.33 claimed. |

### A7. Tasks 1/4 features (task1_task4_contrast.md, `src/fimi/features.py`)

| # | claim (where) | claimed | independent | verdict | safe wording |
|---|---|---|---|---|---|
| 49 | Feature verdicts (spot check, 19 features in 4 fields) | — | 15 defensible. wire_0290 (gap → composition 0.91) and wire_0308 (void → both) rest only on vendor-normalized Ta speckle; 22 wire composition/both verdicts rest on Ta alone. fine_0017 is a false negative. [F: `feat_spotcheck.py`, `spot_*.png`] | CONFIRMED WITH CAVEAT | Flag the Ta-only wire verdicts as low-confidence |
| 50 | BSD-slope relief calls agree with AFM in 29 of 30 decided cases; the miss is brass_main_0008 (task1_task4:301-302) | 29/30 | Counts confirmed. brass_0008 has a ~20-25 nm groove ~0.1 µm off its mask, so the BSD call was probably right [F: `feat_scratch0008.py`] | CONFIRMED WITH CAVEAT | "29-30 of 30" |
| 51 | "BSD slopes call relief for only 29 of the 141 features AFM shows relieved" (task1_task4:303) | 29/141 | The 141 includes 23 wire features with no BSD quadrants. Correct: **29/118 (25 %)**, or 11/58 (19 %) among BSD-resolvable features [F: `feat_audit.py`] | NOT REPRODUCED (denominator) | "29 of 118 (25 %)" |
| 52 | Ablation counts (task1_task4:268-276) | e.g. EDS brass 6/136 | Counts confirmed. Denominators are covered features, not resolvable ones: EDS brass 5-6/11 resolvable (≈ 50 %) [F] | CONFIRMED WITH CAVEAT | Add the resolvable denominators |
| 53 | **α/β BSD-sum slope 0.051 per unit Zn fraction, 95 % CI 0.044-0.057, r 0.51, ≈ 2× Reuter** (task1_task4:132-134) | 0.051 [0.044, 0.057] | 0.047 (0.044 without the offset), r 0.50, n 3097. Peaks at the registered position, so it is real. n_eff ≈ 26 → CI ≈ 0.015-0.08. Within-phase r 0.13 / 0.06, so it is a two-level step. With a plane nuisance term: 0.035 [F: `feat_alphabeta.py`] | CONFIRMED WITH CAVEAT | "≈ 0.04-0.05 (95 % CI ~0.015-0.08), consistent with Reuter within 2×" |
| 54 | Polymer BSD-sum gauge, fine −7.7, broad −5.5 nm/% labeled 0.5-8 µm | −7.7 / −5.5 | Values reproduce with the code's σ = 0.25 / 4 µm, but those σ put half power at ≈ 1.3-21 µm (`run_features.py:239`). True 0.5-8 µm: fine −8.2 (r −0.90), broad −5.5 / −5.7 (r −0.80 / −0.86) [F: `feat_polymer_gauge.py`] | CONFIRMED WITH CAVEAT | Relabel the band |
| 55 | Pit "extreme −365 nm, tip-limited, so a lower bound" (task1_task4:117-118) | lower bound | −365 is a 2nd-percentile relief against a ring plane. afm.md and `tip_and_pit.png` show the tip reaches the floor; deepest point 406 nm [AF] | CONFIRMED WITH CAVEAT | Drop "lower bound"; cite 405 ± 10 nm |
| 56 | Look-elsewhere z → LR (`features.py:1543-1551`) | — | `sidak_z` underflows for z ≳ 37.5. The LR then floors at 0.1 (e.g. Ta z +159.9 → LR 0.1). This affects 132 wire rows; no verdict flips [F: `feat_audit.py`] | REFUTED (code bug) | Fix with `norm.logsf` |

### A8. Simulator and network (sim_and_nn.md)

| # | claim (where) | claimed | independent | verdict | safe wording |
|---|---|---|---|---|---|
| 57 | The discriminator test uses held-out real data (`make_synth.py:231`) | spatial split | Train columns < 0.56 W, test > 0.62 W, ~60 px gap. All three fields are in both sets. 870 overlapping test patches → n_eff ≈ 200. One seed [S] | CONFIRMED WITH CAVEAT | "spatially held-out columns of the same fields" |
| 58 | **"The noise level was the strongest single tell, and it is fixed"** (sim_and_nn.md:108) | fixed | The noise-only CNN still reaches 0.55 in r3, and only one seed was run [S] | NOT REPRODUCED (unsupported) | "reduced from 0.80 to 0.55" |
| 59 | Neural and classical are scored by the same harness | same | One `score_heights` call (`eval_recon_real.py:37-40, 125`). Rerun reproduces every value exactly [S: `eval_real_diff.txt`] | CONFIRMED | as stated |
| 60 | Wording "similar" for broad 29.3 vs 23.6 nm (sim_and_nn.md:307) and a 0.018 difference (:299) | similar | 24 % difference; 0.018 is within fold spread [S] | CONFIRMED WITH CAVEAT | Give the numbers, not "similar" |

### E. Literature (literature.md as cited by the findings)

| # | claim (where) | verdict | note |
|---|---|---|---|
| 61 | Kanaya-Okayama ranges: brass 0.95 µm at 15 kV; PS / LDPE 1.83 / 2.06 µm at 7.5 kV (task2:147, 407) | CONFIRMED | Recomputed: 0.954; 1.83 / 2.06; 5.82 / 6.55 at 15 kV; Si 2.92 [S: `simnn_ko_reuter.py`]. These are our calculations; only the formula is FULLTEXT. |
| 62 | "10-20 % literature expectation" for the gain deficit (task2:191-192) | NOT REPRODUCED | literature.md:487 marks this as the brief's own inference, not a literature value |
| 63 | Paluszynski & Slowko for quadrant BSD topography (bsd.md:298-300) | NOT REPRODUCED | That paper uses an SE detector; cite Slowko2013 or Chen2025 |

Also noted, not counted as rows:
- task2:295 asserts the domains are LDPE as a fact; the literature supports only a hypothesis.
- task1_task4:131, 213, 225 rely on Reuter η(Z) values that are flagged unverified.
- task3_planner:212-214 is CONFIRMED.

---

## 2. Cross-document reconciliation

| quantity | values in the docs (where → definition) | my value | recommended canonical |
|---|---|---|---|
| **Brass pit depth** | **415** (afm.md:41, 426 → deepest pixel, two-pass mean, lines-masked leveling)<br>**404** (afm.md:41, 427 → same, start-transient rows excluded)<br>**388** (task2:261 → ring median − smoothed minimum on the BSD grid)<br>**365** (task1_task4:117 → p2 relief against a ring plane)<br>**362** (afm.md:364 → vendor per-line processing)<br>343 / 428 (task2:266-267 → BSD estimates) | 406 / 399 / 385 / – / 362 | **405 ± 10 nm** (raw AFM, deepest point). "≈ 390 nm rim to floor" if a robust measure is wanted. Vendor processing takes 45-50 nm off. Drop "lower bound". |
| **Polymer broad step** | **305** (afm.md:30 → box medians)<br>**283** (task2:155 → BSD grid)<br>**255** (afm.md → region median in − out, their mask)<br>**216** (task1_task4:168, 207 → 1 µm band inside vs ring outside); vendor 97 (afm.md:30) | 252-287 raw; 68-77 vendor | **260 ± 30 nm** (raw AFM, region median in − out). Name 216 nm as the edge-band step. Vendor processing removes 70-75 %. |
| **Soft-domain height, FIRE** | **25** (afm.md:46, 594 → core median above a 3 µm background, n = 40)<br>**17.4** (afm.md:765 → §7 definition)<br>**28.5** (task2:172, 289 → per-domain p95, n = 43)<br>**20** (task1_task4:152 → median feature relief)<br>**24.7 / 25.3** (task2:289 → BSD estimates) | core median 27.5, p95 32.5 (n = 34) | **≈ 25 nm (17-33 nm by definition)**. Always name the definition. |
| **Soft-domain height, contact** | **14.2** (task2:172, 294 → p95)<br>**2.0** (afm.md:765 → median) | p95 7.8; core −5 | "Contact mode shows the domains 18-33 nm lower than FIRE; ≤ 10 nm proud". Replace "half". |
| **Gain, brass** | 1.75 (task2:183) | 1.746; pit removed 1.18-1.25 | 1.75, with "pit-dominated; 1.2 without the pit" |
| **Gain, polymer fine** | 3.87 (task2:184) | 4.04 (AFM-valid); 4.5-4.8 (all pixels) | 3.9 (3.9-4.8) |
| **Gain, polymer broad** | 2.01 (task2:185, leak-corrected) | 1.14-1.23 uncorrected | "2.0 leak-corrected / 1.2 uncorrected" |
| **Vendor-µm factor** | 0.78 / 1.78 / 0.50 (task2:102, 210-212) | 0.77-0.79 / 1.85-2.22 / 0.52-0.56 | as claimed; fine "1.8-2.2" |
| **BSD gain σ** | task2:183-185 total 14 / 21 / 48 %. `features/summary.json` `gain_rel_sigma` 0.143 / 0.210 / 0.485, which is consistent with task2 and reproduced. Planner `bsd_rel_gain_sigma` 0.30 (`planner.py:88-137`) | — | Use task2's totals everywhere. The planner's 0.30 is too tight for broad (48 %), which task3:339-342 itself reports as under-coverage. |
| **Single-pass AFM noise** | afm.md:24 → FIRE 2.0, broad 3.2, brass 4.2, wire 21. Planner `AFM_NOISE_NM` → polymer 2.0 (also used for broad) | 2.6 / 2.5 / 3.6 / 16.7 | Keep the afm.md values; give the planner broad 3.2 |
| **z-scale disagreement** | afm.md:39 "21 %"; afm.md:325, 809, 827 "15-20 %"; task2:532 "10-20 %"; task2:183-185 bracket "0.81-1.00"; planner `afm_rel_sigma` 0.10 (`planner.py:126`) | 20-24 % (brass, broad); ≤ 6 % FIRE fine | "Topography reads 20-24 % below the z-sensor on brass and broad". Bracket k ∈ [1.00, 1.25]. The planner's 10 % AFM σ is half the measured disagreement. |
| **EDS ↔ SE offset, brass** | eds.md:209-211, 531, 538 → (+2.9, +3.1) | (+3.67, +2.26) | Use the registration.md transform |

---

## 3. Problems, most damaging first

1. **The brass fusion headline does not survive an independent implementation.**
   - Where: task2_geometry.md:443, repeated in task3_planner.md:36-39.
   - The claim is "6 fused lines match 24 AFM-only lines, 4× less AFM time".
   - With the pit excluded, 6 fused lines are no better than 6 AFM-only lines (7.3 vs 7.2 nm).
   - With the pit included, 6 fused lines ≈ 16-24 AFM-only lines, so the whole gain comes from the
     one 400 nm pit.
   - The project's own scorer is not leaking (row 41); the difference is how truth is defined.
     Truth here is the native-grid two-pass mean; theirs is AFM bilinear on the BSD grid.
   - Fix: report the brass curve with and without the pit. State the saving as a polymer result
     (≈ 2-4×). Make `fusion_lookup` return the pit-free brass curve for planning on pit-free ground.
2. **Brass BSD-height agreement and gain are pit-dominated.**
   - Where: task2_geometry.md:35 (band table), 183, 353.
   - Without the pit, the 2-8 µm r drops from 0.91-0.95 to 0.58-0.66, the >8 µm r falls to
     0.04-0.09, and the gain drops from 1.75 to 1.18-1.25 (`task2_masks.json`).
   - Fix: add a "pit excluded" row and a sentence in the summary.
   - The pit lies 12 % inside the AFM-valid mask; its walls are excluded.
3. **"Nothing leaks" is false as written** (task3_planner.md:275-276).
   - Evaluation tiles are chosen by AFM validity (`planner.py:1828`).
   - `afm_frac` survives `hide_afm` (`planner.py:807`).
   - The leak-correction setting was chosen on AFM (`calibrate.py:852`).
   - The measured effects are small: ≤ 0.08 in ρ, and the tile selection makes the test harder.
   - Fix (choose one):
     - select tiles by AFM *footprint* only (`afm_frac` computed from the scan rectangle, not
       validity);
     - fix `leak_correction=False` in the retrospective;
     - reword the text as in row 47.
4. **The α/β BSD-sum confidence interval is 3-4× too narrow.**
   - Where: task1_task4_contrast.md:132-134.
   - The CI treats ~2000-3000 smooth, correlated pixels as independent; n_eff ≈ 26.
   - The relation is a two-level step (within-phase r ≈ 0.1), so "about twice Reuter" is not
     significant.
   - Fix: CI ≈ 0.015-0.08, computed from n_eff or a block bootstrap. Say "consistent with Reuter
     within ~2×".
5. **The EDS offset in eds.md is wrong by ~1 µm** (eds.md:209-211, 531, 538).
   - It is (+3.67, +2.26), not (+2.9, +3.1).
   - Cause: eds.md measured from the vendor landmark, which is itself 1.2 µm off the SE inclusion.
   - Fix: replace the number with the registration.md transform and delete "Add (+2.9, +3.1) µm".
6. **The z-scale bracket is inverted** (`calibrate.py:222-232`; task2_geometry.md:183-185).
   - With the code's own definition (true = k × topography), k should be 1/slope.
   - Fix: `lo, hi = sorted((1/z["slope_topography_vs_zsensor"], 1/z["slope_reverse_regression"]))`,
     and update the table.
   - Also reconcile afm.md:39 ("21 %") with afm.md:325 / 827 ("15-20 %"). The measured value is
     20-24 %.
7. **Wrong denominator.**
   - Where: task1_task4_contrast.md:303.
   - Change "29 of the 141" to "29 of 118 (25 %)", because 23 of the 141 are wire features
     without BSD quadrants.
   - Also give resolvable denominators in the ablation table (:268-276).
8. **`sidak_z` underflow** (`features.py:1549-1551`).
   - Fix: work in log space.
     - `lp = norm.logsf(z)`.
     - `log_pf = log(-expm1(n * log1p(-exp(lp))))`. When `exp(lp) < 1e-12`, use
       `log(n) + lp` instead.
     - Return `norm.isf(exp(log_pf))` while `log_pf > -700`. Below that, use the asymptotic inverse
       `z ≈ sqrt(-2·log_pf − log(-4π·log_pf))`.
   - This affects 132 wire rows, whose LR is capped at 0.1 instead of ≫ 1. No verdict flips today.
9. **Polymer-gauge band mislabeled** (`run_features.py:239`).
   - Gaussian σ = 0.25 / 4 µm is not a 0.5-8 µm half-power band.
   - Fix: use σ = λ·√(ln2/2)/π, i.e. 0.094 / 1.5 µm, or relabel the band "≈ 1.3-21 µm".
10. **Ta-only wire composition verdicts.**
    - 22 verdicts, including wire_0290 and wire_0308, rest on vendor-normalized Ta speckle.
    - Fix: require a second line, or cap P_C when the only evidence is a single minor element.
11. **Literature misuse.**
    - afm.md:47-50: adhesion 0.6× is cited as LDPE support, but Zhang2021 says the opposite.
    - task2:191-192: "10-20 % literature" is an inference, not a literature value.
    - task2:295: LDPE is stated as fact.
    - bsd.md:298-300: wrong citation.
    - Fix: edit these four lines.
12. **Azimuth precision overstated.**
    - Where: bsd.md:49, 55.
    - The 0.07° block std is internal. An AFM reference gives 0 to +3.6° for brass, not −2.6°.
    - Fix: quote ±3° and say the brass offset is unresolved.
13. **Smaller wording fixes.**
    - sim_and_nn.md:108: say "reduced", not "fixed".
    - sim_and_nn.md:307: replace "similar".
    - task2:172, 294: replace "half".
    - task1_task4:117-118: drop "lower bound".
    - afm.md:30: change "305 → 97" to "≈ 260 → 70-100 nm, depending on the definition".
14. **Features depend on the order the scripts run in.**
    - `run_features.py` takes the BSD gain σ through `fimi.calibrate` (`features.py:222`). That
      reads `outputs/task2/summary.json` and `error_model.json`.
    - When those files are absent, calibrate falls back to a smaller σ and records it only as a
      note.
    - In a clean rerun with features before task2, the gain σ falls to 0.06-0.11 instead of
      0.14-0.49, and all `bsd_*_sigma_nm` columns change. Verdicts do not.
    - Fix: fail loudly or log the fallback, and document the order registration → afm → bsd → eds
      → task2 → features → planner. Run in that order, everything reproduces exactly (section 4).

---

## 4. Reproducibility and what could not be checked

### Reruns

Method:
- Run the production scripts in a shadow root (`scripts/verify/rerun_chain.sh` →
  `outputs/verify/rerun_root/`). The committed `outputs/` were not touched.
- Diff against the committed outputs with `v_diff_reruns.py` → `outputs/verify/rerun_diff.json`.
- Tolerance: relative 1e-6.

| step | wall time | result |
|---|---|---|
| run_registration | 11.1 min | 9314 values, **0 differences** |
| run_afm | 2.0 min | 4135 values; only `seconds` fields differ |
| run_bsd | 1.3 min | 2303 values; only runtimes differ. Feature CSVs identical |
| run_eds | 2.3 min | 3309 values; only runtimes differ |
| run_task2 | 9.1 min | 7552 + 234 values, **0 differences** |
| run_features, run before task2 | 4.1 min | Verdicts identical. `gain_rel_sigma` is 0.096 / 0.062 / 0.106 instead of 0.143 / 0.210 / 0.485, so all `bsd_*_sigma_nm` differ (problem 14). Kept in `rerun_root/outputs/features_before_task2/` |
| run_features, run after task2 | 3.8 min | 3101 values and 4 CSVs (924 rows): **0 numeric or text differences**, 0 verdict changes |
| run_planner --retrospective | 1.3 min | 2387 values, **0 differences** |

- Test suite: `pytest tests` → **143 passed, 1 skipped** in 31 s (`outputs/verify/pytest_log.txt`).
- Network evaluation rerun: identical to every printed digit (`outputs/verify/simnn/eval_real_diff.txt`).
- In the correct order, every committed output regenerates bit-for-bit, apart from runtime fields.
- No nondeterminism was found. The only reproducibility hazard is the order dependency in
  problem 14.

### Not checked

- **The planner's time model and minutes.** I checked site counts and P@3 only. The 100-request
  parser test (task3:78-99) was not checked.
- **The BSD-side pit depth** (343 / 428 nm, task2:266-267) and the leak-correction model in
  bsd.md. I did not reimplement the leak model.
- **Network training.** Only the evaluation was rerun; there were no retraining seeds. The
  simulator's physics was not audited.
- **EDS quantification** (k-factors, absorption) and the claim that the polymer EDS "could not be
  registered".
- **Reuter η(Z) values.** They are flagged unverified in literature.md. Only Kanaya-Okayama was
  recomputed.
- **Absolute z calibration.** No step standard exists in the data, so the 20-24 % disagreement
  cannot be assigned to either channel.
- **Features coverage.** Only 19 of ~920 feature rows were spot-checked.
- **Wire BSD.** The wire has no quadrants, so the BSD claims do not apply.
- **Literature without full text.** Only claims marked FULLTEXT were checked against the source.

---

## 5. Strongest and weakest results

### Strongest (reproduced independently, to within noise)

- **Registration.**
  - Brass AFM → SE agrees to 0.02 µm.
  - The 2.3 µm vendor-landmark error is real.
  - Polymer SE 15 → 7.5 kV agrees to 0.05 µm.
  - The wire "60um" scale of 0.333 is confirmed.
- **Identification of the vendor processing.**
  - AFM "processed" = per-line linear detrend.
  - BSD composition = quadrant mean.
  - BSD height = FC × 1/K + quadratic.
  - All three are confirmed to float precision.
- **EDS.**
  - The vendor brass maps are L-line maps.
  - The Zn K fraction is bimodal and spatially coherent.
  - The inclusion is a pit (uniform yield drop).
- **Polymer.**
  - The BSD-sum thickness gauge is −6 nm per % (r −0.95 broad, −0.82 fine). It is valid only with
    offset-corrected contrast.
  - The BSD-height ranking of tile roughness and relief gives ρ 0.8-0.88 on fine and 0.6-0.8 on
    broad.
  - SE texture beats BSD for brass roughness.
- **Reproducibility.** Registration, AFM, BSD, EDS and task2 are bit-identical on rerun, and the
  tests pass.

### Weakest

- **Brass fusion "4× less AFM time"**: not reproduced; the gain is from the pit.
- **Brass BSD-height skill and gain**: one feature (the pit) carries them.
- **The EDS offset in eds.md**: refuted.
- **α/β BSD-sum slope**: the CI is 3-4× too narrow, and the "≈ 2× Reuter" comparison is not
  significant.
- **"Nothing leaks" in the planner retrospective**: false as worded, though the effect is small
  and conservative.
- **Ta-only wire composition verdicts and the "noise tell is fixed" claim**: unsupported.
- **The domain assignment to LDPE**: stiffness supports it; adhesion argues against it; no
  composition measurement exists.
