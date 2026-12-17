# Tasks 1 and 4: what causes the contrast, and how the answer transfers

## Verification status (docs/findings/verification.md rows 49-56; response in verification_response.md)

- **Confirmed:** verdict and ablation counts; BSD relief calls agree with AFM in 29-30 of 30 cases.
- **Corrected:** α/β slope CI 0.007-0.094 (n_eff 17), "about twice Reuter" withdrawn; 29 of 118 (25 %), not 141;
  resolvable ablation denominators; gauge in the true 0.5-8 um band; pit −365 nm is a percentile (canonical 405 ± 10).
- **Code:** `sidak_z` in log space; Ta LR capped (5 wire verdicts → undetermined); 18 Sn-only verdicts flagged.

## 1. What the table is

There is one row per physical feature: a pit, scratch, particle, domain, phase region or filament.
Each feature is found once, in whichever channels show it, and its signal from every modality is
then measured on that same mask. A feature seen in SE, AFM and EDS is therefore one row, not three.

- **Detection** (reference SE raster; the wire is binned 4x to 0.06 um).
  - Blobs at five scales (0.08-3 um) and dark lines in SE, BSD sum, SE 15 kV, AFM height, FIRE
    stiffness and adhesion, and BSD height.
  - EDS class regions (brass alpha/beta, wire Nb core / Cu / mixed) and brass minor-element hot spots.
  - Two-level surfaces in AFM or BSD (the raised film region, plateaus).
  - Candidates from different channels and scales are merged by overlap. Small features are painted
    over regions in the label image.
- **Coverage and resolvability, per feature and modality.**
  - *Covered*: at least half of the mask has data.
  - *Resolvable*: the feature's minor width is at least sqrt(R^2 + (2 sigma_reg)^2), where R is
    the modality's resolution and sigma_reg its registration 1-sigma. The resolutions are:
    - AFM 0.2 um (tip);
    - EDS 0.9 um on brass and 0.5 um on the wire;
    - BSD 0.5 um, the lower edge of the band where BSD carries height information
      (task2_geometry.md), and for the polymer at least 0.55-0.6 um, the BSE escape footprint.
  - A modality that covers a feature but cannot resolve it is "cannot say". It is never read as
    "no contrast".
- **Measurements.**
  - Contrast is measured against a ring of surroundings. Heights are relief against a plane fitted
    to that ring; negative means depressed.
  - For regions, the relief is the step across the boundary (band inside vs ring outside).
  - Each sigma is the larger of two estimates: the analytic noise, and the scatter of the same
    statistic at about 24 random background placements of the same mask.
  - Registration enters as the spread of the statistic when the mask is shifted by +-1 sigma_reg.

### Inference (inspectable, not a classifier)

Each feature gets two yes/no questions.
- **T**: is there surface relief here?
- **C**: does the material under the beam differ here (composition, density, or film thickness that
  the surface relief does not account for)?

Each evidence item turns a z-score into a likelihood ratio (LR): effect ~ exponential with mean
6 sigma, no effect ~ half-normal. The LR of one item is clipped to [1/10, 20]. It is then softened
by a channel-response probability q, giving q x LR + (1 - q): a material difference need not move
any particular channel. q is 0.9 for AFM relief, 0.7 for BSD slopes and 0.5 for each composition
channel.

| question | evidence item | applies when |
|---|---|---|
| T | AFM mean relief; AFM extreme relief against background placements | AFM covers |
| T | BSD quadrant slope excess at the rim (gain-free, so it does not borrow AFM) | BSD covers |
| T | brass: all X-ray lines drop together, Zn fraction unchanged, no new element (fixed LR 4) | EDS covers |
| C | EDS ratio: Zn/(Cu+Zn) on brass, Nb/(Nb+Cu) on the wire | EDS resolves |
| C | EDS new element: largest minor-line z, look-elsewhere corrected; C and O excluded (take-off/absorption dominated) | EDS covers |
| C | FIRE stiffness or adhesion on the flat core (AFM slope < 10 deg) | AFM covers |
| C | BSD sum contrast left after subtracting the slope prediction and, on the polymer, the film-thickness prediction (section 3) | AFM shows a gentle (aspect < 0.1), not tip-limited feature |

- **Priors and posteriors.** Priors are 1:1. The output is P_T, P_C and the four joint
  probabilities p_topography = P_T(1-P_C), p_composition, p_both and p_undetermined = (1-P_T)(1-P_C).
- **Verdict rule.** A cause is established at P >= 0.8.
  - "topography": relief established, and composition either less likely than not or untestable.
    `verdict_basis` says which.
  - "composition": the same rule with T and C swapped.
  - "both": both causes established.
  - Otherwise "undetermined".
- **Confidence** is the probability of the stated verdict. For a verdict whose other cause was
  untestable, it is P of the established cause alone.
- **Evidence column.** `evidence` lists every item with its number, raw and effective LR, every
  "cannot say", and the posterior.

Columns added to the contract, by group:
- **Feature identity:** `subkind`, `tier`, `label_value`, `major_axis_um`, `minor_axis_um`,
  `detected_tags`, `n_detections`.
- **Coverage and resolvability:** `*_coverage`, `reg_sigma_{afm,eds,bsd}_um`,
  `res_needed_*_um`, `res_ratio_*` (width / needed width).
- **SE and BSD:**
  - SE: `se_contrast_sigma`, `se15_contrast(_sigma)`.
  - BSD sum: `bsd_sum_contrast_sigma`, `bsd_sum_pred_contrast` (from slopes),
    `bsd_sum_residual(_sigma)`.
  - BSD slopes and height: `bsd_slope_excess(_sigma)`, `bsd_hard_frac`,
    `bsd_relief_mean_nm/sigma`, `bsd_height_in_band`.
  - Polymer film thickness: `bsd_thickness_pred`, `bsd_sum_residual_thick(_sigma)`,
    `bsd_thickness_k_per_nm`.
- **AFM and FIRE:** `afm_relief_mean_nm/sigma`, `afm_peak_z`, `afm_tip_reach_nm`,
  `afm_tip_limited`, `afm_aspect`, `afm_valid_frac`, `afm_slope_p90_deg`,
  `fire_logk_core/sigma`, `fire_logadh_core/sigma`, `fire_core_px`, `stiffness/adhesion_ratio_sigma`.
- **EDS:** `eds_contrast_quantity`, `eds_contrast_poisson_sigma`, `eds_yield_change/sigma`,
  `eds_minor_z` (JSON), `eds_minor_zmax`, `eds_minor_n`, `eds_new_element`, `eds_px`, `eds_note`.
- **Inference:** `p_T`, `p_C`, `prior_T/C`, `logLR_T/C`, `verdict_basis`, `relief_tested`,
  `composition_tested`.

Heights: `afm_height_nm` and `bsd_height_nm` are the extreme relief (2nd or 98th percentile,
signed); `*_relief_mean_nm` is the median relief over the mask. For regions, both are the boundary
step.

## 2. Per-sample results

Feature counts and verdicts:

| field | features | kinds | topography | composition | both | undetermined |
|---|---|---|---|---|---|---|
| brass main | 136 | small_pit 57, scratch 53, particle 17, phase_region 5, raised_area 2, pit 1, spot 1 | 46 | 6 | 1 | 83 |
| polymer fine | 234 | domain 99, tall_particle 69, bright_disc 50, line 8, spot 5, matrix 2, raised_region 1 | 57 | 5 | 57 | 115 |
| polymer broad | 232 | particle 87, soft_spot 87, tall_particle 19, line 11, dark_spot 11, spot 8, afm_bump 4, afm_dimple 2, matrix 1, raised_region 1, dark_region 1 | 91 | 5 | 32 | 104 |
| wire 60 um | 322 | filament 215, boundary 56, gap 24, void 14, cu_matrix 13 | 1 | 256 | 20 | 45 |

Most "undetermined" rows are features outside the AFM footprint, or features too small for any
modality that could test relief or composition (section 4).

### Brass

- **The large pit (brass_main_0057): topography, confidence 0.70 (P_T 0.98, P_C 0.29).**
  - SE contrast -0.154; BSD sum -0.049; AFM mean relief -205 +/- 2 nm; extreme -365 nm (2nd
    percentile of relief against a plane fitted to the surrounding ring). The pit depth itself is
    **405 ± 10 nm** (canonical: raw AFM, deepest point, afm.md); the -365 nm is this table's
    percentile definition, not a lower bound. The table's tip-limited flag comes from the steep
    walls; afm.md shows the tip reaches the floor.
  - All X-ray lines drop together: total yield -11.6 +/- 0.2 %. The Zn fraction is unchanged
    (-0.014 +/- 0.012).
  - No minor line is up: Pb z +0.2, Mn -0.3, Fe -1.0, S -0.6. O is +3.4, but O is excluded as a
    take-off-angle-sensitive soft line.
  - Composition is not excluded more firmly than P_C 0.29, for two reasons. EDS cannot exclude an
    inclusion that was pulled out. And each composition channel is allowed to stay silent (q = 0.5).
- **Phase regions: composition (5 of 5, confidence 0.52-0.87).**
  - EDS Zn fraction is +0.045 to +0.059 in beta and -0.044 to -0.050 in alpha, relative to the
    surroundings.
  - The AFM step across the boundaries is -2.5 to +2.4 nm, so the two phases are not at different
    polishing levels.
  - The BSD sum does see the phases, weakly. The region contrasts are +0.35 % (beta) and -0.13 to
    -0.42 % (alpha), against an expected 0.2-0.4 % (literature.md).
  - Pixel-wise, on 2046 EDS pixels, the BSD sum contrast rises 0.051 per unit Zn fraction
    (r = 0.51). The pixels are smooth and strongly correlated: the Clifford effective sample size
    is 17, not 2046, so the 95 % interval is **0.007-0.094** (t-interval on n_eff; r 0.05-0.79).
    Spatial block bootstraps with 3-9 um blocks give a narrower 0.040-0.059; the wider interval is
    quoted. With a plane nuisance term the slope is 0.038. The previous interval (0.044-0.057)
    treated the pixels as independent (verification.md row 53).
  - The Reuter eta(Z) fit (flagged unverified) predicts 0.024. That lies inside the interval:
    the data are consistent with Reuter. The point estimate is 2.2× Reuter, but the interval
    allows 0.3-4×, so the earlier "about twice the Reuter prediction" is withdrawn.
  - The relation is a two-level step between the phases (within-phase r ≈ 0.1, verification.md),
    so alpha/beta is measurable in the BSD sum on average, but not labelable per pixel.
- **Scratches: topography where the AFM resolves them, otherwise undetermined.** 18 topography,
  35 undetermined.
  - The median scratch is 4 nm deep on average and 12 nm at its deepest. It is about 0.5 um wide
    by equivalent diameter; its true width is narrower and tip-limited.
  - 39 of 53 lie in the AFM, and 9 of those are wide enough for the AFM to resolve. Only 2 are
    wide enough for the BSD to resolve, and none for EDS.
- **Small pits** (median 0.22 um): 15 topography, 42 undetermined.
  - They are dark in BSD (median -3.9 %), but the BSD cannot say whether that darkening is
    composition (a low-Z inclusion) or a pit too narrow for the tip.
  - The sum-residual test is therefore not applied without a gentle, AFM-resolved profile.
- **Particles:** 10 of 17 topography. They are raised a median 17.5 nm, with no EDS signal at their
  size.

### Polymer fine field (7.5 kV; PS/LDPE film on Si)

- **Domains (99): "both" for 38 of the 47 inside the AFM; 51 undetermined, mostly outside it.**
  - Relief: they stand a median 20 nm proud of the matrix (extreme 26 nm), by this table's
    definition (median relief over the mask against a ring plane). Canonical FIRE domain height:
    ≈ 25 nm, 17-33 nm depending on the definition (afm.md §6.2, §7).
  - Mechanics: FIRE stiffness ratio 0.33 and adhesion ratio 0.60 against the matrix.
  - Contrast: BSD sum -3.7 %, SE -3.4 %.
- **Tall particles (69): 37 topography, 18 both.** Extreme height 116 nm, BSD sum -8.0 % of which
  -2.0 % is predicted from slopes. They are also soft (stiffness 0.23), but FIRE on steep objects is
  less reliable.
- **Bright discs (50): 8 topography, 42 undetermined.**
  - Only 7 lie in the AFM. There they are dimples 40 nm deep with matrix-like mechanics
    (stiffness 1.05, adhesion 0.94).
  - BSD sum +5.5 %.
- **EDS.** The polymer EDS cube has no registration transform (registration.md), so EDS is
  "cannot say" for every polymer feature. EDS also cannot separate two hydrocarbons (eds.md).

### Polymer broad field

- **Raised region (polymer_broad_0002): topography, confidence 0.72.**
  - Edge-band step 216 +/- 4 nm across its boundary (1 um band inside vs ring outside). The
    canonical step of the region is 260 ± 30 nm (raw AFM, region median inside − outside; afm.md).
  - BSD sum -26 %, and no mechanical difference: stiffness 0.97, adhesion 1.00.
  - The thickness-corrected BSD residual is close to zero, so the dark BSD region is thicker film
    of the same material.
- **The SE/BSD-dark region outside the AFM (polymer_broad_0003): topography** (BSD slopes, 0.93).
  Composition cannot be tested there.
- **Soft spots (87): 38 topography, 26 both, 5 composition.** They are FIRE-detected soft spots
  0.3 um across, stiffness 0.72, raised 19 nm.
- **Bright particles (87): 27 topography, 58 undetermined.** They are AFM dimples (median -14 nm)
  that are BSD-bright (+3.2 %), the same signature as the fine-field bright discs.

### Nb3Sn wire (SE only, normalized EDS maps, no BSD quadrants)

- **Filaments (215): composition 199, both 16.** (Counts after the Ta fix below.)
  - EDS Nb fraction is +0.54 against the surroundings.
  - Inside the 20 um AFM scan, the filaments stand +80 nm above their boundary rings (the AFM
    module gives 221 nm from plateau to network). That makes those 16 "both".
  - Outside the AFM, relief cannot be tested, because the wire has no BSD quadrants.
- **Cu matrix (13): composition** (EDS Nb fraction -0.69).
- **Mixed boundary rings (56): 42 composition, 4 both, 10 undetermined.**
- **Gaps (24) and voids (14): mostly undetermined** (gaps 2 composition, 22 undetermined; voids
  1 topography, 13 undetermined).
  - They are dark in SE (-0.21 and -0.44) and narrower (0.57 and 0.82 um) than the EDS needs
    once its registration error is included.
  - Only 1 gap and 3 voids lie in the AFM. There they are 75-144 nm deep.
- The wire EDS maps are vendor-normalized: there are no counts, so the sigma comes from pixel
  scatter, and there is no yield test.
- **Ta-only verdicts (fixed).** The audit found 22 wire composition/both verdicts resting on Ta
  alone, including wire_60um_0290 (gap → composition 0.91) and wire_60um_0308 (void → both). Ta
  M/L lines overlap Nb L and Sn L within 98 eV (eds.md), and the Ta map is vendor-normalized
  speckle. Ta now contributes a likelihood ratio of at most 3 (`fimi.features.OVERLAP_LR_CAP`)
  and every row it touches carries `verdict_flag` = Ta_overlap. After the fix, 5 verdicts changed
  (0290, 0302, 0303 gap → undetermined; 0310 void → undetermined; 0308 void both → undetermined);
  13 rows carry the Ta flag, 3 of them with a composition verdict that still includes (capped) Ta
  evidence alongside other evidence.
- **Single-line verdicts (flagged).** Of the 20 wire composition/both verdicts that rested on one
  minor line before the fix (10 Ta, 10 Sn by our count), 5 became undetermined; the others now
  rest on Sn (capping Ta made Sn the strongest line in five of them). Sn is a real constituent of
  the wire, so it is not capped, but a verdict whose only composition support (effective LR ≥ 1.5,
  `SUPPORT_LR_MIN`) is one minor line of a vendor-normalized map carries `verdict_flag` =
  single_minor_line (low confidence): 18 rows, 16 of them boundary rings. The verifier's rerun
  counts 17 such verdicts; all 17 are among the 18 flagged. Read the 42 boundary-ring
  "composition" verdicts with that in mind.

## 3. The polymer contrast

The polymer BSD sum (the "composition" image) is mostly a film-thickness gauge. Thicker film over
Si means fewer substrate backscattered electrons and a darker pixel. I checked this independently
of Task 2, on this module's registration to the SE raster, in the 0.5-8 um band:

| test | fine | broad |
|---|---|---|
| pixel-wise AFM height vs BSD sum, all pixels | r = -0.90, -8.2 nm per 1 % (95 % CI -8.8 to -7.6; n_eff 161) | r = -0.86, -5.6 nm per 1 % (-6.9 to -4.4; n_eff 29) |
| same, all detected domains/particles masked (matrix only) | r = -0.82, -6.2 nm per 1 % (-7.6 to -4.7; n_eff 34) | r = -0.93, -5.2 nm per 1 % (-6.7 to -3.8; n_eff 11) |
| per feature, mechanically matrix-like features (FIRE stiffness 0.8-1.25) | n = 13, r = -0.84, 11 nm per 1 % (k = -0.0009 per nm, CI -0.0015 to -0.0002) | n = 17, r = -0.92, 9.5 nm per 1 % |
| broad raised region, a single stiffness-neutral step | - | -26 % for the 216 nm edge-band step: 8.3 nm per 1 % (10 nm per 1 % with the 260 nm region step) |

The pixel-wise rows use the offset-corrected sum contrast (vendor signal offset 0.048 removed; the
gauge holds for that definition only) and the true 0.5-8 um band (Gaussian sigma 0.094 / 1.5 um).
Earlier versions used sigma 0.25 / 4 um, which is a 1.3-21 um band, and reported -7.7 / -5.5
(verification.md row 54). The intervals use the Clifford effective sample size, not the pixel count.

Broad agrees with task2_geometry.md (-6.1 nm per 1 %, r -0.95). Fine does not agree closely: -8.2
here against -5.8 there (r -0.89), with the same contrast definition and band. The two differ in
pixel set (this module erodes 4 um from the data edge and works on the SE raster; Task 2 uses the
BSD grid and the AFM-valid mask). Read the fine coefficient as -6 to -8 nm per 1 %; the cause of
the difference was not isolated. The physics fits.
- The Kanaya-Okayama range at 7.5 kV is 1.8-2.1 um in PS or LDPE (literature.md), so the beam
  reaches the Si.
- The Reuter fit gives Si a backscatter coefficient 2.8 times that of PS.
- The EDS Si-K map is strong everywhere (8192 counts per pixel; eds.md), so the film is thin
  compared with the 15 kV range.

**The domains, tested against that gauge.** Each domain's own AFM relief predicts how much darker
its thicker film should be.
- Observed: the 37 FIRE-soft domains in the AFM have a slope-corrected BSD contrast of -3.9 %.
- Predicted: thickness alone gives -1.7 % with the fine-field matrix-like coefficient and -2.5 %
  with the broad-step coefficient. That is 44-65 % of the contrast.
- The remainder, -2.3 % (CI -2.5 to -1.7) or -1.3 % (CI -1.8 to -0.8), is not explained by
  thickness. It is the only part of the BSD contrast that can speak for a material difference.
- Its sign does not identify the polymer. In a film over Si, a lower-Z polymer (PE, whose
  backscatter coefficient is 7 % below PS by the Reuter mixing estimate) backscatters less (darker).
  But a lower-density polymer (LDPE 0.92 vs PS 1.05 g/cm^3) also attenuates the substrate signal
  less (brighter). The two effects act in opposite directions.
- A domain that extends below the surface (a lens) would also be thicker than its 20 nm protrusion
  suggests.

**Other features follow the same gauge.**
- Tall particles: -5.1 % observed, -4.5 % predicted from their mean relief.
- Bright discs and broad particles are dimples and appear bright. They are part of the calibration
  set, so they are not an independent test.

**SE at 15 kV versus 7.5 kV does not discriminate.** At 15 kV, domain contrast keeps 19 % of its
7.5 kV value, bright discs 11 % and tall particles 19 %. The purely topographic tall particles lose
as much as the domains do.

**Conclusion, for a polymer scientist.** The domains are a different material: they are 3 times
softer and have 0.6 times the adhesion, measured on their flat tops. They are also raised by about
20 nm. Their BSD darkness is mostly that 20 nm of extra film, plus a smaller excess that thickness
does not explain. These data do not say which domain is PS and which is LDPE.
- The phase assignment is **undetermined**. The lower stiffness fits LDPE-rich domains, by analogy
  with the standard PS/LDPE test sample in which LDPE forms the raised, softer domains
  (literature.md). The lower adhesion does not: [Zhang2021] reports LDPE as the *more* adhesive
  phase (afm.md §6.2; verification.md row 22). With the two cues in conflict on uncalibrated FIRE
  data, neither phase is assigned.
- The verdict machinery therefore puts the domains at "both": relief from AFM, material from FIRE.
  The BSD sum enters only through its thickness-corrected remainder.

## 4. Transfer across samples, ablations and scale (Task 4)

The same code path runs on all four fields. Which modalities carried the verdicts (evidence items
used, from `summary.json`):

| field | relief evidence | composition evidence | missing |
|---|---|---|---|
| brass | AFM (97 of 136 covered, 35 resolvable), BSD slopes, EDS yield | EDS ratio (11 resolvable), EDS minor lines, BSD residual (9) | - |
| polymer fine | AFM (85), BSD slopes | FIRE (83), thickness-corrected BSD residual (30) | EDS (not registrable) |
| polymer broad | AFM (168), BSD slopes | FIRE (114), BSD residual (7) | EDS (not acquired) |
| wire | AFM (29, 20 um scan only) | EDS ratio (299 resolvable) | BSD quadrants, spectral cube, counts |

### Ablations

Each modality is withheld in turn and the verdicts are re-inferred. Kinds are kept fixed.
Withholding AFM also withholds FIRE and the BSD residual test, because that test's applicability
is judged from AFM. Each cell gives the count over the features the modality covers, then over the
features it can resolve (verification.md row 52); a modality cannot change a verdict on a feature
it cannot resolve except through the coverage prior.

| withheld | brass | polymer fine | polymer broad | wire |
|---|---|---|---|---|
| AFM: verdicts changed, covered | 37 / 97 (38 %) | 72 / 85 (85 %) | 122 / 168 (73 %) | 23 / 29 (79 %) |
| AFM: verdicts changed, resolvable | 20 / 35 (57 %) | 66 / 78 (85 %) | 23 / 36 (64 %) | 23 / 29 (79 %) |
| AFM: mean confidence | 0.62 -> 0.35 | 0.80 -> 0.47 | 0.75 -> 0.28 | 0.82 -> 0.83 |
| AFM: undetermined | 48 -> 83 | 15 -> 62 | 44 -> 163 | 6 -> 5 |
| EDS: verdicts changed, covered | 6 / 136 (4 %) | not covered | not covered | 278 / 319 (87 %) |
| EDS: verdicts changed, resolvable | 5 / 11 (45 %) | - | - | 277 / 299 (93 %) |
| EDS: mean confidence | 0.53 -> 0.52 | - | - | 0.87 -> 0.30 |
| BSD slopes: verdicts changed, covered | 5 / 136 (4 %) | 49 / 232 (21 %) | 7 / 232 (3 %) | no quadrants |
| BSD slopes: verdicts changed, resolvable | 3 / 20 (15 %) | 17 / 114 (15 %) | 6 / 25 (24 %) | - |
| BSD slopes: mean confidence | 0.53 -> 0.50 | 0.62 -> 0.45 | 0.63 -> 0.61 | - |

- On the polymer, AFM carries both questions: relief directly, and composition through FIRE.
  Without it, the 57 fine-field "both" domains and particles become 17 topography and 40
  undetermined.
- On the wire, EDS carries the composition verdicts. Without it, all 256 composition rows become
  undetermined.
- The wire's confidence rises slightly without AFM. "Both" (joint probability) falls back to
  "composition, relief not testable", whose confidence is P_C alone. The information lost shows in
  the 79 % changed verdicts, not in the confidence number.
- On brass, withholding EDS changes about half of the verdicts it could change (5 of 11 resolvable),
  not 4 %: the small share in the covered count reflects how few brass features EDS can resolve.
- On brass, withholding EDS changes only 6 verdicts: 5 phase regions go from composition to
  undetermined, and 1 particle goes from both to topography.

### Validation (no-AFM and no-EDS calls against the withheld modality)

Relief called from BSD slopes alone, against direct AFM. Direct "yes" means |z| >= 3, direct "no"
means |z| <= 1.5. Features: AFM-resolvable ones.

| field | n | no-AFM "yes": AFM yes / no / unsure | no-AFM "unsure": AFM yes / no / unsure |
|---|---|---|---|
| brass | 35 | 4 / 1 / 0 | 17 / 11 / 2 |
| polymer fine | 78 | 20 / 0 / 2 | 47 / 5 / 4 |
| polymer broad | 36 | 5 / 0 / 0 | 25 / 0 / 6 |
| wire | 29 | - | 23 / 3 / 3 |

- When the BSD slopes call relief, the AFM agrees in 29 of 30 decided cases. The one miss is
  brass_main_0008, a scratch with BSD slope excess z 3.4 that the AFM sees as flat on its mask. The
  audit found a 20-25 nm groove about 0.1 um off that mask, so the BSD call was probably right
  (verification.md row 50): "29-30 of 30".
- But the BSD slopes call relief for only **29 of the 118 (25 %)** features with BSD quadrants that
  the AFM shows are relieved (brass 21, fine 67, broad 30). The earlier "29 of 141" counted the 23
  wire features, which have no BSD quadrants (verification.md row 51). Among BSD-resolvable features
  the verifier counts 11 of 58 (19 %). Below about 20 nm of relief at sub-um width, the BSD has no
  skill.
- No-EDS composition calls against direct EDS: without EDS nothing calls composition. Brass has 11
  EDS-resolvable features (6 EDS-yes); the wire 299 (284 EDS-yes). Every one of them was "unsure"
  without EDS. No other channel substitutes for EDS on these samples.

### Confidence against feature size

`confidence_vs_size.png` plots mean confidence against the feature's width divided by the width
the modality needs (resolution combined with twice its registration error).
- **AFM on brass:** confidence is 0.25 below 0.5x, 0.54 at 0.5-1x, 0.77 at 1-2x and 0.98 at 2-4x.
  Without AFM it stays at 0.25-0.35 in every bin below 4x.
- **EDS on the wire:** confidence is 0.41-0.45 below 2x and 0.85-0.90 above. Without EDS it is
  0.25-0.32 at every size.
- **BSD:** confidence does not follow size. Below 0.5 um the BSD says "cannot say" by construction,
  and its slope test is weak at every size on these smooth samples.
- **Brass EDS:** 121 of 136 brass features are below 0.5x of the EDS requirement
  (sqrt(0.9^2 + (2 x 0.58)^2) = 1.47 um). Composition is decidable only for the phase regions and a
  few large features.

## 5. What could not be decided, and what would decide it

1. **Brass small pits and scratches outside the AFM, and every feature below the EDS resolution:
   pit or low-Z inclusion?** Composition is untestable at 0.2-0.5 um with a 1.5 um effective EDS
   footprint (0.58 um registration error). An AFM scan of the remaining field, or EDS at 5-7 kV
   (smaller X-ray range) with registration better than 0.2 um, would decide it.
2. **Polymer domains outside the AFM footprint (51) and bright discs (42 undetermined).** They have
   the same SE/BSD signature as the AFM-tested ones. A kind-level prior learned inside the AFM
   (`infer(priors=True)`, a sensitivity check not used in the table) would call 113 fine-field
   features "both" instead of 57. A larger FIRE scan would decide directly.
3. **Which domain is PS and which LDPE.** BSD sum cannot tell (section 3), and EDS cannot either.
   Measurements that would decide it:
   - film thickness at the domains, by a cross-section, or by an AFM scratch-to-substrate step
     together with a bare-Si Si-K reference. This would turn the -1.3 to -2.3 % thickness-free
     BSD remainder into a density/Z statement;
   - FIRE stiffness calibrated against PS and LDPE references;
   - or a vibrational or chemical map (Raman or IR nano-spectroscopy).
4. **Whether the brass alpha/beta BSD contrast exceeds the Reuter prediction.** The point estimate
   is 2.2× Reuter, but the 95 % interval (0.007-0.094 per unit Zn fraction, n_eff 17) includes the
   prediction (0.024), so no excess is established. If a larger EDS map confirmed an excess,
   channeling contrast between grains or phases could contribute; a tilt series would separate
   channeling from Z contrast.
5. **Wire relief outside the 20 um AFM scan.** There are no BSD quadrants, so no gain-free slope
   test. A BSD-quadrant acquisition, or a larger AFM scan, would decide it.

## 6. Caveats

- All coordinates are nominal stage um. Registration errors used are 0.016 (brass BSD) to 0.58 um
  (brass EDS); polymer EDS is placed nominally +-10 um and is unusable per feature.
- The BSD height of features outside the 0.5-8 um band is flagged (`bsd_height_in_band`). BSD
  height sigma includes the gain uncertainty from Task 2 (`fimi.calibrate.gain_record`, the single
  source; the run fails if it is missing): 21 % brass, 21 % fine, 39 % broad (previously 14 / 21 /
  48 %; the brass value rose with the corrected AFM z-scale bracket, the broad value fell when leak
  correction was turned off).
- Leak correction of the BSD slopes is off on all fields, by the rule in
  `fimi.calibrate.LEAK_CORRECTION_RULE`, which uses no AFM: correct only where the sum contrast is
  compositional and the fit removes at least half of the slope curl. Polymer fails the first test
  (the sum contrast is film thickness, so slopes correlated with it are partly real relief); at the
  reconstruction scale all three fields fail the second (curl reduction 5 % brass, 36 % fine,
  10 % broad). task2_geometry.md and the planner use the same setting.
- Polymer EDS is unregistered. Wire EDS maps are normalized and smoothed, which inflates z-scores;
  the LR clip limits the effect.
- Kind names come from rule-based appearance descriptors (`assign_kind`). They are labels only and
  do not enter the inference.
- Detection is tuned by eye. Faint scratches on brass are under-detected, and a few spurious
  edge-of-coverage lines remain (polymer broad, bottom edge).
