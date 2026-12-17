# Cross-modal registration: SE / BSD / EDS / AFM / FIRE

## Verification status (docs/findings/verification.md rows 7-12; response in verification_response.md)

- **Confirmed:** brass AFM → SE affine; vendor overlay 2.3 um off; FIRE → SE via BSD; wire "60um" = 20 um scan.
- **With caveat:** brass EDS → SE σy ≈ 0.3 um (not 0.148); polymer 15 → 7.5 kV rotation −0.8 to −1.1°.
- **Cross-reference:** the brass EDS → SE translation here, (+3.98, +2.23) um, replaces eds.md's old
  (+2.9, +3.1) um; the independent centroid check gives (+3.67, +2.26) um, within σx.

## Summary

- **Stage coordinates are wrong by micrometers for every cross-instrument pair.**
  - Brass AFM: off by 12.0 um.
  - Polymer AFM/FIRE: 5.1-5.3 um.
  - Polymer SE 15 kV vs 7.5 kV: 8.8 um, not the nominal 0.1 um.
  - Wire AFM files: up to 19.5 um.
  - Brass EDS: 4.6 um.

  Nothing should be compared pixel by pixel through `fimi.io.resample` with zero shift.
- **These pairs are registered to 0.02-0.11 um (1-sigma radial error budget) and graded good:**
  - brass BSD/AFM to SE
  - polymer fine FIRE to SE
  - wire EDS and AFM to SE
  - all trace/retrace pairs

  Polymer broad AFM/FIRE to SE is also good, at 0.23 um.
- **The brass vendor landmark overlay is off by about 2.3 um** (−2.12, +0.83 um at the landmark). Both
  visible scratch sets confirm this.
- **Usable, but with a larger error budget:**
  - polymer fine AFM topography to SEM (0.35 um)
  - polymer fine BSD to SE (0.24 um; the apparent offset depends on which features you match)
  - brass EDS to SE (0.58 um; only one landmark)
- **Not registrable:**
  - polymer fine EDS (no unique match; no transform is published)
  - wire 700 um field to the 60 um field (the speculative attempt failed, as expected)
- **Surprise: the wire AFM files are mislabeled.**
  - The "60um" and "20um" AFM files hold the same scan, which is about 20 um wide.
  - The "60um" file carries the SE field's 60 um extent (3x too large).
  - The "20um" file has the right size but sits 19.5 um from its true position.

## How to use

```python
from fimi.io import load_sample
from fimi.registration import registered, shift_for

s = load_sample("brass")
afm_on_se = registered(s["main/afm_trace"], s["main/se"], s)              # NaN outside the AFM footprint
afm_on_se_l = registered(s["main/afm_trace"], s["main/se"], s, local=True)  # + smooth local correction
eds_on_se = registered(s["main/eds_Cu"], s["main/se"], s, min_grade="usable")
dx, dy = shift_for("brass", "main/bsd_comp", "main/se")   # for fimi.io.resample(src, dst, shift_um=(dx, dy))
```

**Frames.** Every channel belongs to a *frame*, a set of channels acquired together (for example
`main/bsd_*`). Each frame has a 2x3 affine in um, `affine_um`. It takes the frame's nominal stage
coordinates to the nominal coordinates of the field's reference raster:
- brass: `main/se`
- polymer fine: `fine/sem_se_7p5kV`
- polymer broad: `broad/sem_se`
- wire: `60um/se`

The affine is applied as `[x', y'] = A[:, :2] @ [x, y] + A[:, 2]`.

**How `registered(src, dst, sample)` resamples.** It composes the two frames' transforms, so any two
channels of one sample can be put on each other's grid. Interpolation is bilinear by default.

**Convention.** For translation frames, `dx_um, dy_um` is exactly the `shift_um` that
`fimi.io.resample` expects, because the shift is added to the source's nominal position.

**Grade gates.**
- `registered()` refuses frames graded below `min_grade`.
- Frames graded *unreliable* have `affine_um = null`, so they are always refused. Their best guess
  is kept as `unreliable_estimate_affine_um` for inspection only.

**Vendor products.** The vendor's `main/vendor_afm_*_on_se` products are deliberately in no frame.
They carry the vendor's 2 um landmark error.

**Reusable estimators in `fimi.registration`:**
- `masked_ncc` and `peak_stats`: the NCC surface and its peak ratio
- `estimate_translation`: coarse-to-fine search between any two arrays with geometry
- `tile_analysis`, `select_model` and `cross_validate`: tiles and spatial hold-out model choice
- `blob_centroids` and `match_landmarks`: the landmark check
- `local_field_loo`: the leave-one-out local field
- `sample_on_grid`: affine resampling

## What was done

Terms used below:

- **NCC (normalized cross-correlation).** The Pearson correlation between two images as a function of
  their relative shift. 1 means an identical pattern, 0 means unrelated. It is computed by FFT for
  every integer pixel shift, with masks so that no-data borders are ignored (Padfield 2012).
- **Peak ratio.** The best NCC peak divided by the best separate peak at least 0.3-2 um away (the
  distance depends on the pair). A ratio of 1 means two placements fit equally well, which is the
  signature of a false match. It is the main guard against locking onto a wrong but similar feature.
- **Tile.** A 3-12 um window of the overlap. It is registered independently, around the global
  solution, with a small search. Tile shifts show how the offset varies across the field.
- **Translation / similarity / affine.** Increasingly general maps:
  - translation: shift only
  - similarity: shift, rotation and one scale factor
  - affine: shift, rotation, separate x and y scales, and shear

  Shear means the x position drifts in proportion to y. In AFM this comes from slow drift during the
  scan.
- **Trace / retrace.** The AFM records every line twice, once left-to-right (trace) and once
  right-to-left (retrace). Feedback lag displaces the two images in opposite directions along the
  line, which is the fast-scan axis (x).
- **Piezo creep / scanner non-linearity.** The AFM scanner does not move exactly in proportion to its
  drive voltage. Lateral scale errors of a few percent are typical, and positions drift most early in
  the scan.
- **FIRE.** The AFM's force-curve mapping mode. At each pixel it records stiffness (nN/um), adhesion
  (nN) and topography.

### Method

1. **Full-range translation search first.** Each pair is first matched by masked NCC over every shift
   that leaves at least 30-50 % overlap:
   - a coarse step on a 0.06-0.45 um grid,
   - then a fine step at about the finer channel's pixel size, within 0.15-0.9 um of the coarse peak.

   The figures show the coarse NCC surface with the chosen peak (red +) and the runner-up (white x).
2. **Like with like.** Raw intensities are rarely comparable across instruments, so each pair is
   matched on representations that show the same physical feature:
   - **Brass AFM to SE.** AFM curvature (Laplacian of the smoothed height) against SE. Both make
     scratches into thin lines.
   - **Polymer AFM/FIRE to SEM.** Domain contrast: FIRE stiffness or adhesion against BSD composition
     or SE. The AFM height gradient magnitude is matched against the BSD or SE gradient magnitude.
   - **Wire EDS to SE.** The Nb map against SE: Nb filaments are bright in SE.
   - **Wire AFM to SE.** Gradient magnitude against gradient magnitude.
   - **Local normalization ("LN").** Optional. Divides by the local contrast, so faint scratches weigh
     as much as the dominant inclusion.
3. **Model selection by spatial hold-out.** After the global match, about 25-120 tiles are
   registered. Translation, similarity and affine models are fitted robustly: tiles more than 3 MAD
   from the fit are rejected.
   - Each model is cross-validated by fitting on one half of the field (left, right, top or bottom)
     and predicting the other half (`cv_rms_um` in the json).
   - A richer model is accepted only if it lowers this held-out error by more than 15 %. This stops
     the model from bending to fit noise.
4. **Independent checks.** Each pair has one or more checks, kept separate from the primary:
   - other representations and references, each refitted with the same model on its own tiles
   - blob-centroid landmark matching. Domain or particle centers are found by Laplacian-of-Gaussian
     blob detection in both images and paired by nearest neighbor.
   - mutual information (a similarity measure that does not assume a linear gray-level relation)
   - SIFT keypoints with RANSAC outlier rejection
   - closure along transform chains (A to B to C compared with A to C)
5. **Uncertainty.** `sigma_um` is the 1-sigma error of the global transform at the source center. It
   combines three terms in quadrature:
   - (tile scatter)/sqrt(n_eff)
   - the RMS spread of the "precise" independent checks. A check counts as precise if its own
     held-out error is at most 2x the primary's. Imprecise checks are only required to agree within
     3 of their own sigma.
   - a quarter-pixel floor

   `residual_local_shift` gives the distribution of tile shifts left after the model (rms, median,
   p90, max). This is distortion that no global model removes.

   **`pixelwise_error_budget_um`** = sqrt(sigma_x² + sigma_y² + residual_rms²) is the radial 1-sigma
   error to assume when comparing pixels.
6. **Optional local field.** The tile residuals are smoothed into a displacement field, a Gaussian
   kernel average with width chosen by leave-one-out (LOO). LOO predicts each tile from all the others.
   - The field is stored only if LOO beats 0.8x the residual rms.
   - It is applied with `registered(..., local=True)`.
7. **Grade.**
   - **good:** the error budget is below the pair's "good" threshold (`grade_thresholds_um`; 0.05-0.25
     um, small compared with the smallest features that pair is used for), the peak ratio is at least
     1.3, and at least one independent check agrees.
   - **usable:** the budget is below the looser threshold (0.25-1.5 um).
   - **unreliable:** otherwise.
   - Grades were confirmed or overridden only after looking at the figures. Each override carries a
     written justification.

## Results

`dx, dy` is the measured position minus the nominal position, at the source center, in um. For
affine and similarity pairs the full matrix is in `transforms.json`.
- **budget:** the radial pixelwise 1-sigma error.
- **local rms / p90:** the tile residuals after the model.
- **ratio:** the peak ratio.
- **checks:** the number of independent checks that agree.

| sample | pair (src -> dst) | model | dx | dy | sigma x / y | local rms / p90 | budget | ratio | checks | rotation / sx / sy / shear | grade |
|---|---|---|---|---|---|---|---|---|---|---|---|
| brass | bsd_comp -> se | translation | -0.046 | +0.012 | 0.007 / 0.007 | 0.012 / 0.019 | 0.016 | 9.17 | 2 | - | good |
| brass | afm_trace -> se | affine | +10.291 | -6.257 | 0.034 / 0.025 | 0.071 / 0.105 | 0.083 | 2.75 | 1 (+MI, SIFT) | -0.06° / 1.0175 / 1.0055 / -0.0285 | good |
| brass | afm_retrace -> afm_trace | translation | +0.151 | -0.001 | 0.012 / 0.012 | 0.009 / 0.015 | 0.019 | 10.56 | 1 | - | good |
| brass | afm_retrace -> se (direct, closure check only) | translation | +10.476 | -6.255 | 0.058 / 0.021 | 0.199 / 0.299 | 0.208 | 3.27 | 1 | - | good |
| brass | EDS total counts -> se | translation | +3.984 | +2.225 | 0.560 / 0.148 | - | 0.580 | 3.02 | 5 | - | usable |
| polymer | fine bsd_composition -> se_7p5kV | translation | +0.429 | -0.145 | 0.195 / 0.086 | 0.100 / 0.157 | 0.235 | 7.78 | 4 | - | usable |
| polymer | fine se_15kV -> se_7p5kV | affine | +7.810 | +4.011 | 0.034 / 0.055 | 0.076 / 0.128 | 0.100 | 4.81 | 2 | -0.81° / 1.0052 / 1.0174 / +0.0071 | usable |
| polymer | fine afm_topography_trace -> SEM | translation | +3.079 | -4.016 | 0.222 / 0.085 | 0.255 / 0.361 | 0.349 | 3.00 | 2 | - | usable |
| polymer | fine afm retrace -> trace | translation | +0.257 | +0.003 | 0.020 / 0.012 | 0.056 / 0.095 | 0.061 | 4.52 | 1 | - | good |
| polymer | fine fire_stiffness_trace -> SEM | affine | +3.333 | -4.089 | 0.023 / 0.027 | 0.059 / 0.080 | 0.069 | 2.76 | 5 | -0.37° / 0.9913 / 1.0310 / +0.0103 | good |
| polymer | fine FIRE topography -> AFM topography (direct, closure check) | translation | +0.292 | -0.092 | 0.060 / 0.026 | 0.216 / 0.288 | 0.226 | 7.16 | 1 | - | usable |
| polymer | fine FIRE retrace -> trace | translation | +0.032 | +0.001 | 0.012 / 0.011 | 0.011 / 0.017 | 0.020 | 7.05 | 1 | - | good |
| polymer | fine EDS total counts -> SEM | (translation) | (+10.394) | (-1.534) | - | - | - | 1.03 | 0 | - | **unreliable** |
| polymer | broad bsd_composition -> sem_se | translation | +0.118 | -0.042 | 0.071 / 0.028 | 0.056 / 0.085 | 0.095 | 4.34 | 1 | - | good |
| polymer | broad afm_topography_trace -> sem_se | translation | +2.255 | -0.764 | 0.059 / 0.118 | 0.187 / 0.254 | 0.229 | 2.68 | 2 | - | good |
| polymer | broad FIRE stiffness -> AFM topography | translation | -0.001 | +0.023 | 0.013 / 0.013 | - | 0.019 | 6.70 | 1 | - | good |
| polymer | broad afm retrace -> trace | translation | +0.032 | -0.000 | 0.011 / 0.011 | 0.003 / 0.006 | 0.016 | 3.45 | 1 | - | good |
| wire | 60um eds_Nb -> se | affine | +1.447 | +0.659 | 0.018 / 0.016 | 0.054 / 0.079 | 0.059 | 1.93 | 3 | -0.03° / 0.9992 / 1.0108 / +0.0078 | good |
| wire | "60um" afm_topography_retrace -> se | similarity | -0.873 | -1.794 | 0.079 / 0.051 | 0.061 / 0.090 | 0.112 | 1.90 | 1 | -2.56° / 0.3323 / 0.3323 / 0 | good |
| wire | "20um" afm -> "60um" afm | similarity | -4.188 | -17.078 | 0.030 / 0.030 | 0.024 / 0.038 | 0.049 | 5.77 | 1 | 0.00° / 3.0003 / 3.0003 / 0 | good |
| wire | "20um" afm -> se | similarity | -5.062 | -18.875 | 0.071 / 0.038 | 0.060 / 0.088 | 0.101 | 2.51 | 1 | -2.56° / 0.9968 / 0.9968 / 0 | good |

**What "SEM" means in the polymer fine rows.** The AFM and FIRE rows are matched against the BSD
composition image after it has been placed into the SE 7.5 kV frame. The FIRE row's checks also match
SE 7.5 kV directly.

**Chained frames.** Retrace frames are stored as chains: the retrace-to-trace transform composed with
the trace-to-SEM transform. Their sigma and budget combine both links in quadrature. The chained
budgets are:
- brass AFM retrace: 0.085
- polymer fine AFM retrace: 0.354
- polymer FIRE retrace: 0.072
- polymer broad AFM retrace: 0.229

**Optional local correction.** It is recommended and stored for six pairs. With `local=True`, the
local rms falls as follows:

| pair | local rms without -> with (um) |
|---|---|
| brass AFM trace | 0.071 -> 0.034 |
| brass AFM retrace (direct) | 0.199 -> 0.047 |
| polymer fine AFM | 0.255 -> 0.183 |
| polymer fine AFM retrace | 0.056 -> 0.041 |
| polymer broad AFM | 0.187 -> 0.136 |
| wire AFM (either file) | 0.061 -> 0.043 |

The LOO numbers are in the json.

### Offsets from nominal stage coordinates (|dx, dy| at the source center)

| pair | offset from nominal (um) |
|---|---|
| brass BSD -> SE | 0.048 |
| brass AFM trace -> SE | 12.04 |
| brass EDS -> SE | 4.56 |
| polymer fine BSD -> SE 7.5 | 0.45 |
| polymer SE 15 kV -> SE 7.5 kV | 8.78 (nominal says 0.1) |
| polymer fine AFM -> SE | 5.06 |
| polymer fine FIRE -> SE | 5.28 |
| polymer fine FIRE -> AFM | 0.31 |
| polymer broad BSD -> SE | 0.13 |
| polymer broad AFM -> SE | 2.38 |
| wire EDS -> SE | 1.59 |
| wire "60um" AFM -> SE | 2.00 at the center; the corners are about 20 um off because of the 3x scale error |
| wire "20um" AFM -> SE | 19.54 |

### Comparison with the vendor's brass landmark

The vendor anchors AFM pixel (280, 70) to SE pixel (360, 270), which is a shift of (8.434, -5.480) um.
At that AFM pixel our affine gives (10.555, -6.306) um. The vendor placement is therefore off by
(-2.121, +0.826) um at the landmark and (-1.856, +0.777) um at the AFM center.

The evidence is in `brass_afm_trace_to_se_zoom.png` and `brass_afm_trace_to_se_zoom2.png`. AFM feature
contours sit on the SE inclusion and on both scratch families with our transform. With the vendor
transform they miss by about 2 um.

The vendor's own stage-coordinate check in `registration_assessment.json` (no fitted shift) is
consistent with this. It reports NCC -0.013, and its ±1.5 um search found nothing, because the true
AFM offset from stage coordinates is 12.0 um.

The vendor's `vendor_eds_*_on_se` products use nominal coordinates, so they inherit the 4.6 um EDS
offset. `registered()` corrects them through the `eds` frame.

## Per-pair notes

### Brass

- **BSD -> SE.** The two share an acquisition timestamp, yet they differ by -0.046 um in x (1.7 SE
  pixels) with almost no y offset. This is consistent with a detector signal delay along the fast
  scan. It does not matter at AFM or EDS resolution, but it does at SE pixel level.
- **AFM -> SE.** The affine model beat translation on held-out tiles (0.226 vs 0.275 um cv rms). The
  AFM's lateral calibration is off:
  - x scale 1.0175, meaning the AFM image is 1.75 % too small in x
  - y scale 1.0055
  - shear term `A[0,1]` = -0.028, so x drifts by about 0.66 um over the 24 um slow-scan height

  These are typical piezo scanner errors. The local-shift map
  (`brass_afm_trace_to_se_local_shifts.png`) shows a smooth extra 0.1-0.13 um distortion. A curvature
  rotation/flip test during development confirmed the orientation: the identity orientation is the
  only one with a clear peak. Mutual information agrees within its 0.1 um grid. SIFT, with only 6
  inliers, agrees within 0.09 um and independently finds scale 1.016.
- **AFM retrace -> trace.** +0.151 um in x (3 AFM pixels), with 0.009 um residual. This is classic
  trace/retrace feedback lag. The direct retrace -> SE fit closes the chain to 0.013 um rms.
- **EDS -> SE (usable).** The 90x90 EDS map (0.444 um pixels) has one strong feature, the dark
  inclusion, which is a pit. Its X-ray signal is partly shadowed on the side facing away from the
  detector, so its EDS footprint is not its SE footprint. Matching the EDS total counts against
  different references gives x offsets spread over 1.3 um:

  | reference | offset (dx, dy) um |
  |---|---|
  | SE | (3.19, 2.31) |
  | BSD height | (4.45, 2.12) |
  | BSD composition | (4.22, 2.28) |
  | registered AFM height | (4.07, 2.19) |

  The published value is their mean (3.984, 2.225), with sigma_x 0.56 (about 1.3 EDS pixels). The
  ~4 um offset from nominal is certain. The sub-EDS-pixel placement is not. The tabulated sigma_y
  (0.148 um) is the spread of these four references only; the independent check's threshold and NCC
  spread gives about 0.3 um (verification.md row 12), so quote sigma_y ≈ 0.3 um.

  Element maps give similar results:
  - L-lines: (3.23, 2.32)
  - Cu+Zn: (3.29, 2.37)
  - Cu alone: (3.12, 1.90)
  - Zn alone: false match (peak ratio 1.27)

### Polymer

- **Fine BSD -> SE 7.5 kV (usable).** The BSD (Region 8) and SE 7.5 kV (Region 7) are separate
  acquisitions, not one raster. The measured offset depends on the feature class:
  - **Dark round domains** (raw intensity, LN intensity, 163 domain centroids): (+0.43, -0.14). The
    centroids agree to within 0.03 um.
  - **Bright particles** (83 centroids): offset 0.23 um smaller in x.
  - **Gradient magnitude:** (+0.12, -0.01).

  The likely cause is that relief features are shaded differently by the quadrant BSD than by the SE
  detector. The published value follows the domains (the feature of interest). sigma_x 0.195 covers
  the disagreement.
- **SE 15 kV -> SE 7.5 kV (usable, budget 0.100 um, at the good/usable boundary).** The frames are
  not 0.1 um apart as the stage coordinates say. They differ by (+7.81, +4.01) um, with a -0.81°
  rotation and a 0.5 % / 1.7 % (x/y) magnification difference. The affine model cut the held-out
  error from 0.445 to 0.171 um.
  - A beam-energy change alters objective-lens excitation and hence image rotation and magnification,
    so the rotation is physically expected.
  - The anisotropic scale may include drift during the slow 15 kV frame. This is not verified.
  - 82 dark-domain centroids confirm the fit to (0.044, -0.072) um.
- **Fine AFM topography -> SEM (usable).** This is the weakest of the AFM pairs: local rms 0.255 um.
  The tile map (`polymer_fine_afm_trace_to_se7p5_local_shifts.png`) shows coherent 0.3-0.4 um
  displacements in the bottom (late) rows, where the topography also shows streaks and tip-shadow
  artifacts (`..._zoom_bottom.png`).
  - The local field reduces the rms to 0.183 um. Use `local=True` for pixelwise work.
  - Height vs composition intensity does not register (peak ratio 1.12). Domains are not consistently
    raised or sunken. Their rims are what the AFM sees.
  - SIFT found only 2 inliers.
- **Fine FIRE stiffness -> SEM (good).** This is the best polymer pair:
  - soft domains map one-to-one onto dark SE/BSD domains (`polymer_fine_fire_trace_to_se7p5_zoom.png`)
  - 5 independent checks agree, including 53 domain-centroid pairs at (0.004, -0.015) um
  - the y scale is 3.1 % off (1.0310), x scale 0.9913, rotation -0.37°

  **FIRE and topography are separate fine-field scans.** FIRE comes from Region 6 and AFM topography
  from Region 5, so they need separate transforms. FIRE-to-AFM directly gives (+0.292, -0.092) and
  closes against the SEM route to 0.29 um rms (max 0.51 um). That mismatch is mostly the AFM scan's
  own distortion.
- **Fine EDS (unreliable).** The best peak is barely above the runner-up (ratio 1.03), and the four
  representations land 10-20 um apart:

  | representation | best match (dx, dy) um |
  |---|---|
  | total counts vs BSD | (+10.39, -1.53) |
  | total counts vs SE | (+7.42, -14.65) |
  | Si K | (-4.59, +14.88) |
  | C K | (+10.26, -5.05) |

  The 90x90 map at 0.5 s/pixel has no registrable contrast at this domain size. No transform is
  published. Use nominal coordinates only with the stated ±10 um uncertainty, or not at all.
- **Broad field (all good).**
  - BSD -> SE: (+0.118, -0.042).
  - AFM -> SE: (+2.255, -0.764). FIRE stiffness agrees at (+2.21, -0.65), as does a match against
    BSD gradients.
  - FIRE and AFM topography in the broad field are the same scan (Region 4). The measured offset is
    (-0.001, +0.023) um.
  - **A false match the method rejects.** Raw AFM height vs BSD composition gives a confident-looking
    NCC 0.78 at (-18.97, -7.66) um, but with peak ratio 1.66 and no support from any other
    representation. It is driven by the film boundary.

### Wire

- **EDS (1000 px) -> SE (4000 px, searched at 2x2 binning, 30 nm).** Affine, with a 1.1 % y scale
  (1.0108). Held-out error fell from 0.312 (translation) to 0.102 um. Nb, Nb-LN, Sn and inverted Cu all
  agree within 0.015 um, and 121/121 tiles register. The peak ratio is modest (1.93) because the
  filament pattern is quasi-periodic. The tiles and the three elements remove the ambiguity.
- **AFM, two files, one scan.**
  - **"60um" file.** `60um/afm_topography_retrace` has exactly the SE field's 60 um extent. At that
    scale it matches the SE nowhere: best NCC 0.123.
  - **Scale scan** (`wire_afm60file_scale_scan.png`). NCC peaks sharply at scale 0.333 (NCC 0.488).
    The fitted similarity gives scale 0.3323 and a -2.56° rotation, so the scan is about 20 um wide.
  - **"20um" file.** `20um/afm_topography_retrace` correlates 0.889 pixel-for-pixel with the "60um"
    file. A 3.0003x scale maps it onto that file with 0.024 um residual, so the two files hold the
    same scan. The only visible difference is line-by-line leveling: horizontal color bands in
    `wire_afm20file_to_afm60file_overlay.png`.
  - **Positions.** The "20um" file's size is right (scale 0.9968 against SE), but its stage position
    is 19.5 um off. Both routes put the scan center at (-5.63, -38.60) in SE coordinates; the direct
    and chained transforms close to 0.003 um rms.
  - Both files are registered (frames `60um_afm`, `20um_afm`). Use `registered()`; never trust either
    extent.
- **700 um -> 60 um (speculative, not established).** The 60 um Nb map was template-matched inside
  the 700 um Nb map at 0.7 um/px. The best NCC is 0.174 with peak ratio 1.001: the filament-bundle
  pattern repeats, and no location is preferred. The result is in `transforms.json` under
  `speculative_700um`, labeled as such.

## What failed or is limited

- **Polymer fine EDS:** no transform (see above).
- **Brass EDS rests on a single landmark** whose X-ray shadow biases it. It is accurate to about 1
  EDS pixel, not better.
- **Contrast-dependent offset in the polymer fine BSD vs SE.** About 0.3 um depending on the
  features matched. Anyone comparing BSD and SE edges pixel by pixel there should expect it.
- **Polymer fine AFM topography distortion:** 0.26 um rms, or 0.18 um with the local field. No
  global model removes it.
- **SIFT** was useful only for brass AFM (6 inliers). Cross-modal keypoints are too few elsewhere.
- **`registered()` does not model per-pixel errors.** It applies a global affine, plus the optional
  smooth local field. Errors finer than the tile spacing (2-7.5 um) remain inside the stated
  residual.

## Open questions

1. **Polymer BSD vs SE.** Is the bright-particle vs dark-domain offset (about 0.23 um) physical
   (detector shading of relief) or an artifact of the two separate acquisitions? A same-raster BSD/SE
   pair of this film would settle it.
2. **Brass EDS.** The EDS detector azimuth would let the X-ray shadow be modeled and the inclusion
   bias corrected. Alternatively, a higher-resolution EDS map with a second landmark would remove the
   dependence on one feature.
3. **SE 15 kV vs 7.5 kV.** Does the acquisition metadata record a scan-rotation setting? If it does,
   is the -0.81° rotation the uncompensated lens rotation?
4. **Wire AFM.** Can the sponsor confirm that both AFM files are one 20 um scan, and say where the
   "60um" AFM extent came from?
5. **AFM lateral calibration.** The fitted AFM scale errors (brass x +1.75 %, polymer FIRE y +3.1 %)
   are lateral only. Should they be fed back into the AFM analysis, for example for domain sizes
   measured from AFM?

## Figures (`outputs/registration/`)

- **`<pair>_overlay.png`.**
  - Panels for nominal placement, vendor placement (brass AFM only) and measured placement. In the
    composites the reference is magenta and the moved channel green; gray/white/black means the two
    agree.
  - A checkerboard panel.
  - The coarse NCC surface, with the measured peak and the runner-up.
- **`<pair>_local_shifts.png`.** Three panels:
  - tile residuals after the model. Tiles rejected by the robust fit are red arrows; tiles that failed
    to register are red x.
  - raw tile shifts minus the center shift
  - a histogram of residual magnitude. The inlier statistics in its title are the json's
    `residual_local_shift`.
- **`<pair>_zoom*.png`.** A reference crop, the moved channel, and contours of the moved channel's
  dark/bright features (red/cyan) drawn on the reference, for the measured placement and for
  nominal/vendor. A shared yellow 1-2 um grid makes small offsets easy to read.
- **`wire_afm60file_scale_scan.png`.** Best NCC against assumed AFM scale.
