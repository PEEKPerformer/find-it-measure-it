# Task 2: surface height from the four BSD quadrants, checked against AFM

## Verification status (docs/findings/verification.md rows 30-43, 54; response in verification_response.md)

- **Confirmed:** polarity; vendor "µm" factors; pit 388 nm on the BSD grid; thickness gauge (offset-corrected only).
- **With caveat:** brass agreement, gain and fusion rest on the pit; every field now has rows without its dominant feature.
- **Overturned:** brass fusion "4× less AFM time" (§2.7); z-scale bracket was inverted, now k ∈ [1.00, 1.37] / [1.00, 1.08] / [1.00, 1.25].
- **Changed:** leak correction off by an AFM-free rule; gains 1.75 / 3.82 / 1.69, σ 21 / 21 / 39 % (was 14 / 21 / 48 %).

## 1. Results table

How to read it.

- Each entry is **r / RMSE (nm)** against the AFM on the **held-out half**. The gain and a plane
  (offset + two tilts) were fitted on the other half of the AFM footprint, and nothing was fitted on
  the half being scored. There are 4 folds (fit left / score right, right/left, top/bottom,
  bottom/top) and the entries are fold means.
- **strict**: the offset and tilt fitted on one half are extrapolated to the other half.
- **plane-free**: same gain, but a best plane is removed from AFM and prediction on the scored half.
  The AFM's offset and tilt are leveling conventions, not surface properties, so this column is the
  fairer overall number.
- **Bands** are lateral wavelengths in um. "0.5-2" means features roughly 0.25-1 um across.
  The ">8" band is the slow, field-scale shape.
- **AFM ceiling**: how well the AFM agrees with itself. It is computed from the difference between
  the forward and backward passes of the same scan line (trace/retrace), on the same pixels and
  bands. No method can be expected to beat it.
- **flat**: predicting a flat surface. Its RMSE is simply the AFM relief in that band.
- Registration uncertainty was propagated by re-scoring under 12 random shift/warp draws. The spread
  is small next to the fold-to-fold spread: r std ≤ 0.015 and RMSE std ≤ 1.0 nm on the three FIRE /
  brass references, and r std ≤ 0.055 on polymer-fine contact.

**Brass main** (contact AFM, 569 948 px)

| method | strict | plane-free | 0.1-0.5 | 0.5-2 | 2-8 | >8 |
|---|---|---|---|---|---|---|
| AFM ceiling | 0.97 / 2.5 | 0.97 / 2.5 | 0.97 / 0.38 | 0.99 / 0.42 | 0.99 / 0.58 | 0.93 / 1.96 |
| flat (AFM relief) | – / 17.6 | – / 12.0 | – / 1.7 | – / 2.7 | – / 7.3 | – / 12.5 |
| BSD Poisson (default) | 0.57 / 15.9 | 0.77 / 7.0 | 0.32 / 1.6 | 0.69 / 2.0 | 0.91 / 3.3 | 0.32 / 13.9 |
| BSD Poisson + leak corr. | 0.58 / 16.2 | 0.76 / 7.1 | 0.32 / 1.6 | 0.69 / 2.0 | 0.91 / 3.4 | 0.34 / 14.2 |
| BSD Frankot-Chellappa | 0.45 / 17.3 | 0.74 / 7.6 | 0.32 / 1.6 | 0.69 / 2.0 | 0.90 / 3.7 | 0.11 / 15.0 |
| vendor saved height | 0.65 / 10.8 | 0.83 / 6.0 | 0.32 / 1.6 | 0.69 / 1.9 | 0.91 / 2.7 | 0.45 / 9.0 |
| SE intensity | 0.25 / 17.5 | 0.26 / 12.1 | 0.32 / 1.9 | 0.52 / 2.5 | 0.48 / 7.0 | 0.09 / 12.4 |
| BSD sum | 0.13 / 17.6 | 0.16 / 12.1 | 0.25 / 1.8 | 0.37 / 2.5 | 0.36 / 7.2 | −0.20 / 12.5 |
| BSD Poisson + sum (2 gains) | 0.58 / 15.8 | 0.77 / 6.9 | 0.35 / 1.6 | 0.68 / 2.0 | 0.91 / 3.3 | 0.32 / 13.8 |
| *without the pit* (553 308 px; pit + 1 µm excluded, 3.2 % of the overlap) | | | | | | |
| flat (AFM relief) | – / 11.5 | – / 6.7 | – / 1.7 | – / 2.4 | – / 2.4 | – / 9.6 |
| BSD Poisson | 0.31 / 14.6 | 0.57 / 5.6 | 0.31 / 1.6 | 0.64 / 2.0 | **0.75 / 1.7** | 0.10 / 13.3 |
| BSD Frankot-Chellappa | 0.14 / 14.9 | 0.52 / 6.1 | 0.31 / 1.6 | 0.64 / 2.0 | 0.73 / 1.8 | −0.19 / 13.6 |
| vendor saved height | 0.43 / 9.4 | 0.67 / 5.2 | 0.31 / 1.6 | 0.64 / 1.9 | 0.77 / 1.6 | 0.21 / 8.0 |

Without the pit, the brass 2-8 µm agreement drops from r = 0.91 to 0.75 and the AFM relief in that
band from 7.3 to 2.4 nm, so the BSD's 1.7 nm error there is 70 % of the relief, not 45 %. The
independent check, with its own Frankot-Chellappa reconstruction and plain (not held-out)
correlations, finds 2-8 µm r = 0.58-0.66 without the pit (verification.md row 31). Either way, the
pit carries most of the brass result.

**Polymer fine** (FIRE topography, 279 761 px)

| method | strict | plane-free | 0.1-0.5 | 0.5-2 | 2-8 | >8 |
|---|---|---|---|---|---|---|
| AFM ceiling | 0.99 / 1.3 | 0.99 / 1.3 | 0.80 / 0.55 | 1.00 / 0.37 | 1.00 / 0.30 | 0.95 / 0.71 |
| flat (AFM relief) | – / 10.6 | – / 9.4 | – / 0.9 | – / 5.0 | – / 4.8 | – / 4.9 |
| BSD Poisson (default) | 0.63 / 12.4 | 0.73 / 6.6 | 0.09 / 1.2 | 0.81 / 3.4 | 0.87 / 2.7 | 0.56 / 10.3 |
| BSD Poisson + leak corr. | 0.63 / 12.2 | 0.74 / 6.5 | 0.09 / 1.2 | 0.81 / 3.3 | 0.88 / 2.6 | 0.49 / 10.1 |
| BSD Frankot-Chellappa | 0.62 / 12.6 | 0.71 / 6.7 | 0.08 / 1.3 | 0.81 / 3.4 | 0.87 / 2.8 | 0.57 / 10.4 |
| vendor saved height | 0.53 / 12.7 | 0.73 / 6.7 | 0.08 / 1.4 | 0.81 / 3.2 | 0.87 / 2.6 | −0.24 / 10.7 |
| SE intensity (gain < 0) | 0.32 / 10.1 | 0.32 / 9.0 | 0.01 / 1.9 | 0.40 / 4.7 | 0.79 / 4.3 | 0.37 / 4.7 |
| BSD sum (gain < 0) | 0.53 / 9.3 | 0.54 / 8.0 | 0.02 / 2.3 | 0.82 / 3.9 | 0.94 / 3.2 | 0.35 / 4.7 |
| BSD Poisson + sum (2 gains) | 0.69 / 10.3 | 0.76 / 6.3 | 0.06 / 1.6 | 0.83 / 3.2 | 0.91 / 2.4 | 0.63 / 8.0 |
| BSD Poisson leak-corr. + sum (2 gains) | 0.70 / 10.2 | 0.77 / 6.2 | 0.07 / 1.5 | 0.83 / 3.2 | 0.91 / 2.3 | 0.58 / 7.9 |
| *without the tall particles* (225 437 px; objects > 60 nm + 0.5 µm excluded, 19.4 % of the overlap) | | | | | | |
| flat (AFM relief) | – / 9.8 | – / 7.5 | – / 0.9 | – / 3.0 | – / 4.2 | – / 6.2 |
| BSD Poisson | 0.66 / 9.3 | 0.72 / 5.2 | 0.09 / 1.0 | 0.79 / 2.0 | **0.87 / 2.5** | 0.70 / 7.6 |
| vendor saved height | 0.44 / 11.6 | 0.71 / 5.4 | 0.09 / 1.2 | 0.78 / 2.0 | 0.87 / 2.4 | −0.27 / 10.2 |

On polymer fine the result does not depend on the tall particles: 2-8 µm r = 0.87 with and without
them.

**Polymer fine, contact-mode AFM as the reference** (238 177 px; second reference for the same field)

| method | strict | plane-free | 0.1-0.5 | 0.5-2 | 2-8 | >8 |
|---|---|---|---|---|---|---|
| AFM ceiling | 0.89 / 3.0 | 0.89 / 3.0 | 0.81 / 0.70 | 0.89 / 1.69 | 0.92 / 1.00 | 0.89 / 0.95 |
| flat (AFM relief) | – / 7.2 | – / 6.7 | – / 1.2 | – / 4.0 | – / 2.7 | – / 2.4 |
| BSD Poisson | 0.37 / 7.8 | 0.38 / 6.5 | 0.15 / 1.2 | 0.30 / 3.9 | 0.57 / 2.4 | 0.55 / 4.0 |
| vendor saved height | 0.26 / 7.9 | 0.35 / 6.5 | 0.15 / 1.2 | 0.30 / 3.9 | 0.55 / 2.5 | −0.26 / 4.1 |
| BSD Poisson leak-corr. + sum (2 gains) | 0.38 / 7.4 | 0.39 / 6.5 | 0.13 / 1.3 | 0.31 / 3.9 | 0.56 / 2.5 | 0.52 / 3.4 |

**Polymer broad** (FIRE topography, 359 418 px)

| method | strict | plane-free | 0.1-0.5 | 0.5-2 | 2-8 | >8 |
|---|---|---|---|---|---|---|
| AFM ceiling | 1.00 / 2.4 | 1.00 / 2.4 | 0.98 / 0.34 | 1.00 / 0.27 | 1.00 / 0.70 | 0.99 / 1.83 |
| flat (AFM relief) | – / 116.0 | – / 44.3 | – / 2.0 | – / 4.9 | – / 14.2 | – / 108.3 |
| BSD Poisson (default) | 0.92 / 43.6 | 0.79 / 23.8 | 0.09 / 2.1 | 0.67 / 3.7 | 0.79 / 9.3 | 0.95 / 37.7 |
| BSD Poisson + leak corr. | 0.62 / 36.2 | 0.84 / 18.8 | 0.09 / 2.2 | 0.68 / 3.6 | 0.85 / 8.3 | 0.53 / 30.6 |
| BSD Frankot-Chellappa | 0.78 / 62.8 | 0.70 / 28.6 | 0.07 / 2.0 | 0.65 / 4.0 | 0.66 / 10.9 | 0.81 / 56.3 |
| vendor saved height | 0.74 / 75.7 | 0.64 / 32.7 | 0.08 / 2.0 | 0.62 / 4.2 | 0.64 / 11.3 | 0.76 / 69.2 |
| SE intensity (gain < 0) | 0.67 / 62.5 | 0.69 / 43.7 | 0.02 / 9.7 | 0.41 / 5.7 | 0.86 / 10.3 | 0.74 / 49.9 |
| BSD sum (gain < 0) | 0.70 / 56.0 | 0.71 / 39.0 | 0.03 / 6.0 | 0.75 / 3.8 | 0.97 / 8.5 | 0.85 / 45.1 |
| BSD Poisson + sum (2 gains) | 0.79 / 34.0 | 0.75 / 23.3 | 0.06 / 4.1 | 0.76 / 3.3 | 0.91 / 7.0 | 0.95 / 25.7 |
| BSD Poisson leak-corr. + sum (2 gains) | 0.73 / 26.8 | 0.78 / 18.8 | 0.07 / 3.8 | 0.76 / 3.2 | 0.93 / 6.6 | 0.72 / 19.6 |
| *without the raised region* (315 854 px; region + 1 µm excluded, 12.7 % of the overlap) | | | | | | |
| flat (AFM relief) | – / 19.3 | – / 16.3 | – / 2.0 | – / 4.2 | – / 8.4 | – / 12.2 |
| BSD Poisson | 0.68 / 26.7 | 0.57 / 17.2 | 0.06 / 2.1 | 0.62 / 3.6 | **0.71 / 7.0** | 0.76 / 21.7 |
| vendor saved height | 0.51 / 35.0 | 0.43 / 19.8 | 0.05 / 2.0 | 0.56 / 4.0 | 0.54 / 8.1 | 0.64 / 29.4 |

Without its raised region (the 260 nm step), polymer broad keeps r = 0.71 at 2-8 µm but its
plane-free r falls from 0.79 to 0.57, and the BSD's >8 µm skill there (r 0.95) was the step.

"Default" marks the leak-correction setting used for calibration and everything downstream:
**off on every field**, by `fimi.calibrate.LEAK_CORRECTION_RULE`, which uses no AFM (correct only
where the sum contrast is compositional and the fit removes at least half the slope curl; polymer
fails the first test, and at the 8 px reconstruction scale all three fields fail the second:
5 % / 36 % / 10 % curl reduction). Earlier versions chose the setting per field by this table's
held-out strict RMSE, which used AFM and leaked it into the planner's retrospective
(verification.md row 47). That AFM choice would still prefer leak correction on both polymer
fields (`outputs/task2/parts/leak_choice.json`). On broad the rule costs strict RMSE (43.6 vs
36.2 nm) and plane-free RMSE (23.8 vs 18.8 nm), but keeps the >8 µm band (r 0.95 vs 0.53).

Figures: `q2_agreement_bands.png` (this table as bars with registration error bars) and
`q2_maps_<sample>_<field>.png` (AFM, BSD, vendor, and their differences on the AFM footprint).

### The answers in brief

1. **Polarity is +1 on every field.** Bumps reconstruct as bumps.
2. **Agreement depends on feature size, and on brass mostly on one feature.**
   - The BSD reconstruction is good for features about 0.25-4 um across (0.5-8 um bands), with
     r = 0.67-0.91 with the default settings.
   - Each field has one dominant feature. Without it, the 2-8 um r is 0.75 on brass (0.91 with the
     400 nm pit), 0.87 on polymer fine (unchanged without the tall particles) and 0.71 on polymer
     broad (0.79 with the raised region). The brass number rests on the pit.
   - It has no skill below 0.5 um (r = 0.07-0.32).
   - It is unreliable for the field-scale shape (>8 um). On polymer fine it is worse than assuming
     a flat surface.
   - Errors are 3-10 times the AFM's own repeatability overall (plane-free; 10× on broad with the
     default no-leak setting), and 5-14 times within the 0.5-8 um bands.
   - Our reconstruction beats the vendor's on the polymer, most clearly on broad (plane-free
     23.8 vs 32.7 nm). The vendor's beats ours on brass (6.0 vs 7.0 nm), because its background
     removal suppresses our long-wavelength drift.
3. **Absolute scale needs AFM.**
   - The vendor "um" are off by 0.78× (brass), 1.78× (polymer fine) and 0.50× (polymer broad).
   - Our fitted gains differ from the detector-model prior by 0.76×, 1.71× and 0.76×; without
     each field's dominant feature by 0.62×, 1.54× and 1.07×.
   - The brass and polymer-broad gains agree to 1 % (gain/prior 0.761 and 0.758) and transfer to
     each other at no cost. Without the dominant features they differ by 1.7× (0.62 vs 1.07), so
     that agreement is not robust. Nothing transfers to or from polymer fine.
4. **Features.**
   - The brass pit depth is right to within about 12 % with a gain fitted away from the pit (343 vs
     388 nm on the BSD grid; the canonical AFM depth is 405 ± 10 nm, afm.md). Shadowing does not
     break it.
   - The 0.12-um scratches are invisible to the BSD.
   - Polymer domains come out at 0.80× and tall particles at 0.64× their AFM height.
   - The broad-field "mound" is real relief, not composition leak; its size is in section 2.4.
5. **The error model is calibrated on average but ranks pixels only weakly.**
6. **A few AFM lines are worth something on the polymer; on brass the benefit is not established.**
   - 8 AFM lines (16-32 s of AFM time) fused with the BSD cut the BSD-only error by 1.4-3.4×.
   - At the same line count, the lines alone are 1.6× worse on both polymer fields (1.59× on fine
     without the tall particles, 1.27× on broad without the raised region).
   - On brass the 2.0× benefit comes from the pit. Without it our implementation gives 1.24× and the
     independent implementation none (verification.md row 39). The earlier "4× less AFM time on
     brass" headline is withdrawn.
   - Placing lines uniformly beats placing them where the error model predicts the largest error.
7. **Unexpected.** In the polymer film on Si, the BSD **sum** image is a film-thickness gauge:
   about 6 nm of height per 1 % darkening of the offset-corrected sum contrast, the same in both
   polymer fields, and still −5.4 / −5.7 nm per 1 % without each field's dominant feature
   (section 2.6). Without the 0.048 dark-offset correction the coefficient is −8.6 / −9.6.

## 2. Findings in detail

### 2.1 Polarity (Q1)

The gain is the AFM nm per nm of BSD height, fitted with a plane. All fold gains and in-sample gains
are positive:

| reference | BSD Poisson | BSD FC | vendor |
|---|---|---|---|
| brass main | 1.42 (folds 1.01-1.67) | 1.32 (0.88-1.61) | 0.63 (0.53-0.71) |
| polymer fine, FIRE | 2.05 (2.30-2.73) | 1.94 (2.19-2.63) | 1.18 (1.12-1.65) |
| polymer fine, contact | 0.85 (0.24-1.48) | 0.81 (0.22-1.43) | 0.44 (0.14-0.77) |
| polymer broad | 1.74 (1.34-2.49) | 1.35 (0.69-1.54) | 0.54 (0.22-0.55) |

These are broadband in-sample gains, with the fold range in parentheses. The sign convention of
`fimi.bsd` (vendor azimuth table) is therefore correct on all three fields and with both AFM
modes. Figure: `q1_q3_gains.png`, panel 1.

### 2.2 Agreement (Q2)

- **Where the BSD carries information.**
  - The 0.5-2 and 2-8 um bands give r = 0.67-0.91 on the FIRE / brass references.
  - Every BSD-slope method is equivalent there: Poisson, Frankot-Chellappa, leak-corrected or not,
    and the vendor's.
  - RMSE in these bands is 2.0-9.3 nm. The AFM relief there is 2.7-14.2 nm.
  - On brass this band is carried by the pit (§1: 2-8 um r 0.91 → 0.75 without it).
- **Below 0.5 um there is little or no skill.** r = 0.32 on brass and 0.07-0.09 on the polymer.
  - The BSD-reconstructed height has less relief than the AFM in this band.
  - The likely causes are the beam interaction volume (Kanaya-Okayama range 0.95 um in brass at
    15 kV and about 2 um in the polymers at 7.5 kV; `docs/literature.md`) and the smoothing
    implicit in slope integration.
- **Above 8 um the BSD is the weakest part.**
  - Brass: r = 0.32, RMSE 13.9 nm against 12.5 nm AFM relief.
  - Polymer fine: r 0.49-0.56, RMSE 10.1-10.3 nm against only 4.9 nm relief. The reconstruction
    has a bowl-shaped field-scale component that the AFM does not see (`q5_trust_maps.png`, top
    middle). The vendor's height is anti-correlated with the AFM in this band (r = −0.24).
  - Polymer broad is the exception (r = 0.95, default setting) because its raised-region step
    dominates the shape there (283 nm on the BSD grid; canonical 260 ± 30 nm, afm.md). Without that
    region, >8 um r = 0.76.
- **Plane-free RMSE**:

  | field | ours | vendor | flat |
  |---|---|---|---|
  | brass | 7.0 nm | 6.0 nm | 12.0 nm |
  | polymer fine | 6.5 nm | 6.7 nm | 9.4 nm |
  | polymer broad | 23.8 nm (18.8 with leak correction) | 32.7 nm | 44.3 nm |

- **Leak correction** helps only on the polymer fields, and only on average. On broad, two folds
  (the fits made on the halves that hold the BSD-dark region) lose the >8 um band: r = 0.53 mean
  against 0.95 without correction. Section 2.6 explains why: in the polymer the "composition"
  contrast is partly real topography. It is now off on every field by an AFM-free rule (§1).
- **SE intensity and the BSD sum** carry no height information on brass. On the polymer they carry
  a lot (r = 0.94-0.97 at 2-8 um, negative gain), which leads to section 2.6.
- **Contact-mode reference on polymer fine.** Agreement is poor, r ≤ 0.57 in every band. The AFM
  modes themselves disagree on this field: contact mode shows the domains at least 2× lower than
  FIRE (per-domain p95 14.2 vs 28.5 nm here; 18-33 nm lower by other definitions, afm.md §7)
  (section 2.4). Contact-mode z scale is also the least certain (topography / z-sensor 0.98-1.17,
  correlation 0.94 only; `docs/findings/afm.md` §3.2).

### 2.3 Absolute scale and gains (Q3)

**Calibration gain.** This is the AFM-on-BSD regression in the 0.5-8 um band, where the BSD slopes
carry the signal. The reverse regression brackets the errors-in-variables bias.

| field | gain (reverse) | gain / prior 1/K | halves | rel. sigma: halves / registration / EIV / AFM z-scale / total | AFM z-scale bracket k |
|---|---|---|---|---|---|
| brass main | 1.75 (1.97) | 0.76 | 1.40-1.77 | 8 % / 2 % / 6 % / 18 % / **21 %** | 1.00-1.37 |
| polymer fine | 3.82 (5.17) | 1.71 | 3.35-4.19 | 10 % / 1 % / 18 % / 4 % / **21 %** | 1.00-1.08 |
| polymer broad | 1.69 (2.61) | 0.76 | 1.60-2.64 | 24 % / 2 % / 27 % / 13 % / **39 %** | 1.00-1.25 |
| *without the dominant feature* | | | | | |
| brass, without the pit | 1.42 (2.75) | 0.62 | 1.40-1.43 | band r 0.72 (0.94 with the pit) | |
| polymer fine, without the tall particles | 3.43 (4.62) | 1.54 | 2.92-3.90 | band r 0.86 (0.86) | |
| polymer broad, without the raised region | 2.39 (5.58) | 1.07 | 1.63-2.84 | band r 0.65 (0.81) | |

These are the single source of the gains and their sigmas: `outputs/task2/summary.json`
`calibration`, read by `fimi.calibrate.gain_record`, which `fimi.features` and `fimi.planner` call.
Both raise `CalibrationMissing` if the record is absent, so they can no longer run with a fallback
sigma before this script (verification.md problem 14).

- The prior 1/K is the Lambertian detector constant from the saved geometry: 2.30 for brass and
  2.23 for the polymer.
- **The AFM z-scale bracket** (`fimi.calibrate.afm_z_scale_bracket`, from
  `outputs/afm/summary.json` `z_scale_check`) is the factor k by which the true heights may differ
  from the AFM topography channel. The topography reads 20-27 % (brass), about 20 % (broad) and
  3-8 % (FIRE fine) below the z-sensor (afm.md §3.2). If the z-sensor is right, k = 1/ratio > 1,
  so k ∈ [1.00, 1/ratio]. The earlier column (0.81-1.00 / 1.00-1.12 / 0.79-1.00) had the direction
  inverted (verification.md row 43). k enters the gain σ as ± half the bracket width; that raised
  the brass σ from 14 % to 21 %. Gains are quoted in topography-channel units; if the z-sensor is
  right, multiply by k.
- The brass and broad sigmas are dominated by the z-scale and by the fold spread (broad halves
  1.60-2.64). Gain σ before → after this revision: brass 14 → 21 %, fine 21 → 21 %, broad 48 → 39 %
  (the broad drop is because the leak-corrected reconstruction, whose half-field gains ranged
  1.90-3.78, is no longer the default).
- **How far the prior is off.** Brass (−24 %) and broad (−24 %) read low; polymer fine (+71 %)
  reads high. Our own inference was that an uncalibrated 4Q-BSE height scale at 15 kV / WD 16 mm
  should be good to about 10-20 %. That figure is not a literature value: `docs/literature.md` §7.2b
  marks it as the brief's inference from [Wang2026] (5-8 %) and [Bayazid2020] (0-15 %), measured
  under other conditions (verification.md row 62). On that inference brass and broad are just outside it
  and fine is far outside it.
- **The gain depends on wavelength.**

  | field | 0.5-2 | 2-8 | >8 |
  |---|---|---|---|
  | brass | 1.70 | 1.77 | 0.44 (r 0.46) |
  | polymer fine | 4.26 | 3.44 | 0.19 (r 0.20) |
  | polymer broad | 2.26 | 1.64 | 1.29 (r 0.75) |

  A single gain is a compromise. In the 0.1-0.5 band the forward gain collapses toward 0 because
  there is no signal.

**The vendor's units.** This is the AFM nm per vendor "nm" in the same 0.5-8 um band (reverse
regression in parentheses):

| field | factor |
|---|---|
| brass | 0.78 (0.89) |
| polymer fine | 1.78 (2.41) |
| polymer broad | 0.50 (1.15; the vendor's band r is only 0.66) |

So the vendor's "um" are too large by about 1.3× on brass and up to 2× on broad, and too small by
1.8-2.4× on polymer fine. The broadband (gain + plane) factors are 0.63, 1.18 and 0.54.

**Is one gain enough within a field?** The test is a slope-space gain per material class (0.5-8 um
band, 68 % block-bootstrap interval). The blocks are now 8 um, the band's longest wavelength (they
were 2 um, shorter than the correlation length of the band-passed slopes). That leaves 4-16 blocks
per class, so the intervals are rough.

- **Brass, by EDS class.** Alpha (Cu-rich, P > 0.9) gives 1.78 [1.75-1.83]; beta (Zn-rich) gives
  2.11 [1.84-2.47]. The intervals just touch. A single gain is consistent with the data at the
  ~20 % level. Pixel-level slope correlation is modest (r = 0.66 / 0.53), so the reverse
  regressions (4.0 / 7.6) are wide.
- **Polymer fine.**
  - Soft domains plus a 0.15-um rim (FIRE stiffness): 3.48 [3.11-3.87], r = 0.79.
  - The matrix more than 0.4 um from a domain: 0.64, r = 0.23. The matrix is too flat for its
    slopes to rise above BSD noise, so **its gain cannot be measured**. It is not evidence of a
    different gain.
- **Polymer broad.**
  - BSD-dark region: 1.71 [1.67-1.74], r = 0.89, reverse 2.17 (4 blocks only).
  - BSD-bright film: 2.69 [2.42-2.89], r = 0.55, reverse 8.98.
  - These are separated: **one gain is not enough here**. The dark (thicker) region reads about
    1.6× steeper per unit of true slope than the thin film (2.69 / 1.71).
  - This is also why the half-field gains range from 1.60 to 2.64, and why removing the raised
    region raises the field gain from 1.69 to 2.39.

**Transferring a gain between fields (the Task 4 question).** The other field's gain/prior ratio
is applied with this field's prior. Scores are plane-free held-out RMSE.

| target | own gain | prior 1/K | from brass | from polymer broad | from polymer fine |
|---|---|---|---|---|---|
| brass | 6.3 nm | 8.4 (+31 % gain) | – | 6.3 (0 %) | 18.6 (+125 %) |
| polymer fine | 7.5 | 6.6 (−42 %) | 6.9 (−56 %) | 6.9 (−56 %) | – |
| polymer broad | 19.7 | 24.2 (+32 %) | 19.7 (0 %) | – | 54.6 (+126 %) |

- Brass and polymer broad exchange gains at no cost (gain/prior 0.761 vs 0.758). This agreement
  depends on the dominant features: without the pit and the raised region the two ratios are 0.62
  and 1.07, a 1.7× difference. Treat it as a coincidence of two pit/step-dominated fits, not as a
  transferable calibration.
- Polymer fine is the outlier.
  - Its own band gain is *worse* overall than the prior (7.5 vs 6.6 nm), because it also amplifies
    the spurious >8 um bowl.
  - At 2-8 um the own gain is best (2.6 vs 2.8 nm).
- Within the polymer, the two fields' gains differ by 2.3× (3.82 / 1.69; 1.4× without the dominant
  features, 3.43 / 2.39). A "polymer gain" does not exist on this evidence.

Figures: `q1_q3_gains.png` (band gains, material gains, transfer) and
`q3_polymer_thickness_contrast.png`.

### 2.4 Features (Q4)

**Brass pit.**

- **Reference depth.** The AFM depth on the BSD grid is 388 nm: ring median minus the smoothed
  minimum. The canonical depth is **405 ± 10 nm** (raw AFM, deepest point; afm.md), so the BSD-grid
  definition reads about 4 % shallower. Only 12 % of the pit's AFM pixels pass the AFM validity
  mask, because of start-transient rows and lost contact. The AFM depth therefore rests on flagged
  data.
- **BSD depth.**
  - With the gain fitted on the AFM *without* the pit (1.40): 343 nm (−12 % against 388 nm,
    −15 % against 405 nm). This is the only estimate that does not use the pit to calibrate itself.
  - With the field calibration gain: 428 nm (+10 %).
  - With the uncalibrated prior gain: 562 nm (+45 %).
  - The vendor's raw depth is 0.534 "um". Rescaled with its pit-free gain it is 344 nm.
- **Volume.** The BSD pit volume is 3.06 um³ against 3.45 um³ from the AFM (−11 %).
- **Shadowing.** It is present: 10.9 % of pit pixels carry a hard BSD flag, against 0.6 % across
  the field. It does not break the depth. The spread is the gain uncertainty: the half-field gains
  are 1.40-1.77, and 1.40 is also the gain without the pit.
- Profile: `q4_features.png`, top left.

**Brass scratches** (AFM about 9 nm deep, 0.12 um wide; 39 segments).

- Median depth: AFM 8.0 nm, BSD 1.2 nm, vendor 1.2 nm.
- BSD/AFM = 0.13 and the per-segment correlation is r = 0.20.
- The same statistic at random positions scatters by ±1.07 nm (1 sd). The BSD scratch signal is
  therefore at about one noise sd.
- **The BSD cannot measure 0.12-um scratches.** This matches the 0.1-0.5 um band result above.

**Polymer fine objects.** Height is the 95th percentile above a 3-um rolling background inside each
AFM object.

| | n | AFM (FIRE) median | BSD median (calibration gain) | BSD / AFM | vendor | per-object r |
|---|---|---|---|---|---|---|
| domains (AFM ≤ 60 nm) | 43 | 28.5 nm | 24.5 nm | 0.80 | 25.3 nm | 0.59 |
| tall particles (> 60 nm) | 14 | 115 nm | 69 nm | 0.64 | – | 0.98 |

The 28.5 nm is this table's definition (per-domain p95 above a 3 um background, n = 43). The
canonical FIRE domain height is ≈ 25 nm, 17-33 nm depending on the definition (afm.md).

- Tall particles are under-read. Their walls are steep and partly flagged, and the BSD height is
  smoothed over about 0.5 um.
- **The contact-mode AFM gives 14.2 nm for the same domains** with the same definition: contact
  mode shows the domains at least 2× lower than FIRE. By other definitions the difference is
  18-33 nm (afm.md §7; verification.md row 42). The domains are about 3× softer than the matrix
  (FIRE stiffness), and contact-mode load likely compresses them. Which polymer they are is not
  determined (afm.md §6.2: stiffness fits LDPE, adhesion does not).
- Which AFM is "true" decides whether the polymer-fine gain is 1.7× the prior or close to it. **We
  could not establish this.**

**Polymer broad step and the vendor "mound".**

- **Inside the AFM window.** The raised, BSD-dark region stands **283 nm** above the film by AFM
  on the BSD grid: median inside the eroded region minus median outside. The canonical step is
  260 ± 30 nm (raw AFM on its own grid, mask and leveling varied; afm.md).
- **BSD estimates of the same step.**

  | estimate | step |
  |---|---|
  | BSD slope height, no leak correction (default) | 153-239 nm (202 nm at the prior gain) |
  | BSD slope height, leak-corrected | 166-311 nm |
  | vendor | 68 nm |
  | **thickness proxy** (section 2.6): sum contrast × 0.61 um per unit contrast | **288 nm** (321 nm with the reverse coefficient) |

  - The slope-height ranges span the gain fitted on the whole window to gains fitted on the right
    or top half.
  - Read the thickness proxy with care. Its coefficient was fitted on this same window, but on
    0.5-8 um relief, not on the step.
- **The whole field.** Only 20 % of the BSD-dark region lies inside the AFM footprint. Dark-minus-bright
  medians over the whole field:

  | estimate | height |
  |---|---|
  | thickness proxy | 0.27-0.31 um |
  | BSD without leak correction (default) | 0.22 um (calibrated gain) to 0.29 um (prior gain) |
  | vendor, raw | 0.32 "um" |
  | vendor, × its 0.50 factor | 0.16 um |
  | BSD with leak correction | 0.07-0.08 um |

  The vendor's peak-to-valley over the field is 1.24 "um".
- **Verdict.**
  - The mound is **real relief**: a film-thickness plateau about 0.3 um high, seen by AFM where it
    overlaps and by two independent BSD routes outside.
  - It is **not composition leak**. Removing "leak" is what destroys it: leak-corrected 0.07 um
    against 0.27-0.31 um from everything else. The in-window AFM contradicts the leak-corrected
    version, and so does the row profile in `q4_features.png`, bottom right.
  - The vendor's "~1 um" comes from its 2× over-scaling plus long-wavelength integration error. The
    vendor height also has a trough near x ≈ 21 um that the AFM does not show (same profile).

### 2.5 Predictive error model (Q5)

**What is modeled.** Integrated-slope errors are spatially correlated, so a per-pixel sigma of
*absolute* height is not meaningful. The model therefore predicts the error of the **relief
shorter than a cut-off wavelength** (0.5, 2 or 8 um), i.e. height relative to its surroundings.

- log sigma² is linear in BSD-only features: curl, integrability residual, hard and soft flag
  fractions, slope, proximity to composition edges, contrast gradient, |contrast|, local relief.
- It is fitted by Gaussian likelihood on one half of the AFM footprint and validated on the other
  (4 folds).
- The gain uncertainty (section 2.3, including the AFM z-scale) is added in quadrature as
  u_g × local relief.

**Held-out calibration**

| field | cut-off | 68 % coverage | 95 % coverage | Spearman(abs error, sigma) | constant-sigma coverage 68 / 95 |
|---|---|---|---|---|---|
| brass | 0.5 / 2 / 8 um | 0.71 / 0.74 / 0.67 | 0.95 / 0.95 / 0.88 | 0.20 / 0.12 / 0.05 | 0.72-0.77 / 0.93-0.96 |
| polymer fine | 0.5 / 2 / 8 um | 0.69 / 0.72 / 0.67 | 0.95 / 0.94 / 0.87 | 0.18 / 0.20 / 0.02 | 0.72-0.84 / 0.95-0.96 |
| polymer broad | 0.5 / 2 / 8 um | 0.77 / 0.79 / 0.73 | 0.93 / 0.93 / 0.92 | 0.09 / 0.20 / 0.33 | 0.72-0.83 / 0.89-0.95 |

- At 0.5 and 2 um the predicted sigmas have the right size (68/95 % coverage within 0.10 of
  nominal) and the reliability curves follow the diagonal (`q5_error_model.png`).
- **Discrimination is weak.** The rank correlation between predicted sigma and actual error is
  0.1-0.2, and a constant sigma per field reaches similar coverage. The model mainly gets the
  *level* right.
- At 8 um it under-covers (95 % → 0.85-0.93). There are only about 14 independent 8-um patches per
  half-field, so this cut-off is poorly constrained.
- **Leave-one-field-out** (no AFM on the target field) gives 68/95 % coverage of 0.68-0.82 /
  0.89-0.98 at 0.5-2 um. Broad at 8 um: 0.47 / 0.75.

**Trust maps.**

- The median predicted 1-sigma for relief shorter than 2 um is 3.1 nm (brass), 2.9 nm (fine) and
  4.3 nm (broad) inside the AFM footprint, and similar outside it.
- The 95th percentile outside the footprint is 4.8, 12.0 and 11.8 nm: the pit walls, tall
  particles and the edges of the BSD-dark region.
- Files: `trust_sigma_<sample>_<field>_cut{0.5,2,8}um.npy` and `q5_trust_maps.png`.

**Correlated, low-frequency error: the honest number.** This is the held-out rms error of a height
*difference* between two points a baseline L apart (structure function).

| L (um) | 0.25 | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|
| brass BSD | 4.4 | 5.0 | 5.8 | 7.6 | 10.1 | 14.7 |
| brass flat | 5.0 | 6.1 | 8.1 | 12.2 | 16.2 | 21.9 |
| polymer fine BSD | 3.7 | 6.0 | 7.9 | 8.8 | 9.7 | 12.0 |
| polymer fine flat | 4.1 | 8.3 | 12.6 | 13.9 | 13.7 | 13.4 |
| polymer broad BSD | 6.8 | 10.4 | 15.4 | 24.6 | 35.8 | 47.9 |
| polymer broad flat | 8.4 | 14.8 | 24.6 | 42.4 | 73.6 | 121.8 |
| AFM floor (trace/retrace) | 0.8-1.0 | 1.0-1.2 | 1.3-1.4 | 1.4-2.0 | 1.6-2.8 | 1.8-3.4 |

All values are nm. A BSD-derived step height over 2 um carries roughly 8-25 nm (1-sigma) of error
from the reconstruction alone. Add the gain uncertainty times the step itself. These values are
stored as `CalibratedHeight.baseline_sigma_nm`.

### 2.6 The BSD sum is a film-thickness gauge on the polymer

- **Measurement.** In the 0.5-8 um band, AFM height against BSD sum contrast gives the table
  below. **The contrast is offset-corrected**: (S − 0.048) / (median − 0.048) − 1, averaged over the
  four quadrants, with 0.048 the vendor's saved signal offset (`fimi.bsd.quadrant_model`). The gauge
  holds for that definition only: without the offset the coefficient is about 50 % larger. The
  95 % intervals use the Clifford effective sample size of the two band-passed maps
  (`fimi.spatial_stats`), not the pixel count.

  | field | slope (95 % CI) | reverse | r | n_eff | without the 0.048 offset | without the dominant feature |
  |---|---|---|---|---|---|---|
  | polymer fine | −5.8 nm per 1 % (−6.1 to −5.5) | −7.3 | −0.89 | 387 | −8.6 (−9.0 to −8.1) | −5.4 (−5.9 to −4.9), r −0.91 |
  | polymer broad | −6.1 nm per 1 % (−6.6 to −5.6) | −6.8 | −0.95 | 70 | −9.6 (−10.3 to −8.8) | −5.7 (−6.2 to −5.2), r −0.93 |
  | polymer broad, >8 um band | −6.3 nm per 1 % | – | −1.00 | – | – | – |
  | brass | +4.6 nm per 1 % | 42 | 0.33 | – | – | – |

  Brass has no consistent relation (brass values are from the figure
  `q3_polymer_thickness_contrast.png`). The independent check gives −6.0 / −6.2 with the offset
  and −8.9 to −11.2 without (verification.md row 37). `fimi.features` measures the same gauge on its
  own registration, in the same band: −8.2 (fine, r −0.90) and −5.6 (broad, r −0.86)
  (task1_task4_contrast.md §3).
- **Interpretation.** It is not proven, but it is consistent with everything measured.
  - At 7.5 kV the electron range in PS/LDPE is 1.8-2.1 um, much more than the film thickness. Most
    BSE come from the Si substrate (`docs/literature.md` §3.1).
  - Thicker film therefore means less Si signal: darker means higher.
  - The coefficient agrees within 5 % between two fields with different features. Broad is
    dominated by a stiffness-neutral raised region; fine by soft domains. It survives removing
    each field's dominant feature (−5.4 / −5.7).
  - So PS/LDPE composition contrast is small next to thickness contrast.
- **Consequences.**
  1. On the polymer, the "composition" (sum) channel should not be read as phase. It is mostly
     height. This matters for Task 1 segmentation.
  2. The leak correction, which removes slope correlated with composition gradients, removes some
     real slope here. That explains its >8 um failures on broad, and is why the AFM-free leak rule
     turns it off on the polymer.
  3. Adding the sum image as a second regressor (two gains fitted on the fit half) improves the
     held-out polymer results (default, no leak correction):
     - fine: strict 10.3 vs 12.4 nm; 2-8 um 2.4 vs 2.7 nm.
     - broad: strict 34.0 vs 43.6 nm; >8 um 25.7 vs 37.7 nm.

### 2.7 Value of sparse AFM (Q6)

**Set-up.**

- Keep N real AFM scan lines and fuse them with the BSD.
- The fusion is a Poisson solve with BSD slopes fixed and the AFM heights pinned. It equals
  gain × BSD height plus a membrane interpolation of the AFM − BSD residual along the kept lines.
- The gain is fitted from the kept lines' high-passed profiles. With N = 0 the prior 1/K is used.
- Score: plane-free rms error over all valid AFM pixels more than 1.5 lines from a kept line.
- AFM time = N × line period from the channel metadata.

**Results** (uniform placement unless stated; default reconstruction, no leak correction):

| field (line period; full frame) | BSD only (prior gain) | +4 lines | +8 lines | +16 lines | +64 lines | AFM lines only: 8 / 24 / 64 |
|---|---|---|---|---|---|---|
| brass (2 s; 440 lines, 14.7 min) | 10.1 nm | 5.3 (8 s) | 4.0 (16 s) | 3.9 | 3.1 (128 s) | 8.3 / 4.5 / 3.5 |
| brass, without the pit | 8.6 | 4.3 | 3.8 | 3.7 | 3.0 | 4.9 / 4.0 / 3.3 |
| polymer fine (4 s; 487 lines, 32.5 min) | 7.1 | 6.5 (16 s) | 5.2 (32 s) | 4.9 | 3.5 (256 s) | 8.8 / 6.8 / 3.8 |
| polymer fine, without the tall particles | 5.8 | 5.3 | 3.9 | 3.5 | 2.5 | 6.7 / 4.3 / 2.4 |
| polymer broad (4 s; 472 lines, 31.5 min) | 29.1 | 19.1 (16 s) | 8.5 (32 s) | 6.5 | 4.3 (256 s) | 14.0 / 6.8 / 4.4 |
| polymer broad, without the raised region | 18.5 | 12.0 | 7.4 | 6.1 | 4.5 | 9.7 / 6.3 / 4.3 |

**Measured benefit of fusion** = error of N lines alone / error of the same N lines fused with the
BSD, median over N = 3-16 (`fimi.calibrate.fusion_benefit`; it counts as a benefit at ≥ 1.15):

| field | whole overlap | without the dominant feature | independent check (verification.md rows 39-40) |
|---|---|---|---|
| brass | 2.04 | 1.24 | none: 7.3 fused vs 7.2 nm alone at N = 6, pit excluded |
| polymer fine | 1.63 | 1.59 | confirmed (line savings) |
| polymer broad | 1.57 | 1.27 | confirmed (line savings) |

- **Headline (revised).**
  - **Brass: not established.** With the pit, 6 fused lines (12 s, 4.3 nm) match 24 AFM-only lines
    (48 s, 4.5 nm). That was the old "4× less AFM time" headline, and it comes from the pit: the
    BSD supplies the pit's shape, which sparse lines miss. Without the pit our implementation still
    finds a 1.24× benefit at equal N, but the independent implementation (truth on the AFM's native
    grid, per-column linear interpolation) finds none. The planner therefore does not offer BSD
    fusion on brass (`fimi.calibrate.FUSION_INDEPENDENT_CHECKS`); it offers plain sparse lines.
  - **Polymer fine:** 8 fused lines (32 s, 5.2 nm) beat 32 AFM-only lines (128 s, 6.2 nm); without
    the tall particles, 8 fused lines (3.9 nm) match 24-32 lines alone (4.3-3.5 nm).
  - **Polymer broad:** 8 fused lines (32 s, 8.5 nm) match 16 AFM-only lines (64 s, 8.7 nm), 2×;
    without the raised region, 8 fused lines (7.4 nm) still match about 16 lines alone (7.2 nm).
  - So the robust saving is a **polymer** result: about 2-4× fewer AFM lines for the same error,
    and it survives removing each field's dominant feature.
  - By 64 lines (13-15 % of a frame) fusion and AFM-only converge at 3.1-4.4 nm, still above the
    AFM repeatability of 1.3-2.5 nm.
- **One or two lines can be worse than none.**
  - Polymer fine: 8.0 nm at 2 lines against 7.1 nm with none. Polymer broad is not monotone below
    6 lines (16.6 nm at 3 lines, 19.1 nm at 4).
  - The gain from one line is noisy, and one line's offset is extrapolated across the whole field.
  - Use at least 3-4 lines.
- **Placement.**
  - Uniform beats random and beats "where predicted sigma is largest" at almost every N ≥ 3. For
    example brass at 64 lines: 3.1 / 3.4 / 4.6 nm.
  - The sigma map came from the leave-one-field-out error model. Its weak discrimination (section
    2.5) does not justify targeted placement. Coverage matters more.
- **Lines without a common height reference** (free offsets per line) plateau at 5.7 / 5.7 /
  11.2 nm. The value of the AFM lines is largely their *absolute* heights, which fix the BSD's
  long-wavelength drift.
- Figure: `q6_fusion_curve.png`.
- For the planner: `fusion_lookup(sample, field, target_rms_nm=..., variant="without_dominant_feature")`
  returns the precomputed curve with the field's dominant feature removed (the default; `"all"` for
  the whole overlap), the measured benefit, and the number of lines / seconds needed.
  `fusion_curve(..., exclude=mask)` recomputes, and `fuse_sparse_afm(...)` fuses arbitrary AFM
  masks.

## 3. Method

1. **Grid.**
   - Everything lives on the field's BSD raster.
   - The AFM height is the two-pass mean from `fimi.afm.ground_truth`, shifted by dx/2 back to the
     trace frame and moved with `fimi.registration.registered(..., local=True)`.
   - The AFM validity mask excludes start-transient rows, lost contact, steep and tip-limited
     pixels.
   - Polymer-fine AFM was registered against the BSD composition image, so no BSD-frame
     registration sigma is added for that field.
2. **Reconstructions** (`fimi.bsd.reconstruct`).
   - Weighted Poisson (conjugate gradient) or Frankot-Chellappa integration of the
     quadrant-difference slopes, with and without the composition-leak correction (the default,
     by the AFM-free rule, is without).
   - Dominant-feature masks (`fimi.calibrate.dominant_feature_mask`): brass, the AFM pit label
     dilated by 1 um; polymer broad, the AFM raised-region mask dilated by 1 um; polymer fine, AFM
     objects whose p95 height above a 3 um background exceeds 60 nm, dilated by 0.5 um. Scores,
     gains, the thickness gauge and the fusion curve are reported with and without them.
   - The vendor's saved height is used as is.
3. **Scoring** (`score_heights`).
   - The same nuisance model for every method: gain + offset + 2 tilts, or one gain per map for
     multi-map predictions.
   - Fitted on one half, scored on the other, 4 folds.
   - Bands by Gaussian low-pass differences with half power at the band edges, computed by
     normalized convolution over the mask.
   - The AFM ceiling comes from the trace/retrace difference on the same pixels and bands.
   - Registration draws: a global shift from the registration sigma plus a smooth local field with
     the residual tile-shift rms and correlation length; the AFM is re-warped (cubic) 12 times.
4. **Gains.**
   - The 0.5-8 um band regression, forward and reverse.
   - Fold, registration, errors-in-variables and AFM z-scale terms combined in quadrature.
   - Per-material gains in slope space with an 8-um spatial block bootstrap.
   - Thickness gauge: OLS in the same band, 95 % t-interval on the Clifford effective n.
5. **Error model.**
   - Heteroscedastic Gaussian (log-linear sigma²) on high-passed residuals.
   - 4-fold validation, plus leave-one-field-out.
   - Structure function of held-out residuals.
6. **Fusion.** The membrane interpolant on a ≤260-px grid (sparse direct solve), with the gain from
   high-passed along-line profiles.

All numbers come from `scripts/run_task2.py`; sections can be re-run with
`--only q2 q3 q4 q5 q6 fig`.

## 4. What did not work or could not be established

- **Long wavelengths.**
  - The BSD's >8 um shape is not trustworthy on brass or polymer fine.
  - Strict hold-out RMSE on polymer fine is worse than a flat surface (12.2 vs 10.6 nm), entirely
    because of a spurious bowl.
  - Use plane-free or band numbers, or fuse a few AFM lines.
- **Leak correction** is fold-unstable on polymer broad, for the reason in section 2.6. It is now
  off everywhere by an AFM-free rule; on polymer broad that costs 5-7 nm of held-out RMSE (§1).
- **Brass results rest on one pit.** The 2-8 um agreement, the gain and the fusion benefit all fall
  when the pit is removed (§1, §2.3, §2.7).
- **Sub-0.5-um relief** (scratches, fine texture) is not recoverable from the BSD at these
  energies.
- **Polymer-fine gain.** Against FIRE it is 1.71× the detector prior (1.54× without the tall
  particles); the other fields are at 0.76×. Contact mode shows the domains at least 2× lower than
  FIRE.
  - We cannot tell whether the BSD under-reads soft domains or the FIRE topography over-reads
    them.
  - The FIRE z-scale bracket, k ∈ [1.00, 1.08], does not cover it.
- **The error model's per-pixel ranking is weak** (Spearman 0.1-0.2). It should not be used to
  target AFM lines; uniform placement did better.
- **The full-field mound** in polymer broad is constrained by AFM on only about 20 % of the dark
  region. The whole-field estimate rests on the thickness proxy and the BSD's least reliable band.
- An early slope-binned gain analysis (binning on AFM slope) was selection-biased and was dropped.

## 5. Open questions

1. Is the polymer-fine domain height 28 nm (FIRE, p95 definition) or 14 nm (contact)? An
   independent check is needed: a step-height standard, or a low-force tapping image.
2. Is the thickness-contrast coefficient (−6 nm/% of offset-corrected contrast) linear beyond
   about 300 nm of film, and how much of the domain darkening is a composition difference? A flat
   region of known composition would separate the two.
3. Why does the BSD read slopes about 1.65× steeper in the thick, BSD-dark polymer region than on
   the thin film? Possibly the angular distribution of BSE from polymer versus Si.
4. The AFM topography z-scale vs the z-sensor is unresolved: the topography reads 20-27 % (brass),
   about 20 % (broad) and 3-8 % (FIRE fine) below the z-sensor (`docs/findings/afm.md` §3.2). It is
   carried as k ∈ [1, 1/ratio] in every gain σ.

## 6. API (`src/fimi/calibrate.py`)

```python
afm_on_grid(sample, field, which="afm", *, local=True) -> (height_um, sigma_um, valid)
score_height(pred, sample, field, *, which="afm", fit="gain+plane", holdout="spatial",
             bands=(0.1, 0.5, 2, 8), n_registration_draws=12, mask=None, seed=0, local=True) -> dict
score_heights({name: pred}, sample, field, **same) -> dict   # pred may be a list of maps (one gain each)
calibration_gain(sample, field, leak=False, which="afm") -> {gain, gain_reverse, r, afm_rms_nm}
gain_record(sample, field) -> dict              # the task2 calibration record; raises CalibrationMissing
prior_gain_rel_sigma(sample, field) -> dict     # prior-gain uncertainty from the OTHER fields' records
afm_z_scale_bracket(sample, field, which="afm") -> (1.0, k_max)
default_leak_correction(sample, field) -> False # LEAK_CORRECTION_RULE, no AFM
dominant_feature_mask(sample, field) -> bool map on the BSD grid
calibrated_bsd_height(sample, field, *, gain="afm"|"prior"|"transfer"|float, leak_correction=None,
                      which="afm", sigma_cutoff_um=2.0) -> CalibratedHeight
fuse_sparse_afm(bsd_height, afm_height, measured, pixel, *, gain=None, prior_gain=1.0, line_id=None,
                smooth_um=0.2, free_line_offsets=False) -> {height, gain, gain_source, correction}
fusion_curve(sample, field, *, which="afm", n_lines=(0, 1, ..., 64), placements=("uniform", "random", "sigma"),
             n_random=3, leak_correction=None, sigma_map=None, prior_gain=None, free_line_offsets=False,
             afm_only=True, seed=0, exclude=None) -> dict
fusion_benefit(curve, afm_only, n_range=(3, 16)) -> {median_ratio, beneficial, ...}
fusion_lookup(sample, field, *, placement="uniform", target_rms_nm=None,
              variant="without_dominant_feature") -> dict
```

`CalibratedHeight` fields:

- `height_um`, `sigma_um`, `valid`, `gain`, `gain_info`, `polarity`;
- `bands` (dict of band-limited heights);
- `sigma_by_cutoff_um`, `baseline_sigma_nm`, `pixel_size_um`, `grid`, `leak_correction`, `notes`.

`gain="prior"` uses `prior_gain_rel_sigma` (from the other fields' records: brass 62 %, fine 39 %,
broad 57 %); `gain="transfer"` adds the between-field gain scatter to the uncertainty.

## 7. Files

- `outputs/task2/summary.json` holds every number above. `outputs/task2/parts/*.json` holds the
  per-section details.
- Figures in `outputs/task2/`:
  - `q2_agreement_bands.png`, `q2_maps_{brass_main,polymer_fine,polymer_broad}.png`
  - `q1_q3_gains.png`, `q3_polymer_thickness_contrast.png`
  - `q4_features.png`
  - `q5_error_model.png`, `q5_trust_maps.png`
  - `q6_fusion_curve.png`
- Maps (float32 .npy, BSD grid):
  - `calibrated_height_<sample>_<field>.npy`
  - `trust_sigma_<sample>_<field>_cut{0.5,2,8}um.npy`
  - `q4_broad_maps.npy` (AFM, BSD without and with leak correction, vendor, thickness proxy)
  - `q4_brass_pit_profiles.npy`
- `outputs/task2/error_model.json` holds the error-model coefficients per field and cut-off,
  including the leave-one-field-out versions.
