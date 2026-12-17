# Four-quadrant BSD: composition vs slope, detector geometry, height from quadrants

## Verification status (docs/findings/verification.md rows 1-6, 63; response in verification_response.md)

- **Confirmed:** quadrant pairing; polymer-fine azimuths; vendor composition and height formulas.
- **With caveat:** label pairs ≈ 0 on brass/fine, +0.3 on broad; brass rotation ±3° (sign unresolved), not ±0.07°.
- **Not reproduced:** the Paluszynski & Slowko citation; replaced by [Slowko2013] / [Chen2025] (end of file).
- **Changed:** leak correction is off on every field by an AFM-free rule (`LEAK_CORRECTION_RULE`, section 5).

## Conventions (also in the `fimi.bsd` docstring)

- Grid: the field's SE/BSD raster. x = column (right), y = row (**down**). In these fields stage
  Y increases with row, so +y is +stage-Y.
- `slope_x = dh/dx`, `slope_y = dh/dy`, dimensionless, "uncalibrated": slope = gain x (gain-balanced
  fractional quadrant asymmetry), gain = 1 by default. Heights are um x gain, mean removed.
- Azimuths are degrees counter-clockwise from image +x with image-up positive (45 = up-right as
  displayed).
- Polarity: a facet whose normal tilts toward a quadrant's azimuth is brighter in that quadrant.
- Dark offset 0.048 (the vendor's saved "Detector Signal Offset") is subtracted before
  normalizing; each quadrant is then divided by its field median (flat-field). This removes the
  field-mean slope, which is not observable once quadrant gains are unknown.

## 1. Detector geometry: which way each quadrant looks

**The compass labels do not describe the viewing directions.** Opposite quadrants are NW/NE and
SW/SE, not NW/SE and NE/SW. We tested this three independent ways:

- Correlation of the quadrant residuals (each quadrant over the four-quadrant mean, 10 px
  low-pass): NW-NE -0.99, SW-SE -1.00 (brass); -0.95 and -0.96 (polymer fine); -0.97 and -0.95
  (polymer broad). The label-implied pairs are near zero on brass and fine (brass NW-SE +0.17,
  NE-SW +0.17 here; +0.08 / +0.08 in the independent check) and about +0.3 on broad
  (verification.md row 2).
- Integrability. For each candidate pairing we fit the two pair axes freely and minimize the
  rotational energy fraction of the resulting slope field (0 for a true gradient field, about 0.5
  for noise; generalized eigenproblem, `estimate_geometry`). At 4 px scale the best fits are:
  - NW-NE / SW-SE: 0.020 (brass), 0.041 (fine), 0.33 (broad).
  - Label pairing NW-SE / NE-SW: 0.256, 0.275, 0.41.
  - NW-SW / NE-SE: 0.262, 0.276, 0.42.

  Taking the labels literally (image-up = north) gives 0.72, 0.68 and 0.56, worse than noise.
- The integrable assignment is unique up to 180 deg. Rotating the fitted azimuths by theta gives a
  minimum only at theta = 0 and 180. Every mirrored (handedness-flipped) assignment stays at about
  0.5 (`*_geometry.png`). The fit therefore fixes both axes and the handedness. Only the global
  sign is free.

Fitted azimuths (the vendor's own saved table is NW 45, NE 225, SW 135, SE 315):

| field | kV | NW | NE | SW | SE | rotation vs vendor table | axis angle | block std (4 px) |
|---|---|---|---|---|---|---|---|---|
| brass main | 15 | 42.5 | 222.5 | 132.3 | 312.3 | -2.6 deg | 89.8 | 0.07 deg |
| polymer fine | 7.5 | 59.7 | 239.7 | 150.4 | 330.4 | +15.0 deg | 90.7 | 0.20 deg |
| polymer broad | 7.5 | 62.1 | 242.1 | 149.0 | 329.0 | +15.6 deg | 86.9 | 1.3 deg |

The rotation estimate is stable within each field (internal precision only; see the AFM check
below):

- Brass: -2.6 deg at every smoothing scale (2, 4, 8 px), in each image quarter, and with dark
  offset 0 or 0.048.
- Polymer fine: 14.9-15.2 deg across the same tests.
- Polymer broad: 14.5-15.9 deg. Its block spread is larger (1.3-1.5 deg at 4-8 px) because the
  field is noisier.

For the polymer, the fitted rotation is clearly more integrable than the vendor table (fine: 0.041
vs 0.103). For brass the difference is small (0.020 vs 0.022).

**External check against AFM (verification.md rows 3-5).** Regressing the AFM gradient field on the
quadrant asymmetries in the 0.5-8 um band gives brass NW 45.0, SW 138.6 deg (0 to +3.6 deg from the
vendor table, not −2.6), polymer fine 58.9 / 150.3 (agrees), polymer broad 60.4 / 155.0. The brass
rotation offset is therefore not established: the integrability fit and the AFM regression differ
by 2.5-6 deg, and the 0.07 deg block std above is internal precision only. Quote the brass
azimuths as "within ±3 deg of the vendor table" and the polymer rotation as "about +15 deg from the
vendor table" (12-16 deg relative to brass by AFM). The pairing and quadrant order are confirmed.

Confidence:

- High: the pairing and quadrant order in all three fields, and the axis directions in polymer
  fine. Brass axis directions: within ±3 deg of the vendor table (the sign of the small offset is
  not established).
- Moderate: the axis directions in polymer broad.
- Not established: why the polymer fields (7.5 kV) are rotated by about 15 deg (12-18 deg,
  depending on the brass reference) relative to brass (15 kV). A plausible cause is an energy-dependent rotation of the BSE trajectories in the lens
  field, or a scan-rotation difference, but we have only two beam energies and no metadata that
  decides between them. Until it is understood, use the per-field fit (`geometry="data"`, the
  default).

**Polarity (bump vs pit) is not determined by BSD.** Negating the surface and rotating every
azimuth by 180 deg gives identical quadrant images; `test_bump_vs_pit_polarity_is_a_global_sign`
checks this. We take the sign from the vendor table read in the convention above. On that reading
our heights correlate positively with the vendor's in all three fields (gain +2.29 / +2.23), so the
vendor software uses the same sign. Under it, the brass inclusion is a depression. That is still
one assumption shared by two pipelines, not a measurement.

Any one external fact fixes the polarity:

- AFM at the brass inclusion. `fit_gain` returns a negative gain if the polarity is wrong.
- A tilted-stage stereo pair.
- One feature of known relief, such as a particle known to sit on top of the film.

## 2. Signal model: composition vs slope

- **The vendor composition channel is exactly the mean of the four raw quadrants.** Fitted
  coefficients are 0.25 each with zero intercept, R^2 = 1.0, and the maximum absolute difference from the
  quadrant mean is 0 in all three fields. It applies no gain balancing and no offset.
- **The quadrants are not balanced.** Field medians:
  - Brass: NW 0.715, NE 0.726, SW 0.716, SE 0.726. Spread 1.6 % (1.7 % after the dark offset).
  - Polymer fine: NW 0.151, NE 0.145, SW 0.145, SE 0.152. Spread 4.9 % (7.2 % after the offset).
  - Polymer broad: NW 0.135, NE 0.128, SW 0.129, SE 0.134. Spread 4.8 % (7.6 % after the offset).

  Without flat-fielding, a 3-4 % imbalance inside a pair is a constant false slope that integrates
  to a ramp across the field.

  A binned regression of each quadrant on the mean over flat pixels (`gain_offset_regression`)
  gives relative gains of 0.97-1.03 for polymer broad. It is ill-conditioned for brass and polymer
  fine, where the brightness range of the flat pixels is only 2 % and 1.3 %. We do not use those
  two regressions.
- **Dark offset.** A photon-transfer fit (noise variance against local mean, x-intercept) works only
  in polymer broad, which spans 0.085-0.14. It gives 0.046, 0.052, 0.054 and 0.057 for the four
  quadrants, which matches the vendor's 0.048. Brass and polymer fine do not span enough brightness
  for this fit; their values are meaningless and stay in the JSON only for completeness. The offset
  matters for the polymer: at a signal of about 0.13 it scales normalized differences by about
  1.6x, and by more in dark regions.
- **Noise.** Per-pixel quadrant noise from vertical neighbor differences:
  - Brass: 0.0104-0.0109 (median/noise about 66-70).
  - Polymer fine: 0.0033-0.0036 (about 40-45).
  - Polymer broad: 0.0054-0.0070 (about 18-25). SW is the noisiest quadrant in all three.

  Slope noise per pixel (uncalibrated): 0.011, 0.024 and 0.050. The smallest step between stored
  values is about 2e-5, far below the noise.
- **Topography in the sum.** Slope magnitude explains part of the common-mode signal: R^2 = 0.22
  (brass), 0.37 (fine), 0.22 (broad), and corr(common, |slope|) = -0.47, -0.61, -0.40. Steep places
  are darker in the sum. In brass this is visible as dark scratches and a dark rim on the inclusion
  in `bsd_comp`. The R^2 is an upper bound on leakage, because real composition features can also
  carry relief.
- **Composition in the differences.** Linear regression of each dipole mode on the common mode
  gives R^2:
  - Brass: 0.04 and 0.01.
  - Polymer fine: 0.01 and 0.01.
  - Polymer broad: 0.20 and 0.11.

  Section 5 gives the integrability-based test that separates leakage from co-located relief.

## 3. Reconstruction

`reconstruct(sample, field, ...)` runs these steps:

1. Normalize each quadrant: offset-correct and flat-field.
2. Form r_i = each quadrant over the four-quadrant mean, minus 1.
3. Compute slopes = M r with the fitted 2x4 estimator M; the two diagonal pair axes are rotated
   into x/y by M.
4. Integrate twice:
   - Frankot-Chellappa: FFT least squares with mirror (even) extension, the usual attribution
     being Frankot & Chellappa 1988.
   - Weighted, screened Poisson least squares (`integrate_poisson`): CG with an exact DCT Poisson
     preconditioner, converging in 32-47 iterations. Weight-0 pixels are filled by a membrane, and
     weights also scale with slope SNR.
5. Compute the per-pixel curl, the residual |grad h - slopes|, and the FC vs Poisson disagreement.

Statistical height noise from white slope noise, after plane removal (uncalibrated): 0.00033 um
(brass), 0.0010 (fine), 0.0018 (broad). That is about 0.8, 2.3 and 4.0 nm at the prior gain.

**Where the reconstruction can be trusted.** Read this from the rotational energy of our slopes per
wavelength band (`curl_fraction_by_band`) together with the height SNR against integrated white
noise:

| field | >8 um | 4-8 | 2-4 | 1-2 | 0.5-1 | 0.25-0.5 | <0.25 |
|---|---|---|---|---|---|---|---|
| brass curl / SNR | 0.21 / 71 | 0.13 / 122 | 0.10 / 69 | 0.08 / 27 | 0.10 / 9.5 | 0.26 / 2.5 | 0.47-0.50 / 1 |
| fine | 0.09 / 7.6 | 0.09 / 5.5 | 0.04 / 6.8 | 0.02 / 7.7 | 0.08 / 3.5 | 0.45 / 1.0 | 0.50 / 1 |
| broad | **0.44** / 54 | 0.09 / 25 | 0.05 / 10 | 0.11 / 2.5 | 0.37 / 1.0 | 0.50 / 0.7 | 0.51 / 1 |

Reliable bands:

- Brass and polymer fine: 0.5-8 um.
- Polymer broad: 1-8 um.

Shorter wavelengths are noise-dominated. The longest band is where systematics show up: in polymer
broad the >8 um slope field is almost as rotational as noise, so the large-scale shape there is not
a consistent gradient field (section 5).

Measured more than 10 px from hard-invalid pixels, FC and Poisson agree to r >= 0.98 in every
band for brass, and in every band above 0.12 um for polymer fine (0.85 below). For polymer broad they diverge at large scales: r = 0.89 (>8 um), 0.95
(4-8 um) and 0.96 (2-4 um). The SNR weighting de-emphasizes the dark region there.

## 4. The vendor `bsd_height`: what it is

We emulated the vendor product (`emulate_vendor_height`): vendor azimuth table, offset 0.048,
FC integration, gain 1/K. It matches the saved product up to a quadratic background. After a
2-D quadratic is removed from both, the correlation is 0.99999 (brass), 0.998 (fine) and 0.99997
(broad), and the rms difference is 0.17, 0.57 and 0.76 nm against height rms of 45, 9 and 94 nm.

From this, the vendor step appears to:

1. **Use a gain of exactly 1/K** for an annular quadrant detector with Lambertian emission. K is
   built from the saved geometry: inner radius 3 mm, outer radius 9.35 mm, detector height = WD -
   2.8 mm. The prior is 1/K = 2.296 (brass, WD 15.94 mm) and 2.231 (polymer, WD 15.53 mm). The
   mid-band gains fitted from the data are 2.292 and 2.225 / 2.227. So the vendor's "um" are
   geometric-model um, not calibrated um.
2. **Low-pass the highest frequencies.** The transfer function stays flat to a few cycles/um and
   then rolls off like a Gaussian with sigma about 0.40 px in all three fields. Band correlation
   falls to 0.85-0.90 below 0.12 um.
3. **Add a field-dependent quadratic background** that we cannot reproduce from the quadrants. It
   is 14 % of the vendor height variance in brass, 34 % in polymer fine and 72 % in polymer broad.
   Our own FC result has its own quadratic (7 %, 78 %, 75 %). The polymer fine "full-field"
   correlation is only 0.22 because the two quadratics differ, while every band of 0.5-4 um
   correlates at >= 0.999. Treat any feature of the vendor polymer maps larger than about 8 um as
   processing-dependent.
4. **Shift the minimum to 0, without clipping.** Exactly one pixel equals 0 in each field.

## 5. Failure modes and the validity mask

`result.flags` is a per-pixel bit field; `fimi.bsd.FLAG_*` documents each bit.

- Hard flags get Poisson weight 0: NaN, spike, saturated, low signal, steep, shadow halo.
- Soft flags get weight 0.3: high curl, composition-like edge, quadrupole residual, scan-line jump.

Fractions:

| field | hard-invalid | soft only | clean |
|---|---|---|---|
| brass | 0.57 % | 2.1 % | 97.3 % |
| polymer fine | 0.51 % | 0.5 % | 99.0 % |
| polymer broad | 0.01 % | 0.005 % | 99.99 % |

- **Shadowing and steep walls (brass inclusion).** Steep pixels are 0.14 % and the shadow halo
  0.21 %. Both concentrate on the inclusion rim, where the residual |grad h - slopes| and the
  FC-Poisson disagreement peak (`brass_main_validity.png`). The inclusion's depth is the least
  trustworthy height in the brass field.
- **The high polymer values are a frame-start transient, not detector saturation.** Polymer fine
  starts with NaN rows. Its first valid pixels (row 4, cols 824-827) read 0.97, 0.34, 0.34 and
  0.28 (mean of four quadrants), while the maximum anywhere else in the field is 0.25. These
  pixels are flagged as spike. The median contrast of that first row is +0.021, against about
  +0.01 for the next 35 rows, so any settling beyond the first row is small. No brass or polymer
  broad pixel is flagged as spike or saturated.
- **Charging.** We found no row-wise instability signature. The row noise relative to white noise
  is 1.00 (brass), 1.16 (fine) and 0.63 (broad), and the dark region of polymer broad is not worse
  (0.53 against 0.67 above it). What we do find in both polymer fields is a slope component
  proportional to the composition-like contrast (`estimate_leak`):
  - It can arise from mismatched dark offsets or gains within a pair, or from charging that
    deflects BSE; BSD alone cannot tell these apart.
  - Polymer broad: w = (0.079, -0.041) per unit contrast. Polymer fine: w = (0.073, -0.014).
    Brass: |w| = 0.024, with no curl benefit.
  - Its direction is stable when the offset is changed to 0 (27.9 vs 27.6 deg for broad), but its
    size is not (0.069 vs 0.089).
  - Removing it from polymer broad lowers the >8 um curl fraction from 0.44 to 0.13 and halves the
    height rms (0.087 to 0.038, uncalibrated). Corrected and raw heights then correlate at only
    0.28.

  **Most of the roughly 1 um mound in the vendor's broad-field height, centered on the dark
  lower-left region, is therefore suspect.** `reconstruct(..., leak_correction=True)` gives the
  corrected version (`polymer_broad_leak.png`); AFM over that region decides which is right.

  Later result (task2_geometry.md 2.4, 2.6): AFM shows the broad-field dark region is a real
  raised plateau (step 260 ± 30 nm), and the polymer BSD sum is mostly a film-thickness signal. The
  "leak" fit therefore partly removes real, thickness-correlated relief there. The pipeline default
  is now **no leak correction on any field**, by a rule that uses no AFM
  (`fimi.calibrate.LEAK_CORRECTION_RULE`): correct only where the sum contrast is compositional
  (not a thin film on a substrate) and the fit removes at least half the curl at the
  reconstruction scale. Polymer fails the first test. At 8 px the measured curl reductions are
  5 % (brass), 36 % (fine) and 10 % (broad), so all three fail the second test too. Previously the
  setting was chosen per field by held-out AFM error, which let AFM into the planner's
  retrospective (verification.md row 47).
- **Composition edges.** Strong edges in the composition-like signal are soft-flagged: 2.4 % of
  brass pixels, mostly scratches and pits, whose sum contrast is itself topographic. At a correct
  offset and balanced gains, a pure composition step leaves no slope; the synthetic test checks
  this, and with a wrong offset the step leaks.

## 6. Contrast attribution (Task 1 input)

The four normalized quadrants split exactly into orthonormal modes:

- common mode: composition-like;
- two dipoles: slope-like;
- a quadrupole: zero under the model.

`result.attribution` holds the noise-corrected local energies (3 px Gaussian window) and their
fractions. `outputs/bsd/<field>_features.csv` lists connected features above noise with
`f_composition`, `f_slope`, `f_residual`, mean contrast, mean slope and the hard-invalid fraction.

| field | pixels above noise | energy share comp / slope / residual | features (comp-dominant / slope-dominant) |
|---|---|---|---|
| brass | 41 % | 0.77 / 0.22 / 0.003 | 464 (412 / 28) |
| polymer fine | 19 % | 0.88 / 0.11 / 0.006 | 215 (213 / 0) |
| polymer broad | 53 % | 0.99 / 0.006 / 0.002 | 450 (213 / 46) |

The quadrupole residual stays below 1 % of the energy everywhere, so the four-quadrant model
describes these data well.

Caveat: "composition-like" means "the same in all four quadrants". That includes second-order
topographic contrast: tilt-dependent yield, edge brightening, shadowing, and the dark scratches in
brass. It is an upper bound on composition, and EDS has to confirm it.

## For the AFM stage

```python
from fimi.bsd import reconstruct, fit_gain
r = reconstruct("brass", "main")              # or ("polymer","fine"), ("polymer","broad"); leak correction off by default
afm_on_bsd = resample(afm_channel, r.grid, shift_um=measured_shift)   # fimi.io.resample
fit = fit_gain(r, afm_on_bsd, labels=None)    # gain, intercept(+plane), corr, rms; per label if given
r_cal = r.with_gain(fit["global"]["gain"])
```

Expected outcomes:

- If the polarity is right, the fitted gain is positive and should be near the prior 1/K (2.30 for
  brass, 2.23 for the polymer) if the Lambertian model holds.
- `band_compare` and `transfer_function` give per-band agreement against AFM.
- Compare in the reliable bands from section 3, after plane or quadratic removal.

## Not established

- **Polarity.** It needs one external fact (section 1).
- **Calibrated heights.** The prior 1/K assumes Lambertian emission and the vendor's detector-height
  reading. Neither has been checked.
- **The cause of the 7.5 kV vs 15 kV azimuth rotation** (section 1).
- **The physical origin of the polymer contrast leak.** Candidates are offset mismatch and
  charging, and whether the broad-field mound is real is open.
- **Which large-scale quadratic is right**, ours or the vendor's.
- **Topography leakage into the sum, as opposed to co-located relief.** Without independent
  composition, the R^2 values are upper bounds.

Method attributions, checked against `docs/literature.md` (section 9 keys):
- the quadrant slope model, (I_A − I_B)/(I_A + I_B) ∝ ∂z/∂x: [Slowko2013] Eq. 3 (a four-quadrant
  BSE diode) and [Chen2025] Eq. 4, both read in full;
- BSE shape from shading with multiple detectors: [ReimerBongelerDesai1987] (abstract only);
- the integration: [FrankotChellappa1988], with the low-frequency bias documented by [Harker2014];
- quadrant-detector topography in general: [Lebiedzik1979] (metadata only; PDF not retrieved).

An earlier version cited Paluszynski & Slowko for BSE shape from shading. That paper uses a
secondary-electron quadruple detector, not a BSE detector (literature.md section 8.1;
verification.md row 63), so it is no longer cited here.
