# Detection, segmentation and classification numbers, and the physics checks

Written 15 Dec 2026 in answer to four mock jurors. Code: `src/fimi/metrics.py`,
`scripts/metrics/run_metrics.py`, `tests/test_metrics.py`, `scripts/figures/fig7_metrics.py`.
Numbers: `outputs/metrics/*.json`. Figure: `docs/figures/fig7_metrics.png`.

Nothing here uses hand labels. Each score compares a fast channel (SE, four-quadrant BSD) with an
independent slow one (AFM height, FIRE stiffness, EDS) on the registered overlap. The slow channel
is a reference, not ground truth: it has its own noise, resolution and registration error, and the
tables say which reference was used. The 924-feature table and its segmentation were not changed.
No detector was retuned for the detection scores. Where a segmentation setting was chosen from
data, it was chosen on one spatial half of the field and scored on the other.

## 0. The worst news first

1. **Topographic detection on brass is poor.** Against features found independently on the AFM,
   the fast-channel detector has precision 0.17 (95 % interval 0.08-0.26) and recall 0.43
   (0.23-0.61), with only 28 AFM features to score against. Of the 59 fast-channel features with no
   AFM counterpart, 55 show no AFM relief above what random placements give.
2. **Recall collapses below 0.5 µm on every field.** Pooled over brass and both polymer fields,
   recall is 0.76 for AFM features of 0.5-1 µm, 0.43 for 0.35-0.5 µm and 0.14 below 0.35 µm. On the
   polymer broad field most AFM features are that small, so overall recall there is 0.33.
3. **Wire detection against AFM could not be measured** (2 AFM features in the overlap). The wire
   rows of the feature table come from the EDS class map, not from SE (285 of 322), and 58 of the
   215 filament rows hold two or more EDS-distinct filaments (up to 11).
4. **SE alone cannot separate the brass phases.** Accuracy against the EDS Zn map is 0.59
   (0.49-0.68), not distinguishable from chance. The BSD sum can (accuracy 0.79, 0.73-0.85), but BSD
   is not part of the shipping instrument.
5. **EDS classifies few features.** On brass 6 of 136 features get an EDS phase call; 125 are
   smaller than the EDS can resolve. On the polymer no feature and no pixel gets a material class.
6. **The brass point spectrum and the spectrum image disagree about location.** The point
   spectrum has the β composition (Zn K fraction 0.377 ± 0.003). The map at its recorded position
   is α, and the nearest β pixel is 2.5-5.0 µm away.
7. **The thickness-gauge interval in the summary is too narrow.** The coefficient is about 6 nm
   per 1 %, but defensible analysis choices span 4.5 to 11. Soft domains are 2.1 % darker than
   their height explains, so the gauge is not purely a thickness reading.
8. **The pit depth "405 ± 10 nm" understates the uncertainty.** On the topography channel the
   depth is 0.41 µm with a spread of 0.36-0.46 µm; on the z-sensor channel it is 0.50-0.51 µm.
9. **EDS is not a fast channel.** A 90 × 90 EDS map took 67.5 min, four times the 16.7 min AFM
   scan of the same sample. SE and BSD frame times are not recorded at all.
10. **Five of the seven "problems in the data package" are caveats the package already states.**
    Two are undisclosed errors (section 5.2).

## 1. Feature detection against AFM (Part 1a)

**Prediction.** `fimi.features` candidate detectors with their shipped thresholds, run on fast
maps only: blobs on SE, BSD sum, SE 15 kV and BSD height; lines on SE and BSD sum; level regions on
BSD sum; then the shipped `merge`. The thresholds were set by eye by people who could see the AFM
overlay, so they are not blind to the reference; they were not changed here.

**Reference.** The same detectors run on the registered AFM height only. A second reference, from
a different algorithm, is the AFM module's own segmentation (`outputs/afm/seg_*.npy`, afm.md
section 6).

**Matching rule.** One-to-one (Hungarian) assignment on the IoU of the two masks after each is
dilated by a tolerance τ = min(0.25 µm, 2 × the combined AFM and BSD registration σ), which is
0.11 µm on brass and 0.25 µm on the polymer. A pair counts at tolerance IoU ≥ 0.2. A merged or
split feature therefore scores once at most. The "lenient" rule counts an object as hit when half
its pixels lie within τ of the other set. Objects are scored inside the AFM coverage eroded by
0.5 µm. Regions (≥ 40 µm² or two-level surfaces) are left to section 2. Intervals: 2000 bootstrap
resamples of 4 µm blocks; per-bin recall uses Wilson intervals.

**Baseline.** Otsu threshold on one channel, minority side, connected components of ≥ 4 pixels.

| Field | AFM features | Fast features | Precision | Recall | F1 | Lenient P / R | Otsu SE: P / R / F1 | Otsu BSD sum: P / R / F1 |
|---|---|---|---|---|---|---|---|---|
| Brass | 28 | 71 | 0.17 (0.08-0.26) | 0.43 (0.23-0.61) | 0.24 (0.12-0.35) | 0.24 / 0.54 | 0.00 / 0.46 / 0.01 | 0.19 / 0.14 / 0.16 |
| Polymer fine | 76 | 56 | 1.00 (1.00-1.00) | 0.75 (0.67-0.84) | 0.86 (0.80-0.91) | 1.00 / 0.84 | 0.01 / 0.83 / 0.02 | 0.51 / 0.74 / 0.61 |
| Polymer broad | 113 | 48 | 0.77 (0.67-0.87) | 0.33 (0.25-0.40) | 0.46 (0.37-0.54) | 0.73 / 0.34 | 0.01 / 0.03 / 0.01 | 0.00 / 0.00 / 0.00 |
| Wire | 2 | 2 | not measurable | | | | | |

Otsu on SE returns thousands of objects (5086 on brass, 5355 on polymer fine), which is why its
recall can be high while its precision is zero.

**Recall against size** (hits / AFM features; Figure 7a):

| Equivalent diameter | Brass | Polymer fine | Polymer broad | Pooled recall |
|---|---|---|---|---|
| below 0.35 µm | 1 / 8 | 1 / 4 | 8 / 59 | 0.14 |
| 0.35-0.5 µm | 2 / 5 | 2 / 6 | 16 / 36 | 0.43 |
| 0.5-1 µm | 8 / 13 | 47 / 59 | 11 / 15 | 0.76 |
| above 1 µm | 1 / 2 | 7 / 7 | 2 / 3 | 0.83 |

Recall falls below 0.5 for features smaller than 0.5 µm on all three fields. The lenient rule moves
that limit to 0.35 µm on polymer fine only.

**Recall against AFM relief.** Polymer fine: 4 of 11 below 20 nm, 33 of 39 at 20-50 nm, 20 of 26
above 50 nm. Polymer broad, features of at least 0.5 µm: 8 of 9 at 20-50 nm, 5 of 7 above 50 nm.
Size, not relief, is what limits recall on the broad field.

**Boundary agreement of matched pairs** (plain Dice and IoU, no tolerance; median and quartiles):
brass Dice 0.34 (0.27-0.40), IoU 0.20, n = 12; polymer fine Dice 0.68 (0.50-0.87), IoU 0.51,
n = 57; polymer broad Dice 0.65 (0.22-0.74), IoU 0.49, n = 37. On brass the fast-channel outline
and the AFM outline of the same feature overlap poorly.

**Second reference** (AFM module segmentation): brass 61 objects, precision 0.23, recall 0.25,
F1 0.24; polymer fine 52 objects, precision 0.68, recall 0.75, F1 0.71 (lenient 0.98 / 0.81; the
gap is merged and split objects).

**Sensitivity to the matching rule** (τ halved or doubled, IoU threshold 0.1 or 0.3): F1 is
0.18-0.30 on brass, 0.83-0.86 on polymer fine and 0.39-0.55 on polymer broad.

**What the unmatched brass features are.** For each fast-channel feature we measured the AFM
relief under its mask and compared it with the same statistic at 393 random placements. Of 59
unmatched features, 4 exceed the 95th percentile of the random placements (29 nm); their median
relief is 10 nm against 7 nm at random. So they are not missed topography. They are composition
contrast (which AFM cannot see) or false alarms, and AFM cannot tell which. Precision against AFM
is therefore a lower bound on true precision, and we have no upper bound.

**How the shipped table was detected.** 483 of the 924 rows carry a fast-channel tag: brass 117 of
136, polymer fine 212 of 234, polymer broad 117 of 232, wire 37 of 322. The other 441 were found
only on AFM, FIRE or the EDS class map.

**Shipping configuration (SE only, no BSD):**

| Field | Fast features | Precision | Recall | F1 |
|---|---|---|---|---|
| Brass | 43 | 0.23 (0.09-0.39) | 0.36 (0.16-0.55) | 0.28 (0.12-0.44) |
| Polymer fine | 44 | 0.91 (0.83-1.00) | 0.54 (0.42-0.65) | 0.68 (0.57-0.77) |
| Polymer broad | 36 | 0.78 (0.63-0.90) | 0.25 (0.17-0.33) | 0.38 (0.27-0.47) |

## 2. Segmentation against EDS, FIRE and AFM (Parts 1b-1d)

Intervals are block bootstraps (brass 4.5 µm blocks, 49 blocks; polymer 4 µm, 36 blocks; wire 6 µm,
100 blocks). "Tuned" means the channel, smoothing, high-pass and threshold were chosen on one half
of the field by balanced accuracy or Dice and applied to the other half, in both directions; the
score is over both test halves. The baseline is an untuned Otsu threshold on the raw channel.

| Target and reference | Method | Dice | IoU | Accuracy | n | Baseline (Otsu on raw SE) |
|---|---|---|---|---|---|---|
| Brass β phase vs EDS Zn K class | BSD sum, tuned | 0.81 (0.74-0.87) | 0.69 (0.59-0.77) | 0.79 (0.73-0.85) | 3681 EDS px | Dice 0.66, accuracy 0.49: it calls everything β |
| same | SE only, tuned | 0.63 (0.51-0.73) | 0.46 (0.34-0.57) | 0.59 (0.49-0.68) | 3681 | |
| Wire Nb filament core vs EDS class | SE, tuned smoothing | 0.78 (0.77-0.79) | 0.64 (0.63-0.66) | 0.78 (0.77-0.79) | 969 589 px | Dice 0.70 (0.69-0.72) |
| same, EDS-confident pixels (52 % of field) | SE | 0.99 | 0.98 | 0.99 | 502 588 px | Dice 0.91 |
| Wire, three classes vs EDS | SE, multi-Otsu, tuned smoothing | macro 0.78 (0.77-0.79) | | 0.78 (0.77-0.78), κ 0.66 | 969 589 px | accuracy 0.54, κ 0.28 |
| Polymer fine soft domains vs FIRE stiffness | BSD sum, tuned | 0.83 (0.80-0.85) | 0.71 (0.67-0.74) | 0.97 | 281 880 px | Dice 0.23; Otsu on BSD sum 0.67 |
| same | SE only, tuned | 0.69 (0.63-0.75) | 0.53 (0.46-0.60) | 0.94 | 281 880 px | |
| Polymer fine raised objects vs AFM height | BSD sum, tuned | 0.69 (0.60-0.77) | 0.53 (0.43-0.63) | 0.89 | 281 880 px | Dice 0.36; Otsu on BSD sum 0.41 |
| Polymer broad raised region vs AFM height | BSD sum, 0.5 µm smoothing, Otsu (no tuning) | 0.91 (0.79-0.97) | 0.83 (0.65-0.94) | 0.98 | 370 996 px, one region | Dice 0.84 (0.63-0.91) |
| same | SE, 0.5 µm smoothing, Otsu | 0.97 (0.92-1.00) | 0.93 (0.85-1.00) | 0.99 | one region | |

**Brass.** Confusion matrix, BSD-sum call against EDS phase (EDS pixels): α called α 1241, α
called β 644, β called α 118, β called β 1678. Balanced accuracy 0.80 (0.74-0.84), Matthews
correlation 0.61 (0.52-0.70). The call is biased toward β: 34 % of α pixels are called β.
- A logistic regression trained on one half reaches accuracy 0.82 (0.76-0.87), so the simple
  threshold is near the ceiling of these channels.
- More than two EDS pixels from a phase boundary the accuracy is 0.84; within two pixels it is
  0.75. The EDS registration σ is 0.58 µm (1.3 EDS pixels), and the chosen smoothing is 1.3 µm, so
  boundaries are not resolved.
- The phase contrast in the BSD sum is 0.15 % (β brighter). The Reuter fit [Goldstein2018] predicts
  0.13 % for the measured compositions, so the sign and size are physical.
- This revises task1_task4_contrast.md, which called the phases "not labelable per pixel"
  (r = 0.51 with the Zn fraction). That holds for raw pixels: the raw BSD sum on the EDS grid
  correlates with the Zn fraction at r = 0.23, and an Otsu threshold on it is useless. After
  clipping pit pixels (3 robust SD) and smoothing over about 1.3 µm, r is 0.59 and the phases
  separate at accuracy 0.79. It is a domain-scale result, not a pixel-scale one.
- The polarity (β brighter) was also selected by the tuning. With the polarity fixed in advance
  from the physics the result is identical.

**Wire.** SE brightness reproduces the EDS classes where the EDS is confident and fails in the
mixed boundary class (Dice 0.69; Figure 7e). Smoothing the SE by 0.48 µm, the scale of the EDS
resolution, is what the tuning chose in both halves. "Bright means Nb" is one bit of supervision
taken from the EDS. The field has no Ta-barrier and no Sn-rich class to score: the Ta map exceeds
0.3 on 0.10 % of pixels, and Sn follows Nb.

**Wire filament lumping** (juror 4, item 4). An EDS-distinct filament is a connected component of
the EDS Nb-core class after erosion by 0.5 µm, which separates filaments that touch: 339 of them.
- Shipped table, 215 filament rows: 143 hold exactly one EDS-distinct filament, 58 (27 %) hold two
  or more (29 hold two, 8 hold three, 21 hold four or more, the largest 11), and 14 hold none
  because they are narrower than 1 µm. This is under-segmentation.
- No EDS-distinct filament is split across rows, so there is no over-segmentation. 6 filaments are
  in no row.
- With erosion 0.25 µm the under-segmented share is 31 %; with 0.75 µm it is 9 %, but then 133 rows
  hold no filament.
- A plain SE threshold is much worse: 27 of its 34 components above 2 µm² hold two or more
  filaments, and one holds 37.

**Polymer.** The two references disagree with each other: FIRE-soft pixels against AFM-raised
pixels give Dice 0.61 (0.52-0.70). The soft domains cover 10 % of the fine overlap and the raised
objects 21 %. A fast-channel score against either cannot be read as a material call. The broad
raised region is one object, so its interval reflects boundary placement only. FIRE reads that
region 19 % softer than its surroundings (stiffness ratio 0.81, as in afm.md; the 0.97 in
task1_task4_contrast.md is a per-feature value from a different mask).

## 3. EDS-supported classification (Part 2)

### 3.1 Brass, per pixel

Reran `fimi.eds.classify("brass")`; it reproduces eds.md.

| Quantity | α | β | Other |
|---|---|---|---|
| Pixels (of 8100) | 5108 | 2884 | 108 anomalous (low X-ray yield: pit, shadow) |
| Zn K fraction, mixture mean | 0.309 | 0.378 | |
| Intrinsic spread (SD) | 0.008 | 0.004 | per-pixel counting σ 0.018 |
| Zn K fraction, mean of pixels with P > 0.95 | 0.304 (0.303-0.305) | 0.386 (0.385-0.386) | selection pushes these outward |
| Zn wt %, standardless (central, range over k) | 38.6 (36.6-38.9) | 46.0 (44.0-46.4) | |
| Cu-Zn phase diagram at 454 °C | α limit 38.95-39.0 | β′ Cu-rich limit 45.0-45.5 | [Campbell2012], [Massalski] |

- 83 % of pixels have a class probability above 0.95; 1387 are ambiguous. The expected
  misclassification is 3.7 % from the posteriors and 3.6 % analytically at the median pixel σ
  (the two phase means are 3.8 pixel σ apart).
- The compositions sit on the two ends of the α + β′ tie line near 454 °C, within the standardless
  range. Below about 300 °C the published boundaries are estimates and differ by 1-3 at %
  [Eastman2020], so the comparison is not sharper than about 1 wt %. The standardless k-factor is
  the larger uncertainty on our side.
- The "inclusion" is a pit: Zn K fraction 0.317 ± 0.002, the α value, with all lines reduced
  (eds.md). Particle identities (Pb, Mn-P(-S), Fe-Mn) are ROI-spectrum calls in eds.md; 3 feature
  rows carry a new-element flag (Sn twice, Mn + S once).

### 3.2 Brass, point spectrum against the spectrum image

Not analyzed before. The point spectrum (25.0 s, 376 475 counts, 43 172 in the Cu K and Zn K
lines) was fitted with the same K-window model as the map (χ² per degree of freedom 0.93). As a
check of the fit, the summed spectra of the confident α and β pixels give 0.3045 and 0.3859, the
class means.

- **Composition: consistent.** Zn K fraction 0.3774 ± 0.0028, or 46.0 wt % Zn. That is 0.1 σ from
  the β mean and 7.8 σ from the α mean.
- **Location: not consistent.** The spectrum was saved in the SE experiment at (524.87, −266.60)
  µm, at the edge of the SE field. Mapped into the EDS image with the measured transform, the
  3 × 3 pixels there average 0.298 ± 0.006 and are all α; the nearest β pixel is 5.0 µm away.
  Taking the coordinates unchanged gives 0.307 ± 0.006, all α, nearest β 2.5 µm away. The EDS
  registration σ is 0.58 µm.
- So the two measurements agree on what β is and disagree on where the point was. The recorded
  position of the point spectrum cannot be trusted to better than several micrometers.

### 3.3 Per feature

A feature is classified when the EDS covers it, resolves it, and gives a class probability of at
least 0.8.

| Field | Features | Classified | Calls | Unclassified: no EDS | below EDS resolution | mixed (P < 0.8) |
|---|---|---|---|---|---|---|
| Brass | 136 | 6 | α 5, β 1 | 0 | 125 | 5 |
| Polymer fine | 234 | 0 | none | 171 | 63 | 0 |
| Polymer broad | 232 | 0 | none | 232 | 0 | 0 |
| Wire | 322 | 290 | Nb filament core 215, mixed boundary 60, Cu matrix 15 | 3 | 20 | 9 |

- Wire, per pixel: Nb filament core 0.40, mixed boundary 0.37, Cu matrix 0.23; 86 % of pixels have
  P ≥ 0.9. The maps are vendor-normalized with no counts, so there is no stoichiometry and no
  composition uncertainty, and "Nb filament core" means Nb-rich, not a verified Nb3Sn phase.
  No Ta-barrier or Sn-rich class exists in the 60 µm field.
- Polymer: confirmed that no vendor element map shows its element. Against the Si K window of the
  spectral cube the "Al" map correlates at r = 0.93 and the "Si" map at r = −0.01; the other ten
  maps have |r| ≤ 0.04. Si K gives about 8000 counts per pixel and C K about 1. EDS cannot
  separate PS from LDPE (both are C and H), and the map has no measured transform to the SEM.
  `classify("polymer")` returns thickness anomalies only (25 + 4 of 8100 pixels).

### 3.4 Smallest feature EDS can classify

- **Brass.** The map pixel is 0.45 µm. The K X-ray generation range at 15 kV is about 0.4 µm
  (Anderson-Hasler formula as given in Goldstein et al.; not re-checked against the source), so
  sampling and counts set the limit, not the interaction volume. A 2 σ α / β call needs about
  2 × 2 pixels, 0.9 µm. Attaching the call to a specific SE feature also needs the 0.58 µm
  registration σ: about 1.5 µm. The smallest classified feature is 1.7 µm wide.
- **Wire.** Pixel 0.06 µm, resolution about 0.5 µm (Nb L range 0.65 µm by the same formula).
  The smallest classified feature is 0.57 µm wide.

### 3.5 Shipping configuration (SE + EDS + AFM, no BSD, no FIRE)

The EDS class calls do not use BSD, so sections 3.1-3.4 are unchanged. What changes:

| Field | Rows that exist without BSD or FIRE | Rows lost | EDS-classified | Verdicts changed by dropping BSD evidence |
|---|---|---|---|---|
| Brass | 87 of 136 | 49 | 5 (α 4, β 1) | 5 |
| Polymer fine | 187 of 234 | 47 | 0 | 49 ("topography" 57 to 8, "undetermined" 71 to 120) |
| Polymer broad | 181 of 232 | 51 | 0 | 6 |
| Wire | 322 of 322 | 0 | 290 | 0 |

- Brass phases cannot be read from SE (section 2), so in the shipping configuration the phase map
  needs the 67.5 min EDS map.
- Detection with SE alone: section 1, last table.
- The thickness gauge (section 4.1) needs BSD and is not available.

## 4. Physics and consistency

### 4.1 The polymer "thickness gauge" (3a)

**Facts from the metadata.** BSD and SE at 7.5 kV. Sample "LDE-PS", described as "phase-separated
polymer on silicon". It is one film in one experiment file, imaged in two fields about 210 µm
apart (Region 4 at x −534.6, y −78.9; Region 3 at x −715.1, y 33.5), not two films. No nominal
film thickness is stated anywhere in the package.

**Mechanism.** The Kanaya-Okayama range at 7.5 kV is 1.8 µm in PS and 2.0 µm in polyethylene
[Goldstein2018, Eq. 1.5], so the beam passes through a sub-micrometer film. Silicon backscatters
about three times more than the polymer: measured η at 7 keV is 0.182 for Si and 0.071 for carbon
[Joy2004: Hunger and Küchler], 0.060 for PMMA [Joy2004]. A thicker film returns fewer electrons
from the silicon, so it is darker.

**Size and sign from a simple estimate.** Take η falling from η_Si to η_film over the depth that
holds 90 % of the backscattered electrons, D = 0.285 × the range for carbon [Goldstein2018,
Table 2.2], 0.52 µm for PS and 0.57 µm for polyethylene. A linear fall gives 7.7-8.6 nm of film per
1 % darkening and an exponential one 3.3-3.7. The sign is negative. The measured value sits inside
that bracket. We found no measured η(thickness) curve for a polymer on silicon, so the two shapes
are assumptions and this is an order-of-magnitude check. The estimate also says the gauge must
saturate for films thicker than about 0.5 µm at 7.5 kV. Per nm, polyethylene attenuates 6 % less
than PS (density 0.94 against 1.06 g/cm³ [ESTAR]; the 0.94 is generic polyethylene, LDPE is
usually quoted lower, not verified).

**One statement of the coefficient.** With the 0.048 detector offset subtracted and both maps in
the 0.5-8 µm band, the BSD sum darkens by 1 % for about 6 nm of AFM height, and defensible
analysis choices span 4.5 to 11 nm per 1 %. Without the offset every value is 1.5 times larger
(9 to 17).

| Analysis choice | Fine | Broad |
|---|---|---|
| All trusted AFM pixels, this rerun | −6.0 (−6.4 to −5.4), r −0.87 | −5.9 (−6.2 to −5.6), r −0.96 |
| Same, Task 2 / verification pass | −5.8 / −6.0 | −6.1 / −6.2 |
| Reverse regression (height as the regressor) | −7.9 (Task 2: −7.3; verification: −9.0) | −6.5 (−6.8) |
| A different pixel set (task1_task4_contrast.md) | −8.2 (−8.8 to −7.6) | −5.6 |
| One phase only: FIRE-selected matrix, this rerun | −4.5 (−5.1 to −3.0), r −0.71; reverse −9.1 | see next row |
| One level only (broad): outside / inside the raised region | | −5.7 (−6.1 to −5.3) / −6.2 (−6.9 to −5.5) |
| Features masked (task1_task4_contrast.md) | −6.2 (−7.6 to −4.7) | −5.2 (−6.7 to −3.8) |
| Per feature, matrix-like stiffness | −8.6 (−11.1 to −6.1), n = 19; earlier 11, n = 13 | −4.7 (−7.3 to −3.6), n = 75; earlier 9.5, n = 17 |
| Raised-region step | | 5.9 (288 nm, −49 %, region interiors); earlier 8.3-10 (216-260 nm, −26 %, edge band) |
| Without the 0.048 offset | × 1.48 | × 1.58 |

The interval quoted in the summary (−6.1 to −5.5) is the sampling interval of the first row only.

**The thickness-against-composition test.**
- Within one phase the relation survives. On matrix pixels selected by FIRE stiffness (71 % of the
  trusted fine-field pixels, at least 0.4 µm from soft or tall objects), BSD still follows height
  at r = −0.71. The height there varies by only 3.5 nm (SD), so the forward slope is diluted by
  noise; forward and reverse fits bracket it at 4.5 to 9.1 nm per 1 %. On the broad field the
  slope is the same on the two levels of the film (−5.7 and −6.2).
- Between phases it is confounded. Fitting contrast = a + b × height + d × [soft phase] on flat
  pixels of the fine field gives d = −2.1 % (−2.8 to −1.5): at equal height a soft domain is 2.1 %
  darker than the matrix. That is 45 % of the domains' contrast (−4.6 % for 27 nm of height).
  task1_task4_contrast.md found the same remainder (−2.3 % or −1.3 %).
- The density difference cannot explain this remainder if the soft domains are LDPE: a less dense
  phase of equal thickness would be brighter, not darker. Candidate causes are a domain that
  extends below the surface, a film that is thicker under the domains, or the contact-mode tip
  compressing the soft domains so that the AFM under-reads them. The data cannot separate these,
  and which phase is PS is itself undetermined.
- If the film were 300 nm thick, the 6 % density effect alone would be worth about 3 % of contrast
  between a PS column and a polyethylene column of equal thickness. That is as large as the domain
  contrast, so the juror's objection is material for the domains.

**What is established.** At 7.5 kV on this film the BSD sum falls as the AFM surface rises, on both
fields (r −0.87 and −0.96), with the sign and size expected for a polymer film on silicon, and the
relation holds within a single phase.

**What is not established.** That the quantity is film thickness: the AFM measures the top surface,
BSD responds to mass thickness, and no thickness reference exists (no nominal thickness, no
scratch to the substrate). The coefficient to better than a factor of about two. That one
coefficient reads domain heights correctly: the all-pixel fit is dominated by the domains on the
fine field and by the raised region on the broad field, where composition and height vary
together. "The BSD sum tracks film height" is a correlation with a plausible mechanism, and it is
relative, not absolute.

### 4.2 The brass pit depth (3b)

All three quoted numbers are the topography channel. They differ in definition.

| Number quoted | Where | What it is |
|---|---|---|
| 405 ± 10 nm | summary, README, errata | deepest point of the aligned two-pass mean, masked line leveling, outside the 38 start-transient rows (404 nm; 415 nm with them). The ± 10 is the spread of those two definitions only. |
| −365 ± 16 nm | demo card, video outline | feature-table relief: 2nd percentile inside the feature mask against a plane fitted to a ring around it. A robust floor, not the deepest point. |
| "20-24 % below the z-sensor" | README, errata | scale difference between the topography and z-position channels, not a depth. |

Rerun with an independent leveling (`outputs/metrics/pit.json`), two-pass mean:

| Channel | Deepest pixel | 1st percentile | 2nd percentile | Trace / retrace deepest |
|---|---|---|---|---|
| Topography | 395 nm (386 outside the transient rows) | 377 nm | 370 nm | 447 / 408 nm |
| z position (z-sensor) | 514 nm (501) | 489 nm | 480 nm | 592 / 526 nm |

- The 2nd percentile (370 nm) reproduces the demo card's 365 nm, so the summary and the card agree
  once the definition is matched.
- This rerun reads 20 nm shallower than afm.md (395 against 415) because it levels each pass
  separately without the fast-axis alignment. afm.md gives 362-460 nm across leveling schemes.
- Trace and retrace differ by 39-44 nm at the bottom, and by 55 nm RMS over the pit floor.
- The topography channel reads 0.77 of the z-sensor in this rerun (slope 0.769-0.775, r 0.997),
  23 % below. afm.md reports 0.73-0.75 from another estimator; `calibrate` carries a bracket of
  1.00-1.37.

**Single number.** The pit is 0.41 µm deep on the topography channel, with 0.36-0.46 µm covering
leveling, pass and definition. If the z-sensor is the calibrated channel the depth is 0.51 µm
(0.47-0.63). The package does not say which channel is calibrated, so the honest interval for the
physical depth is 0.36-0.63 µm. "405 ± 10 nm" should not be quoted as an uncertainty.

### 4.3 BSD height against AFM, ours and the vendor's (3c)

Rerun of `fimi.calibrate.score_heights` in one 0.5-8 µm band. A gain, an offset and two tilts are
fitted on one half of the AFM overlap and scored on the other; values are means over four folds.
The sealed overnight evaluation was not opened or rerun.

| Field | Beam | AFM relief in band (RMS) | Ours: r, RMSE | Vendor: r, RMSE | RMSE range over folds (ours; vendor) |
|---|---|---|---|---|---|
| Brass | 15 kV | 8.5 nm | 0.87, 4.3 nm | 0.87, 3.7 nm | 2.6-5.9; 2.5-5.0 |
| Polymer fine | 7.5 kV | 8.6 nm | 0.86, 5.2 nm | 0.86, 4.9 nm | 3.7-6.5; 3.5-6.0 |
| Polymer broad | 7.5 kV | 17.0 nm | 0.78, 11.4 nm | 0.65, 13.5 nm | 6.8-16.5; 8.5-19.5 |

- Ours and the vendor's are equal within the fold spread on brass and polymer fine; the vendor's
  mean error is the lower one on both. Ours has the lower mean error on polymer broad (11.4
  against 13.5 nm), but the fold ranges overlap and four folds of one field do not make an
  interval.
- Validity band 0.5-8 µm: below 0.5 µm r is 0.09-0.32 (task2_geometry.md). The AFM repeatability
  floor in this band is 0.6-0.9 nm.
- These are shape errors after a fitted gain. The gain is field-specific (ours 1.34, 2.50, 1.78 in
  this one-band fit; the vendor's 0.65, 1.38, 0.45), so neither height is absolute without AFM on
  the field. The nm values also carry the AFM z-scale bracket (up to × 1.37 on brass, 1.08 on
  fine, 1.25 on broad).
- The plane-free whole-band RMSE reproduces the README row: brass 6.9 against 5.9 nm, fine 6.6
  against 6.7, broad 23.8 against 32.7.

### 4.4 What "1 % of contrast" is 1 % of (3d)

It is a change of 0.01 in c = mean over the four quadrants of (S − 0.048) / (median(S) − 0.048) − 1,
that is, 1 % of the field-median BSD signal after subtracting the vendor's saved detector offset of
0.048, with c and the AFM height both band-passed to 0.5-8 µm. In raw signal the same step is
0.68 % (fine) or 0.63 % (broad).

### 4.5 The planner's cost model (3e)

The 60 s per AFM site (stage move, approach and settle) is an assumption, labeled as such in
`fimi.planner.ASSUMPTIONS` ("not recorded in the metadata"). The metadata neither supports nor
contradicts it: consecutive AFM scans in the package are 8.9-52 min apart, which includes operator
time. The same holds for the SE dwell (1 µs per pixel per average), the 10 s SE frame overhead and
the 10 s EDS point overhead. Recorded and used: the AFM line rate and tip speed, the EDS dwell of
0.5 s per pixel and the 25 s point spectrum.

## 5. Checks against the data package (juror 4)

### 5.1 Acquisition time of every channel

AFM frame time is lines / line rate. EDS map time is the recorded real time. SE and BSD frames
record only `pixelAverages` and an end-of-frame time, so their duration is not recorded; the only
bound is the gap to the previous frame's end. The planner's assumed value is given for comparison.

| Field | Channel | Size | Recorded setting | Acquisition time |
|---|---|---|---|---|
| Brass | SE + four BSD quadrants (one frame) | 1000 × 1000 | 15 kV, 32 pixel averages | not recorded; at most 8.3 min; planner assumes 42 s |
| Brass | EDS spectrum image | 90 × 90 | 15 kV, 0.5 s per pixel | 67.5 min (4050 s real, 4038 s live) |
| Brass | EDS point spectrum | 1 point | 15 kV | 25.0 s real, 24.97 s live |
| Brass | AFM contact (topography, deflection, z position) | 500 × 500 | 0.5 Hz | 16.7 min |
| Polymer fine | SE + BSD | 1000 × 1000 | 7.5 kV, 16 averages | not recorded; planner assumes 26 s |
| Polymer fine | SE 15 kV | 1000 × 1000 | 16 averages | not recorded; at most 9.1 min, including the kV change |
| Polymer fine | EDS spectrum image | 90 × 90 | 15 kV, 0.5 s per pixel | 67.5 min (4050 s real, 4034 s live) |
| Polymer fine | AFM contact | 500 × 500 | 1 Hz | 8.3 min |
| Polymer fine | AFM FIRE (stiffness, adhesion, topography) | 500 × 500 | 0.25 Hz | 33.3 min |
| Polymer broad | SE + BSD | 1000 × 1000 | 7.5 kV, 8 averages | not recorded; a neighboring 8-average frame took at most 2.6 min; planner assumes 18 s |
| Polymer broad | AFM FIRE | 500 × 500 | 0.25 Hz | 33.3 min |
| Wire 60 µm | SE | 4000 × 4000 | 15 kV, 1 average | not recorded; at most 9.6 min; planner assumes 26 s |
| Wire 60 µm | EDS maps (Cu, Nb, Sn, Ta) | 1000 × 1000 | dwell not recorded | not recorded; at most 44 min |
| Wire | AFM tapping, 20 µm (the exported scan) | 500 × 500 | 0.5 Hz | 16.7 min |
| Wire | AFM tapping, other saved regions | 800 and 1000 lines | 0.5 Hz | 26.7 and 33.3 min |

"The electron channels image a field in seconds" is wrong for EDS and unverified for SE and BSD.
The brass EDS map is the slowest acquisition in the package. The fast-and-slow framing holds only
as SE and BSD (fast, by assumption) against AFM and EDS (slow, recorded).

### 5.2 Which of the seven errata the package already states

| # | Erratum | What the package says | Status |
|---|---|---|---|
| 1 | Stage coordinates disagree by up to 20 µm | README: "saved scan coordinates and correlation flags are included in the sidecars. They help place scans but do not independently certify pixelwise registration." Brass AFM, SEM and BSD regions: `regionIsCorrelated: false`. Polymer: "All source regionIsCorrelated flags are false; no forced feature registration is claimed." Wire: "Treat cross-modal alignment as nominal unless independently validated." | Stated caveat. Our contribution is the measured offsets and transforms. |
| 2 | Vendor brass overlay 2.3 µm off | `cross_modal_registration.json`: "the feature anchor supports a visual registration for this review package, not a full-field quantitative validation" and "The broad field is not expected to show high pixelwise correlation across modalities." | Stated as visual only. The residual at the anchor is new. |
| 3 | "Processed" AFM removes relief | Each processed sidecar records a `Detrend` step in its pipeline string, and brass ships "acquired" files beside "processed" ones. Nothing says the detrend is unmasked or changes feature depths, and polymer broad exports processed channels only. | Recorded, not explained. The consequence (45-50 nm of the pit, 70-75 % of the broad step) is undisclosed. |
| 4 | Wire "60 µm" AFM file is the 20 µm scan | The package states the opposite. README: "This dataset includes a 60 µm SE/AFM/EDS field, a nested 20 µm AFM topography/phase field". `dataset_metadata.json` lists the file as "saved correlated AFM field", 60 µm wide. | Undisclosed error. |
| 5 | Brass EDS element maps are L-line maps | README: "element maps are recorded signal values, not calibrated concentrations." Sidecar: "Map pixels are exported as stored; no recalibration or intensity normalization was applied." The line is not named. | Missing information inside a stated caveat. |
| 6 | Polymer element maps do not show their elements | README: "The polymer EDS contrast is weak/noisy." Metadata: "Keep as optional exploratory evidence. It is weak/noisy at this sampling and includes a notable Si substrate signal". The files are still named for Al, Si and ten other elements, and the "Al" map is the Si K peak. | Undisclosed error (mislabeled maps) inside a stated caveat. |
| 7 | Vendor BSD height is in model units | README: "treat reconstructed topography as comparative data, not certified height standards" and "BSD data in the brass and polymer folders are experimental review material". The sidecar unit is still "um". | Stated caveat. Only the unit label needs fixing. |

Two undisclosed errors (4 and 6), one undocumented consequence (3), and four quantified caveats
(1, 2, 5, 7). The write-ups should not call all seven "problems in the data package".

## 6. Numbers that now disagree with the write-ups

| Where | Quoted | Now |
|---|---|---|
| summary.md line 8; video_outline.md shot 1 ("The electron image takes seconds") | SE and BSD "take seconds" | SE and BSD durations are not recorded (at most 2.6-9.6 min; 18-42 s is our assumption). EDS map 67.5 min, slower than AFM. |
| summary.md Table 1 and line 28; README line 27; video shot 3 and demo text | gauge −5.8, −6.1 nm per 1 %, CI −6.1 to −5.5 and −6.6 to −5.6 | about 6 nm per 1 %, range 4.5-11 across analysis choices (9-17 without the offset) |
| summary.md line 28 | "On polymer film the BSD sum measures thickness"; "A coefficient measured on one field therefore predicts height on the other" | tracks AFM height, relative only; soft domains 2.1 % darker than height explains; transfer between fields holds for the all-pixel fit only |
| README line 25 and line 46; sponsor_errata.md item 3; video shot 2 ("four-hundred-nanometer pit") | 405 ± 10 nm | 0.41 µm on the topography channel, 0.36-0.46 µm; 0.51 µm on the z-sensor |
| video_outline.md demo shot 4 | AFM −365 ± 16 nm next to the summary's 405 | same channel, 2nd percentile against deepest point; state the definition |
| README line 200; sponsor_errata.md smaller notes | topography 20-24 % below the z-sensor | 23 % in this rerun, 25-27 % in afm.md: quote 20-27 % |
| summary.md line 43; README line 41; video shot 2 | "seven problems in the data package" | two undisclosed errors, one undocumented consequence, four caveats the package states |
| task1_task4_contrast.md (not one of the four files, but the source of a claim) | α and β "not labelable per pixel" | true per raw pixel; separable at domain scale from the BSD sum (accuracy 0.79), not from SE |
| task1_task4_contrast.md | raised-region stiffness ratio 0.97; step 8.3-10 nm per 1 % | 0.81 from region interiors; step 5.9 nm per 1 % from region interiors |
| summary.md line 35; README line 26; video shot 3 | "347 of 924 features undetermined" | unchanged, but 441 of the 924 rows were not found on a fast channel, and in the shipping configuration the fine-field "topography" verdicts fall from 57 to 8 |

The summary already says "one polymer film imaged at two scales", which matches the metadata.

## 7. What is weak or could not be measured

- No reference is ground truth. AFM cannot see composition contrast, so detection precision is a
  lower bound. EDS at 0.45 µm pixels cannot judge phase boundaries.
- The AFM overlaps are small: 28 reference features on brass and 2 on the wire. The brass
  intervals are wide and the wire has no detection score.
- The detection reference uses the same detector family as the prediction. The second reference
  (a different algorithm on the same AFM data) gives lower precision on polymer fine (0.68).
- Detector thresholds were tuned by eye with the AFM visible. They were not retuned, but they are
  not blind.
- Segmentation settings were cross-fitted on two halves of one field. There is no second brass,
  wire or polymer sample, so nothing here tests transfer to a new sample.
- The brass α / β call from BSD rests on a 0.15 % contrast and about 1.3 µm of smoothing. It was
  not tested at another beam energy, magnification or detector gain.
- Wire classes come from vendor-normalized maps: Nb-rich, mixed, Cu. Nb3Sn, Ta and Sn-rich phases
  are not identified.
- The film-on-silicon estimate uses assumed shapes for η(thickness); the polymer η at 7.5 keV is
  taken from PMMA; LDPE density is not sourced.
- Cu-Zn boundaries below 300 °C are published as estimates. [Massalski] was read from a
  third-party copy of the assessed diagram, and the two CALPHAD assessments were not opened.
- The pit depth has no independent check (no step-height standard, no second tip).
- The point spectrum's position disagreement was not resolved.

## 8. Reproduce

```
.venv/bin/python -I scripts/metrics/run_metrics.py              # all sections, about 10 min
.venv/bin/python -I scripts/metrics/run_metrics.py --use-cache  # reuse the cached stacks, about 4 min
.venv/bin/python -I scripts/metrics/run_metrics.py --use-cache --only detect   # one section
.venv/bin/python -I scripts/figures/fig7_metrics.py
.venv/bin/python -I -m pytest -q
```

Sections: `stacks detect brass wire polymer eds gauge pit geometry times`. The cached stacks in
`outputs/metrics/cache/` are derived from the sponsor data and must stay local.

![Figure 7](../figures/fig7_metrics.png)

**Figure 7.** (a) Recall of AFM-detected features by the fast-channel detector against feature
size, with Wilson 95 % intervals; bins with fewer than three AFM features are not drawn. Titles
give overall precision and recall, and the Otsu baseline in parentheses. (b) Wire: EDS-distinct
filaments held by each filament row of the feature table. (c) Dice of fast-channel segmentations
against the slow reference, with the Otsu baseline on raw SE. (d, e) Confusion matrices as shares
of each EDS class.

## References

- [Goldstein2018] Goldstein et al., Scanning Electron Microscopy and X-Ray Microanalysis, 4th ed.,
  Springer 2018. Eq. 1.5 (Kanaya-Okayama range), Eq. 2.2 (Reuter fit to Heinrich's 20 keV data),
  Eq. 2.3 (mass-fraction mixing), Table 2.2 (depth holding 90 % of the backscattered electrons:
  0.285 of the range for carbon). doi:10.1007/978-1-4939-6676-9. Checked.
- [Joy2004] D. C. Joy, A Database of Electron-Solid Interactions, 2004 revision. Backscatter
  coefficients at 7 keV: C 0.071, Si 0.182 (Hunger and Küchler 1979); PMMA 0.060 (Joy and Joy
  1996). Checked in the database text, not in the original papers.
- [ESTAR] NIST ESTAR material tables: polystyrene 1.060 g/cm³, polyethylene 0.940 g/cm³. Checked.
- [Campbell2012] F. C. Campbell (ed.), Phase Diagrams: Understanding the Basics, ASM International
  2012, ch. 9, Fig. 9.3: α dissolves up to 39.0 wt % Zn at 455 °C and 35.2 % at 249 °C; β′ Cu-rich
  boundary 45.0 wt % at 454 °C. Checked.
- [Massalski] Miodownik's assessed Cu-Zn diagram in Massalski, Binary Alloy Phase Diagrams: α
  38.27 at % Zn (38.95 wt %) and β′ 44.8 at % (45.5 wt %) at 454 °C. Read from a third-party copy.
- [Eastman2020] Eastman, Zhang, Zhao, J. Phase Equilib. Diffus. 41:642 (2020),
  doi:10.1007/s11669-020-00831-3: boundaries below 300 °C are estimated. Checked.
- Not found or not opened: a measured η(thickness) curve for a polymer film on silicon (Niedrig,
  J. Appl. Phys. 53:R15, 1982, could not be retrieved); the Anderson-Hasler range formula at its
  source.
