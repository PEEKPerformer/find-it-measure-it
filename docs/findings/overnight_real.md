# Overnight real-data push: height from BSD, scored against AFM on held-out quadrants

Problem 1.22, "Find It, Measure It". Night of December 14–15, 2026. Every number below comes from the
three fields with AFM (brass main, polymer fine, polymer broad). Method development and selection
used one half of each AFM overlap (SELECT); the other half (REPORT) was scored once, at the end, for
configurations fixed beforehand. Figure: `docs/figures/fig5_overnight.png`.

## Summary

- **One configuration held up on the held-out half.** A network/classical hybrid plus a polymer-film
  thickness term, its coefficient transferred from the other polymer field, scored 0.749
  [0.709–0.787] of classical integration's 0.5–8 µm RMSE on REPORT (0.724 on SELECT). Per field:
  3.80 / 4.05 / 7.89 nm against 3.87 / 4.96 / 15.03 nm (brass / fine / broad).
- **The network alone did not.** The best network-only map (9-member ensemble, whole-field inference)
  and its Wiener hybrid scored 0.790 and 0.775 on SELECT but 1.012 and 1.008 on REPORT. All of the
  loss is the broad field's 260 nm step, which lies only in REPORT: a gain fitted on the step-free
  quadrant makes the step 1.76 times too tall. Without the dominant features they score 0.750 and
  0.757 on REPORT, as on SELECT.
- **Brass did not improve.** Every method gives 3.67–3.87 nm on brass REPORT.
- **Intervals.** Leave-one-field-out calibration brought coverage close to nominal on held-out
  texture (68 %: 0.66 / 0.84 / 0.74) but not at the step (broad 0.29 / 0.48). No interval exists for
  the gauge configuration.
- **The gauge disagreement is a pixel-set effect.** −5.9 nm per 1 % on AFM-valid fine pixels in both
  halves. −8.2 appears only when tip-limited and steep AFM pixels are included, and mainly in the
  REPORT half.
- **Selection pressure.** 152 scored trials on SELECT; 97 of 113 height-map rows beat classical
  there. The selected network map lost 0.22 in ratio from SELECT to REPORT, the gauge configuration
  0.025. REPORT was opened once.

## 1. Protocol

Only three fields have AFM: brass main, polymer fine and polymer broad. Every comparison in this
note is scored against those three AFM maps, so choosing among variants on them would be choosing
on the test set. Before any variant was scored, each AFM overlap was split into two regions.

**Split.** On the BSD pixel grid, the AFM footprint (geometry only, no AFM values) is cut at its
median row and median column. A 1 µm guard band on each side of both cuts is removed. The top-left
and bottom-right quadrants form SELECT; the top-right and bottom-left form REPORT. Each quadrant is
about 10 × 10 µm.

**Folds.** Every score is out-of-sample for the nuisance fit. On SELECT, the gain, offset and two
tilts are fitted on TL and the residual is scored on BR, then the reverse; REPORT does the same
with TR and BL. Band filtering (Gaussian low-pass differences, σ = 0.1874 λ, normalized convolution)
runs over the scored quadrant only, so no AFM pixel from the fit quadrant leaks into a scored band.
Methods that are themselves fitted to AFM (band fusion weights, gauge coefficients, interval
scales, fine-tuning) are fitted on the fit quadrant of each fold, or on the other two fields'
SELECT region (leave-one-field-out, LOFO).

**Validation of the scorer.** Given the harness's own spatial halves and band support over the
whole mask, `scripts/overnight/protocol.py` reproduces `fimi.calibrate.score_heights` to
0.00 nm on all three fields, including the documented whole-overlap classical numbers (brass 0.5–2 µm
r 0.69 / RMSE 2.00 nm, 2–8 µm 0.91 / 3.28 nm; fine 0.81 / 3.38, 0.87 / 2.69; broad 0.67 / 3.73,
0.79 / 9.31).

**Metrics, fixed before any result.** Primary: held-out RMSE (nm) in the 0.5–8 µm band after the
gain + plane fit, per field, and the geometric mean over the three fields of RMSE / classical RMSE
("ratio" below; 1.00 = classical integration, lower is better). Secondary: held-out r in the 0.5–2
and 2–8 µm bands, total plane-free RMSE, the fitted gain and its fold-to-fold spread, and the
coverage of the nominal 68 % and 95 % intervals.

**Dominant features.** Each field's dominant feature falls unevenly across the split:

| field | dominant feature | TL (SELECT) | BR (SELECT) | TR (REPORT) | BL (REPORT) | guard |
|---|---|---|---|---|---|---|
| brass main | 400 nm pit | 47 % | 0 | 26 % | 0 | 27 % |
| polymer fine | particles > 60 nm | 3 % | 29 % | 54 % | 3 % | 12 % |
| polymer broad | raised region, 260 nm step | 0 | 0 | 0 | 100 % | 0 |

SELECT broad therefore contains no step at all, while REPORT broad contains all of it. Every metric
is reported with and without the dominant feature.

**Seal on REPORT.** `protocol.quadrant()` refuses to return a REPORT quadrant unless
`outputs/overnight/selection.json` exists and `FIMI_OVERNIGHT_OPEN_REPORT=1` is set, and logs every
opening to `outputs/overnight/report_openings.jsonl`.

## 2. What was tried

All trials below were scored on SELECT only and appended to `outputs/overnight/ledger.jsonl`
(one row per trial, losers and failures included, with code hash, checkpoint sha256 and wall time).

**Baselines.** Classical integration (`fimi.bsd.reconstruct` defaults: weighted Poisson,
data-fitted detector geometry, no leak correction), the vendor's saved height, the 15-minute smoke
network, the three full cluster seeds (`full_s{0,1,2}/best.pt`), their 3-seed ensemble (slope
fields averaged, integrated once, seed spread added in quadrature to the aleatoric sd), and the
annealed final weights of the same three runs (`v1_full_s{k}_last`, step 120 000). The `best.pt`
files are the validation-NLL-best checkpoints at steps 4000, 26 000 and 2000, not the final weights.

**E1, inference settings.** Test-time augmentation over flips and 90° rotations, with the detector
quadrants permuted consistently (the quadrupole channel changes sign when a transform maps the
NW/NE pair axis onto the SW/SE axis; slopes rotate as vectors). Overlapping tiles. Running the
whole 1000 × 1000 field as one tile. Input variants: vendor azimuth table instead of the fitted
geometry, per-quadrant flat-fielding by a 20 µm low-pass, dark offset 0 instead of 0.048.

**E2, interval calibration.** The network's height sd rescaled by a temperature (rms z), or by the
68 % or 95 % quantile of |z|, fitted on the fit quadrant or leave-one-field-out; the same for the
aleatoric-only sd; a constant-sigma classical model as a reference; and block-wise split-conformal
scaling with 8 µm blocks (the longest scored wavelength), leave-one-field-out. Exchangeability
assumption: 8 µm blocks of the z-field are exchangeable across fields and quadrants.

**E3, band-wise fusion of network and classical.** Per band (< 0.5, 0.5–2, 2–8, > 8 µm), the AFM is
regressed on the two band-passed heights on the fit quadrant, giving a mixing weight (Wiener-style)
or two free gains; leave-one-field-out weights; and a fixed rule with nothing fitted (classical
below 8 µm, network above).

**E4, polymer thickness gauge.** The offset-corrected BSD sum contrast enters as a second height
channel: (a) fitted on the fit quadrant of the same field, broadband or per band; (b) transferred
from the other polymer field's SELECT (fine → broad, broad → fine) as one fixed coefficient in the
0.5–8 µm band, with only the slope height's gain and the plane fitted on the target. Brass has no
polymer film; in the transferred variant it keeps the base height alone.

**E5, few-shot adaptation.** The network fine-tuned on AFM slopes (AFM low-passed at 0.5 µm over the
training pixels only), loss 1 − correlation of the blurred, crop-mean-removed slopes plus a small
penalty tying the log-variances to the frozen model, lr 2e-5, ≤ 400 steps, early stopping on a
held-back strip (outer quarter of the training quadrant). (a) within field: trained on the fit
quadrant, scored on the other; (b) leave-one-field-out: trained on the other two fields' SELECT.

**E6.** (a) Per-3-µm-tile roughness (band RMS) predicted vs AFM. (b) A mechanism test for the
whole-field gain of E1: 512 px tiles with every GroupNorm layer frozen to the statistics of a
whole-field pass. (c) The leak-corrected classical reconstruction as the fusion partner in E3 and E4.
(d) Heights of individual AFM-segmented objects (fine particles, the brass pit, on REPORT also the broad
step), each map with its fold's nuisance fit. (e) The height gain fitted on the other polymer field's
SELECT instead of the fit quadrant. (d) and (e) are diagnostics outside the selection; (b) and (c)
entered their families like any other trial.

**AFM consumed.** Every configuration, classical included, fits its gain and plane on one fit
quadrant: 59 000–144 000 AFM-valid pixels on the BSD grid, from 168–231 AFM scan lines (brass TL
90 054 px / 168 lines, BR 143 898 / 230; fine TL 59 302 / 215, BR 59 309 / 228; broad TL 69 614 / 199,
BR 79 082 / 231). The Wiener weights (E3) come from the same quadrant. The transferred gauge (E4)
also uses the other polymer field's whole SELECT region (fine 118 611 px, broad 148 696 px). The
leave-one-field-out interval scale (E2) uses the other two fields' SELECT regions.

## 3. SELECT results, by experiment

All numbers in this section are SELECT-only: the geometric-mean ratio of the held-out 0.5–8 µm RMSE
to classical integration ("ratio"; classical = 1.000), followed by the per-field RMSE in nm for brass /
fine / broad. Classical itself is 2.97 / 5.64 / 9.39 nm.

### Baselines

The vendor height is worse than classical (1.123; broad 13.9 nm). The smoke network matches it
(1.004). The three full seeds at their default inference setting (512 px tiles) score 1.025, 0.951
and 1.055, and their 3-seed ensemble 0.923. The annealed final weights of the same runs (step 120 000)
score 1.055, 1.023 and 1.045 at that setting, so on real data the val-NLL-best early checkpoints and
the annealed ones are indistinguishable at 512 px tiles, even though the annealed weights reach about
5× lower height error on the synthetic validation set.

### E1: inference context matters more than anything else tried on the network

Running the network on the whole 1000 × 1000 field as one tile, instead of 512 px tiles with 64 px
overlap, was the largest single change of the night. Seed 1 went from 0.951 to 0.841 (brass 3.46 → 2.96,
broad 6.80 → 5.35 nm); seed 0 from 1.025 to 0.954; seed 2 from 1.055 to 1.015; the annealed seeds from
1.023–1.055 to 0.839–0.858. Wider tile overlap at 512 px (192 px) recovered only part of this (0.907),
so the gain comes from context, not from seam artifacts. The networks were trained on 256 px crops;
a whole field gives the integration-relevant long-wavelength slope structure that a 512 px tile cuts off.

Flip TTA (identity, two mirror flips, 180° rotation, with the quadrant permutation) helped single
models a little (seed 1 at 512 px 0.951 → 0.927; at whole-field 0.841 → 0.832) and the 8-element
dihedral set no more (0.923). Over the 6-member ensemble it did not help (0.823 vs 0.817). Input
variants did not help: the vendor azimuth table (0.960) and per-quadrant flat-fielding (0.963) were
worse; dark offset 0 instead of 0.048 helped one model at 512 px (0.919) and tied at whole field
(6-member ensemble 0.8166 vs 0.8173).

Ensembles at whole field: the three val-NLL-best seeds 0.865, the three annealed seeds 0.841, all six
0.817 (3.12 / 5.49 / 5.02 nm). The annealed seeds agree with each other more and are better on broad
(4.7–5.1 nm) but worse on fine (6.4–6.8 nm, worse than classical); the early seeds are the reverse,
which is why the 6-member average is the best network-only map.

**The v2 sweep (cluster agent, trained overnight on simulator v2).** At whole-field inference the
three v2 control seeds score 0.831, 0.800 and 0.866 (mean 0.832), against 0.839, 0.845 and 0.858
(mean 0.847) for the v1 annealed seeds. The ranges overlap, so v2 is not distinguishable from v1
at this setting. Their 3-seed ensemble scores 0.818. Adding them to the six v1 members gives a
9-member ensemble at 0.790 (3.01 / 5.57 / 4.62 nm), the best network-only map on SELECT.
Five single-seed variants, each one change against the v2 control, scored at whole-field inference:
384 px training crops 0.820, a wider network 0.820, the auxiliary contrast head 0.872, the band-weighted
spectral loss 0.880 and widened sim-to-real nuisance terms 0.902. The control seeds span 0.800–0.866,
so with one seed each only the nuisance variant falls outside that range, and it is worse. At the
cluster agent's default setting (512 px tiles) the same eight runs scored 0.898–1.049, the control
seeds 0.934–0.979.

Most of the network's SELECT advantage is on broad. Per fold (TL→BR, BR→TL), the 6-member ensemble
scores 6.0 / 4.0 nm on broad against 10.2 / 8.6 nm for classical, 6.9 / 4.1 against 7.1 / 4.2 nm on
fine, and 2.4 / 3.9 against 2.4 / 3.6 nm on brass, where it is slightly worse. These per-fold values
pool squared errors over 3 µm blocks.

### E2: interval calibration

Coverage is measured on the datum-free residual (both maps plane-removed on the scored quadrant),
z = |e| / √((g·sd)² + σ_AFM²), against the nominal 68 % and 95 %.

| ens6, whole field | brass 68 / 95 | fine 68 / 95 | broad 68 / 95 |
|---|---|---|---|
| raw sd (aleatoric ⊕ member spread) | 0.65 / 0.90 | 0.90 / 0.98 | 0.96 / 0.99 |
| aleatoric sd only | 0.54 / 0.80 | 0.51 / 0.78 | 0.46 / 0.76 |
| aleatoric × LOFO 68 %-quantile scale | 0.73 / 0.95 | 0.74 / 0.91 | 0.71 / 0.94 |
| raw × fit-quadrant 68 %-quantile scale | 0.67 / 0.91 | 0.67 / 0.85 | 0.70 / 0.93 |
| raw × LOFO 68 %-quantile scale | 0.55 / 0.81 | 0.91 / 0.98 | 0.97 / 0.99 |
| block conformal, 8 µm blocks, LOFO, 68 % | 0.51 / 0.77 | 0.92 / 0.98 | 0.97 / 0.99 |

The raw sd over-covers on the polymer fields and under-covers on brass because the member spread
is large on polymer and small on brass. Scaling the aleatoric sd alone by one factor learned on the
other two fields brings all three fields within 0.03 of 68 % and within 0.04 of 95 %. Block-wise
split conformal with blocks as long as the longest scored wavelength is not usable at this data
size: a held-out field has only 8 calibration blocks of 8 µm from the other two fields' SELECT, and a
95 % conformal bound needs at least 19, so the 95 % scale is infinite. Exchangeability assumption
for the LOFO scales: the z-scores of one field are exchangeable with those of the other two.

The same calibration was rerun on the 9-member ensemble once it became the network pick. Raw sd:
0.73 / 0.95, 0.92 / 0.98, 0.97 / 0.99 (brass, fine, broad; 68 / 95 %). Aleatoric sd scaled by the
LOFO 68 % quantile: 0.70 / 0.94, 0.72 / 0.89, 0.68 / 0.91. The rule picked the latter (mean
absolute coverage error 0.053 against 0.221 for the raw sd).

### E3: band-wise fusion of network and classical

Per-band Wiener-style weights fitted on the fit quadrant lowered the ratio of the 6-member ensemble
from 0.817 to 0.804 (3.07 / 5.35 / 4.97 nm). The same weights learned on the other two fields
(LOFO) were worse than the network alone (0.883), so the useful weights are field-specific. Free
per-band gains (0.820) and the fixed rule "classical below 8 µm, network above" (0.837) were between.

On the 9-member ensemble (section E1, v2 sweep) the Wiener hybrid scores 0.775 (3.00 / 5.30 / 4.60 nm).

### E4: polymer thickness gauge

The BSD sum contrast alone is a poor height map (1.341), but as a second channel on the polymer
fields it carries real 0.5–8 µm height information. Transferring the gauge coefficient from the
other polymer field's SELECT (fine → broad, broad → fine) and fitting only the slope height's gain and
plane on the target gave 0.785 on classical, 0.742 on the ensemble and 0.724 on the E3 hybrid
(3.07 / 4.90 / 3.97 nm). Fitting per-band coefficients on the same field gave 0.743–0.826; on brass
the contrast regressor over-fits (brass 4.04 nm vs 2.97), and restricting it to the polymer fields
removed that (0.743). Without the dominant features the transferred-gauge hybrid scores 0.723, so
the gain does not come from the fine field's tall particles (SELECT broad has no step to begin with).

The transferred coefficients, fitted jointly with the slope height on the other field's SELECT, are
−4.4 nm per 1 % contrast (broad → fine) and −5.2 nm per 1 % (fine → broad) with the network as the
slope height, and −5.4 / −3.7 nm per 1 % with classical.

A secondary metric exposed a problem with the full-band transfer. Adding the contrast term at every
wavelength raises the total plane-free RMSE on the polymer fields (fine 9.7 nm, broad 16.0 nm, against
6.1 and 6.5 nm for the network alone), because the sum contrast also carries < 0.5 µm and > 8 µm
structure that is not thickness at that coefficient. Adding it only in the 0.5–8 µm band keeps the
total RMSE at 5.8 / 6.2 nm and still improves the primary metric (0.759). The selection rule picks the
full-band version on the primary metric; the band-limited twin was added to the REPORT scoring as a
labeled extra before REPORT was opened.

On the 9-member ensemble the transferred-gauge hybrid scores 0.720 (3.00 / 4.97 / 3.94 nm) and its
band-limited twin 0.750. The first is within 1 % of the 6-member version (0.724), so the selection
rule's tie-break (equal fitted quantities, then the lower ratio without dominant features: 0.723
against 0.726) keeps the 6-member version.

### E5: few-shot real adaptation

Fine-tuning the best single model (annealed seed 0, whole-field inference) on AFM slopes of one
SELECT quadrant (42 000–107 000 AFM pixels, 164–228 AFM scan lines per fold) and scoring the other
quadrant changed the ratio from 0.839 to 0.832 (without dominant features 0.765 → 0.730). A tenfold
larger learning rate stopped early and gave 0.842. Leave-one-field-out adaptation (190 000–265 000 AFM
pixels from the other two fields) made the model worse (0.904). The adaptation lowered the slope
correlation loss on the held-back strip in every fold (for example brass 0.54 → 0.40), but almost none
of that reached the integrated height in the scored band.

### E6: why whole-field inference helps, and two smaller checks

The network normalizes with GroupNorm, whose statistics come from each input tile. Running seed 1
on the usual 512 px tiles, but with every GroupNorm layer frozen to the statistics of a whole-field
pass of the same input, scored 0.840 (2.95 / 5.92 / 5.35 nm). Whole-field inference scored 0.841
(2.96 / 5.92 / 5.35 nm) and plain 512 px tiles 0.951. With frozen statistics, the whole-field pass
reproduces the plain one to 7 × 10⁻⁷ in slope, so the hook itself changes nothing. The E1 gain
therefore comes from normalization statistics that differ from tile to tile, not from missing
context. A synthetic benchmark scored on 256 px crops cannot see this effect.

**Object heights.** RMSE over a band does not say whether a single feature is measured correctly.
Each map was given its fold's nuisance fit, then each AFM-segmented object lying in the scored
quadrant was measured: 25 fine-field particles (95th percentile above a 3 µm rolling background;
AFM median 29 nm, three above 60 nm) and the part of the brass pit inside TL (depth below a 1–2 µm
ring, AFM 181 nm). The pit depth is right to within 5 % for every map (classical 0.99 of the AFM,
ensemble 0.96). The particles are not. For the 22 particles up to 60 nm the median ratio to the AFM is
0.50 for classical, 0.55 for the vendor height, 0.71 for the ensemble, 0.73 for the Wiener hybrid
and 1.14 for the transferred-gauge hybrid (0.76 for its band-limited twin). The three particles above
60 nm come out at 0.35–0.46 of their AFM height in every map. The gauge rescues small polymer particles
partly and overshoots them; no method measures the tall ones. The same measurement, with the broad
field's step added, runs once on REPORT inside FINAL.

**Gain transferred between the polymer fields.** The protocol fits each map's gain on one
10 µm quadrant. On fine that gain is unstable for every method: the ensemble's two folds give 1.25
and 2.18, classical's 2.31 and 3.89. A gain fitted instead on both SELECT quadrants of the other
polymer field, with only offset and tilts fitted on the target, lowered the fine 0.5–8 µm RMSE of the
ensemble from 5.49 to 4.24 nm, of the 3-seed ensemble from 5.56 to 4.49 nm and of classical from 5.64
to 5.37 nm. On broad it was neutral for the networks (5.02 → 5.34, 5.93 → 5.98 nm) and helped
classical (9.39 → 8.79 nm). It hurt the vendor height (fine 5.42 → 7.33 nm), whose transferred gain
was 0.21. Two readings fit this. The networks compress tall features (see the object heights
above), so a gain fitted on a quadrant with or without tall particles differs. And one 10 µm
quadrant is a small calibration sample. Either way, the per-quadrant gain fit is the noisiest step
of the protocol on fine. It applies to every method alike, so the ratios stay comparable.

The leak-corrected classical reconstruction (0.867 on its own) did not help as the fusion
partner: the Wiener hybrid went from 0.804 to 0.828 and the transferred-gauge hybrid from 0.724 to
0.732. Only the fixed rule improved (0.837 → 0.811), and it stays behind the default Wiener hybrid.


Tile roughness: per 3 µm tile (14–18 tiles per field on SELECT), the log RMS of the 0.5–8 µm band was correlated with
the AFM's. On brass every map reaches r = 0.86–0.91. On broad the networks reach 0.91–0.95 against 0.75
for classical and 0.57 for the vendor height, and the ensemble's tile RMS falls within a factor 1.5 of
the AFM's in 87 % of tiles (classical 53 %). On fine no map exceeds 0.56. With so few tiles this is a
diagnostic, not a result.

## 4. Selection (SELECT only, before REPORT was opened)

`scripts/overnight/select_final.py` applied the rule in `outputs/overnight/selection_rule.md` to the
ledger and wrote `outputs/overnight/selection.json` at 06:14:21. REPORT was opened at 06:15:25.
Within each family the rule takes the lowest SELECT ratio. Configurations within 1 % of the best
go to the one with fewer fitted quantities, then to the lower ratio without dominant features.

| family | selected | SELECT ratio | without dominant features | trials in family | runner-up |
|---|---|---|---|---|---|
| network-only | `ens6v2_tile1024` (6 v1 + 3 v2 members, whole-field tile) | 0.790 | 0.763 | 59 | `v2_ctrl_s1_tile1024` 0.800 |
| hybrid | `e3_wiener[ens6v2_tile1024]` (band-wise Wiener fusion with classical) | 0.775 | 0.761 | 18 | `e3_wiener[ens6_tile1024]` 0.804 |
| with gauge | `e4_xfer_h[ens6_tile1024]` (Wiener hybrid + transferred polymer gauge, full band) | 0.724 | 0.723 | 27 | `e4_xfer_h[ens6v2_tile1024]` 0.720, within 1 %; lost the tie-break on 0.726 without dominant features |
| classical control (extra) | `classical_leak` (leak-corrected classical integration) | 0.867 | 0.873 | 6 | `e3_bandgain_c` 0.981 |

Interval calibration was chosen for the selected network map: the E2 configuration whose SELECT
coverage is closest to nominal (mean over fields of |cov68 − 0.68| + |cov95 − 0.95|), preferring a
leave-one-field-out version within 0.02. The pick was `e2_q68_lofo_alea[ens6v2_tile1024]` (the ensemble's aleatoric sd, scaled by the 68 % quantile of |z| on the other two fields) (score 0.053, against 0.221
for the raw sd).

Also scored on REPORT, but not selected: classical integration, the vendor height, the smoke
network and the 3-seed ensemble at 512 px tiles (the reference points of earlier notes); the best
classical-only variant (leak correction on) as a control; and the band-limited twin of the selected
gauge configuration (section 9, item 6).

## 5. REPORT (TR + BL), opened once

`selection.json` was written at 06:14:21. `final.py` opened REPORT at 06:15:25 and finished at
06:16:43, in one process. `report_openings.jsonl` holds 73 entries, all from that process: 34 reads
each of the TR and BL quadrants, two gauge checks each on REPORT and on the whole overlap, and the
evaluation call itself. Nothing was refitted or reselected afterward. Intervals are 95 % spatial-block
bootstrap intervals (3 µm blocks; probably too narrow, section 9 item 9). P(ratio < 1) is the
fraction of bootstrap draws in which the configuration beats classical. In the secondary-metrics
table, fold 1 fits gain and plane on TR and scores BL; fold 2 does the reverse.

Figure 5 (`docs/figures/fig5_overnight.png`): (a) every scored SELECT trial by family, the selected
configuration circled; (b) SELECT (open) against REPORT (filled, with interval) for the baselines and
selections, the small marker being REPORT without dominant features; (c) REPORT 0.5–8 µm RMSE per
field; (d) REPORT coverage of the selected network map's intervals, raw sd (open) and calibrated
(filled), circles at 68 % and squares at 95 %.

### 0.5–8 µm RMSE, all pixels

| method | brass | fine | broad | ratio to classical (geo mean) | P(ratio < 1) |
|---|---|---|---|---|---|
| classical integration | 3.87 [3.10–4.72] | 4.96 [4.29–5.55] | 15.03 [12.49–17.45] | 1.000 [1.000–1.000] | — |
| vendor height | 3.67 [2.86–4.50] | 5.28 [4.71–5.90] | 18.63 [15.43–21.49] | 1.078 [1.016–1.153] | 0.01 |
| smoke network (512 px tiles) | 3.70 [2.95–4.53] | 5.22 [4.57–5.83] | 16.11 [13.79–18.45] | 1.025 [0.955–1.108] | 0.25 |
| 3-seed ensemble (512 px tiles) | 3.68 [2.94–4.50] | 4.95 [4.29–5.61] | 17.30 [13.53–20.66] | 1.030 [0.966–1.085] | 0.18 |
| selected network: `ens6v2_tile1024` | 3.76 [2.98–4.60] | 4.53 [3.65–5.36] | 17.56 [13.70–20.57] | 1.012 [0.943–1.075] | 0.40 |
| selected hybrid: `e3_wiener[ens6v2_tile1024]` | 3.79 [3.00–4.62] | 4.44 [3.68–5.14] | 17.57 [13.71–20.59] | 1.008 [0.943–1.066] | 0.43 |
| selected gauge: `e4_xfer_h[ens6_tile1024]` | 3.80 [3.02–4.64] | 4.05 [3.33–4.71] | 7.89 [6.33–9.13] | 0.749 [0.709–0.787] | 1.00 |
| classical (extra): `classical_leak` | 3.86 [3.10–4.69] | 5.06 [4.41–5.67] | 16.33 [12.66–19.83] | 1.033 [0.989–1.072] | 0.07 |
| gauge_band (extra): `e4_xfer_h_band[ens6_tile1024]` | 3.80 [3.02–4.64] | 4.15 [3.41–4.83] | 9.13 [7.93–10.16] | 0.793 [0.753–0.834] | 1.00 |

### 0.5–8 µm RMSE, without dominant features

| method | brass | fine | broad | ratio to classical (geo mean) | P(ratio < 1) |
|---|---|---|---|---|---|
| classical integration | 3.80 [2.98–4.66] | 3.61 [2.96–4.30] | 9.15 [8.19–9.86] | 1.000 [1.000–1.000] | — |
| vendor height | 3.55 [2.76–4.35] | 4.34 [3.71–5.04] | 9.46 [8.48–10.44] | 1.051 [1.011–1.108] | 0.01 |
| smoke network (512 px tiles) | 3.72 [2.89–4.56] | 3.79 [2.97–4.65] | 9.13 [8.13–9.97] | 1.009 [0.955–1.059] | 0.41 |
| 3-seed ensemble (512 px tiles) | 3.65 [2.82–4.51] | 3.56 [2.80–4.32] | 6.59 [5.99–7.19] | 0.881 [0.835–0.931] | 1.00 |
| selected network: `ens6v2_tile1024` | 3.72 [2.86–4.60] | 3.01 [2.08–3.84] | 4.72 [4.34–5.03] | 0.750 [0.697–0.785] | 1.00 |
| selected hybrid: `e3_wiener[ens6v2_tile1024]` | 3.73 [2.89–4.59] | 3.09 [2.33–3.82] | 4.73 [4.33–5.03] | 0.757 [0.721–0.790] | 1.00 |
| selected gauge: `e4_xfer_h[ens6_tile1024]` | 3.74 [2.91–4.61] | 2.58 [1.78–3.28] | 3.50 [3.19–3.83] | 0.645 [0.595–0.685] | 1.00 |
| classical (extra): `classical_leak` | 3.79 [2.97–4.65] | 3.79 [3.16–4.45] | 7.54 [6.60–8.46] | 0.952 [0.909–1.004] | 0.96 |
| gauge_band (extra): `e4_xfer_h_band[ens6_tile1024]` | 3.74 [2.91–4.61] | 2.73 [1.92–3.44] | 5.89 [5.41–6.42] | 0.783 [0.728–0.827] | 1.00 |

### SELECT vs REPORT

| configuration | SELECT ratio | REPORT ratio | SELECT nodom | REPORT nodom | REPORT per field (nm) |
|---|---|---|---|---|---|
| classical integration | 1.000 [1.000–1.000] | 1.000 [1.000–1.000] | 1.000 | 1.000 | 3.87 / 4.96 / 15.03 |
| vendor height | 1.123 [1.068–1.165] | 1.078 [1.016–1.153] | 1.113 | 1.051 | 3.67 / 5.28 / 18.63 |
| smoke network (512 px tiles) | 1.004 [0.927–1.088] | 1.025 [0.955–1.108] | 1.004 | 1.009 | 3.70 / 5.22 / 16.11 |
| 3-seed ensemble (512 px tiles) | 0.923 [0.838–1.026] | 1.030 [0.966–1.085] | 0.895 | 0.881 | 3.68 / 4.95 / 17.30 |
| selected network: `ens6v2_tile1024` | 0.790 [0.725–0.880] | 1.012 [0.943–1.075] | 0.763 | 0.750 | 3.76 / 4.53 / 17.56 |
| selected hybrid: `e3_wiener[ens6v2_tile1024]` | 0.775 [0.717–0.862] | 1.008 [0.943–1.066] | 0.761 | 0.757 | 3.79 / 4.44 / 17.57 |
| selected gauge: `e4_xfer_h[ens6_tile1024]` | 0.724 [0.664–0.815] | 0.749 [0.709–0.787] | 0.723 | 0.645 | 3.80 / 4.05 / 7.89 |
| classical (extra): `classical_leak` | 0.867 [0.815–0.949] | 1.033 [0.989–1.072] | 0.873 | 0.952 | 3.86 / 5.06 / 16.33 |
| gauge_band (extra): `e4_xfer_h_band[ens6_tile1024]` | 0.759 [0.700–0.846] | 0.793 [0.753–0.834] | 0.751 | 0.783 | 3.80 / 4.15 / 9.13 |

### Secondary metrics

| method | field | r 0.5–2 µm | r 2–8 µm | total plane-free RMSE (nm) | gain (fold 1, fold 2) |
|---|---|---|---|---|---|
| classical integration | brass | 0.63 | 0.64 | 4.6 | 1.37 (1.22, 1.52) |
| classical integration | fine | 0.83 | 0.84 | 6.1 | 3.60 (3.57, 3.62) |
| classical integration | broad | 0.69 | 0.80 | 26.7 | 1.97 (2.42, 1.52) |
| vendor height | brass | 0.63 | 0.71 | 4.8 | 0.59 (0.52, 0.67) |
| vendor height | fine | 0.83 | 0.78 | 6.1 | 1.64 (1.58, 1.70) |
| vendor height | broad | 0.66 | 0.74 | 25.4 | 0.58 (0.63, 0.53) |
| smoke network (512 px tiles) | brass | 0.64 | 0.70 | 4.6 | 0.68 (0.70, 0.67) |
| smoke network (512 px tiles) | fine | 0.82 | 0.89 | 6.5 | 1.97 (2.01, 1.93) |
| smoke network (512 px tiles) | broad | 0.61 | 0.59 | 23.9 | 1.04 (0.74, 1.35) |
| 3-seed ensemble (512 px tiles) | brass | 0.64 | 0.71 | 4.6 | 0.54 (0.50, 0.57) |
| 3-seed ensemble (512 px tiles) | fine | 0.85 | 0.93 | 5.9 | 1.68 (1.80, 1.56) |
| 3-seed ensemble (512 px tiles) | broad | 0.65 | 0.61 | 27.2 | 1.10 (1.36, 0.84) |
| selected network: `ens6v2_tile1024` | brass | 0.65 | 0.66 | 4.6 | 0.63 (0.61, 0.66) |
| selected network: `ens6v2_tile1024` | fine | 0.87 | 0.93 | 5.4 | 2.17 (2.40, 1.94) |
| selected network: `ens6v2_tile1024` | broad | 0.74 | 0.94 | 32.1 | 1.53 (2.01, 1.06) |
| selected hybrid: `e3_wiener[ens6v2_tile1024]` | brass | 0.65 | 0.64 | 4.4 | 0.66 (0.61, 0.72) |
| selected hybrid: `e3_wiener[ens6v2_tile1024]` | fine | 0.86 | 0.90 | 5.4 | 2.52 (2.69, 2.34) |
| selected hybrid: `e3_wiener[ens6v2_tile1024]` | broad | 0.73 | 0.94 | 32.1 | 1.54 (2.01, 1.06) |
| selected gauge: `e4_xfer_h[ens6_tile1024]` | brass | 0.65 | 0.64 | 4.5 | 0.64 (0.59, 0.70) |
| selected gauge: `e4_xfer_h[ens6_tile1024]` | fine | 0.86 | 0.93 | 9.4 | fixed in builder |
| selected gauge: `e4_xfer_h[ens6_tile1024]` | broad | 0.79 | 0.96 | 21.9 | fixed in builder |
| classical (extra): `classical_leak` | brass | 0.63 | 0.64 | 4.6 | 1.37 (1.22, 1.51) |
| classical (extra): `classical_leak` | fine | 0.83 | 0.82 | 6.1 | 3.62 (3.50, 3.74) |
| classical (extra): `classical_leak` | broad | 0.67 | 0.44 | 22.6 | 2.52 (3.03, 2.01) |
| gauge_band (extra): `e4_xfer_h_band[ens6_tile1024]` | brass | 0.65 | 0.64 | 4.5 | 0.64 (0.59, 0.70) |
| gauge_band (extra): `e4_xfer_h_band[ens6_tile1024]` | fine | 0.85 | 0.92 | 5.2 | fixed in builder |
| gauge_band (extra): `e4_xfer_h_band[ens6_tile1024]` | broad | 0.79 | 0.83 | 11.4 | fixed in builder |

### What happened

**Only the gauge configuration held up.** The selected gauge configuration scores 0.749
[0.709–0.787] on REPORT against 0.724 on SELECT, with P(ratio < 1) = 1.00. Its band-limited twin
scores 0.793 [0.753–0.834]. Both improvements come from the polymer fields: on fine the
gauge configuration reaches 4.05 nm against 4.96 for classical, and on broad 7.89 nm against 15.03.

**The network-only and hybrid picks fell back to classical.** They score 1.012 [0.943–1.075] and
1.008 [0.943–1.066] on REPORT, against 0.790 and 0.775 on SELECT. The whole loss is on broad
(17.6 nm against 15.0 for classical). Brass and fine are no worse than classical, and fine is better
(4.53 and 4.44 nm against 4.96). Without the dominant features the two picks score 0.750 and 0.757,
the same as on SELECT (0.763 and 0.761). The network's advantage on texture therefore carried over
to REPORT; what broke it is the broad field's 260 nm step, which lies entirely in REPORT (64 % of BL)
and which SELECT could not test (section 9 item 10).

**Mechanism on broad: one gain cannot serve both the step and the texture.** Each REPORT fold fits
gain and plane on one quadrant and scores the other. On broad, the network's fitted gain is 2.01 on
TR (no step) and 1.06 on BL (the step). Carried from TR into BL, a gain of 2.01 makes the network's
step 1.76 times the AFM step of 241 nm. Before the gain the network reproduces the step at about
0.88 of its AFM height (1.76 / 2.01), but the 0.5–8 µm texture at about half. Classical integration
has the same problem in milder form (gains 2.42 and 1.52; step 1.29 times AFM). The network's broad
map is well correlated with AFM in the 2–8 µm band (r 0.94 against 0.80 for classical); its error is
the amplitude, not the shape. In the gauge configurations part of the step is carried by the
contrast term, whose coefficient was fixed on the other polymer field, so less of the step depends on
a gain fitted on a step-free quadrant. That reading is an inference from the step ratios (1.35 for
the gauge configuration, 1.00 for its band twin), not a separate test.

**The SELECT-only winners among the controls also regressed.** The 3-seed ensemble went from 0.923
to 1.030, and leak-corrected classical from 0.867 to 1.033. Both, like the selected network, still
beat classical without the dominant features (0.881 and 0.952).

**Brass did not move.** Every method lies between 3.67 and 3.87 nm on brass REPORT, inside each
other's intervals. Nothing tried overnight improved brass on either half.

### Total height and coverage

The total plane-free RMSE (all wavelengths, plane removed, no gain) is the check on whether the
0.5–8 µm improvement costs accuracy elsewhere. On REPORT fine it is 6.1 nm for classical, 5.4 for the
selected network, 9.4 for the selected gauge configuration and 5.2 for its band twin; on broad 26.7,
32.1, 21.9 and 11.4 nm. The full-band gauge term costs total accuracy on fine, as it did on SELECT.
The band twin is the most accurate map on both polymer fields by this measure.

Coverage is reported for the selected network map only; no interval was calibrated for the gauge or
hybrid configurations. Coverage is the fraction of AFM pixels whose datum-free residual lies inside
the nominal interval.

| interval | brass 68 / 95 % | fine 68 / 95 % | broad 68 / 95 % |
|---|---|---|---|
| raw sd, SELECT | 0.73 / 0.95 | 0.92 / 0.98 | 0.97 / 0.99 |
| calibrated, SELECT | 0.70 / 0.94 | 0.72 / 0.89 | 0.68 / 0.91 |
| raw sd, REPORT | 0.72 / 0.93 | 0.95 / 0.98 | 0.70 / 0.90 |
| calibrated, REPORT | 0.62 / 0.88 | 0.79 / 0.96 | 0.29 / 0.48 |
| raw sd, REPORT without dominant features | 0.75 / 0.94 | 0.98 / 0.99 | 0.99 / 1.00 |
| calibrated, REPORT without dominant features | 0.66 / 0.91 | 0.84 / 0.98 | 0.74 / 0.94 |

Away from the dominant features the calibration did what it was chosen to do: it brought the
polymer fields from 0.98–0.99 down to 0.74–0.84 at 68 %, and brass stayed close to nominal. At the
broad step it failed badly. With all broad REPORT pixels the rms of residual / calibrated sd is 4.2
(1.04 without the step), and coverage falls to 0.29 / 0.48. The raw sd looks better on broad with all pixels (0.70 / 0.90)
only because it is two to three times too wide on the texture. Neither interval knows about the
gain error at the step.

### Object heights on REPORT

The same diagnostic as on SELECT (section 3, E6), using each fold's fitted gain and plane.

| field | objects (AFM median, max nm) | method | median ratio to AFM | ≤ 60 nm | > 60 nm | RMSE (nm) | r |
|---|---|---|---|---|---|---|---|
| fine particles | 26 (41, 297) | classical integration | 0.66 | 0.74 (n 16) | 0.58 (n 10) | 46.0 | 0.98 |
| fine particles |  | vendor height | 0.66 | 0.69 (n 16) | 0.59 (n 10) | 45.0 | 0.98 |
| fine particles |  | selected network: `ens6v2_tile1024` | 0.92 | 1.13 (n 16) | 0.26 (n 10) | 83.9 | 0.50 |
| fine particles |  | selected hybrid: `e3_wiener[ens6v2_tile1024]` | 0.87 | 1.04 (n 16) | 0.37 (n 10) | 73.5 | 0.83 |
| fine particles |  | selected gauge: `e4_xfer_h[ens6_tile1024]` | 0.83 | 0.98 (n 16) | 0.48 (n 10) | 63.3 | 0.95 |
| fine particles |  | gauge_band (extra): `e4_xfer_h_band[ens6_tile1024]` | 0.78 | 0.89 (n 16) | 0.47 (n 10) | 64.9 | 0.92 |
| brass pit depth | 1 (375, 375) | classical integration | 0.97 | — | — | 11.7 | — |
| brass pit depth |  | vendor height | 0.89 | — | — | 41.3 | — |
| brass pit depth |  | selected network: `ens6v2_tile1024` | 0.81 | — | — | 70.6 | — |
| brass pit depth |  | selected hybrid: `e3_wiener[ens6v2_tile1024]` | 0.90 | — | — | 37.6 | — |
| brass pit depth |  | selected gauge: `e4_xfer_h[ens6_tile1024]` | 0.90 | — | — | 37.6 | — |
| brass pit depth |  | gauge_band (extra): `e4_xfer_h_band[ens6_tile1024]` | 0.90 | — | — | 37.6 | — |
| broad step height | 1 (241, 241) | classical integration | 1.29 | — | — | 69.2 | — |
| broad step height |  | vendor height | 0.80 | — | — | 49.0 | — |
| broad step height |  | selected network: `ens6v2_tile1024` | 1.76 | — | — | 183.0 | — |
| broad step height |  | selected hybrid: `e3_wiener[ens6v2_tile1024]` | 1.76 | — | — | 183.0 | — |
| broad step height |  | selected gauge: `e4_xfer_h[ens6_tile1024]` | 1.35 | — | — | 83.6 | — |
| broad step height |  | gauge_band (extra): `e4_xfer_h_band[ens6_tile1024]` | 1.00 | — | — | 0.1 | — |

On the fine field the network maps give the small particles (≤ 60 nm, n 16) about the right height
(network 1.13, hybrid 1.04, gauge configuration 0.98 times AFM), where classical and vendor give
0.74 and 0.69. On the tall particles (> 60 nm, n 10, up to 297 nm) every map is too low, and the
network-only map worst (0.26, against 0.58 for classical). Across particles, classical ranks the
heights almost perfectly (r 0.98) with a constant shortfall; the network-only map does not (r 0.50).
On SELECT, where only 3 of 25 particles exceeded 60 nm, the network's small-particle ratio was 0.71,
so the small-particle result moved between halves with the fitted gain (fine network gains 1.25 /
2.18 on SELECT, 2.40 / 1.94 on REPORT). The brass pit (375 nm in REPORT) comes out at 0.81–0.97 of
its AFM depth, classical closest. The hybrid and both gauge configurations give the same pit depth
(0.90) although two ensembles are involved. On brass the gauge term is off and the Wiener weight of
each band is clipped to [0, 1], so at the pit's length scale these maps are probably the same
classical-dominated mixture. This was not checked, because checking would reopen REPORT.

## 6. The fine-field gauge disagreement (−5.8 vs −8.2 nm per 1 %)

FINAL repeated the E4 diagnostic on REPORT and on the whole overlap, switching one implementation
difference at a time.

| fine field, nm per 1 % contrast | SELECT | REPORT | whole overlap |
|---|---|---|---|
| AFM-valid pixels, local registration (task 2) | −5.87 | −5.88 | −5.79 |
| all finite AFM pixels (incl. tip-limited and steep) | −6.94 | −8.02 | −7.45 |
| AFM-valid + 4 µm edge erosion | −5.32 | −6.64 | −6.07 |
| all finite + 4 µm edge erosion (as in `features`) | −5.38 | −9.18 | −8.16 |
| AFM-valid, without dominant feature | −4.84 | −5.72 | −5.38 |

The −8.2 reproduces on the whole overlap (−8.16) with the pixel set that `features` used: every
finite AFM pixel, including those the task-2 mask rejects as tip-limited or too steep, after a 4 µm
edge erosion. On AFM-valid pixels the coefficient is −5.8 to −5.9 on SELECT, REPORT and the whole
overlap alike. The steeper value appears only when the rejected pixels are included, and only in the
REPORT half (−9.18 there against −5.38 on SELECT). REPORT holds 57 % of the tall-particle area and
SELECT 32 %, and the tip-limited and steep pixels are expected mostly on and around those particles
(from how the mask is defined; they were not counted per particle). On the broad field every variant
gives −5.5 to −6.2 on the whole overlap.

The defensible coefficient is therefore about −6 nm per 1 % on AFM-valid pixels, the same on both
polymer fields within the intervals. That agreement is what lets the gauge transfer from one polymer
field to the other. The −8.2 is not an arithmetic error; it comes from including pixels whose AFM
height the task-2 mask does not trust.

## 7. The old whole-overlap protocol (run after FINAL)

This section uses REPORT AFM. It was run after `report_scores.json` existed, for comparison with the
smoke-model table in `sim_and_nn.md` (section 5) only, and nothing was selected or refitted from it.

`scripts/eval_recon_real.py` was run unchanged on the three val-NLL-best checkpoints
(`full_s0/s1/s2/best.pt`, steps 4000, 26 000 and 2000) with its default inference settings
(512 px tiles). Its protocol differs from the one above. It scores the whole AFM overlap, fits one
gain and an offset plane on one spatial half and scores the other half (4 folds), and reports the
total RMSE over all wavelengths, which the > 8 µm content dominates. The interval coverage is that of
the raw network sd, uncalibrated. Outputs: `outputs/nn/real_full_s{0,1,2}/eval_real.json`.

| field | method | all | 0.5–2 µm | 2–8 µm | > 8 µm | gain | cov68 / cov95 |
|---|---|---|---|---|---|---|---|
| brass | smoke | 0.836 / 16.6 | 0.691 / 2.0 | 0.912 / 3.5 | 0.816 / 14.4 | 0.75 | 0.13 / 0.28 |
|  | full_s0 | 0.859 / 17.3 | 0.681 / 2.0 | 0.906 / 4.0 | 0.872 / 15.0 | 0.56 | 0.13 / 0.26 |
|  | full_s1 | 0.863 / 15.3 | 0.701 / 1.9 | 0.924 / 2.9 | 0.867 / 13.4 | 0.69 | 0.14 / 0.30 |
|  | full_s2 | 0.971 / 17.5 | 0.678 / 2.0 | 0.915 / 4.1 | 0.985 / 15.1 | 0.57 | 0.18 / 0.36 |
| | classical | 0.577 / 15.9 | 0.688 / 2.0 | 0.913 / 3.3 | 0.322 / 13.9 | 1.34 | |
| | classical_leak | 0.582 / 16.2 | 0.690 / 2.0 | 0.913 / 3.3 | 0.339 / 14.2 | 1.33 | |
| | vendor | 0.657 / 10.8 | 0.688 / 1.9 | 0.916 / 2.6 | 0.451 / 9.0 | 0.65 | |
| fine | smoke | 0.952 / 14.3 | 0.811 / 3.4 | 0.876 / 2.8 | 0.985 / 12.3 | 1.46 | 0.32 / 0.60 |
|  | full_s0 | 0.945 / 14.9 | 0.824 / 3.3 | 0.892 / 2.6 | 0.965 / 13.0 | 1.35 | 0.22 / 0.42 |
|  | full_s1 | 0.966 / 14.0 | 0.824 / 3.3 | 0.914 / 2.4 | 0.983 / 12.2 | 1.45 | 0.14 / 0.29 |
|  | full_s2 | 0.995 / 13.2 | 0.790 / 3.6 | 0.898 / 3.1 | 0.998 / 10.7 | 0.91 | 0.32 / 0.62 |
| | classical | 0.626 / 12.4 | 0.814 / 3.4 | 0.870 / 2.7 | 0.555 / 10.3 | 2.50 | |
| | classical_leak | 0.635 / 12.2 | 0.810 / 3.3 | 0.882 / 2.6 | 0.485 / 10.1 | 2.63 | |
| | vendor | 0.528 / 12.7 | 0.815 / 3.2 | 0.870 / 2.6 | -0.236 / 10.7 | 1.38 | |
| broad | smoke | 0.825 / 62.2 | 0.655 / 3.9 | 0.784 / 9.1 | 0.826 / 57.0 | 1.18 | 0.08 / 0.15 |
|  | full_s0 | 0.953 / 34.2 | 0.661 / 3.8 | 0.864 / 8.9 | 0.973 / 27.7 | 1.03 | 0.11 / 0.22 |
|  | full_s1 | 0.356 / 48.3 | 0.658 / 3.8 | 0.774 / 11.2 | 0.269 / 39.7 | 1.14 | 0.07 / 0.13 |
|  | full_s2 | 0.962 / 41.6 | 0.684 / 3.6 | 0.887 / 7.1 | 0.965 / 37.5 | 1.01 | 0.06 / 0.12 |
| | classical | 0.919 / 43.5 | 0.673 / 3.7 | 0.790 / 9.3 | 0.947 / 37.6 | 1.78 | |
| | classical_leak | 0.618 / 36.1 | 0.678 / 3.6 | 0.854 / 8.3 | 0.531 / 30.5 | 2.59 | |
| | vendor | 0.744 / 75.5 | 0.621 / 4.2 | 0.643 / 11.2 | 0.761 / 69.1 | 0.45 | |

Cells are hold-out r / RMSE (nm); gain is the fold mean. `smoke` is the table in `sim_and_nn.md`.

Under this protocol no full seed beats classical integration on brass (15.3–17.5 nm against 15.9)
or fine (13.2–14.9 nm against 12.4). On broad, two of three seeds beat classical (34.2 and 41.6 nm
against 43.5) and one beats the leak-corrected classical (s0, 34.2 against 36.1); the seeds spread
from 34 to 48 nm. All three seeds improve on the smoke model on broad (62.2 nm). On brass and fine
they lie within 1.3 nm of it in either direction (15.3–17.5 against 16.6; 13.2–14.9 against 14.3). In the 0.5–2 µm band every seed lies within 0.3 nm of classical. In the 2–8 µm
band they lie within 0.8 nm of it on brass and fine, and span 7.1–11.2 nm against 9.3 on broad.
The raw network sd covers 6–32 % of pixels at the nominal 68 %, because the residual here is
dominated by > 8 µm error that the sd does not describe.

## 8. What failed

- **The network-only and hybrid picks on REPORT.** 0.790 → 1.012 and 0.775 → 1.008 from SELECT to
  REPORT, both with intervals that include 1. The loss is the broad field's 260 nm step, which a
  gain fitted on the step-free quadrant inflates 1.76-fold (section 5).
- **Calibrated intervals at the step.** Broad REPORT coverage 0.29 / 0.48 against 0.68 / 0.95. The
  calibration also under-covered brass on REPORT (0.62 / 0.88).
- **The SELECT-only controls.** The 3-seed ensemble (0.923 → 1.030) and leak-corrected classical
  (0.867 → 1.033) lost their SELECT advantage on REPORT for the same reason (broad 17.3 and 16.3 nm
  against 15.0).
- **Object heights from the network.** Tall fine-field particles come out at 0.26 of their AFM height
  on REPORT (classical 0.58), and the small-particle ratio moved from 0.71 (SELECT) to 1.13 (REPORT)
  with the fitted gain.
- **The v2 simulator and its variants.** No v2 run beat the v1 ensemble alone; the v2 control seeds
  (0.800–0.866) overlap the v1 seeds (0.839–0.858). They helped only as extra ensemble members.
- **Test-time augmentation.** Flips and the 8-element dihedral set helped a single model at 512 px
  tiles by at most 0.03 in ratio and did nothing for the whole-field ensemble (0.823 vs 0.817).
- **Input variants.** The vendor azimuth table (0.960 vs 0.951) and per-quadrant flat-fielding
  (0.963) made seed 1 worse. Dark offset 0 tied at whole field.
- **Annealed weights.** The step-120 000 weights reach about 5× lower height error than the
  val-NLL-best checkpoints on synthetic validation data, but at 512 px tiles they score 1.023–1.055
  on real data against 0.951–1.055. They help only in the ensemble, and only on broad.
- **Few-shot adaptation (E5).** Fine-tuning on 42 000–107 000 AFM pixels of one quadrant moved the
  ratio from 0.839 to 0.832. A tenfold learning rate gave 0.842. Leave-one-field-out adaptation on
  190 000–265 000 AFM pixels made the model worse (0.904). The adaptation lowered the slope loss on
  the held-back strip in every fold, but almost none of that reached the integrated 0.5–8 µm height.
- **Fusion weights do not transfer between fields.** Wiener weights learned on the other two fields
  give 0.883, worse than the network alone (0.817).
- **Same-field gauge fits over-fit brass.** Per-band contrast regression on brass raised the
  brass RMSE from 2.97 to 4.04 nm. Brass has no polymer film, so the sum contrast is not a
  thickness signal there.
- **The full-band gauge term damages the total height.** It raises the total plane-free RMSE on fine
  from 6.1 to 9.7 nm and on broad from 6.5 to 16.0 nm (SELECT), while improving the 0.5–8 µm band.
- **Raw network intervals.** They under-cover on brass (68 % → 0.65) and over-cover on the polymer
  fields (0.90–0.96), because the seed spread is large on polymer and small on brass.
- **Block conformal intervals.** With 8 µm blocks there are only 8 calibration blocks per held-out
  field; a 95 % bound needs at least 19, so the 95 % interval is infinite, and the 68 % one
  under-covers brass (0.51).
- **Leak-corrected classical as the fusion partner.** Worse for the Wiener and gauge hybrids.
- **Reproducing −8.2 nm per 1 % on SELECT.** It appears only with the `features` pixel set and only
  in the REPORT half; on AFM-valid pixels both halves give −5.9 (section 6).

## 9. Deviations from the plan and other things a reader should know

1. **Lock gap.** The first E2/E3/E4 runs loaded AFM and classical maps for about 30 s before taking
   the Mac lock, overlapping another job. From then on, every builder held the lock throughout.
   This affected memory use only, not any number.
2. **Dropped trial.** A whole-field 8-element TTA run on the ensemble was removed from the queue
   under memory pressure before it started. It has no ledger row.
3. **Memory pressure.** Other processes on the Mac (3D renders, an ingest job, a local VLM) caused
   heavy swap; one whole-field evaluation took about 20 min instead of about 4. Timing only.
4. **Erratum.** The `full_s*/best.pt` files are the validation-NLL-best checkpoints at steps 4000,
   26 000 and 2000, not final weights. A ledger row (`erratum_full_seed_steps`) records this.
5. **Selection rule timing.** `selection_rule.md` was written at 20:35, after the baseline and E1
   results had been seen but before any E2–E6 result.
6. **Extra REPORT row.** The band-limited twin of the selected gauge configuration was added to the
   REPORT scoring as a labeled extra, not a selection, after the secondary metric (total RMSE) on
   SELECT showed the problem with the full-band version. This was decided before REPORT was opened.
7. **Diagnostics added to FINAL.** The fine-gauge check on REPORT and on the whole overlap was
   planned. The object-height diagnostic was added to FINAL at about 02:00, after its SELECT
   result had been seen and before `selection.json` was written. Neither selects anything.
8. **Many trials on SELECT.** The ledger holds 152 scored rows (144 distinct configurations). 39 are interval calibrations that leave the height map unchanged; of the other 113, 97 beat classical on SELECT.  The best SELECT score in a
   family is optimistic by construction; the SELECT-to-REPORT change measures by how much.
9. **Bootstrap blocks.** Intervals resample 3 µm blocks, shorter than the 8 µm longest scored
   wavelength, so neighboring blocks are correlated and the intervals are probably too narrow.
   With about 10 × 10 µm quadrants, 8 µm blocks would leave one or two blocks per quadrant.
10. **SELECT broad has no step.** All of the broad field's 260 nm step lies in REPORT (BL). SELECT
   could not test how any method handles it.
11. **Independent code review (02:00).** A separate agent read the overnight scripts without running
    them. It found no path by which REPORT AFM sets a fitted parameter used on a REPORT fold, other
    than that fold's own fit quadrant or other fields' SELECT. It did find three weaker dependences.
    (i) The fine field's dominant-feature mask, defined before the night in `fimi.calibrate`, uses
    whole-overlap AFM (a global median fill and background debiasing). The "without dominant
    features" SELECT numbers, and the tie-break that uses them, therefore depend weakly on REPORT
    AFM. The primary ratio does not. (ii) The split's set-up step recorded where each dominant feature
    falls by quadrant (the table in section 1) from AFM segmentation masks, REPORT quadrants included.
    (iii) A failure inside FINAL after REPORT was opened would have saved nothing. Scores are now
    written before the bootstrap and the diagnostics, and a failing field is recorded rather than
    fatal. An AFM-free check confirmed that every scored map is finite on every quadrant, so all
    methods and the classical reference are scored on the same pixels.
12. **REPORT openings.** REPORT was opened once, by `final.py`, from 06:15:25 to 06:16:43 in one
    process (73 logged reads), after `selection.json` was written at 06:14:21. The FINAL dry runs
    used SELECT only. After FINAL, the old whole-overlap evaluation (section 7) read the whole AFM
    overlap, REPORT included, for three single checkpoints; nothing was selected or refitted from
    it. The two weak dependences in item 11 (i) and (ii) predate the night and are the only other
    ways REPORT AFM touched anything before FINAL.

## 10. What may be claimed

Each item names the evidence; all REPORT numbers come from the single opening.

1. **A transferred polymer-thickness gauge improves 0.5–8 µm height on held-out quadrants of both
   polymer fields.** Adding the BSD sum contrast, at a coefficient fitted on the other polymer field,
   to the network/classical hybrid gave a REPORT ratio of 0.749 [0.709–0.787] (SELECT 0.724). Fine
   4.96 → 4.05 nm, broad 15.03 → 7.89 nm; brass unchanged (no film there).
2. **The band-limited version does this without hurting total height.** 0.793 [0.753–0.834] on
   REPORT, with total plane-free RMSE 5.2 nm (fine) and 11.4 nm (broad) against 6.1 and 26.7 for
   classical. It was reported as a labeled extra, not selected.
3. **On texture away from dominant features, the whole-field network ensemble beats classical on
   both halves.** Without dominant features: SELECT 0.763, REPORT 0.750 [0.697–0.785].
4. **With all pixels, the network-only map does not beat classical on held-out data** (REPORT
   1.012 [0.943–1.075]). A per-field gain fitted on one quadrant does not transfer to a quadrant with
   a 260 nm step: it overestimates the step 1.76-fold.
5. **The thickness-gauge coefficient is about −6 nm per 1 % contrast on AFM-valid pixels**, the same
   on SELECT, REPORT and the whole overlap of the fine field (−5.8 to −5.9) and on broad (−5.5 to
   −6.2 across pixel sets). The earlier −8.2 comes from including tip-limited pixels.
6. **Whole-field inference helps through GroupNorm statistics, not receptive field** (SELECT only):
   512 px tiles with GroupNorm frozen to whole-field statistics score 0.840, against 0.841 at whole
   field and 0.951 for ordinary 512 px tiles.
7. **Leave-one-field-out interval calibration is close to nominal on held-out texture and fails at
   the step.** REPORT coverage without dominant features 0.66 / 0.84 / 0.74 at 68 % and 0.91 / 0.98 /
   0.94 at 95 % (brass / fine / broad); with the step, broad falls to 0.29 / 0.48.

What may not be claimed:

- That the network-only or hybrid map beats classical integration on held-out data (REPORT 1.012
  and 1.008, intervals spanning 1).
- Calibrated uncertainty for the gauge configuration. No interval was calibrated for it.
- That the v2 simulator, or any single v2 variant, improved on v1. One seed per variant, inside the
  control seeds' spread.
- Object-level heights from the network maps. The small-particle ratio moved from 0.71 to 1.13
  between halves, and tall particles come out at a quarter of their height.
- That any configuration generalizes beyond these three fields. All selection used the same three
  fields' SELECT halves; REPORT tests spatial hold-out within the same fields, not new samples.
- That the transferred gauge works on brass or on any non-polymer field. It applies only where the
  BSD sum contrast tracks a film thickness, and its coefficient came from the other polymer field.
- Absolute heights without AFM. Every number here includes a gain fitted to AFM (on a fit quadrant
  of the same field, or for the gauge partly on the other polymer field).
- The bootstrap intervals at face value. They resample 3 µm blocks, shorter than the correlation
  length of the scored band, so they are probably too narrow.

## Appendix A. The ledger

Every trial, in the order it was run, losers and failures included (`outputs/overnight/ledger.jsonl`; SELECT 0.5–8 µm RMSE in nm, ratio = geometric mean of RMSE / classical over the three fields; `what changed` truncated). Diagnostic rows carry no score.

| # | time | name | family | status | geo all | geo nodom | brass | fine | broad | what changed |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 20:19 | smoke | network | ok | 1.004 | 1.004 | 3.41 | 5.18 | 9.00 | baseline: 15-min laptop smoke model (1.1 M params), default inference (tile 512/64, no TTA |
| 2 | 20:21 | classical | classical | ok | 1.000 | 1.000 | 2.97 | 5.64 | 9.39 | baseline: fimi.bsd.reconstruct defaults (weighted Poisson, data-fitted geometry, no leak c |
| 3 | 20:21 | vendor | vendor | ok | 1.123 | 1.113 | 2.96 | 5.42 | 13.89 | baseline: the instrument's saved height map, as is |
| 4 | 20:21 | classical_leak | classical | ok | 0.867 | 0.873 | 2.98 | 5.34 | 6.45 | classical with leak correction on (off by the AFM-free rule) |
| 5 | 20:21 | classical_fc | classical | ok | 1.106 | 1.099 | 2.96 | 5.72 | 12.55 | classical, Frankot-Chellappa integration instead of weighted Poisson |
| 6 | 20:23 | full_s0 | network | ok | 1.025 | 0.947 | 4.43 | 5.80 | 6.59 | baseline: full cluster model seed 0 (5.4 M params, 120k steps), default inference (tile 51 |
| 7 | 20:24 | full_s1 | network | ok | 0.951 | 0.948 | 3.46 | 5.74 | 6.80 | baseline: full cluster model seed 1 (5.4 M params, 120k steps), default inference (tile 51 |
| 8 | 20:25 | full_s2 | network | ok | 1.055 | 1.021 | 4.29 | 5.62 | 7.66 | baseline: full cluster model seed 2 (5.4 M params, 120k steps), default inference (tile 51 |
| 9 | 20:27 | ens3 | network | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | baseline: 3-seed ensemble of the full models (mean slopes, one integration); sd = aleatori |
| 10 | 20:27 | erratum_full_seed_steps | note | note | - | - | - | - | - | Correction to rows full_s0/full_s1/full_s2: their best.pt files are the val-NLL-best check |
| 11 | 20:29 | full_s1_tta-flips | network | ok | 0.927 | 0.943 | 3.48 | 5.71 | 6.32 | E1: full_s1 + TTA over {id, fx, fy, r180} with detector-consistent quadrant permutation |
| 12 | 20:31 | full_s1_tta-d8 | network | ok | 0.923 | 0.936 | 3.49 | 5.71 | 6.21 | E1: full_s1 + TTA over all 8 flips/90-degree rotations (detector-consistent) |
| 13 | 20:33 | full_s1_tile1024 | network | ok | 0.841 | 0.826 | 2.96 | 5.92 | 5.35 | E1: full_s1, whole-field tile (1024, full context) instead of 512/64 |
| 14 | 20:34 | full_s1_tile512-ov192 | network | ok | 0.907 | 0.901 | 3.22 | 5.61 | 6.50 | E1: full_s1, tiles 512 with 192 px overlap |
| 15 | 20:36 | full_s1_vendorgeom | network | ok | 0.960 | 0.954 | 3.49 | 5.85 | 6.83 | E1: full_s1, inputs with the vendor azimuth table instead of the data-fitted geometry |
| 16 | 20:38 | full_s1_flat20 | network | ok | 0.963 | 0.956 | 3.83 | 5.64 | 6.51 | E1: full_s1, each quadrant flat-fielded by its own 20 um low-pass before the inputs |
| 17 | 20:40 | full_s1_offset0 | network | ok | 0.919 | 0.909 | 3.50 | 5.74 | 6.09 | E1: full_s1, dark offset 0 instead of 0.048 in the inputs |
| 18 | 20:40 | e4_gauge_discrepancy_check | diagnostic | ok | - | - | - | - | - | E4 diagnostic (no method scored): fine-field gauge -5.8 vs -8.2 nm/%; one implementation d |
| 19 | 20:43 | v1_full_s0_last | network | ok | 1.055 | 0.993 | 3.17 | 6.51 | 8.95 | v1 baseline seed 0, ANNEALED final weights (last.pt step 120000 converted to fp16, height- |
| 20 | 20:45 | v1_full_s1_last | network | ok | 1.023 | 0.973 | 3.70 | 6.56 | 6.94 | v1 baseline seed 1, ANNEALED final weights (last.pt step 120000 converted to fp16, height- |
| 21 | 20:48 | v1_full_s2_last | network | ok | 1.045 | 0.989 | 3.51 | 6.89 | 7.44 | v1 baseline seed 2, ANNEALED final weights (last.pt step 120000 converted to fp16, height- |
| 22 | 20:49 | e3_wiener[ens3] | hybrid | ok | 0.934 | 0.928 | 3.12 | 5.27 | 7.78 | E3: per-band mixing weight w_b of network (ens3) and classical (kappa-scaled), fitted on t |
| 23 | 20:49 | e3_wiener_lofo[ens3] | hybrid | ok | 1.001 | 0.985 | 3.24 | 5.30 | 9.19 | E3: same, weights from the other two fields' SELECT (leave-one-field-out) |
| 24 | 20:49 | e3_bandgain_nc[ens3] | hybrid | ok | 0.926 | 0.921 | 3.12 | 5.47 | 7.32 | E3: free per-band gains of network and classical (2 regressors per band), fit quadrant |
| 25 | 20:49 | e3_bandgain_c | classical | ok | 0.981 | 0.993 | 2.95 | 5.39 | 9.36 | E3 control: classical alone with a free gain per band (fit quadrant), no network |
| 26 | 20:49 | e3_bandgain_n[ens3] | hybrid | ok | 0.945 | 0.909 | 3.98 | 5.60 | 5.96 | E3 control: network alone with a free gain per band (fit quadrant) |
| 27 | 20:49 | e3_net>8_cl<8[ens3] | hybrid | ok | 0.907 | 0.886 | 3.38 | 5.39 | 6.43 | E3: fixed rule without fitting: classical below 8 um, network above |
| 28 | 21:06 | e4_2gain_c | gauge | ok | 0.950 | 0.945 | 2.98 | 5.44 | 8.32 | E4: [classical, sum contrast] with one gain each (broadband, fit quadrant) |
| 29 | 21:06 | e4_2gain_n[ens3] | gauge | ok | 0.903 | 0.875 | 3.75 | 5.46 | 5.67 | E4: [network ens3, sum contrast], one gain each |
| 30 | 21:06 | e4_bandstack_c | gauge | ok | 0.826 | 0.767 | 4.04 | 5.21 | 4.21 | E4: per band AFM ~ a_b classical_b + c_b contrast_b (fit quadrant) |
| 31 | 21:06 | e4_bandstack_n[ens3] | gauge | ok | 0.864 | 0.776 | 4.68 | 5.30 | 4.09 | E4: per band AFM ~ a_b network_b + c_b contrast_b |
| 32 | 21:06 | e4_bandstack_nc[ens3] | gauge | ok | 0.819 | 0.752 | 3.97 | 5.25 | 4.15 | E4: per band AFM ~ a_b network_b + b_b classical_b + c_b contrast_b |
| 33 | 21:06 | e4_contrast_only | gauge | ok | 1.341 | 1.191 | 7.07 | 5.90 | 9.09 | E4 control: the BSD sum contrast alone as the height map (gain + plane) |
| 34 | 21:06 | e4_xfer_c | gauge | ok | 0.785 | 0.794 | 2.97 | 4.92 | 5.20 | E4: gauge coefficient (0.5-8 um) from the OTHER polymer field's SELECT, fixed; classical g |
| 35 | 21:06 | e4_xfer_n[ens3] | gauge | ok | 0.799 | 0.774 | 3.75 | 5.02 | 4.27 | E4: as e4_xfer_c with the network as the slope height; brass = network |
| 36 | 21:31 | e2_raw[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 37 | 21:31 | e2_temp[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 38 | 21:31 | e2_q68[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 39 | 21:31 | e2_q95[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 40 | 21:31 | e2_temp_lofo[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 41 | 21:31 | e2_q68_lofo[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 42 | 21:31 | e2_q95_lofo[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 43 | 21:31 | e2_const_sigma_classical_q68 | calibration | ok | 1.000 | 1.000 | 2.97 | 5.64 | 9.39 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 44 | 21:31 | e2_raw_alea[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 45 | 21:31 | e2_q68_alea[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 46 | 21:31 | e2_q68_lofo_alea[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 47 | 21:31 | e2_blockconf68_lofo[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 48 | 21:31 | e2_blockconf95_lofo[ens3] | calibration | ok | 0.923 | 0.895 | 3.75 | 5.56 | 5.93 | E2: interval calibration of the ens3 height sd (fit quadrant or leave-one-field-out); heig |
| 49 | 21:53 | v1_full_s0_last_tile1024 | network | ok | 0.839 | 0.765 | 3.10 | 6.43 | 4.66 | cluster checkpoint v1_full_s0_last/final_fp16.pt [E1 setting: whole-field tile] |
| 50 | 22:03 | v1_full_s1_last_tile1024 | network | ok | 0.845 | 0.769 | 3.06 | 6.45 | 4.81 | cluster checkpoint v1_full_s1_last/final_fp16.pt [E1 setting: whole-field tile] |
| 51 | 22:37 | v1_full_s2_last_tile1024 | network | ok | 0.858 | 0.784 | 2.96 | 6.63 | 5.07 | cluster checkpoint v1_full_s2_last/final_fp16.pt [E1 setting: whole-field tile] |
| 52 | 22:39 | full_s0_tile1024 | network | ok | 0.954 | 0.954 | 3.44 | 5.45 | 7.27 | E1: full_s0, whole-field tile (1024) |
| 53 | 22:41 | full_s2_tile1024 | network | ok | 1.015 | 0.992 | 3.72 | 5.40 | 8.20 | E1: full_s2, whole-field tile (1024) |
| 54 | 22:44 | ens3_tile1024 | network | ok | 0.865 | 0.830 | 3.28 | 5.43 | 5.73 | E1: 3-seed ensemble (val-NLL-best weights), each member run as one whole-field tile |
| 55 | 22:47 | ens3last_tile1024 | network | ok | 0.841 | 0.767 | 3.01 | 6.55 | 4.74 | E1: 3-seed ensemble of the annealed v1 weights (step 120000), whole-field tile |
| 56 | 22:49 | ens6_tile1024 | network | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E1: 6-member ensemble (3 seeds x {val-NLL-best, annealed}), whole-field tile |
| 57 | 22:51 | e3_wiener[ens3_tile1024] | hybrid | ok | 0.860 | 0.853 | 3.04 | 5.44 | 6.04 | E3: per-band mixing weight w_b of network (ens3_tile1024) and classical (kappa-scaled), fi |
| 58 | 22:51 | e3_wiener_lofo[ens3_tile1024] | hybrid | ok | 0.963 | 0.938 | 3.08 | 5.47 | 8.33 | E3: same, weights from the other two fields' SELECT (leave-one-field-out) |
| 59 | 22:51 | e3_bandgain_nc[ens3_tile1024] | hybrid | ok | 0.857 | 0.859 | 3.05 | 5.40 | 6.01 | E3: free per-band gains of network and classical (2 regressors per band), fit quadrant |
| 60 | 22:51 | e3_bandgain_c | classical | ok | 0.981 | 0.993 | 2.95 | 5.39 | 9.36 | E3 control: classical alone with a free gain per band (fit quadrant), no network |
| 61 | 22:51 | e3_bandgain_n[ens3_tile1024] | hybrid | ok | 0.886 | 0.866 | 3.46 | 5.42 | 5.84 | E3 control: network alone with a free gain per band (fit quadrant) |
| 62 | 22:51 | e3_net>8_cl<8[ens3_tile1024] | hybrid | ok | 0.883 | 0.860 | 2.95 | 5.49 | 6.71 | E3: fixed rule without fitting: classical below 8 um, network above |
| 63 | 22:52 | e3_wiener[ens6_tile1024] | hybrid | ok | 0.804 | 0.787 | 3.07 | 5.35 | 4.97 | E3: per-band mixing weight w_b of network (ens6_tile1024) and classical (kappa-scaled), fi |
| 64 | 22:52 | e3_wiener_lofo[ens6_tile1024] | hybrid | ok | 0.883 | 0.853 | 3.04 | 5.39 | 6.61 | E3: same, weights from the other two fields' SELECT (leave-one-field-out) |
| 65 | 22:52 | e3_bandgain_nc[ens6_tile1024] | hybrid | ok | 0.820 | 0.806 | 3.12 | 5.50 | 5.04 | E3: free per-band gains of network and classical (2 regressors per band), fit quadrant |
| 66 | 22:52 | e3_bandgain_c | classical | ok | 0.981 | 0.993 | 2.95 | 5.39 | 9.36 | E3 control: classical alone with a free gain per band (fit quadrant), no network |
| 67 | 22:52 | e3_bandgain_n[ens6_tile1024] | hybrid | ok | 0.826 | 0.795 | 3.12 | 5.60 | 5.07 | E3 control: network alone with a free gain per band (fit quadrant) |
| 68 | 22:52 | e3_net>8_cl<8[ens6_tile1024] | hybrid | ok | 0.837 | 0.819 | 2.97 | 5.37 | 5.79 | E3: fixed rule without fitting: classical below 8 um, network above |
| 69 | 22:54 | e4_2gain_c | gauge | ok | 0.950 | 0.945 | 2.98 | 5.44 | 8.32 | E4: [classical, sum contrast] with one gain each (broadband, fit quadrant) |
| 70 | 22:54 | e4_2gain_n[ens6_tile1024] | gauge | ok | 0.810 | 0.777 | 3.12 | 5.43 | 4.94 | E4: [network ens6_tile1024, sum contrast], one gain each |
| 71 | 22:54 | e4_bandstack_c | gauge | ok | 0.826 | 0.767 | 4.04 | 5.21 | 4.21 | E4: per band AFM ~ a_b classical_b + c_b contrast_b (fit quadrant) |
| 72 | 22:54 | e4_bandstack_n[ens6_tile1024] | gauge | ok | 0.806 | 0.734 | 3.76 | 5.43 | 4.04 | E4: per band AFM ~ a_b network_b + c_b contrast_b |
| 73 | 22:54 | e4_bandstack_nc[ens6_tile1024] | gauge | ok | 0.810 | 0.745 | 3.80 | 5.39 | 4.09 | E4: per band AFM ~ a_b network_b + b_b classical_b + c_b contrast_b |
| 74 | 22:54 | e4_contrast_only | gauge | ok | 1.341 | 1.191 | 7.07 | 5.90 | 9.09 | E4 control: the BSD sum contrast alone as the height map (gain + plane) |
| 75 | 22:54 | e4_xfer_c | gauge | ok | 0.785 | 0.794 | 2.97 | 4.92 | 5.20 | E4: gauge coefficient (0.5-8 um) from the OTHER polymer field's SELECT, fixed; classical g |
| 76 | 22:54 | e4_xfer_n[ens6_tile1024] | gauge | ok | 0.742 | 0.739 | 3.12 | 5.00 | 4.13 | E4: as e4_xfer_c with the network as the slope height; brass = network |
| 77 | 22:54 | e4_bandstack_c_poly | gauge | ok | 0.743 | 0.759 | 2.95 | 5.21 | 4.21 | E4: as e4_bandstack_c but contrast regressor on the polymer fields only (brass: classical  |
| 78 | 22:54 | e4_bandstack_n_poly[ens6_tile1024] | gauge | ok | 0.758 | 0.745 | 3.12 | 5.43 | 4.04 | E4: as e4_bandstack_n, contrast on polymer fields only |
| 79 | 22:54 | e4_bandstack_nc_poly[ens6_tile1024] | gauge | ok | 0.759 | 0.751 | 3.12 | 5.39 | 4.09 | E4: as e4_bandstack_nc, contrast on polymer fields only |
| 80 | 22:55 | e2_raw[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 81 | 22:55 | e2_temp[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 82 | 22:55 | e2_q68[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 83 | 22:55 | e2_q95[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 84 | 22:55 | e2_temp_lofo[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 85 | 22:55 | e2_q68_lofo[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 86 | 22:55 | e2_q95_lofo[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 87 | 22:55 | e2_const_sigma_classical_q68 | calibration | ok | 1.000 | 1.000 | 2.97 | 5.64 | 9.39 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 88 | 22:55 | e2_raw_alea[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 89 | 22:55 | e2_q68_alea[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 90 | 22:55 | e2_q68_lofo_alea[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 91 | 22:55 | e2_blockconf68_lofo[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 92 | 22:55 | e2_blockconf95_lofo[ens6_tile1024] | calibration | ok | 0.817 | 0.783 | 3.12 | 5.49 | 5.02 | E2: interval calibration of the ens6_tile1024 height sd (fit quadrant or leave-one-field-o |
| 93 | 23:10 | e5_within[v1_s0_last] | network_adapted | ok | 0.832 | 0.730 | 3.14 | 6.24 | 4.63 | E5 within: base v1_full_s0_last_tile1024 fine-tuned on SELECT AFM slopes (corr loss, lr 2e |
| 94 | 23:30 | e5_lofo[v1_s0_last] | network_adapted | ok | 0.904 | 0.768 | 3.48 | 6.83 | 4.89 | E5 lofo: base v1_full_s0_last_tile1024 fine-tuned on SELECT AFM slopes (corr loss, lr 2e-0 |
| 95 | 23:31 | e6_tile_roughness | diagnostic | ok | - | - | - | - | - | E6: per-3-um-tile band RMS, predicted vs AFM (SELECT folds; gain+plane from the fit quadra |
| 96 | 23:37 | full_s0_tile1024_flips | network | ok | 0.899 | 0.897 | 3.25 | 5.44 | 6.47 | E1: full_s0, whole-field tile + flip TTA (id, fx, fy, r180) |
| 97 | 23:38 | v1_full_s0_last_tile1024_flips | network | ok | 0.827 | 0.760 | 3.05 | 6.41 | 4.55 | E1: annealed v1 seed 0, whole-field tile + flip TTA |
| 98 | 23:40 | full_s1_tile1024_flips | network | ok | 0.832 | 0.828 | 2.92 | 5.96 | 5.20 | E1: full_s1, whole-field tile + flip TTA (id, fx, fy, r180) |
| 99 | 23:41 | v1_full_s1_last_tile1024_flips | network | ok | 0.845 | 0.778 | 3.06 | 6.57 | 4.72 | E1: annealed v1 seed 1, whole-field tile + flip TTA |
| 100 | 23:43 | full_s2_tile1024_flips | network | ok | 0.901 | 0.873 | 3.48 | 5.49 | 6.04 | E1: full_s2, whole-field tile + flip TTA (id, fx, fy, r180) |
| 101 | 23:44 | v1_full_s2_last_tile1024_flips | network | ok | 0.852 | 0.778 | 2.96 | 6.76 | 4.86 | E1: annealed v1 seed 2, whole-field tile + flip TTA |
| 102 | 23:46 | ens6_tile1024_flips | network | ok | 0.823 | 0.805 | 3.08 | 5.63 | 5.05 | E1: 6-member ensemble, whole-field tile + flip TTA per member |
| 103 | 23:52 | final_py_dryrun_on_select | diagnostic | ok | - | - | - | - | - | scripts/overnight/final.py run end-to-end on SELECT with a dry selection (REPORT sealed);  |
| 104 | 00:03 | e4_xfer_h[ens6_tile1024] | gauge | ok | 0.724 | 0.723 | 3.07 | 4.90 | 3.97 | E4/E6: transferred gauge (other polymer field's SELECT) on the E3 Wiener hybrid of the sam |
| 105 | 00:14 | full_s0_tile1024_offset0 | network | ok | 0.969 | 0.977 | 3.44 | 5.41 | 7.68 | E1: full_s0, whole-field tile, dark offset 0 in the inputs |
| 106 | 00:16 | v1_full_s0_last_tile1024_offset0 | network | ok | 0.846 | 0.768 | 3.13 | 6.29 | 4.84 | E1: annealed v1 seed 0, whole-field tile, dark offset 0 |
| 107 | 00:17 | full_s1_tile1024_offset0 | network | ok | 0.854 | 0.829 | 2.98 | 5.84 | 5.64 | E1: full_s1, whole-field tile, dark offset 0 in the inputs |
| 108 | 00:19 | v1_full_s1_last_tile1024_offset0 | network | ok | 0.837 | 0.762 | 3.08 | 6.25 | 4.79 | E1: annealed v1 seed 1, whole-field tile, dark offset 0 |
| 109 | 00:20 | full_s2_tile1024_offset0 | network | ok | 1.082 | 1.078 | 3.76 | 5.50 | 9.65 | E1: full_s2, whole-field tile, dark offset 0 in the inputs |
| 110 | 00:21 | v1_full_s2_last_tile1024_offset0 | network | ok | 0.857 | 0.784 | 2.98 | 6.45 | 5.17 | E1: annealed v1 seed 2, whole-field tile, dark offset 0 |
| 111 | 00:23 | ens6_tile1024_offset0 | network | ok | 0.817 | 0.783 | 3.13 | 5.26 | 5.20 | E1: 6-member ensemble, whole-field tile, dark offset 0 in the inputs |
| 112 | 00:45 | e5_within_long[v1_s0_last] | network_adapted | ok | 0.842 | 0.754 | 3.04 | 6.14 | 5.05 | E5 within: base v1_full_s0_last_tile1024 fine-tuned on SELECT AFM slopes (corr loss, lr 0. |
| 113 | 01:05 | e4_xfer_n_band[ens6_tile1024] | gauge | ok | 0.782 | 0.770 | 3.12 | 5.19 | 4.65 | E4: as e4_xfer_n, contrast term only in the 0.5-8 um band |
| 114 | 01:05 | e4_xfer_c_band | gauge | ok | 0.846 | 0.844 | 2.97 | 5.10 | 6.28 | E4: as e4_xfer_c, contrast term only in the 0.5-8 um band |
| 115 | 01:05 | e4_xfer_h_band[ens6_tile1024] | gauge | ok | 0.759 | 0.751 | 3.07 | 5.07 | 4.42 | E4/E6: as e4_xfer_h, contrast term added only in the 0.5-8 um band (added after e4_xfer_*  |
| 116 | 01:33 | e3_wiener[ens6_tile1024+clleak] | hybrid | ok | 0.828 | 0.815 | 3.09 | 5.26 | 5.49 | E6: classical partner = leak-corrected reconstruction; E3: per-band mixing weight w_b of n |
| 117 | 01:33 | e3_net>8_cl<8[ens6_tile1024+clleak] | hybrid | ok | 0.811 | 0.796 | 2.94 | 5.28 | 5.41 | E6: classical partner = leak-corrected reconstruction; E3: fixed rule without fitting: cla |
| 118 | 01:35 | e4_xfer_h[ens6_tile1024+clleak] | gauge | ok | 0.732 | 0.736 | 3.09 | 4.91 | 4.08 | E6: classical partner = leak-corrected reconstruction; E4/E6: transferred gauge (other pol |
| 119 | 01:35 | e4_xfer_h_band[ens6_tile1024+clleak] | gauge | ok | 0.773 | 0.770 | 3.09 | 5.08 | 4.64 | E6: classical partner = leak-corrected reconstruction; E4/E6: as e4_xfer_h, contrast term  |
| 120 | 01:42 | full_s1_tile512_gnwhole | network | ok | 0.840 | 0.825 | 2.95 | 5.92 | 5.35 | E6 diagnostic: 512/64 px tiles with every GroupNorm frozen to the whole-field statistics o |
| 121 | 01:51 | e6_object_heights | diagnostic | ok | - | - | - | - | - | E6 diagnostic (no method scored): per-object heights (fine particles) and pit depth (brass |
| 122 | 01:55 | e6_object_heights | diagnostic | ok | - | - | - | - | - | E6 diagnostic (no method scored; re-run with the brass pit included): per-object heights ( |
| 123 | 01:57 | e6_object_heights | diagnostic | ok | - | - | - | - | - | E6 diagnostic (no method scored): per-object heights (fine particles) and the pit depth (b |
| 124 | 02:10 | e6_object_heights | diagnostic | ok | - | - | - | - | - | E6 diagnostic (no method scored): per-object heights (fine particles) and the pit depth (b |
| 125 | 02:18 | e6_gain_transfer | diagnostic | ok | - | - | - | - | - | E6 diagnostic: height gain fitted on the other polymer field's SELECT and applied as fixed |
| 126 | 04:35 | v2_ctrl_s2 | network | ok | 0.979 | 0.904 | 3.28 | 6.53 | 6.90 | overnight sweep (sim v2), final annealed weights, step/stop 120000 steps; control: v2 simu |
| 127 | 04:37 | v2_ctrl_s2_tile1024 | network | ok | 0.866 | 0.801 | 3.27 | 6.43 | 4.88 | control: v2 simulator, network/loss/optimizer unchanged [E1 setting: whole-field tile] |
| 128 | 04:39 | v2_ctrl_s0_tile1024 | network | ok | 0.831 | 0.773 | 3.12 | 6.34 | 4.56 | control: v2 simulator, network/loss/optimizer unchanged [E1 setting: whole-field tile] |
| 129 | 04:41 | v2_ctrl_s1_tile1024 | network | ok | 0.800 | 0.778 | 2.93 | 6.34 | 4.33 | control: v2 simulator, network/loss/optimizer unchanged [E1 setting: whole-field tile] |
| 130 | 04:42 | ensv2ctrl_tile1024 | network | ok | 0.818 | 0.776 | 3.01 | 6.40 | 4.48 | E1/v2: ensemble of the v2 control seeds at whole-field tile (3 members) |
| 131 | 04:43 | ens6v2_tile1024 | network | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E1/v2: 6-member v1 ensemble plus 3 v2 control seeds, whole-field tile |
| 132 | 04:44 | e2_raw[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 133 | 04:44 | e2_temp[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 134 | 04:44 | e2_q68[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 135 | 04:44 | e2_q95[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 136 | 04:44 | e2_temp_lofo[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 137 | 04:44 | e2_q68_lofo[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 138 | 04:44 | e2_q95_lofo[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 139 | 04:44 | e2_const_sigma_classical_q68 | calibration | ok | 1.000 | 1.000 | 2.97 | 5.64 | 9.39 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 140 | 04:44 | e2_raw_alea[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 141 | 04:44 | e2_q68_alea[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 142 | 04:44 | e2_q68_lofo_alea[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 143 | 04:44 | e2_blockconf68_lofo[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 144 | 04:44 | e2_blockconf95_lofo[ens6v2_tile1024] | calibration | ok | 0.790 | 0.763 | 3.01 | 5.57 | 4.62 | E2: interval calibration of the ens6v2_tile1024 height sd (fit quadrant or leave-one-field |
| 145 | 04:45 | e3_wiener[ens6v2_tile1024] | hybrid | ok | 0.775 | 0.761 | 3.00 | 5.30 | 4.60 | E3: per-band mixing weight w_b of network (ens6v2_tile1024) and classical (kappa-scaled),  |
| 146 | 04:46 | e4_xfer_n[ens6v2_tile1024] | gauge | ok | 0.735 | 0.743 | 3.01 | 5.09 | 4.08 | E4: as e4_xfer_c with the network as the slope height; brass = network |
| 147 | 04:46 | e4_xfer_n_band[ens6v2_tile1024] | gauge | ok | 0.769 | 0.768 | 3.01 | 5.27 | 4.51 | E4: as e4_xfer_n, contrast term only in the 0.5-8 um band |
| 148 | 04:46 | e4_xfer_h[ens6v2_tile1024] | gauge | ok | 0.720 | 0.726 | 3.00 | 4.97 | 3.94 | E4/E6: transferred gauge (other polymer field's SELECT) on the E3 Wiener hybrid of the sam |
| 149 | 04:46 | e4_xfer_h_band[ens6v2_tile1024] | gauge | ok | 0.750 | 0.749 | 3.00 | 5.13 | 4.31 | E4/E6: as e4_xfer_h, contrast term added only in the 0.5-8 um band (added after e4_xfer_*  |
| 150 | 04:48 | v2_ctrl_s0 | network | ok | 0.941 | 0.894 | 3.21 | 6.46 | 6.33 | overnight sweep (sim v2), final annealed weights, step/stop 120000 steps; control: v2 simu |
| 151 | 04:49 | v2_ctrl_s1 | network | ok | 0.934 | 0.897 | 2.92 | 6.32 | 6.95 | overnight sweep (sim v2), final annealed weights, step/stop 120000 steps; control: v2 simu |
| 152 | 04:51 | v2_nuis_s0 | network | ok | 1.049 | 0.977 | 4.00 | 6.14 | 7.38 | overnight sweep (sim v2), final annealed weights, step/stop 120000 steps; v2 with the sim- |
| 153 | 05:02 | v2_spec_s0 | network | ok | 0.898 | 0.903 | 3.28 | 6.11 | 5.69 | overnight sweep (sim v2), final annealed weights, step/stop 120000 steps; v2 + band-weight |
| 154 | 05:36 | v2_nuis_s0_tile1024 | network | ok | 0.902 | 0.826 | 4.10 | 6.16 | 4.57 | v2 with the sim-to-real nuisance terms widened (configs/sim_v2_strong.json) [E1 setting: w |
| 155 | 05:39 | v2_spec_s0_tile1024 | network | ok | 0.880 | 0.819 | 3.86 | 5.80 | 4.79 | v2 + band-weighted spectral height loss (0.5-2, 2-8, >8 um, equal weights, total weight 0. |
| 156 | 05:49 | v2_crop384_s0_tile1024 | network | ok | 0.820 | 0.806 | 2.88 | 6.12 | 4.91 | v2 + 384^2 training crops, batch 7 (same pixels per step as 256^2 x 16): more long-wavelen |
| 157 | 05:50 | v2_crop384_s0 | network | ok | 0.977 | 0.949 | 3.77 | 6.29 | 6.19 | overnight sweep (sim v2), final annealed weights, step/stop 120000 steps; v2 + 384^2 train |
| 158 | 05:58 | v2_aux_s0 | network | ok | 1.041 | 0.928 | 3.28 | 6.37 | 8.50 | overnight sweep (sim v2), final annealed weights, step/stop 120000 steps; v2 + auxiliary c |
| 159 | 06:05 | v2_aux_s0_tile1024 | network | ok | 0.872 | 0.764 | 3.45 | 6.48 | 4.67 | v2 + auxiliary composition-contrast head (eta/median - 1), weight 0.1 [E1 setting: whole-f |
| 160 | 06:06 | v2_wide_s0 | network | ok | 0.921 | 0.865 | 3.01 | 6.40 | 6.38 | overnight sweep (sim v2), final annealed weights, step/stop 109863 time_budget; v2 + capac |
| 161 | 06:08 | v2_wide_s0_tile1024 | network | ok | 0.820 | 0.776 | 3.00 | 6.30 | 4.60 | v2 + capacity: widths 48-96-192-288-288, bottleneck dilations 1-2-4-8 [E1 setting: whole-f |
| 162 | 06:14 | SELECTION | final | ok | - | - | - | - | - | selection.json written from SELECT ledger rows by the pre-written rule |
| 163 | 06:16 | FINAL_report_scoring | final | ok | - | - | - | - | - | REPORT region opened once: baselines + selected configurations (see report_scores.json) |


## Appendix B. Files and commands

All commands run from the repository root; every script that reads sponsor data is run as
`.venv/bin/python -I <script>` and takes the Mac lock (`outputs/overnight/.mac_lock`).

| what | file |
|---|---|
| split, folds, scorer, REPORT seal | `scripts/overnight/protocol.py` (`--validate` reproduces `fimi.calibrate.score_heights`) |
| per-fold builders, block sums | `scripts/overnight/perfold.py` |
| ledger (append-only) | `scripts/overnight/ledger.py`, `outputs/overnight/ledger.jsonl`; `ledger.py --table` prints Appendix A |
| baselines | `scripts/overnight/baselines.py` |
| checkpoint scoring (E1) | `scripts/overnight/eval_ckpt.py`, `ensemble.py`, `nnutil.py`, `scan_runs.py`, `late_v2.py` (v2 hand-off) |
| E2, E3, E4 | `scripts/overnight/experiments.py e2|e3|e4|gauge_check --net <maps> [--with-hybrid] [--only ...]` |
| E5 | `scripts/overnight/e5_finetune.py` |
| E6 | `scripts/overnight/e6_roughness.py`, `e6_gnstats.py`, `e6_features.py`, `e6_gainxfer.py` |
| selection rule (written 20:35) | `outputs/overnight/selection_rule.md` |
| selection | `scripts/overnight/select_final.py` → `outputs/overnight/selection.json` |
| FINAL (REPORT, once) | `scripts/overnight/final.py` → `outputs/overnight/report_scores.json`; openings in `outputs/overnight/report_openings.jsonl` |
| tables in this note | `scripts/overnight/report_tables.py` |
| figure | `scripts/figures/fig5_overnight.py` → `docs/figures/fig5_overnight.{png,pdf}` |
| per-trial evaluations | `outputs/overnight/evals/*.json`; network height maps in `outputs/overnight/preds/` |
| old whole-overlap protocol (after FINAL) | `scripts/eval_recon_real.py --ckpt outputs/nn/runs/full_s<k>/best.pt --out outputs/nn/real_full_s<k>`; table by `scripts/overnight/old_protocol_table.py` |
| test suite at the end | `.venv/bin/python -m pytest tests -q` → 180 passed, 1 skipped (`outputs/overnight/logs/pytest_mac_final.log`) |
| queue scripts and logs | `outputs/overnight/logs/` |

New code is confined to `scripts/overnight/` and `scripts/figures/fig5_overnight.py`. Nothing under
`src/fimi/` was changed.
