# Find It, Measure It: when can the fast channel stand in for the slow one?

**Team:** [TEAM NAME AND MEMBERS: placeholder]
Problem 1.22, Machine Learning for Microscopy Hackathon 3 (sponsor: Quantum Design). Code and data notes: [REPOSITORY URL: placeholder]

## Problem and approach

The FusionScope puts an SEM and an AFM over the same spot. Electrons image a field in seconds; the AFM tip measures height, slowly. Problem 1.22 asks a system to find features, explain their contrast, predict surface geometry from the four-quadrant backscatter (BSD) detector, and recommend where to spend AFM time. Our rule: know when the fast channel can stand in for the slow one, and measure only where it cannot. One code path (`fimi`) runs on all four sponsor fields (brass, two polymer films, a superconducting wire); one script regenerates every number in 32.5 min. A separate verification pass re-derived 62 of our claims; where it weakened a result, we quote the weaker number.

**Table 1.** Headline results. Fields in the order brass, polymer fine, polymer broad.

| Result | Value | Uncertainty or condition |
|---|---|---|
| Brass AFM position error from stage coordinates | 12.0 µm | registered to 0.08 µm (1σ budget) |
| Vendor brass AFM-on-SE overlay | 2.3 µm off | one landmark |
| Brass inclusion depth (AFM) | 405 ± 10 nm | vendor "processed" AFM loses 45-50 nm |
| Features explained, 4 fields | 924 | 347 left undetermined |
| Polymer BSD sum as thickness gauge | −5.8 (fine), −6.1 (broad) nm per 1 % | 95 % CI −6.1 to −5.5; −6.6 to −5.6 |
| BSD height vs AFM, 0.5-8 µm, held-out r | 0.67-0.91 | 0.62-0.87 without each field's dominant feature; 0.09-0.32 below 0.5 µm |
| BSD gain (AFM / BSD height) | 1.75, 3.82, 1.69 | σ 21, 21, 39 %; Lambertian prior 2.30, 2.23 |
| Planner vs random order, sites to find 3 | 1.9-7.1× fewer | 2.2-3.9× without the dominant feature; ρ +0.65 to +0.90 |
| Request parser, exact match, 100 held-out | rules 0.67 | best fine-tuned 4B model 0.62 |
| Contrast explainer, real features (n = 431) | 0.30 | fast-channel rule 0.47 |
| Height error vs classical, 0.5-8 µm, sealed half | 0.75 with thickness term | 95 % interval 0.71-0.79; network alone 1.01 (0.94-1.08) |

## Results

**Registration and a dataset audit.** Stage coordinates are wrong by micrometers: the brass AFM scan lies 12.0 µm from where its coordinates place it, and offsets across 12 instrument pairs run from 0.05 to 19.5 µm (Figure 1). We measure each transform by masked cross-correlation on tiles and state a 1σ error budget per pair (0.02-0.58 µm). This exposed problems in the package itself, now written up for the sponsor. The vendor brass AFM overlay is 2.3 µm off. Its "processed" AFM subtracts a per-line fit that removes 45-50 nm of the brass pit. The two wire AFM files show the same area. The brass EDS maps are L-line maps, and no polymer element map shows its element. The vendor BSD height in "µm" is off from AFM by a factor of 0.5 to 2.2.

![Figure 1](figures/fig1_registration.png)
**Figure 1.** Registration. (a) Brass SE image with the AFM pit outline placed by stage coordinates (dotted), the vendor's one-landmark overlay (dashed) and our measured affine (solid). (b) Offset from stage coordinates (dot) and 1σ error budget (diamond) for every registered pair.

**Contrast, per feature, across modalities.** Each of 924 features gets two questions, relief and composition, answered by likelihood ratios from every channel that resolves it. With a verdict threshold of P ≥ 0.8, 347 stay undetermined rather than guessed. Withholding a modality shows its value. Without AFM, mean confidence on brass falls from 0.62 to 0.35; without EDS, the wire's falls from 0.87 to 0.30. The dark brass inclusion is a 405 nm pit with no new element: Cu and Zn yields drop together and the Zn fraction is unchanged (Figure 2a). Brass α and β differ in composition (Zn K fraction 0.31 and 0.38), with no polishing step above about 3 nm between them. On the polymer film, darker BSD means higher AFM, so the BSD "composition" image measures film thickness (Figure 2b). Which phase is PS and which LDPE cannot be decided: the soft domains (0.33× the matrix stiffness) fit LDPE [Young2011], but they are 0.6× as adhesive, and LDPE is the more adhesive phase in the reference kit [Zhang2021].

![Figure 2](figures/fig3_contrast.png)
**Figure 2.** Contrast. (a) One feature per sample in every channel, with the verdict and its probability. Heights are relative to the crop median, on one color scale per row. (b) Polymer film: BSD sum contrast against AFM height, both band-passed to 0.5-8 µm; line and band, fitted slope and 95 % interval.

**Geometry from four quadrants.** The opposite detector pairs are NW/NE and SW/SE, not what the labels suggest. We integrate the quadrant slopes [Slowko2013] with a weighted Poisson solver [Harker2014] and score them against registered AFM on held-out halves, by spatial band (repository file docs/figures/fig2_geometry.png). BSD height has skill only between 0.5 and 8 µm (Table 1). We match the vendor's height on polymer fine, beat it on polymer broad (plane-free RMSE 23.8 vs 32.7 nm), and not on brass (7.0 vs 6.0 nm). The gain is field-specific, so absolute heights still need some AFM on each field.

**From request to measurement plan.** A rule parser turns a request into a strict JSON query. The planner picks AFM boxes by expected information per minute, pads them by 2σ of the registration error, and converts them to stage commands. For the sponsor's example request it proposes two boxes, 4.9 and 3.0 µm wide, taking 3.7 of 20 min; nine of the ten best matches already lie inside the existing AFM scan (Figure 3a). To test the planner, we hid the AFM, ranked 3 µm tiles from SE, BSD and EDS, then revealed the AFM (Figure 3b). On brass, SE texture ranks roughness at least as well as BSD height (ρ 0.69 vs 0.65).

![Figure 3](figures/fig4_planning.png)
**Figure 3.** Planning. (a) The sponsor's request on the brass field: the ten best matches by rank, the existing AFM scan (dashed) and the two recommended boxes. (b) Retrospective test with AFM hidden: AFM time to find three qualifying tiles for the planner, random order (median of 2000), one whole-field scan and an oracle.

## Learned models, including negative results

A BSD simulator was calibrated until a CNN separated simulated from real patches with 0.70-0.85 accuracy (0.5 is indistinguishable): a measured gap, not a closed one. The rule parser was not beaten by a fine-tuned 4B language model (0.67 vs 0.62 for the best of four fine-tunes; 95 % CI of the difference −0.15 to +0.06), so the rules ship (0.64 on their first held-out run). A simulator-trained vision-language model that names the cause of contrast scored 0.80 on simulated validation but 0.30 on real features. It reads dark BSD as composition: real small relief darkens the BSD sum twice as often as simulated relief (42 % vs 21 % of topographic features), the thickness-gauge physics again. Retraining on a simulator extended with that darkening did not change the real score (0.30).

**Height networks, tested once on a sealed half.** We trained U-Nets on simulated scenes only (nine models, 120,000 steps each) and tried 113 height variants overnight. To keep that search honest, each AFM overlap was split into a selection half and a report half; the selection rule was written first, every trial was logged, and the report half was scored once (repository file docs/figures/fig5_overnight.png). The network alone led classical integration by 21 % on the selection half and only matched it on the report half (ratio 1.01, 95 % interval 0.94-1.08): a 260 nm step lies only in the report half, and the gain fitted without it overestimates the step 1.76-fold. One configuration held up. Adding the BSD-sum thickness term to the network height, with its coefficient taken from the other polymer field, cut the 0.5-8 µm error to 0.75 of classical (0.71-0.79): 15.0 to 7.9 nm on polymer broad, 5.0 to 4.1 nm on polymer fine, and no change on brass (3.9 to 3.8 nm). Calibrated intervals for the network height covered close to nominal on surface texture and under half the pixels at the step.

## Limitations

Only three fields have AFM, so every gain and correlation rests on three fields, each split into halves. BSD heights need AFM on each field: the gain uncertainty is 21-39 % with AFM and 39-62 % without it. Below 0.5 µm the BSD height has no skill. AFM topography reads 20-24 % below the z-sensor on brass and polymer broad, so absolute heights carry that bracket. Two implementations of the fine-field gauge disagree (−5.8 vs −8.2 nm per 1 %), cause not isolated. The planner was tested on the fields that shaped it.

## What we would measure next

First, the two recommended brass boxes (3.7 min), to test the predicted roughness. Then a step-height standard to settle the AFM z-scale gap, one film-thickness reference per polymer sample (ellipsometry or a scratched step) to make the gauge absolute, and infrared or Raman spectra to assign PS and LDPE.

## References

- [Harker2014] Harker, M., O'Leary, P. (2014). Regularized reconstruction of a surface from its measured gradient field: algorithms for spectral, Tikhonov, constrained, and weighted regularization. J. Math. Imaging Vis. doi:10.1007/s10851-014-0505-4.
- [Slowko2013] Słówko, W., Krysztof, M. (2013). Detector system for three-dimensional imaging in the variable pressure/environmental SEM. Acta Phys. Pol. A 123:877-879. doi:10.12693/APhysPolA.123.877.
- [Young2011] Young et al. (2011). The use of the PeakForce quantitative nanomechanical mapping AFM-based method for high-resolution Young's modulus measurement of polymers. Meas. Sci. Technol. 22:125703. doi:10.1088/0957-0233/22/12/125703.
- [Zhang2021] Zhang, S., Weng, Y., Ma, C. (2021). Quantitative nanomechanical mapping of polyolefin elastomer at nanoscale with atomic force microscopy. Nanoscale Res. Lett. 16:113. doi:10.1186/s11671-021-03568-1.
