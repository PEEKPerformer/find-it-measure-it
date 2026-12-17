# EDS: what the spectra support, with uncertainties

## Verification status (docs/findings/verification.md rows 23-29; response in verification_response.md)

- **Confirmed:** brass Zn fraction bimodal; the inclusion is a pit; vendor maps are L-line; polymer "Al" is Si.
- **With caveat:** polymer C and O are Poisson apart from ~16 C-hot pixels.
- **Not reproduced:** vendor Si map r −0.105; independent −0.02, now "no correlation".
- **Refuted:** EDS → SE offset (+2.9, +3.1) um; replaced by the registration.md transform (+3.98, +2.23) um.

## Method (common to brass and polymer)

- **Line energies.** Energies come from xraydb 4.6 (Elam, Ravel and Sieber 2002), not from memory.
  The test file re-checks 24 lines and the Cu K edge and Zn K fluorescence yield against xraydb.
  For light elements Elam's values can differ by a few eV from other tables; P Kα1, for example, is
  2010.5 eV here.
- **Detector model.** Gaussian lines are integrated over each 10 eV bin. Resolution follows
  FWHM² = noise² + 2.355² × 3.71 eV × F × E. The energy calibration E_true = offset + gain × E is
  fitted on the summed spectrum.
- **Net maps.** Each pixel spectrum in a window is fitted as a linear model: unit-area line
  families with fixed internal ratios, a polynomial continuum, and absorption-edge steps. The
  weights are shared across pixels, so the estimator is one fixed matrix P. Its Poisson covariance
  is P diag(μ) Pᵀ, which gives a σ for every pixel, along with the Cu–Zn covariance used for the
  ratio errors.
  - At about 1 count per pixel (polymer C and O), μ is the field-mean spectrum.
  - The tests show the errors are calibrated: pull SD 0.9–1.1, and Zn-fraction SD matches the
    Monte Carlo within 6 %.
- **Phases.** A 1-D Gaussian mixture is fitted to the per-pixel ratio, with each pixel's own
  measurement error deconvolved (extreme deconvolution). This gives the intrinsic width of each
  phase, the posteriors, and a BIC for K = 1, 2, 3. Anomalous pixels come from a
  contaminated-normal model.

## Brass (`main`, 90 × 90 px at 0.449 um, 15 kV, 0.5 s dwell)

**Acquisition and calibration.**
- 7383 counts/pixel, 59.8 M counts in total.
- Input 15.4 kcps; dead time 3.9 %; live time 0.4984–0.4992 s per pixel.
- Calibration fitted on the summed K lines: offset −2.1 eV, gain 1.00057.
- FWHM 142.9 eV at Cu Kα, 125.0 eV at Mn Kα, 67.0 eV at Cu Lα (Fano 0.109).

**Kβ/Kα ratios are measured, not tabulated.**
- Cu: 0.1333 ± 0.0005, against 0.146 in xraydb.
- Zn: 0.1274 ± 0.0007, against 0.148 in xraydb.

With the tabulated ratios the K-window residuals are large and structured. The measured ratios
absorb detector efficiency and in-sample absorption: Zn Kβ at 9.57 keV lies above the Cu K edge
at 8.98 keV, so the copper in brass absorbs it strongly. Fit quality:
- Summed spectrum (59.8 M counts): χ²_red = 2.98, so the fit is model-limited at this count
  level.
- Per pixel: median χ²_red = 0.998, with 5–95 % range 0.87–1.14. That is the expected Poisson
  scatter.

### Peaks in the summed spectrum

Each entry gives net counts, z, and the free-centroid check where one was run.

**Real, from the alloy**
- Cu K: 4.63 M; Zn K: 2.32 M; Cu L and Zn L.
- Sn L: 39.8 k, z 22.5. Centroid 3444.1 ± 2.3 eV; the Lα blend is 3443.2.
- Pb M: 14.6 k, z 6.1. Centroid 2331.9 ± 6.8 eV, between Pb Mα (2342.3) and S Kα (2308.8). It
  comes from particles (see below).
- Mn K: 4.9 k, z 5.0. Comes from particles.

**Real but spatially uniform, origin uncertain**
- Fe K: 62.1 k, z 58.8. Centroid 6399.1 ± 1.4 eV against 6400.8.
- Co K: 43.0 k, z 41.7. Centroid 6929.5 ± 2.0 eV against Co Kα 6925.8. The Zn Kα Si-escape at
  6891 eV is ruled out.
- Ni K: 7.9 k, z 8.4.
- Al K: 14.7 k, z 8.7. Centroid 1485.8 ± 2.7 eV.
- Si K: 41.6 k, z 17.2.
- O K: 35.1 k, z 11.2.
- C K: 3.5 k, z 3.5.

**Detector artifacts, modeled explicitly**
- L+L pile-up at 1855, 1939 and 2023 eV: z 11.3, 8.0, 7.7.
- K+K pile-up at 16.08, 16.67 and 17.26 keV: z 11.3, 13.0, 3.3.
- Cu/Zn Kα minus Si Kα escape: 14.1 k, z 10.6.

**Not detected (|z| < 3):** N, K, Ca (2.7), Cr, S in the sum (2.9), Pb L (1.1). Pb L is barely
excited at 15 kV: the overvoltage on the Pb L3 edge is only 1.15.

**Fe, Co and Ni** are spatially uniform.
- Dispersion per pixel 1.09, 1.02 and 1.03 times Poisson.
- They do not partition between phases: β/α = 0.96, 1.04, 1.05, all |z| < 1.2.
- They are absent from the polymer spectrum taken on the same instrument (Fe z 0.7, Co z −1.3).
- Co is not a normal brass addition.

My working hypothesis is stray X-rays: Cu/Zn K radiation and backscattered electrons from the
brass fluorescing Fe-Co-Ni hardware (pole piece or holder). Confidence is moderate; the data cannot
exclude uniform trace Fe and Ni in solid solution.

The uniform Si at 5 counts/px is consistent with the detector's own Si internal-fluorescence peak.
Uniform O and C (4.3 and 0.4 counts/px) are surface oxide and contamination.

### Cu Kβ / Zn Kα overlap

Cu Kβ (8.905 keV) sits 274 eV above Zn Kα, which is 1.9 FWHM. The fit separates them using
fixed, measured line ratios.

| Measure | Value |
|---|---|
| Cu Kβ share of line counts in a Zn Kα window, ±FWHM/2 | 0.03 % |
| Same, ±FWHM | 0.6 % |
| Same, ±1.5 FWHM | 4.6 % |
| Naive-window Zn fraction minus fitted, α | −0.001 |
| Naive-window Zn fraction minus fitted, β | −0.002 |
| Zn-fraction shift from Cu Kβ/Kα changed by ±5 % | ≤ 0.0003 |
| Median per-pixel Cu–Zn amplitude correlation | +0.105 (from the shared background, carried into the ratio error) |

At this resolution the overlap matters only for windows wider than about 1 FWHM. The systematic
error it leaves (≤ 0.0003) is about 60 times smaller than the per-pixel σ.

The synthetic tests (`test_overlap_correction_recovers_zn`, `test_wrong_kbeta_ratio_biases_zn`)
show two things at 290 eV FWHM, where the overlap is strong:
- the fit recovers Zn = 0 and Zn = 300 counts without bias;
- a Kβ ratio 10 % off biases Zn by more than 20 times the model error.

### Maps (`brass_{cu,zn}_k_{net,sigma}.npy`, `brass_zn_fraction{,_sigma}.npy`)

- Cu K: 572 counts/px, median relative σ 4.7 %.
- Zn K: 286 counts/px, median relative σ 7.3 %.
- Zn K fraction Zn/(Cu+Zn): median σ 0.018 per pixel.

**The vendor maps are L-line maps.**
- Vendor Cu vs my Cu L map: r = 0.988. Vendor Cu vs my Cu K map: r = 0.739.
- Zn: r = 0.994 with Zn L, 0.744 with Zn K.
- Vendor Zn fraction: r = 0.995 with the L-line fraction, 0.851 with the K-line fraction.
- Per-pixel contrast-to-noise (β−α over within-phase SD): vendor 5.4, L 5.3, K 4.9.

L lines give more counts but are absorption- and topography-sensitive. Zn L also lies above the
Cu L3 edge, so the L-line fraction is not linear in composition. I use K lines for all
quantitative statements.

### Phases: bimodal, and how much pooling a 2σ call needs

The 1-D mixture on the Zn K fraction, with per-pixel errors deconvolved, prefers two components.
A third is not supported.
- ΔBIC(K1 − K2) = 1853; ΔBIC(K3 − K2) = +24.

| Phase | Zn K fraction | Intrinsic SD | Area share |
|---|---|---|---|
| α | 0.3091 | 0.0083 | 0.64 |
| β | 0.3780 | 0.0044 | 0.36 |

- The separation of 0.0689 is 3.8 per-pixel σ. Ashman D = 10.4, a clean bimodal split.
- 83 % of pixels have max P > 0.95 and 69 % have max P > 0.99. Class counts: α 5108, β 2884,
  anomalous 108.
- Posterior calibration, checked by simulating from the fitted model:
  - misclassification is 3.5 %;
  - extreme bins are well calibrated (predicted 0.008 → observed 0.005; 0.988 → 0.985);
  - intermediate bins are about 0.05–0.10 overconfident toward β (predicted 0.45 → observed
    0.35).
- Pooling for a 2σ call (half the separation ≥ 2σ, intrinsic spread included): 1.41 px for α and
  1.25 px for β.
  - 2 × 2 px blocks (0.9 um): 98.3 % of blocks have P > 0.95; expected misclassification 0.4 %.
  - So the smallest feature that supports a 2σ phase call is about **0.9 um (2 × 2 px)**.
  - That is also about the limit set by physics: the K-line X-ray range in brass at 15 kV is about
    0.4 um, close to one pixel.
- The posteriors use no spatial prior.

### Standardless composition (defensible as a range, not as an assay)

- k_ZnCu = 0.713, model range 0.702–0.775. This comes from thick-target overvoltage models (Bethe
  and (U−1)^n with n = 1.5–1.8), fluorescence yields, atomic weights and a detector-efficiency ratio
  of 0.97–1.00.

| | Zn, wt % (model range) |
|---|---|
| α | 38.6 (36.6–38.9) |
| β | 46.0 (44.0–46.4) |
| Field mean | 41.3 (39.3–41.7) |
| β − α | 7.5 |

These are close to the textbook α and β boundary compositions of a duplex (60/40) brass. The
ranges are model ranges, not confidence intervals. Absorption, backscatter and secondary
fluorescence are neglected at the ~1 % level, and there is no standard. The phase difference is
more robust than either absolute value.

### Minor elements, particles (`brass_minor_*_net.npy`, `brass_minor_elements.png`)

- **Sn partitions into β**: 10.5 vs 1.76 counts/px, ratio 6.0, z 19.9. Sn is a real alloy
  constituent.
- **Mn** is mostly in particles: α 0.70, β 0.18 counts/px.

Particles, from 3 × 3-pooled hot spots with ROI spectra (r ≤ 1.5 px) compared with an annulus
4–7 px away. Positions are EDS stage coordinates; see the offset note under the inclusion.
| Stage (x, y) um | Excess | Reading |
|---|---|---|
| (544.6, −253.9) | Pb M z 18.9; S z −5.2 | **Pb particle**. Free peak 2386 ± 3 eV = Pb Mα + Mβ blend (2342 / 2443), not S |
| (510.8, −231.8) | Pb M z 9.0; free peak 2407 ± 5 eV | **Pb particle** (leaded brass) |
| (532.0, −266.9) | Mn z 16.6, P z 11.7 (2005 ± 3 eV; P Kα 2010.5), S z 7.7 (2314 ± 9 eV) | **Mn–P–S-rich particle**, 4 um from the inclusion |
| (522.5, −235.9) | Mn z 15.1, P z 9.7 (2007 ± 4 eV) | **Mn–P-rich particle** |
| (524.3, −236.3) | Si z 4.8 | weak Si-rich speck next to the particle above |
| (540.1, −230.5) | Fe z 11.4, Mn z 7.6, Pb M z 4.9 | **Fe–Mn particle** |
| (518.5, −241.7) | O z 6.2; Cu K −9 %, Cu L and Zn K also low | small pit or oxide (6 px low-yield anomaly) |

A further 5-px low-yield anomaly at (511.0, −264.5) shows no element excess and is likely a pit.

The P assignment rests on the centroid: 2005–2007 eV against P Kα 2010.5. A Zn L + Zn L
pile-up would sit at 2023 eV and would be *lower* over these particles, which have less L-line
signal.

### The elongated dark inclusion (vendor landmark 526.9, −258.9)

**Verdict: a pit or void with brass at its floor. It is not a particle. Confidence: high.**

- Mask: 89 px (18.0 um²), about 7.6 × 3.2 um.
- Centroid (524.06, −261.99), which is (−2.85, −3.09) um from the vendor landmark.
- **EDS → SE offset: use the registration transform, not this difference.** The brass EDS → SE
  translation is **(+3.98, +2.23) um** (σ 0.56 um in x, about 0.3 um in y;
  `outputs/registration/transforms.json`, [registration.md](registration.md) table, `registered()`
  applies it). An earlier version of this file said "add (+2.9, +3.1) um", taken as
  landmark − EDS centroid. That was off by about 1 um because the vendor landmark is not the SE
  inclusion centroid: it sits (−0.79, +0.91) um from it. Measured centroid to centroid (SE inclusion
  vs EDS inclusion) the offset is (+3.67, +2.26) um for four thresholds (verification.md row 29,
  `scripts/verify/eds_offset.py`), consistent with the registration value within its 0.56 um σx. No
  code used the old number.
- Zn K fraction 0.317 ± 0.002: α-like.
- Total counts 0.84 of the surroundings.
- Ratios to an α-only ring 1–2 um outside:
  - Cu K 0.942 ± 0.007; Zn K 0.977 ± 0.011.
  - Cu L 0.760 ± 0.025; Zn L 0.84 ± 0.05.
  - Continuum: 0.81 at 1.15–1.4 keV, 0.81 at 2.5–3.3 keV, 0.88 at 3.8–5.6 keV, 0.91 at
    10.3–12 keV, 0.94 at 12–14.5 keV.
- Every signal is lost, and soft X-rays and continuum are lost more than hard ones. That pattern
  means absorption along the exit path, through the rim of a depression, plus partial shadowing.
  It does not mean a different material.
- Nothing foreign is added:
  - Pb M 0.95 ± 1.8 times the ring;
  - S, P, Al, Mn, Fe all |z| < 2 and mostly negative;
  - Si z 0.9.
- O K is 1.97 ± 0.56 times the ring (z 2.8; z 3.3 against the full ring), and C K is 1.7 ± 0.7
  times. That is weak evidence of a thin oxide or contamination film on the pit surfaces.
  - The excess is 4 counts/px.
  - An oxide thick enough to absorb 24 % of the Cu L would give far more O.
- Rejected alternatives:
  - **Pb particle:** no Pb M.
  - **Sulfide:** no S.
  - **Oxide particle or debris:** the O excess is tiny and no foreign element is present.
- SE shows an elongated depression with a bright edge, which is consistent with a pit.

### EDS variation from topography

- Outside the anomalies, the within-phase Cu L/Cu K ratio is pure Poisson: z variance 1.00
  (robust 1.02). Pixels with z < −3 are 0.2 %, against 0.13 % expected.
- The flat field therefore shows no detectable absorption change. Topography appears in EDS only
  at the inclusion (mean z(L/K) −4.7) and the anomaly spots: 108 px, P(anomalous) > 0.5, ε = 1.5 %.
- Total counts:
  - robust SD 100.6 against Poisson 86.0, so 0.7 % extra variation;
  - row means track the input rate (r = 0.998);
  - range 0.985–1.010, trend +0.70 ± 0.17 %/h.

  This is beam-current drift. It cancels in the K-line Zn fraction.

### What EDS supports for brass

**Supports:**
- the α/β map with per-pixel probabilities (2σ calls at 0.9 um);
- the Zn-fraction contrast;
- standardless compositions as a model range;
- Sn partitioning into β;
- identity of the Pb, Mn–P(–S) and Fe–Mn particles;
- the inclusion as a topographic pit.

**Does not support:**
- absolute wt % better than the model range;
- whether Fe, Co, Ni, Al are in the alloy or stray;
- crystal structure. "fcc/bcc" in the legend is inferred from composition, not measured.

## Polymer film on Si (`fine`, 90 × 90 px at 0.449 um, 15 kV, 0.5 s dwell, 67.5 min)

**Spectrum content.** 9981 counts/px.
- **Si K** from the substrate: 66.3 M counts, 8180 counts/px.
- **C K** from the film: 8.8 k counts, z 20.7, 1.08 counts/px.
- **O K**: 4.1 k counts, z 6.4, 0.51 counts/px.

The rest is detector physics:
- Si+Si pile-up at 3479 eV: 216 k counts, z 219, 0.33 % of Si.
- Si Kα+Kβ pile-up at 3577 eV: z 32.
- A low-energy tail on the Si peak. Even with the tail, the Si window is model-limited: χ²_red 83
  at 66 M counts.
- Measured Si Kβ/Kα = 0.039. Fitted, because the tabulated light-element Kβ weights do not fit.
- Calibration: offset +6.5 eV, noise FWHM 37 eV. Gain is fixed at 1 because only one strong peak
  is available.

**A small excess near 2.0 keV**, 8.6 k ± 1.4 k counts (z 6.3; 1.3 × 10⁻⁴ of the Si counts). I
cannot identify it.
- Its free centroid is 1986–1999 eV depending on the fit window (±3–9 eV statistical).
- References: P Kα 2010.5 eV; Si+C pile-up 2016.6 eV.
- The Si+C pile-up predicted from the measured Si+Si sum peak is only 57 counts.
- It sits on the high-energy shoulder of a peak that is not perfectly modeled. A Si-peak shape
  residual or trace P (for example a dopant) are the candidates. It is not a film constituent and
  is not mapped.

**Not established.** K K z 3.4 (on the tail of the 216 k-count sum peak); Zn K z 2.5; S K z 2.3.
Mg comes out at z −6.5. A negative amplitude means the continuum model has a ~2 k-count error at
0.7–1.4 keV, not that Mg is present.

**Not detected.** N, Ne, Na, Cl, Rh, Ca, Sc, Ti, Xe, Fe, Co, Ni, Cu.

**Al cannot be determined.** It sits under the Si peak's low-energy tail. Fitted Al is −6.9 k,
+13.8 k or +18.7 k ± 12.7 k counts for tail widths of 30, 60 and 100 eV. Any Al is below about
7 × 10⁻⁴ of the Si signal.

### The 12 vendor auto-ID maps

| Map | Verdict | Evidence |
|---|---|---|
| **Al** | **Artifact: it is the Si peak** | r = 0.91 with my Si net map, 0.84 with total counts; mean 5.3 × 10⁻⁵, 30–400× every other map; no Al in the cube |
| **Si** | **Artifact (misassigned)** | mean 1.8 × 10⁻⁷ (0.3 % of the Al map); no correlation with true Si: r ≈ −0.02 with an independent Si net map (verification.md row 28). This file's own net-map estimator gave −0.105 and raw counts at the line −0.01, so the sign is not robust. |
| N, Ne, Mg, Sc, Fe, Co, Ni, Zn, Rh, Xe | **Noise** | cube z from −6.5 to 2.5 (none > 3); \|r\| ≤ 0.09 with total counts; \|r\| ≤ 0.07 with raw counts at their own line |

Nothing in the vendor set is a real minor element. The vendor software assigned the 1.74 keV peak
to Al instead of Si. C and O, the elements that are actually present, are not among the vendor
maps.

**EDS cannot separate PS from LDPE.** Both are hydrocarbons, and H gives no X-rays. They differ
only in C mass fraction (92.3 vs 85.6 wt %) and density (1.05 vs 0.92 g/cm³). Both effects are
confounded with film thickness.
- **C K route.**
  - The PS/LDPE contrast is +23 % for a thin film of equal thickness (C areal density).
  - It is only +1.5 % for a film thick enough that C K escape is absorption-limited: μ at 277 eV
    is 2596 /cm in PS and 2142 /cm in LDPE.
  - At 1.08 counts/px (σ 135 % per pixel), a 2σ call needs 137 px pooled in the best case (about
    5 um across) and 31,900 px (more than the whole map) in the thick case.
- **Si K route.** Film attenuates Si K (absorption plus electron energy loss):
  - d ln(Si)/dt = 0.285 per um for PS and 0.262 per um for LDPE, so the difference is 2.3 % per
    um of film;
  - the 1σ thickness sensitivity per pixel is about 41 nm of PS (assumed 35° take-off;
    order-of-magnitude).

  The observed excess Si variance (below) is 0.036 of the Poisson variance, 2σ upper bound 0.063.
  Therefore:
  - if the film were thicker than **about 0.26 um**, 50/50 PS/LDPE domains of equal thickness and
    larger than the X-ray footprint would already be visible;
  - since they are not, either the film is thinner than that, or the domains are smaller than the
    footprint (KO range in Si 2.9 um), or thickness differences cancel the composition contrast.

  This constrains the domains; it does not measure composition.

### Maps (`polymer_{si,c,o}_k_{net,sigma}.npy`, `polymer_c_over_si{,_sigma}.npy`)

- Si: 8192 counts/px, relative σ 1.16 % per pixel.
- C: 1.11 counts/px, σ 1.49, SNR 0.64 per pixel.
- O: 0.50 counts/px, σ 3.3.
- C and O σ use the field-mean variance model (see the `net_maps` docstring). The observed
  variance over σ² is 0.99 and 0.98 (table below).

C/Si: mean 1.35 × 10⁻⁴; σ per pixel 1.8 × 10⁻⁴ (133 %).

Pooling:
| Block | C SNR | C/Si relative σ |
|---|---|---|
| 3 × 3 (1.3 um) | 2.2 | 46 % |
| 5 × 5 (2.2 um) | 3.6 | 27 % |
| 9 × 9 (4.0 um) | 6.6 | 15 % |

### Are 1–2 um domains detectable? No.

Per-pixel C SNR is 0.64. A 1–2 um domain (3 × 3 to 5 × 5 px) reaches C SNR 2.2–3.6, which
measures the C signal only to ±27–46 %. That is not enough for the 1.5–23 % PS/LDPE contrast.

Spatial statistics against a pure-Poisson null (20 simulated maps through the same estimator):
| Map | Variance ratio (null mean ± SD) | Moran's I (null mean ± SD) |
|---|---|---|
| C | 0.989 (0.995 ± 0.016) | 0.012 (0.003 ± 0.009) |
| O | 0.982 (0.996 ± 0.015) | −0.009 (−0.002 ± 0.011) |
| Si (row-detrended, \|z\| < 4) | 1.034 (0.998 ± 0.014) | 0.019 (−0.001 ± 0.009) |

- C and O are indistinguishable from Poisson noise in variance and autocorrelation, with one
  exception: the independent check counts about 16 C-hot pixels where about 3 are expected
  (verification.md row 26). They are isolated pixels, not domain-shaped.
- Si shows a marginal excess: 2.6σ in variance, 2.2σ in Moran's I.
  - Lag-1 correlation is 0.022 along the fast scan and 0.012 along the slow scan (null SDs 0.013
    and 0.012).
  - That is 0.22 % rms of Si K, or about 8 nm of PS-equivalent film.

The radially averaged autocorrelation (`polymer_autocorrelation.png`) has one point outside the
null band. It is the first ring (lag 1, which includes the diagonal neighbors):
- C: 0.019, null SD 0.0055;
- Si: 0.019, null SD 0.0060.

I do not read this as domains:
- The rook-neighbor Moran's I and the x/y lag-1 correlations for C are within 1.3σ of the null.
- Lags 2–5 (0.9–2.2 um) are inside the null band for C, O and Si. Domains of 1–2 um would raise
  exactly those lags.

There is no evidence of 1–2 um compositional domains at the counting statistics available.

**Si-K deficit spots** (class 1 in the classifier).
- 25 pixels (0.3 %) have a 4–6 % Si deficit, equivalent to about 0.13–0.21 um of extra
  hydrocarbon. 4 pixels have a Si excess.
- Several coincide with bright SE particles (overlay in `polymer_maps.png`).
- The best SE→EDS shift is (−1.5, −1.0) um, where r(SE, Si z) = −0.053. Away from that shift r has
  SD 0.012 and its most extreme value is −0.037.
- So there is weak support for "debris or particles on the film". Most of the deficits are
  single pixels.

### Drift and charging over 67 min

- Input rate 21.1 kcps (1–99 %: 20.5–21.6 k); dead time 5.3 % (4.2–6.4 %); live time
  0.4980–0.4982 s.
- **Beam current drifted:**
  - Row-mean Si spans 0.991–1.007 (SD 0.40 %, against 0.12 % Poisson).
  - It tracks the input rate (r = 0.985) and the 4–12 keV continuum (r = 0.68). Si trend is
    +0.70 ± 0.11 %/h.
  - The Si/continuum ratio has no trend (+0.15 ± 0.16 %/h), so the film did not change.
- **No charging detected.**
  - The Duane–Hunt limit (Kramers continuum convolved with the detector response, fitted on
    10-row blocks) moves +2 ± 13 eV/h, with block SD 12 eV against 16 eV per-block error.
  - Charging would lower it over time.
  - The same test on the conductive brass gives −34 ± 17 eV/h (block SD 19 eV), so the method
    floor is about ±30 eV/h.
  - Absolute limits are 14.912 keV (polymer, gain fixed, uncertain) and 15.256 keV (brass,
    biased high by pile-up continuum). They are not interpretable as beam energy.
  - With KO electron ranges of 5.8 um (PS) and 2.9 um (Si), and a strong Si signal, the beam
    reaches the substrate.

### What EDS supports for the polymer

**Supports:**
- "hydrocarbon film on Si with surface O";
- a film-thickness-like signal (Si K deficit) at about 40 nm per pixel per 1σ;
- particles on top;
- the absence of charging;
- the vendor-map verdicts.

**Does not support:**
- PS vs LDPE identification;
- 1–2 um domain mapping;
- any Al, N or metal content.

The classifier (`polymer_eds_class_*.npy`) is therefore thickness-anomaly classes, not polymer
phases: film within noise 8071 px, Si deficit 25, Si excess 4.

## Wire (vendor maps only; no spectrum cube)

**What the data are.** Each element map is normalized to 0–1 and heavily clipped.
- 60 um field: Cu is 44 % zeros and 24 % ones; Nb is 30 % zeros and 26 % ones.
- 700 um field: C and N are 99.7 % and 99.98 % zeros.

These are relative signals per element, not concentrations. As a result:
- Elements cannot be compared on one scale. A Sn signal of 0.14 inside filaments is not "14 % Sn".
- No stoichiometry, so 3:1 Nb:Sn cannot be tested.
- No Poisson uncertainty, because counts are unknown.
- No detection limits.
- No way to tell a weak element from leakage in the vendor's peak deconvolution.

I rescale each map to its 99.5th percentile, smooth it, and segment with a Gaussian mixture in
element space. The "probability" maps are GMM posteriors. They are model-based and not calibrated
against ground truth.

**60 um field: segmentation** (`wire60_eds_class_*.npy`, 1000 × 1000 px at 60 nm).
| Class | Area | Mean Cu / Nb / Sn / Ta signal |
|---|---|---|
| Cu matrix | 0.23 | 0.96 / 0.03 / 0.009 / 0.0006 |
| Nb filament core | 0.40 | 0.05 / 0.79 / 0.14 / 0.033 |
| filament/matrix boundary (mixed) | 0.37 | 0.49 / 0.42 / 0.09 / 0.016 |

- Median max-posterior is 0.995; 13.9 % of pixels are below 0.9, nearly all at boundaries.
- No Sn-rich, Ta-rich or void class appeared.
  - Ta exceeds 0.3 on only 0.10 % of pixels.
  - Ta follows Nb weakly (0.033 in filaments, 0.0006 in Cu). This is either Ta alloyed into the Nb
    or leakage in the vendor deconvolution: Ta Mγ at 1968 eV sits next to Nb Ll/Lη at 1904 and
    1998 eV, and Ta Lα at 8146 eV sits next to Cu Kα. Normalized maps cannot tell these apart.
  - There is no Ta barrier in this field.
  - Consequence for feature verdicts: the Ta map cannot establish a composition difference on its
    own. Ta Lα (8146 eV) is 98 eV from Cu Kα (8048 eV), well inside one detector FWHM (about
    140 eV at 8 keV), so a local Ta excess may be Cu. `fimi.features` caps a Ta-only "new element"
    likelihood ratio at 3 and flags the row `Ta_overlap` (verification.md row 49: 22 wire
    composition/both verdicts rested on one minor line, Ta or Sn). After the fix 5 verdicts became
    undetermined and 18 boundary/gap verdicts that rest on Sn alone carry the flag
    `single_minor_line` (task1_task4_contrast.md §2, wire).

**Sn and Nb co-location.**
- r(Sn, Nb) = 0.78 and r(Sn, Cu) = −0.84.
- Mean Sn signal is 0.137 where Nb > 0.5 and 0.027 where Cu > 0.5.
- Across the filament edge, Sn falls with Nb over the same ~0.3 um.
- Inside a subelement, Cu next to filaments (0.2–0.6 um away) has 5× more Sn signal than Cu between
  subelements: 0.027 vs 0.005. This is Sn dissolved in Cu (bronze) or beam spread from the
  adjacent Nb-Sn; a 15 kV X-ray range of ~0.5 um cannot separate them.

This qualitatively supports a reacted Nb–Sn phase in the filaments. Sn is where Nb is and not in
the inter-subelement Cu. It cannot confirm Nb3Sn rather than another Nb–Sn phase or unreacted Nb
plus Sn, because the maps carry no ratio. That needs the spectrum cube, or point spectra with
standards.

**700 um field: architecture** (`wire700_eds_class_*.npy`, 0.70 um px).
| Region | Radius / size | Signal |
|---|---|---|
| Wire | equivalent radius 317.6 um | |
| Nb-bearing core (filament pack + barrier) | equivalent radius 226.5 um; center within 1.5 um of the wire center | |
| Outer Cu | 49 % of the cross-section | |
| Cu stabilizer | thickness 91 um median, 82.5–101 um over 360 rays | Cu 0.985; Nb, Sn, Al, O ≤ 0.006 |
| Filament pack (> 25 um inside the core edge) | | Cu 0.58, Nb 0.19, Sn 0.19 |
| Nb barrier ring | FWHM 4.2 um, peak 5.3 um inside the core's outer edge | Nb 0.48 vs pack baseline 0.19 |

Inside to outside, the profile against distance to the core edge runs: filament pack, a Cu-rich
layer, the Nb barrier ring, then the stabilizer.
- Sn in the barrier is 0.14 on its inner half and 0.065 on its outer half. Sn has partly reacted
  into the inside of the barrier. The outer part looks like unreacted Nb.
- O (0.09 vs 0.013 in the pack) and Al (0.04) are raised at the barrier/stabilizer interface. My
  reading is a gap or crack holding polishing residue, but the evidence is weak.
- The classifier gives the ring its own class (1.2 % of the field) by a soft rule on lightly
  smoothed maps. The ring is too small for a GMM component. The rule is stored in the
  classification's `evidence["barrier_rule"]`.

**Al is mount/background.**
- 69 % of all Al signal lies in the mount, which is 28 % of the field.
- Mean Al is 0.092 in the mount and 0.001 in the stabilizer.
- In the mount, Al tracks Si (r = 0.87). Likely filler or polishing media (alumina and silica).
- The mount also carries O (0.36) and Si (0.39).
- C and N maps are empty, so the C of an epoxy mount is not mapped.

**What EDS supports here:**
- the arrangement: Cu stabilizer, Nb barrier, filament pack, subelements;
- where Sn sits relative to Nb;
- that Al, O and Si belong to the mount.

**What it does not support:** any composition, phase identity (Nb3Sn vs others), barrier
material purity, or any uncertainty, because there are no counts.

## `fimi.eds.classify` for other modules

```python
from fimi import eds
from fimi.io import resample
cl = eds.classify("brass")              # "polymer"; ("wire", "60um"); ("wire", "700um")
cl.labels    # (H, W) int16, argmax class
cl.prob      # (K, H, W) float32, per-class probability (sums to 1)
cl.legend    # K class names
cl.extent    # (x0, x1, y0, y1) stage um of first/last pixel centers (fimi.io convention)
cl.evidence  # numbers behind the classes; cl.maps: supporting maps on the same grid
lab_on_se = resample(cl.to_channel(), se_channel, order=0)                     # labels
p_beta_on_se = resample(cl.to_channel("p", cl.prob[1]), se_channel, order=1)   # one probability map
```

Shapes:
- brass: 90 × 90, K = 3;
- polymer: 90 × 90, K = 3;
- wire 60 um: 1000 × 1000, K = 3;
- wire 700 um: 1000 × 1000, K = 5.

The classes are listed in `summary.json` under each sample's `classification`/`legend`. Brass
probabilities are [P(α)(1 − p_anom), P(β)(1 − p_anom), p_anom]. The brass EDS frame is offset
from SE by (+3.98, +2.23) um (registration.md; σ 0.56 / about 0.3 um). Place EDS maps with
`fimi.registration.registered()` before comparing them pixel-by-pixel with SE or BSD.

## Open questions

1. **Fe, Co, Ni (and Al) in brass: alloy or stray?** A spectrum of a low-Z or non-ferrous
   reference taken right after the brass, in the same geometry, would settle it.
2. **The EDS ↔ SE offset.** Brass: settled by registration.md, (+3.98, +2.23) um EDS → SE, which
   agrees within σ with the inclusion centroid-to-centroid offset (+3.67, +2.26) um. The value this
   file gave earlier (from the vendor landmark) was about 1 um off. Polymer: best SE correlation at
   (−1.5, −1.0) um, weak; registration.md publishes no polymer EDS transform.
3. **Polymer film thickness.** From AFM, or a bare-Si reference spectrum, this would turn the
   Si-K bound (domains hidden only if the film is under about 0.26 um) into a direct statement.
   It would also settle the 2.0 keV excess (P vs Si-peak shape).
4. **Wire.** The raw spectrum cube, or point spectra with Nb and Sn standards, is needed to test
   the 3:1 Nb:Sn ratio. It would also settle whether the weak Ta signal is Nb–Ta alloying or
   deconvolution leakage, and whether the O/Al at the barrier interface is a gap with polishing
   residue.
5. **Brass absolute composition.** A certified brass standard measured under the same conditions
   would replace the standardless model range (k = 0.70–0.77) with a calibrated k and a real
   uncertainty.
6. **Identity of the Mn–P(–S) particles.** A higher-count point spectrum, and a lower kV for the
   light elements, would give the Mn:P:S ratio.
