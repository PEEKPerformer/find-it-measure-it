# Literature brief: correlative SEM (SE, 4-quadrant BSE), EDS and AFM-in-SEM

Problem 1.22 "Find It, Measure It". Compiled 2026-12-14 for the agents working on registration, BSD height reconstruction, EDS phase classification, AFM metrology and measurement planning, and for the final write-up.

## How to use this file

- **Claims** are written as `[Key] claim (location in source)`. Locations are section, equation, table or figure numbers, and page where it helps. Some PDFs were preprints or accepted manuscripts, so their page and equation numbers can differ from the journal version. Each such case is flagged in the reference list.
- **Verification status** is given for every reference in Section 9:
  - **FULLTEXT**: the PDF was read, equations and figures from the page images.
  - **ABSTRACT**: only the abstract or metadata was seen. Such papers are cited for qualitative statements only; no equation or number is attributed to them.
  - **UNVERIFIED-LEAD**: a standard result recalled but not checked against a source in this session. Do not cite these without checking.
- **"Our calculation"** marks numbers computed for this brief from verified formulas or standard constants. The inputs are stated so anyone can redo them. They are not literature values.
- Section 8 lists the papers that could not be retrieved. Section 7 holds the recommendations for each agent and sentences the write-up can safely use.

---

## 0. Key numbers at a glance

| Quantity | Value | Source / status |
|---|---|---|
| 4Q-BSE slope model | (I_A − I_B)/(I_A + I_B) = (d/c)·tanφ·cosθ = (d/c)·∂z/∂x | [Slowko2013] Eq. 3; [Chen2025] Eq. 4 (FULLTEXT) |
| Validity range of the Lambert/secant model | surface tilt θ < 60° | [Chen2025] p. 4 and p. 13, attributing it to Paluszynski & Slowko and to Slowko (secondary) |
| 4Q-BSE accuracy vs beam energy | relative size error 0–5% at 3 kV, rising to 10–15% at 20 kV | [Bayazid2020] Fig. 9b, p. 3 (FULLTEXT) |
| 4Q-BSE accuracy vs working distance | best at WD 9–10 mm in their SU3500; error rises at larger WD | [Bayazid2020] Fig. 9c (FULLTEXT) |
| Best physics-based BSE heights vs AFM | Cu step bunches: 3.87 vs 4.22 nm and 14.72 vs 13.97 nm (about 5–8%) | [Wang2026] Fig. 5e (FULLTEXT, arXiv) |
| FusionScope geometry | SEM 3.5–15 keV, WD 16 mm, AFM scan 22 × 22 µm (closed loop), optional 4Q-BSE, EDS port | [Alipour2023] pp. 17–18 (FULLTEXT) |
| FusionScope AFM–SEM positioning | tip visible in SEM; positioning accuracy "significantly less than one micron"; no registration-error number given | [Alipour2023] p. 20 |
| Mean Z, α brass Cu-30/35 wt% Zn | 29.30 / 29.35 | our calculation, mass-fraction weighting |
| Mean Z, β brass Cu-45/48 wt% Zn | 29.45 / 29.48 | our calculation; the phase compositions are assumed (UNVERIFIED-LEAD) |
| BSE contrast α vs β | about 0.2–0.4% | our calculation with the Reuter η(Z) fit (UNVERIFIED-LEAD) |
| Smallest ΔZ separated by quantitative BSE | ΔZ ≈ 0.4 separated, ΔZ ≈ 0.23 not separated (15 keV, 110 nm lamella) | [Calkovsky2022] p. 9, Fig. 6 (FULLTEXT) |
| Mean Z, PS (C8H8) | 5.61 (mass-weighted); 4.30 using √(Σ c_i Z_i²) with atom fractions | our calculation; the definitions disagree badly for H-rich polymers |
| Mean Z, LDPE (CH2) | 5.28 (mass-weighted); 3.56 (√ atom-fraction form) | our calculation |
| Kanaya–Okayama range | R(nm) = 27.6·A·E0^1.67 / (Z^0.89·ρ) | [Bayazid2020] Eq. 2 (FULLTEXT; typeset ambiguously there; the standard K-O form is shown here) |
| K-O range in brass | 0.30 µm at 7.5 kV, 0.95 µm at 15 kV | our calculation |
| K-O range in PS / LDPE | 1.8 / 2.1 µm at 7.5 kV; 5.8 / 6.6 µm at 15 kV | our calculation |
| K-O range in Si / Nb3Sn / Cu at 15 kV | 2.9 / 1.0 / 0.9 µm | our calculation |
| Cu Kα1, Cu Kβ1, Zn Kα1 | 8047.78, 8905.29, 8638.86 eV | [XDB] Table 1-2 (rows seen) |
| Cu Lα1 / Zn Lα | 929.7 eV / 1.012 keV | [XDB] Table 1-2 (Cu); [Newbury2014] Table 4 (Zn) |
| Ta Lα1 | 8146.1 eV, 98 eV above Cu Kα1 | [XDB] |
| Nb Lα, Ta Mα | 2.166 keV, 1.709 keV | [Newbury2014] Table 4 (FULLTEXT) |
| Standardless EDS accuracy | ±30% relative needed to capture 95% of analyses | [Newbury2014] Fig. 2, p. 496 (FULLTEXT) |
| Standards-based SDD-EDS accuracy | about ±5% relative for majors | [Newbury2014] pp. 515–516 (FULLTEXT) |
| Polishing needed for EDS accuracy | below 50 nm rms; rough or fractured surfaces give errors up to about an order of magnitude | [Newbury2014] p. 517, Fig. 4 (FULLTEXT) |
| Brass microhardness | β 90–124 HV, α 60–70 HV (Cu-35Zn-1.5Al cast) | [Iecks2018] Table 3 (FULLTEXT) |
| Nb3Sn / Nb nanoindentation hardness | H_IT 12.0 ± 2.0 GPa (about 1136 HV) / 1.2 GPa (about 115 HV) | [Pudasaini2023] Table 1 (FULLTEXT; Nb3Sn film on Nb) |
| Cu matrix microhardness in a wire | 80–94 HV | [Scheuerlein2007] Table 2 (FULLTEXT; Nb-Ti/Cu wire) |
| PS / LDPE modulus | PS 3.0 GPa (supplier), 3.24 GPa by indentation; LDPE 0.20 GPa (supplier), 0.24 GPa by indentation | [Young2011] Tables 1 and 3 (FULLTEXT) |
| PS/LDPE kit sample on Si (PeakForce) | LDPE about 90 MPa and PS about 2.5 GPa at 2 kHz; LDPE 11.7 MPa at 0.1 Hz rising to 89.6 MPa at 2 kHz | [Zhang2021] Table 1, p. 9 (FULLTEXT) |
| Nb3Sn composition | 18–25 at.% Sn | [Barzi2019] p. 23; [Godeke2006] Fig. 1 (FULLTEXT) |
| GP active learning savings | 10–30% of grid points (simple GP); 5.8× less data at <6% error (spiral GP); about 1% budget (deep kernel learning) | [Ziatdinov2022] pp. 18, 20, 34 (FULLTEXT; some secondary) |

---

## 1. Topography from multi-segment / four-quadrant BSE detectors

### 1.1 Synthesis

**Signal model.**

The classic photometric model has three parts:

- **Total yield vs tilt.** The total BSE (and SE) yield rises with local tilt φ as a secant law, δ(φ) = δ0 (cos φ)^−n with n ≈ 1. [Slowko2013] call this the Lambert distribution, Eq. 1.
- **Per-detector signal.** Each detector i collects I_i = I_PE (δ0/π)[d·tanφ·cos(θ_i − θ_p) + c] (Eq. 2). Here φ and θ_p are the local surface tilt and its azimuth, θ_i is the detector azimuth, and c and d are detector-geometry coefficients.
- **Normalized difference.** Dividing the difference of an opposite pair by its sum cancels both δ0 (composition) and I_PE (beam current): (I_A − I_B)/(I_A + I_B) = (d/c)·tanφ·cosθ_p = (d/c)·∂z/∂x (Eq. 3). The other pair gives ∂z/∂y.

This is the basis of the statement "sum ~ composition, normalized difference ~ slope". [Chen2025] write the same model with an explicit angular factor R0(θ) (their Eqs. 1–4):

- I_i = R0(θ)[d_i·cos(φ_i − φ_n)·sinθ + c_i·cosθ].
- With R0 = secθ this reduces to the tan form.
- The ratio is only exactly ∂z/∂x if the opposite quadrants have identical c and d.

**Two cautions on the signal model.**

1. **The slope law is model-dependent.**
   - The unnormalized BSE difference is proportional to R0(θ)·sinθ.
   - [ReimerBongelerDesai1987] (ABSTRACT) state that the BSE difference signal is proportional to sinΦ·cosχ to first order, while the SE difference is linear in ∂z/∂x.
   - [Chen2025] found that R0 = secθ "does not accurately capture real BSE responses" (p. 4). They replaced it with a quartic polynomial R(θ) and per-quadrant offsets e_i (Eqs. 5–6). This cut the model intensity error from 7.16 to 0.27 (Table 1).
   - So the factor relating the normalized difference to the true slope must be calibrated, and it may be non-linear above about 15–20°.
2. **Composition does not cancel if offsets or gains differ.**
   - The ratio cancels δ0 only when each quadrant's signal is strictly proportional to δ0.
   - Stored BSE images are "not raw detector signals" because brightness and contrast have been adjusted ([Chen2025], offsets e_i, p. 4).
   - Our derivation: with I_i = g_i·δ0·(…) + e_i, the normalized difference picks up a term (e_A − e_B)/(I_A + I_B) that varies with δ0. A phase boundary therefore produces a spurious slope step unless offsets are removed first.
   - [Chen2025] list "material-dependent emission variability... may confound material contrast with geometric variation" as an open limitation (p. 8).

**Calibration.**

- The ratio d/c sets the height scale. In [Chen2025]'s single-view baseline, "the ratio c/d ... determines the height scaling", and they had to rescale its height range to match a multi-view reference (p. 6).
- The constants depend on detector geometry. [Wang2026] note that the solid angle each pixel sees depends on field distribution, working distance and kV, and they precompute it as a lookup table (p. 9).
- [Bayazid2020] found the reconstructed size of Ti-6Al-4V spheres depends strongly on WD, kV and magnification on a Hitachi SU3500 4Q-BSE:
  - best at WD 9–10 mm, 3 kV and ≥1000×;
  - error 0–5% at 3 kV, rising to 10–15% at 20 kV (Fig. 9b);
  - error rising steeply above WD 10 mm (Fig. 9c);
  - they attribute the kV trend to the larger interaction volume (Eq. 2, Kanaya–Okayama).
- The FusionScope column works at a fixed 16 mm WD with 3.5–15 keV [Alipour2023]. That is outside Bayazid's best range, so the constants must be calibrated on our own data rather than borrowed.

**Integration (gradient to height).**

- [Harker2014] (FULLTEXT, arXiv version) is the most useful practical reference. Points they make:
  - Frankot–Chellappa (FC) assumes periodic boundaries, so it "cannot reconstruct" even a plane z = ax + by. Its results show a "low-frequency bias" and are "unusable for non-periodic data" (p. 2 fn. 1, p. 14).
  - Global least squares (GLS), written as a Sylvester equation and using consistent 3-point derivative matrices, is the maximum-likelihood solution for i.i.d. Gaussian gradient noise (pp. 3, 5, 17).
  - Tikhonov regularization toward a prior surface Z0, Dirichlet boundary constraints and weighted least squares are all available in closed form (Secs. 4–6).
- Integration errors concentrate at long wavelengths:
  - [Wang2026] report that Poisson integration gives "global shape drift or tilt distortion" and path integration gives "stripe-like artifacts" (p. 7).
  - [Harker2014] show that gross outliers create low-frequency bias, which Tikhonov regularization suppresses (p. 18).
- [Giardino2023] (ABSTRACT) apply Tikhonov and Dirichlet regularization specifically to four-quadrant BSD images, to reduce distortions from unequal quadrant sensitivity and detector–gun misalignment.

**Fusion with sparse true heights.**

- [Beil1990] (ABSTRACT) fused dense shape-from-shading slopes with sparse, accurate stereo heights. This is the direct analog of fusing BSD slopes with AFM heights.
- [Harker2014] give Dirichlet (boundary) constraints and Tikhonov with a prior Z0 in closed form.
- Fixing heights at arbitrary interior points is "not stated" in [Harker2014]. It has to be implemented as a soft penalty (Section 7b).
- [Wang2026] instead train their integrator with AFM supervision (p. 13).

**Accuracy evidence (what is actually reported).**

- [Wang2026] (physics simulator plus neural integrator, BSE):
  - Graphene/Cu step angle 152.07° vs AFM 151.80°, with a commercial 3D detector at 153.60° (Fig. 4c).
  - Cu step bunches 3.87 vs 4.22 nm and 14.72 vs 13.97 nm by contact-mode AFM (Fig. 5e).
  - No area RMS error vs AFM is reported.
- [Chen2025]: simulation only. Average Chamfer distance is 17.5 nm with multi-view plus BSE, against 512 nm for single-view photometric stereo (Table 1). They give no AFM comparison and argue AFM is an unsuitable reference (Supp. D).
- [Wassink1991] (ABSTRACT): roughness from four diodes agreed with a stylus profilometer only for gently sloped surfaces; shadowing and aliasing were the limits.
- [Neggers2022] (ABSTRACT): fits model parameters and topography jointly for three or more detectors and validates against AFM on three samples. The numbers could not be verified (PDF not retrieved).
- **No paper read in full reports an area-wise RMS error of 4Q-BSE heights against AFM on a two-phase or polymer sample.** Our benchmark would fill that gap, and this can be said in the write-up.

**Failure modes (consolidated).**

- **Shadowing.** Signals blocked from some quadrants [Chen2025] p. 4; [Slowko2013] p. 879. Chen detect shadows with the mask S = (|F − b| < αd), α = 0.25–0.5.
- **Quadrant asymmetry, and gun or detector misalignment.** [Chen2025] p. 4; [Giardino2023] (ABSTRACT).
- **Steep slopes.** The model holds only below about 60° [Chen2025]. In [Bayazid2020] Fig. 5 (Ti-6Al-4V spheres on Si), shadows and small features in the 4Q-BSE images change with kV.
- **Composition and channeling contrast leaking into slope.** See the offset argument above. Channeling modulates the BSE signal of crystalline grains: Si(111) tilted ±10° showed channeling modulation [Calkovsky2022] Fig. 3C.
- **Long-wavelength drift and tilt from integration.** [Harker2014]; [Wang2026].
- **Loss of fine texture.** The integration step suppresses detail; [Slowko2013] p. 879 recommend overlaying an SE image for texture.
- **Charging.** Causes pixel drift [Chen2025] p. 8. It matters for the PS/LDPE film.

### 1.2 Claims

- [Slowko2013] Lambert/secant total-yield law δ(φ) = δ0(cosφ)^−n, n ≈ 1 (Eq. 1). Per-detector signal I_A = I_PE(δ0/π)[d·tanφ·cos(θ_A − θ_p) + c], where δ0 depends on composition and c, d, θ_A are detector-geometry coefficients (Eq. 2).
- [Slowko2013] (I_A − I_B)/(I_A + I_B) = (d/c)·tanφ·cosθ_p = (d/c)·dz/dx (Eq. 3). The full surface is built as z(x,y) = a_x∫[(I_A − I_B)/(I_A + I_B)]_y dx + a_y∫[(I_C − I_D)/(I_C + I_D)]_{x=x0} dy (Eq. 4, Fig. 1b).
- [Slowko2013] The method suits "relatively smooth objects" with few features for stereo matching. Integration strips fine texture, so they overlay an SE image (pp. 877, 879).
- [Chen2025] I_i(n) = R0(θ_n)[d_i·cos(φ_i − φ_n)·sinθ_n + c_i·cosθ_n]; R0 = secθ gives I_i = d_i·cos(φ_i − φ_n)·tanθ_n + c_i (Eqs. 1–3, pp. 3–4). With φ_A = φ_B + π and equal c, d: ∂z/∂x = (c/d)(I_A − I_B)/(I_A + I_B) (Eq. 4).
- [Chen2025] Generalized model F_i = R(θ)[d_i·cos(φ_i − φ_n)·sinθ + c_i·cosθ] + e_i, with R(θ) = 1 + p1θ + … + p4θ⁴. It has 16 parameters, self-calibrated with a variance penalty on c, d, e (Eqs. 5–6, 10).
- [Chen2025] Model error (pixel MAE) is 0.27 for their model vs 7.16 for the secθ model (Table 1). Direct Eq. 4 gradients give a 135.6 nm average Chamfer error, against 17.5 nm for the full method, on simulated two-photon-lithography (TPL) objects (Table 1).
- [Chen2025] Acquisition: Zeiss Gemini 560, 5–7 kV, WD 7–12 mm. A homogeneous emission coefficient is assumed, "reasonable for our coated samples and low accelerating voltage" (pp. 4, 13).
- [Chen2025] Limitations: charging-induced pixel drift; material-dependent emission confounding geometry; regions shadowed in all quadrants are unrecoverable (p. 8).
- [Bayazid2020] Hitachi SU3500 VP-SEM with a 4Q-BSE detector on Ti-6Al-4V spheres (2.7–16.9 µm radius) on Si. Ranges tested: 500–2000×, 3–20 kV, WD 8–12 mm (Sec. 2). Optimum was 1000×, 3 kV and 9 mm, and they note the optimum varies with detector–pole-piece distance (Sec. 5).
- [Bayazid2020] Relative radius error Rr = (r_Z − r_XY)/r_XY × 100 (Eq. 1). It rises from 0–5% to 10–15% as kV goes from 3 to 20 kV (Fig. 9b, p. 3). Below 3 kV the signal is lost (p. 3, thermionic gun).
- [Wang2026] The forward model is single scattering with Lambertian BSE emission. Each pixel integrates over a "Visible Angle", the detector solid angle minus self-occlusion. Field, WD and kV enter through a precomputed table (pp. 9, 12; Figs. 2b, 3a).
- [Wang2026] Integrator losses: gradient fidelity, Poisson residual (∇²z − (∂x p + ∂y q))² and a Neumann boundary term. It is supervised with AFM (Fig. 3d, pp. 11, 13). The symbols p and q are not defined in the paper; they appear to be the target gradients.
- [Wang2026] Validation against AFM: step angle within 0.27° on graphene/Cu (Fig. 4c); Cu step bunches within 0.35 and 0.75 nm (Fig. 5e). Data-driven models generalize poorly across kV (p. 6).
- [ReimerBongelerDesai1987] (ABSTRACT) Difference signals from two- or multi-detector SE or BSE systems can reconstruct profiles. Light-optical shape from shading carries over if detection differences are accounted for, and iterative correction reduces self-shadowing.
- [Wassink1991] (ABSTRACT) Two opposed pairs of Schottky diodes; composition differences show in the four-diode sum. Profilometer agreement held only below stated mean and maximum slope limits (numbers not verified); shadowing and aliasing are named limitations.
- [Giardino2023] (ABSTRACT) Gradient is taken as the normalized difference of opposite quadrants and least-squares integration is the standard. Tikhonov and Dirichlet regularization reduce distortion from quadrant-sensitivity variation and FQBSD/gun-axis misalignment. Validated on 316L indents, laser-patterned Al and Si.
- [Neggers2021] / [Neggers2022] (ABSTRACT) Principal-image decomposition, then a generic model with three or more detectors whose non-linear parameters are fitted jointly with the topography. AFM validation on three samples (numbers not verified).
- [Lebiedzik1979] (metadata only) "An automatic topographical surface reconstruction in the SEM", *Scanning* 2(4):230–237. **It exists as cited**; the PDF was not retrieved.

### 1.3 Integration claims ([Harker2014], FULLTEXT of arXiv 1308.4292v1)

- Cost: ε(Z) = ‖Z·D_xᵀ − Ẑ_x‖²_F + ‖D_y·Z − Ẑ_y‖²_F. The normal equations form a Sylvester equation, D_yᵀD_y·Z + Z·D_xᵀD_x = D_yᵀẐ_y + Ẑ_x·D_x, solved in O(n³) against O(n⁶) for the vectorized system (Sec. 2.2, Eqs. 17–21, 26–28).
- Use consistent second-order 3-point end-point formulas. Mixing forward, central and backward differences, as MATLAB `gradient` does, is inconsistent (pp. 4–5, Eqs. 10–16, fn. 3).
- The solution is unique only up to a constant (rank-one deficiency). Fixing the constant gives a mean-free surface (p. 5; Eqs. 103, 110, 130).
- FC: periodic boundaries; low-frequency bias; unusable for non-periodic data; but the fastest (0.40 s vs 14.5 s for GLS at 1024²) (p. 2 fn. 1, p. 14, Table 2).
- Tikhonov: add μ²‖L_y(Z − Z0)‖² + λ²‖(Z − Z0)L_xᵀ‖². The prior Z0 can be any surface. L of degree 0, 1 or 2 penalizes height, slope or curvature. λ is chosen by the L-curve (Eqs. 55–60, 76–79).
- Standard-form Tikhonov is worse than GLS for i.i.d. noise but best for gross outliers, which cause low-frequency bias (p. 18). Monte Carlo at 10% gradient noise gives about 2% relative height error for GLS (Fig. 8, approximate reading).
- Dirichlet boundary constraints: Z = P_m·Z_I·P_nᵀ + Z_B (Eqs. 80–83). These are "exceptionally robust to outliers" (Fig. 12). Weighted least squares handles heteroscedastic noise through covariance matrices (Sec. 6, Eqs. 85–99).

---

## 2. Correlative AFM–SEM and cross-modal registration

### 2.1 Synthesis

**FusionScope.**

- The FusionScope is an AFM built into a compact SEM. Its cantilever is self-sensing: deflection is read as a resistance change in a piezoresistive Wheatstone bridge, with no optical lever [Alipour2023].
- The tip scans; the sample does not move. Scan range is 22 × 22 µm closed loop in x–y and 15 µm in z.
- The SEM column uses a thermal field-emission source at 3.5–15 keV, WD 16 mm.
- Other hardware: a trunnion tilting 0–80° for profile view, an Everhart–Thornley detector, an optional four-quadrant BSE detector, and EDS through a top port.
- SEM and AFM share a "joint coordinate system". Because the tip is visible in the SEM, a region chosen in the SEM can be found with the AFM to "significantly less than one micron".
- [Alipour2023] give no registration-error or overlay-offset numbers.
- Our dataset notes say the vendor landmark overlay puts the brass AFM field about 8.4 µm (x) and 5.5 µm (y) away from the nominal stage position. Stage coordinates are therefore initialization only, and image-based registration is required.
- FIRE is described as "a novel off-resonance intermittent contact" mode that gives sample stiffness and adhesion [Alipour2023]. Its calibration and units are not stated, consistent with the dataset caveat that FIRE values are uncalibrated.
- Other platforms, all ABSTRACT: LiteScope/CPEM records AFM and SEM signals simultaneously [Novotna2020]; GETec AFSEM [Winhold2018]. A review of correlative SEM–AFM for 2D materials is [Wu2026].

**Registration methods.**

- **Translation.** Phase correlation with upsampled-DFT refinement gives subpixel translation, as accurate as FFT upsampling at a fraction of the cost [GuizarSicairos2008] (ABSTRACT).
- **Multimodal intensity.** Mutual information [Maes1997] (ABSTRACT; subvoxel accuracy in medical multimodality registration) and normalized gradient fields [HaberModersitzki2006] (ABSTRACT) work when the two images are related non-linearly.
- **Learned matchers.** Foundation-model feature matchers have been benchmarked on cross-modal microscopy pairs [Durmaz2026] (ABSTRACT).
- **Physics-matched representation.** None of the papers read in full gives a registration accuracy for SEM↔AFM specifically. The best choice for this dataset follows from Section 1:
  - The BSD normalized difference N_x is linear in ∂z/∂x ([Slowko2013] Eq. 3), so the AFM gradient field is a physics-matched partner for N_x.
  - That allows a linear similarity measure (normalized cross-correlation or phase correlation) rather than mutual information.

### 2.2 Claims

- [Alipour2023] Self-sensing cantilever read through piezoresistors in a Wheatstone bridge; no optical beam deflection (pp. 17–18).
- [Alipour2023] SEM: thermal field-emission source; "beam acceleration voltages that can be varied between 3.5 and 15 keV for applications where EDX modality is required"; WD 16 mm (p. 18, Fig. 2).
- [Alipour2023] AFM: "sub-nanometer resolution (<50 pm @ 1 kHz)"; scanner 22 × 22 µm closed loop (x, y), 15 µm open loop (z) (pp. 17–18).
- [Alipour2023] Joint coordinate system and automatic relocation of SEM-selected areas. "significantly less than one micron" positioning thanks to the visible tip. AFM data overlaid on SEM in 2D and 3D. No registration error numbers (pp. 20–21, Figs. 1C, 6).
- [Alipour2023] Modes: static, dynamic, MFM, c-AFM, EFM, KPFM and FIRE. FIRE is "a novel off-resonance intermittent contact" mode for stiffness and adhesion (p. 17).
- [Alipour2023] Example force-curve calibration: cantilever stiffness 7.02 N/m, deflection sensitivity 119.7 µV/nm (Table 1). The calibration method is not stated.
- [QD-FusionScope-web] (ABSTRACT, vendor page) The FIRE acronym expands to "Finite Impulse REsponse". Stiffness and adhesion are derived by comparing the excitation profile with the cantilever deflection.
- [GuizarSicairos2008] (ABSTRACT) Matrix-multiply DFT upsampling and non-linear optimization give 2D translation to a small fraction of a pixel, matching FFT-upsampling accuracy in much less time.
- [Maes1997] (ABSTRACT) Maximizing mutual information achieved subvoxel accuracy in multimodality medical registration against a stereotactic reference.
- [HaberModersitzki2006] (ABSTRACT) Normalized gradient fields are a similarity measure for multimodal images that relies on edge alignment.

---

## 3. BSE Z-contrast: brass, PS/LDPE on Si, beam energy

### 3.1 Synthesis

**Brass (α vs β).**

- The two phases differ in mean Z by only about 0.1–0.2. We assumed illustrative compositions α ≈ Cu-30–35 wt% Zn and β ≈ Cu-45–48 wt% Zn; these phase limits are UNVERIFIED-LEAD (Cu–Zn phase diagram not retrieved).
- With the commonly used Reuter polynomial for η(Z) (UNVERIFIED-LEAD), η ≈ 0.305 at Z ≈ 29.35 and dη/dZ ≈ 0.0072. The α/β BSE contrast is then about 0.2–0.4% (our calculation).
- [Calkovsky2022] could separate ΔZ ≈ 0.4 but not ΔZ ≈ 0.23 between Zn(O,S) layers, even in an optimized thin-lamella geometry at 15 keV. Their bulk-thickness curves at 15 keV were nearly identical (Fig. 4).
- Expect α/β to be at or below the detection limit in BSE. Grain-to-grain contrast in polished brass is more likely to be electron channeling (orientation) contrast, which [Calkovsky2022] show modulates BSE (Fig. 3C), or polishing relief, than Z contrast.
- Detecting a 0.35% contrast needs on the order of (5/C)² ≈ 2 × 10⁶ BSE per pixel. This is our calculation using the Rose criterion (UNVERIFIED-LEAD).
- Consequence: the four-quadrant **sum** image will not reliably separate α from β. EDS Zn/Cu is the discriminating signal.

**PS/LDPE film on Si.**

- PS is denser (1.05 vs 0.92 g/cm³) and has slightly higher mean Z than PE under either definition, so bulk PS should be brighter.
- The film sits on Si (η_Si ≈ 0.16 against about 0.05–0.06 for the polymers, Reuter fit, UNVERIFIED-LEAD).
- K-O range is 1.8–2.1 µm at 7.5 kV and 5.8–6.6 µm at 15 kV in the polymers (our calculation). Unless the film is several µm thick, the BSE signal comes mostly from the substrate, and the contrast reports local polymer mass-thickness at least as much as composition.
- [Calkovsky2022], on polymer multilayers on Si:
  - Contrast between neighboring polymer layers vanished at 5 keV once the neighbors were included in the simulation; 2 keV was optimal (Fig. 8).
  - Measured contrast deviated from Monte Carlo by up to 25%, attributed to beam damage changing composition (pp. 12–14).
- Lowest-risk interpretation: in the polymer sample, BSE and SE contrast are not a clean phase label. AFM stiffness, adhesion and height are the primary phase evidence.
- Mean-Z definitions diverge strongly for H-rich polymers. Mass-weighted gives PS 5.61 / PE 5.28. The √(Σ c_i Z_i²) atom-fraction form used by [Calkovsky2022] gives 4.30 / 3.56 (our calculation). Any η estimate for the polymers carries this definitional uncertainty.

**Beam energy.**

- Lower kV shrinks the interaction volume and improves 4Q-BSE topography accuracy [Bayazid2020].
- Polymer layer contrast was best at 2 keV [Calkovsky2022].
- At 15 kV the brass K-O range is about 0.95 µm, larger than the 449 nm EDS pixel (our calculation).

### 3.2 Claims

- [Calkovsky2022] Mean atomic number Z̄ = √(Σ c_i Z_i²), with c_i the at.% concentrations (no source given). Tabulated values include ZnO 21.95, ZnS 24, PTB7 5.26 and PC71BM 5.62 (Tables 2–3).
- [Calkovsky2022] Range R = 40·E0^1.75/ρ nm, attributed to Kurniawan & Ong 2007 (Eq. 5). The polymer ranges quoted at 2 keV (42 and 58 nm) are about half what Eq. 5 gives with the paper's own densities (the reading agent's check). Use the formula, not the quoted polymer values.
- [Calkovsky2022] Detected intensity is energy-weighted above a 500 eV detector threshold (Eq. 2). Detection angle θ = π − arctan(r/d) with d = WD − 1.5 mm (Eq. 1). Changing WD did not improve Zn(O,S) layer contrast (p. 8).
- [Calkovsky2022] At 15 keV and 110 nm thickness, Z 22.6 vs 23 were distinguished but Z 23 vs 23.23 were not (p. 9, Fig. 6). There was no significant layer contrast at 2 or 5 keV, and ZnO appeared brighter than ZnS despite its lower Z (Fig. 4, p. 6).
- [Calkovsky2022] Small tilts have an insignificant effect on η (citing Reimer). Tilting Si(111) by ±10° showed channeling modulation (Fig. 3C, pp. 5–6).
- [Calkovsky2022] PTB7/PC71BM on Si:
  - PTB7 was brighter at 2–15 keV in measurement.
  - With neighboring layers in the Monte Carlo, no contrast is expected at 5 keV; 2 keV is optimal.
  - The PTB7 MC intensity is 25% below the measured value at 2 keV, attributed to beam damage (pp. 11–14, Figs. 8–9).
- [Calkovsky2022] Monte Carlo with NISTMonte (screened Rutherford, Joy–Luo stopping power). Results depend strongly on the screening parameter, which must be calibrated per material (pp. 4–5, Fig. 2).
- [Calkovsky2022] A 2 nm SiO2 overlayer does not significantly change the bulk-Si BSE signal at 5–30 keV (p. 5).
- [Bayazid2020] K-O range R(nm) = 27.6·(A/Z^0.89)·E0^1.67/ρ, with A in g/mol, ρ in g/cm³ and E0 in keV, attributed to Goldstein et al. (Eq. 2). Higher kV gives a larger interaction volume and less surface detail (p. 2).

---

## 4. EDS: brass, polymer, Nb3Sn; accuracy and counting statistics

### 4.1 Synthesis

**Line energies.**

- Brass:
  - Cu Kα1 8047.78 eV, Cu Kβ1 8905.29 eV and Zn Kα1 8638.86 eV [XDB].
  - Zn Kα is separated from Cu Kα by 591 eV but sits only 266 eV below Cu Kβ1.
  - A wide Zn Kα window, or a wide Cu Kβ tail, causes crosstalk; MLLS fitting avoids it.
  - The Cu L and Zn L lines (929.7 eV and 1.012 keV) are 82 eV apart and should not be used to separate the phases.
- Nb3Sn wire at 15 kV:
  - The Nb and Sn K lines lie above the beam energy and cannot be excited. Nb Kα ≈ 16.6 keV and Sn Kα ≈ 25 keV are UNVERIFIED-LEAD values, but any K line above 15 keV is necessarily unexcited.
  - Nb must therefore be mapped with Nb Lα 2.166 keV [Newbury2014] and Sn with its L lines (≈3.44 keV, UNVERIFIED-LEAD).
  - Ta Lα1 at 8146.1 eV is 98 eV from Cu Kα1 [XDB]. In a Cu-stabilized wire, Ta maps built from windows will be contaminated by Cu, so use Ta Mα (1.709 keV) or MLLS.
  - [Newbury2014] flag Ta Mα as close to Si Kα, a risk if colloidal-silica polishing residue is present (Table 4).

**Accuracy.**

- Standardless analysis needs a ±30% relative band to capture 95% of analyses (ZnS: Zn +14%, S −28%). Standards-based k-ratio analysis of the same spectra was within ±3.6% [Newbury2014].
- The vendor maps in this dataset are uncalibrated (~1e-5 "%"). Treat them as relative intensities only, and classify from count ratios in the cube.
- Topography is the largest hazard. On rough or fractured surfaces errors reach roughly an order of magnitude, and the raw analytical total flags it; normalizing to 100% hides it. Polish to below 50 nm rms [Newbury2014].

**Counting statistics.**

- [Newbury2014] gives the limit of detection C_DL = 3·N_B^½/(N_S − N_B)·C_S (Eq. 4, attributed to Goldstein et al.).
- For a two-element ratio, our calculation treats the Zn fraction f = N_Zn/(N_Cu + N_Zn) as binomial, with σ_f = √(f(1 − f)/N).
- Separating α from β, assuming Δf ≈ 0.12, at about 3σ for each class needs σ_f ≤ 0.02, which means N ≳ 450 Cu K + Zn K counts per pixel or superpixel. Check this against the cube; bin pixels until it is met.

**Interaction volume.**

- Brass at 15 kV: about 1 µm electron range (our K-O calculation). EDS pixels within about 1 µm (two pixels) of a phase boundary are mixed.
- PS/LDPE: both are C + H, and H gives no EDS signal. The electron range at 15 kV (about 6 µm) far exceeds any likely film thickness, so the spectrum is dominated by Si.
- **EDS cannot chemically separate PS from LDPE**; at best it shows C-signal (thickness) variation. Use AFM mechanics.

### 4.2 Claims

- [Newbury2014] Standardless (commercial, 2013) analysis needs ±30% relative to capture 95% of analyses (Fig. 2, p. 496). Standards-based SDD-EDS with MLLS reaches about ±5% (major), ±10% (minor) and ±25% (trace) relative (pp. 515–516).
- [Newbury2014] More than 98% of reported EDS quantification is standardless (informal survey, p. 497). Standards-based analytical totals fall within 0.98–1.02 (p. 497).
- [Newbury2014] MLLS fitting resolved overlaps of 38 eV (PbS), 14 eV (MoS2) and 3–4 eV at the minor/trace level. Peak shape is stable from 2% to 77% deadtime (pp. 502–514). Keep deadtime around 10%; coincidence peaks become significant above 15% (pp. 503–504).
- [Newbury2014] Misidentification hazards: Zn Lα 1.012 keV (near Na Kα); Nb Lα 2.166 keV (near Au Mα, Hg Mα); Ta Mα 1.709 keV (near Si Kα, W Mα) (Table 4, p. 501).
- [Newbury2014] Topography: 600-grit, chipped and shard surfaces scatter results by nearly an order of magnitude. A pyrite fragment gave errors from −93% to +107%. Polish to below 50 nm rms (Fig. 4, Fig. 21, p. 517).
- [Newbury2014] Limit of detection C_DL = 3·N_B^½/(N_S − N_B)·C_S (Eq. 4). Above 50 million counts, LOD is "well below" 0.001 mass fraction (p. 513).
- [Newbury2014] No Cu/Zn (brass) overlap example is given in the paper. The brass line separations above come from [XDB].
- [XDB] Cu Kα1 8047.78 eV, Kα2 8027.83 eV, Kβ1 8905.29 eV, Lα1 929.7 eV. Zn Kα1 8638.86 eV, Kα2 8615.78 eV, Kβ1 9572.0 eV. Ta Lα1 8146.1 eV, Lα2 8087.9 eV (Table 1-2).
- [Pinard2020] (ABSTRACT) Standardless analysis of unnormalized totals was benchmarked; accuracy is better when light elements are excluded.
- [Forslund2014] (ABSTRACT) In duplex Cu40Zn, the β grains are more Zn-rich than the α matrix.

---

## 5. AFM metrology: tip convolution, roughness, PS vs LDPE mechanics

### 5.1 Synthesis

**Tip effects.**

- The AFM image is the specimen dilated by the reflected tip: i = s ⊕ p, where p(x,y) = −t(−x,−y) [Villarrubia1997] Eqs. 3–5.
- Erosion, s_r = i ⊖ p, gives the best possible reconstruction. It is an upper bound on the true surface, and regions the tip never touched cannot be recovered (Eqs. 8–12; p. 445).
- Consequence of the dilation definition: protrusions such as LDPE domains are imaged wider than they are, pits narrower, and plateau heights are preserved only when the tip reaches the surrounding floor. Villarrubia gives no closed-form width correction.
- Blind tip reconstruction gives the bluntest tip consistent with the image (an outer bound), with a threshold of 3–5× rms noise (Secs. 6.3, 7.3).
- Noise biases eroded heights low by about 2σ, so smooth the image before eroding, not after (Sec. 6.1).

**Roughness.**

- Sq depends on the scan size. Slope (Sdq) and curvature depend on pixel size, noise and the finite-difference stencil [Jacobs2017]. ISO 25178-2 uses a first-order stencil and ASME B46.1 a sixth-order one (p. 3).
- Recommended procedure: tilt-correct, then apply a radial Hann window normalized to ∫w² = area, then compute the 2D PSD.
  - h²_rms = (1/A)ΣC^2D
  - h′²_rms = (1/A)Σq²C^2D
  - h″²_rms = (1/4A)Σq⁴C^2D
  - (Eqs. 13–15, 30–36)
- White-noise floor: C^iso = l_x·l_y·σ² (Eq. 21).
- Tip cutoff for a sinusoid of amplitude χ: λ_c = 2π√(χ·R_tip) (Eq. 16, attributed). Data above the corresponding q_c are "not reliable" (Eqs. 18–20).
- Report a bandwidth with every roughness number, and build a "master PSD" across instruments rather than comparing single Sq values (pp. 14–15).

**PS vs LDPE mechanics.**

- [Young2011], bulk microtomed samples:
  - PS 3.0 GPa (supplier), 3.24 GPa by indentation.
  - LDPE 0.20 GPa (supplier), 0.24 GPa by indentation.
  - PeakForce QNM read LDPE high (0.34–0.62 GPa, depending on probe) because PS served as the tip-radius calibration reference.
  - A cantilever that is too stiff cannot resolve the force; one that is too soft lets deflection errors read as sample deformation (p. 7).
- [Zhang2021], Bruker PS/LDPE blend spin-cast on Si:
  - PS is the flat matrix and LDPE forms raised domains.
  - At 2 kHz, LDPE is about 90 MPa and PS about 2.5 GPa.
  - LDPE modulus is strongly rate dependent (11.7 ± 5.2 MPa at 0.1 Hz to 89.6 ± 17.3 MPa at 2 kHz; E = 15.31·f^0.23).
  - The text says LDPE is more adhesive than PS but shows no adhesion image or numbers (p. 9).
- For uncalibrated FIRE stiffness and adhesion maps: expect PS stiffer and LDPE more compliant and probably more adhesive. The **modulus ratio is not transferable**, because it depends on rate, model and cantilever, and the stiff phase may saturate the cantilever.

### 5.2 Claims

- [Villarrubia1997] Imaging: i(x′,y′) = −min_(x,y)[t(x − x′, y − y′) − s(x,y)] (Eq. 1). Dilation: i = max_(u,v)[s(x − u, y − v) + p(u,v)] (Eq. 4).
- [Villarrubia1997] Erosion: s_r = min_(u,v)[i(x + u, y + v) − p(u,v)] (Eq. 12). s_r ⊇ s, and s_r ⊕ p = i (Eqs. 9–10).
- [Villarrubia1997] Certainty map (procedure credited to Pingali & Jain): a pixel is certain where the tip touches s_r at a single point. With σ = 1 nm noise on a 160 nm vertical scale, the certainty map degrades to a correlation of 0.2–0.4 with the ideal map (Secs. 4.3–4.4, 6.2).
- [Villarrubia1997] Blind reconstruction: P_{i+1} = ∩_{x∈I}[(I − x) ⊕ P′_i(x)] ∩ P_i (Eq. 14). It works when the specimen has features sharper than the tip (Fig. 6).
- [Villarrubia1997] Threshold: optimum about 3σ; expected range 2.3σ–4.3σ for 10²–10⁵ pixels; recommended 3–5× rms noise. Measure noise by rescanning, or with the lateral scan off (Secs. 6.3, 7.3).
- [Villarrubia1997] Flatten line by line, excluding features from the background fit, before reconstructing. Image a separate characterizer before and after the specimen to catch tip changes (Secs. 7.1, 7.4).
- [Jacobs2017] (author manuscript; PDF pages) PSD definitions and sum rules (Eqs. 1–6, 25–36). The pseudo-1D PSD differs from the 1D PSD by a factor of 2/π (Eqs. 5–6). Units in the literature vary (m², m³, m⁴), and the definitional variants give "meaningfully different numerical results" (p. 4).
- [Jacobs2017] Always tilt-correct, then window. Use a radial Hann window, because product windows add false anisotropy. Without a window, edges add a spurious q⁻² (1D) or q⁻³ (2D) tail (Sec. 3.3, pp. 12, 15, 20).
- [Jacobs2017] Tip artifacts add a C^iso ∝ q⁻⁵ term. A 40 nm tip caused 9% error in Sdq and 27% in Sdq2 on a test surface (Eq. 17, pp. 16–20). The AFM slow-scan axis is more drift-prone, so check isotropy along three directions (p. 9).
- [Young2011] PS 3.24 ± 0.03 GPa and LDPE 0.24 ± 0.001 GPa by instrumented indentation. LDPE by QNM was 0.34–0.62 GPa depending on the probe (Table 3). DMT model, and PS used as the calibration reference (pp. 4–5).
- [Zhang2021] Calibrated PeakForce QNM on the Bruker PS/LDPE kit: DMT model; tip radius 22.5 ± 3.2 nm; spring constant 3.9 ± 1.4 N/m (nominal 5); deflection sensitivity calibrated on sapphire (p. 3). Sharp tips "may overestimate the modulus" (p. 9).
- [Wagner2016] (ABSTRACT) The PS–LDPE blend is used as a demonstration sample for high-resolution nanomechanical and nanochemical mapping.
- [Sanner2021] (ABSTRACT) Roughness parameters are scale-dependent and should be reported with the scale at which they were measured.

---

## 6. Nb3Sn wire microstructure and polishing relief

### 6.1 Synthesis

**Wire architectures.**

- **Bronze route.**
  - Nb filaments sit in a Sn-bearing bronze (the bronze holds at most about 13 wt% Sn).
  - A Ta or Nb barrier separates the bronze from the high-purity Cu stabilizer.
  - Filaments are the finest of any route (about 2–3 µm) [Barzi2019].
- **Internal tin (IT) and RRP.**
  - Nb filaments in Cu surround Sn or Sn-alloy rods.
  - RRP uses an Nb barrier that itself partly reacts to Nb3Sn; other IT designs use Ta, Nb or Nb/Ta barriers.
  - Sub-elements are about 40–80 µm (for example, about 80 µm in a 54/61 wire at 0.8 mm).
- **Powder-in-tube (PIT).**
  - Nb tubes filled with NbSn2 powder, no separate barrier.
  - The reaction runs NbSn2 → Nb6Sn5 → Nb3Sn; about 50 µm filaments in a 1.25 mm wire.
  - The volume change leaves voids [Barzi2019].

**Composition.**

- Nb3Sn spans 18–25 at.% Sn [Barzi2019; Godeke2006].
- Composition gradients across the A15 layer are unavoidable in wires [Godeke2006].
- Ta or Ti additions sit on Nb sites [Godeke2006].
- Commercial A15 grains are 100–200 nm [Godeke2006, Sec. VII]. That is about 7–13 pixels per grain in the 15 nm/px SE images, so grains are resolvable in principle if channeling or etch contrast is present. They are not resolvable in the 60 nm/px EDS maps or the 120 nm/px AFM.

**Barrier integrity.**

- Sn leaking through a damaged barrier lowers the Cu RRR. For internal-tin wires, barriers of 3, 4.2 and 6 µm gave RRR of about 20, 60 and 160 [Barzi2019].
- A planner should therefore treat **barrier continuity** in the Ta/Nb EDS map as a high-value inspection target.

**Polishing relief (expected; an inference, not a measured relief).**

- Hardness ranking: Nb3Sn H_IT ≈ 12 GPa (about 1100 HV) [Pudasaini2023], against Nb ≈ 1.2 GPa (about 115 HV) [Pudasaini2023] and Cu ≈ 80–110 HV in a superconducting-wire matrix [Scheuerlein2007].
- After mechanical polishing, Nb3Sn regions should therefore stand proud of the Cu, and unreacted Nb should sit between them.
- The magnitude (nm) is not in any source read. Measure it with AFM; that is a finding, not a prior.
- For brass, β (90–124 HV) is harder than α (60–70 HV) [Iecks2018], so β should stand slightly proud. Iecks also note that soft, Cu-rich regions deform plastically during polishing (p. 6).
- [Scheuerlein2007] note that polishing work-hardens the surface, with about 0.2 µm of damage after a 0.1 µm colloidal-silica polish (p. 4299).

### 6.2 Claims

- [Barzi2019] (pages = printed − 22) Bronze route: filaments about 2–3 µm; bronze can hold only about 13 wt% Sn; Ta or Ta/Nb barrier (pp. 26–27, Fig. 2.2).
- [Barzi2019] Internal-tin barrier choices: one barrier around the wire ("Ta or Ta/Nb") or one per bundle ("Nb, Ta or Nb/Ta") (p. 27, Fig. 2.3). RRP: Nb barrier that also reacts (p. 33).
- [Barzi2019] PIT: NbSn2 powder in Nb tubes; reaction stops after about 64 h at 675 °C as the Sn is used up; voids form from the volume change (pp. 31–32). 288 × 50 µm filaments in a 1.25 mm wire (p. 36).
- [Barzi2019] Internal-tin barriers of 3, 4.2 and 6 µm give RRR of about 20, 60 and 160 (p. 38). Damaged cable edges reached RRR ≈ 13 against ≈ 120 on the faces (p. 44).
- [Barzi2019] Nb3Sn is 18–25 at.% Sn, brittle and strain-sensitive (p. 23). Cu lowers the formation temperature from about 930 °C to about 650 °C (p. 26).
- [Godeke2006] (arXiv version) A15 phase field about 0.18 ≤ β ≤ 0.25 (Fig. 1). a(β) = 0.0136β + 0.5256 nm (Eq. 2). Grains in commercial wires are 100–200 nm (Sec. VII).
- [Godeke2006] Cu is detected in A15 layers but is generally assumed to sit at grain boundaries. Ta (≥2.8 at.%) and Ti (≥1.3 at.%) suppress the tetragonal phase (Sec. VI).
- [Pudasaini2023] Nb3Sn film on Nb: H_IT 11.98 ± 1.98 GPa (Hv 1136 ± 184), E_I 169 ± 22 GPa. Nb: H_IT 1.2 ± 0.09 GPa, E 116 ± 7 GPa. Hv = 94.5 × H_IT (GPa). Nb3Sn shows pop-ins attributed to micro-cracking (Table 1, pp. 2–4).
- [Scheuerlein2007] Nb-Ti/Cu LHC wires (not Nb3Sn): Cu matrix 79.7–94.4 HV0.05, Nb-Ti about 270–294 HV. Hardness is load-independent only above about 100 gf. Yield ≈ HV/3 for work-hardened metals (Table 2, pp. 4298–4300).
- [Tarantini2014] (ABSTRACT) RRP sub-elements contain A15, a residual Cu + Sn core and an Nb-Ta barrier fraction; barrier breaches degrade RRR.

---

## 7. Measurement planning, recommendations for each agent, uncertainty, safe sentences

### 7.1 Planning literature (synthesis and claims)

**GP model and acquisition.**

- [Ziatdinov2022] (author manuscript):
  - Kernels: RBF and Matérn-5/2 (Eqs. 1–2).
  - GP posterior: μ = m + K*ᵀK⁻¹(y − m), Σ = K** − K*ᵀK⁻¹K* (Eq. 5).
  - Next point: x_next = argmax averaged over hyperparameter samples (Eq. 6).
  - Acquisition: a = c1·μ + c2·√diag(Σ) (Eq. 7). c1 = 0, c2 = 1 is pure exploration (maximum uncertainty); c1 = 1, c2 > 0 is UCB.
  - Expected improvement is described only in words. No cost-aware or multi-fidelity acquisition is formulated.
- [Ziatdinov2022] Deep kernel learning (DKL): a neural net g maps image patches to a latent space, k_DKL = k_base(g(x_i), g(x_j)) (Eq. 8). It learns which **cheap structural channel** predicts an **expensive measurement**, and can choose the channel by how fast posterior variance falls (pp. 22–24). This is the closest published analog to "use SEM/BSD to decide where to spend AFM or EDS time".
- [Ziatdinov2022] Structured GP: a physical model replaces the prior mean (Eq. 12), and even a partly correct model helps. Hypothesis learning chooses among models by which one reduces uncertainty fastest (pp. 29–33).

**Reported efficiency.**

- [Ziatdinov2022] Simple GP needs 10–30% of grid points (p. 20, citing ref 86).
- Spiral scan plus GP: 5.8× less data at <6% error (p. 18, citing ref 85 = [Kelley2020]).
- DKL: effective reconstruction at about 1% of the imaging budget (p. 34).
- Costs include compute and drift correction (pp. 33–34).

**Cost-aware leads (ABSTRACT only).**

- [Slautin2025] co-optimize measurement duration and cost.
- [Kandel2023] FAST: sparse sampling with less than 25% of the scan.
- [Kalinin2021]: Bayesian active learning in SPM.

**Expected information gain per unit cost (our formulation).**

- For a Gaussian observation with noise variance σ_n² at a point with posterior variance σ²(x), the expected information gain is ½·ln(1 + σ²(x)/σ_n²). This is a standard Gaussian identity, not taken from the papers above.
- Rank candidate actions by EIG/cost, with cost in instrument minutes. Candidates include an AFM tile, a longer EDS dwell on a region and a low-kV BSD frame.
- For classification targets, replace σ² by the expected reduction in label entropy.

### 7.2 Recommendations for each agent (concrete and checkable)

**(a) Registration**

1. Initialize from the vendor overlay and stage coordinates only. Expect a translation of the order of 10 µm. The brass overlay is about (8.4, 5.5) µm off the stage position (dataset notes); [Alipour2023] claim relocation to below 1 µm only through the visible tip.
2. Register in a physics-matched space:
   - Compute AFM ∂z/∂x and ∂z/∂y and resample them to the BSD pixel grid (27.9 nm vs 48.1 nm/px, a scale ratio of about 1.72).
   - Correlate them with the BSD normalized differences N_x and N_y, which are linear in slope ([Slowko2013] Eq. 3).
   - Use phase correlation with upsampled-DFT refinement [GuizarSicairos2008] for translation, then optimize similarity or affine parameters.
   - Use mutual information [Maes1997] or NGF [HaberModersitzki2006] only for SE↔AFM or EDS↔SEM, where the intensity relation is non-linear.
   - Check: the N_x ↔ ∂z/∂x correlation coefficient at the optimum should clearly exceed the SE ↔ height correlation. Report both.
3. Allow affine, or a low-order polynomial, for AFM scan distortion. The slow axis is the more drift-prone one [Jacobs2017], so fit and report its scale separately.
4. Report the registration residual in nm, from sub-tile bootstrap or feature-centroid residuals. Propagate it to height error as δz ≈ |∇z|·δr (our derivation): with slopes of 0.1 and δr = 50 nm, δz ≈ 5 nm.

**(b) Height from four BSD quadrants**

1. Remove per-quadrant offsets before forming ratios. Fit e_i, or use a blanked or flat-region estimate ([Chen2025] Eq. 6).
   - Check: N_x and N_y should show no step across phase boundaries or polymer domain edges where AFM shows no slope change. If they do, composition is leaking in.
2. Confirm the quadrant azimuths relative to the image axes (scan rotation), and rotate (N_x, N_y) into image coordinates ([Slowko2013] Eq. 2 uses the detector azimuth θ_A).
3. Calibrate slope = k·N (+ optional cubic term) against AFM gradients on half of the overlap region, band-limited to the same smoothing, and test on the other half.
   - Report k with a confidence interval and the held-out error.
   - The constant sets the height scale ([Chen2025] p. 6), and its tan-vs-sin non-linearity is model-dependent ([Chen2025] Eqs. 2–6; [ReimerBongelerDesai1987]).
4. Mask or down-weight:
   - shadowed pixels ([Chen2025] mask S = (|F − b| < αd));
   - slopes above about 60° (model validity);
   - composition edges.
5. Integrate with GLS or Tikhonov (Sylvester form, consistent 3-point derivatives) [Harker2014], not Frankot–Chellappa. FC's periodic assumption gives low-frequency bias and cannot represent a plane.
   - For AFM fusion, use Tikhonov with Z0 = AFM height, weighted by an AFM-coverage mask, or a soft penalty on AFM pixels. Hard interior constraints are not given by Harker.
   - Choose λ by L-curve and report it.
6. Score against AFM after removing a plane from both. Report:
   - RMS and MAE;
   - error split into long-wavelength (λ > 5 µm) and short-wavelength bands, using a PSD of the difference map or band-pass filters;
   - Pearson r of heights.
   Do the same for the vendor reconstruction. Expect most of the disagreement at long wavelengths [Harker2014; Wang2026].
7. Realistic expectations from the literature:
   - about 5–8% on nm steps with a full physics model plus AFM training [Wang2026];
   - 0–5% size error at 3 kV and 10–15% at 20 kV for spheres [Bayazid2020].
   At 15 kV and WD 16 mm, a 10–20% height-scale uncertainty before AFM calibration is a defensible prior. This is an inference; state it as such.

**(c) EDS phase classification**

1. Work from the cube counts, not the uncalibrated vendor percentage maps.
   - Brass: integrate the Cu Kα (8.048 keV) and Zn Kα (8.639 keV) windows, kept narrower than the 266 eV gap to Cu Kβ (8.905 keV), or fit with MLLS [Newbury2014].
   - Do not use the L lines (82 eV apart).
2. Per-pixel uncertainty: σ_f = √(f(1 − f)/N) for f = Zn/(Cu + Zn). Bin into superpixels until σ_f ≤ Δf/6. Report N per pixel and the binning used.
3. Treat pixels within about 1 µm (two EDS pixels) of a boundary as mixed. The brass K-O range at 15 kV is 0.95 µm (our calculation).
4. Do not use the BSD sum to label α/β. The expected contrast is about 0.2–0.4% (our calculation), and [Calkovsky2022] did not separate ΔZ = 0.23. Grain contrast is probably channeling.
5. Do not report absolute wt% from standardless data. [Newbury2014] give a 95% band of ±30%; report class labels and relative Zn fraction.
6. PS/LDPE: declare EDS non-discriminating (C + H only, Si-dominated at 15 kV). Classify from AFM stiffness, adhesion and height, with LDPE as the raised, compliant domains [Zhang2021]. Use BSE/SE only as a secondary cue.
7. Nb3Sn wire:
   - Nb and Sn by L lines.
   - Ta via Mα, or MLLS against Cu Kα, because Ta Lα1 is only 98 eV from Cu Kα1 [XDB].
   - Labels: Cu stabilizer; Nb3Sn (Nb + Sn); unreacted Nb (Nb only); Ta or Nb barrier ring; Sn-rich core or bronze (Cu + Sn).
   - Flag any barrier discontinuity as a high-priority finding [Barzi2019].

**(d) AFM quality and roughness**

1. Noise and feedback:
   - The trace − retrace RMS is a feedback-error indicator. This is a recommendation; [GonzalezMartinez2012] (ABSTRACT) discuss feedback artifacts in PSDs.
   - Estimate the noise σ from a rescan or a flat region [Villarrubia1997].
2. Line-by-line flattening, excluding features from the background fit [Villarrubia1997], then plane removal.
3. Roughness:
   - Tilt-correct, apply a radial Hann window, then compute the 2D PSD.
   - Report Sq, Sdq and Sdq2 with their bandwidth (q_min = 2π/L, q_max = π/pixel), and the noise floor C = l_x·l_y·σ² [Jacobs2017].
   - Compare SEM vs AFM only over the common band (about 100 nm to 22–24 µm wavelength for brass).
4. Tip:
   - Blind tip reconstruction with threshold 3–5σ, plus a certainty map [Villarrubia1997].
   - Report λ_c = 2π√(χ·R_tip) [Jacobs2017] as the resolution limit.
   - LDPE domain widths are overestimated by dilation.
5. State that the brass AFM z-sensitivity is "Calibrated: false" (dataset notes). Heights are relative, and the AFM-calibrated BSD scale inherits this unknown factor.
6. FIRE: report stiffness and adhesion **rankings and contrast ratios with uncertainty**, not moduli. Expect PS stiffer; literature moduli are about 2.5–3.2 GPa for PS vs 0.09–0.24 GPa for LDPE depending on rate and method [Young2011; Zhang2021]. Watch for cantilever saturation on PS [Young2011] p. 7.

**(e) Planner**

1. Surrogate: a GP with Matérn-5/2 kernel over (x, y) for each target, such as height error, label entropy or Zn fraction [Ziatdinov2022] Eqs. 2, 5.
   - For "cheap channel predicts expensive channel", use DKL on SE/BSD patches [Ziatdinov2022] Eq. 8.
2. Score each action by EIG/cost, with EIG = ½·ln(1 + σ²/σ_n²) for continuous targets (our formulation) or entropy reduction for labels. Costs come from instrument minutes per tile.
3. Prior-informed targets:
   - barrier continuity in the wire [Barzi2019];
   - α/β boundaries where EDS σ_f is large;
   - shadowed or steep BSD regions where the slope model fails [Chen2025];
   - regions with low AFM certainty [Villarrubia1997].
4. Report expected savings conservatively: published GP gains are 10–30% of points for simple GPs and larger only with DKL [Ziatdinov2022].

### 7.3 How to state uncertainty (all agents)

Give four separate terms. Do not merge them into one number.

1. **Statistical:**
   - Poisson/binomial counts for EDS (σ_f);
   - image noise for BSD (σ of N on flat regions);
   - AFM noise σ.
2. **Calibration:**
   - the BSD slope constant k with its CI;
   - the AFM z-sensitivity (uncalibrated for brass);
   - FIRE (uncalibrated);
   - standardless EDS (±30% at 95%, [Newbury2014]).
3. **Model/systematic:**
   - slope-law non-linearity and validity below 60°;
   - shadowing;
   - composition leakage through offsets;
   - tip convolution (certainty map);
   - interaction volume (about 1 µm in brass at 15 kV).
4. **Registration:** the residual δr, propagated as |∇z|·δr.

### 7.4 Sentences the write-up can safely make

1. "Four-quadrant BSE topography rests on a first-order model in which the normalized difference of opposite detectors is proportional to the local surface slope, (I_A − I_B)/(I_A + I_B) = (d/c)·∂z/∂x, so that composition (the emission coefficient) cancels to first order [Slowko2013; Chen2025]."
2. "The proportionality constant sets the height scale and depends on detector geometry, working distance and beam energy, so absolute heights require calibration [Chen2025]; in one systematic 4Q-BSE study, size error grew from 0–5% at 3 kV to 10–15% at 20 kV [Bayazid2020]."
3. "Integrating slopes with Fourier (Frankot–Chellappa) methods imposes periodic boundaries and introduces low-frequency bias, whereas global least-squares and Tikhonov-regularized solutions avoid this and allow a prior surface such as AFM data to be included [Harker2014]."
4. "Because the α and β phases of brass differ in mean atomic number by only about 0.1–0.2, their BSE contrast is a few tenths of a percent; quantitative BSE studies did not resolve a mean-Z difference of 0.23 even under optimized conditions [Calkovsky2022], so phase labels were taken from EDS Zn/Cu ratios."
5. "Standardless EDS has a 95% relative-error band of about ±30%, and surface topography can corrupt results further [Newbury2014]; we therefore report EDS-derived classes and relative Zn fractions rather than absolute compositions."
6. "AFM images are the specimen dilated by the tip shape, so lateral sizes of protrusions are overestimated and only regions the tip touched can be reconstructed [Villarrubia1997]; roughness values depend on scan size and pixel size and are reported with their bandwidth [Jacobs2017]."
7. "In the PS/LDPE blend, PS forms the stiffer matrix and LDPE the raised, more compliant domains, with literature moduli of about 2.5–3.2 GPa for PS versus about 0.01–0.24 GPa for LDPE depending on measurement rate and method [Young2011; Zhang2021]; because the FIRE channel is uncalibrated, we use it as a ranking, not a modulus."
8. "Gaussian-process active learning in scanning probe microscopy typically reconstructs maps from 10–30% of grid points, with larger savings when a cheap imaging channel informs the model [Ziatdinov2022]."

---

## 8. Start points that did not hold up, and items not retrieved

### 8.1 Corrections to the starting list

- **Carli et al. 2011** (MST 22:035103) is about uncertainty in **stereo-pair** 3D-SEM, not four-quadrant BSE (seen in the abstract and cited as such by [Bayazid2020] ref. 20). It cannot be used as a 4Q-BSE uncertainty reference.
- **The Hoefnagels group (Eindhoven) quantitative 4Q-BSE paper** was not found in OpenAlex, Semantic Scholar or web search.
  - The closest match is the multi-detector BSE topography of J. Neggers (an Eindhoven PhD) with S. Roux et al. at Paris-Saclay [Neggers2021; Neggers2022].
  - The quadrant regularization paper is [Giardino2023].
- **Paluszynski & Slowko 2009** (J. Microsc.) uses a **secondary-electron** quadruple detector, not BSE (seen in the abstract). [Slowko2013] is the BSE-diode version.
- **"Sum ~ Z, normalized difference ~ slope"** is only first-order.
  - The slope law (tan vs sin) depends on the angular model [Chen2025; ReimerBongelerDesai1987].
  - Composition leaks into the difference when quadrant offsets or gains differ [Chen2025].
  - In brass the "sum ~ Z" contrast is too small to separate α from β (Section 3).
- **Kanaya–Okayama.** [Calkovsky2022] use the Kurniawan–Ong range formula, not K-O. K-O was verified via [Bayazid2020] Eq. 2. The original Kanaya & Okayama 1972 paper was not read.
- **Nb3Sn hardness.** Neither [Barzi2019] nor [Godeke2006] gives hardness. The value used here is from thin films [Pudasaini2023]. [Scheuerlein2007] measured only Nb-Ti/Cu wires.
- **[Zhang2021] material wording.** The paper's title says "polyolefin elastomer", and the text calls the soft phase "low density polyolefin (LDPE)" from the Bruker PS/LDPE kit. The modulus values may not represent LDPE homopolymer.

### 8.2 Could not retrieve (handoff; nothing was retried in a loop)

Grabs attempted: about 28; 18 succeeded. Most failures were Cloudflare blocks on Elsevier, Wiley, Cambridge and HAL hosts, plus a translation server that was not running. These need a manual download:

| Paper | DOI | Manual / OA URL |
|---|---|---|
| Neggers et al. 2022, *Strain* (multi-detector BSE, AFM validation; **high priority**) | 10.1111/str.12416 | https://hal.science/hal-04502013v1/document |
| Giardino, Menon, Janner 2023, *Ultramicroscopy* (FQBSD regularization; **high priority**) | 10.1016/j.ultramic.2023.113746 | https://www.sciencedirect.com/science/article/pii/S0304399123000633/pdf |
| Neggers et al. 2021, *Ultramicroscopy* | 10.1016/j.ultramic.2020.113200 | https://www.sciencedirect.com/science/article/am/pii/S0304399120303405 (also HAL hal-03261200) |
| Reimer, Böngeler, Desai 1987, *Scanning Microscopy* 1(3):963–973 | none | https://digitalcommons.usu.edu/cgi/viewcontent.cgi?article=1824&context=microscopy or https://core.ac.uk/download/395018776.pdf |
| Wassink et al. 1991, *Scanning Microscopy* 5(4):919–926 | none | https://digitalcommons.usu.edu/microscopy/vol5/iss4/2 or https://core.ac.uk/download/429667829.pdf |
| Lebiedzik 1979, *Scanning* 2(4):230–237 | 10.1002/sca.4950020405 | paywalled; institutional access or interlibrary loan |
| Reimer 1985, "Imaging with SE and BSE", Springer Ser. Opt. Sci. chapter | 10.1007/978-3-662-13562-4_6 | paywalled; institutional access |
| Sartipi et al. 2019, *Microsc. Microanal.* (SEM 3D via optimization, AFM comparison) | 10.1017/s1431927619001855 | Cambridge OA PDF (via the DOI landing page) |
| Wagner & Mueller 2016, *Microscopy Today* (PS–LDPE mapping) | 10.1017/s1551929516000298 | Cambridge OA PDF (via the DOI landing page) |

---

## 9. References

Status codes:

- **FULLTEXT**: PDF read in this session; locations refer to the version noted.
- **ABSTRACT**: abstract or metadata only; qualitative use only.
- **UNVERIFIED-LEAD**: not checked; do not cite without checking.

### FULLTEXT

- [Alipour2023] Alipour, Arat, Alemansour, et al. (2023). A highly integrated AFM-SEM correlative analysis platform. *Microscopy Today*. doi:10.1093/mictod/qaad083.
- [Barzi2019] Barzi, E., Zlobin, A. V. (2019). Nb3Sn wires and cables for high-field accelerator magnets. In *Nb3Sn Accelerator Magnets* (Springer), ch. 2. doi:10.1007/978-3-030-16118-7_2. PDF page = printed page − 22.
- [Bayazid2020] Bayazid, S. M., Brodusch, N., Gauvin, R. (2020). Investigation of the effect of magnification, accelerating voltage, and working distance on the 3D digital reconstruction techniques. *Scanning* 2020:3743267. doi:10.1155/2020/3743267.
- [Calkovsky2022] Čalkovský, M., Müller, E., Gerthsen, D. (2022). Quantitative analysis of backscattered-electron contrast in scanning electron microscopy. *J. Microscopy*. doi:10.1111/jmi.13148. Journal pages; PDF page = journal + 1.
- [Chen2025] Chen et al. (2025). Neural field-based 3D surface reconstruction of microstructures from multi-detector signals in scanning electron microscopy (NFH-SEM). arXiv:2508.04728v2. doi:10.48550/arXiv.2508.04728. The supplement is hosted under CVPR 2026.
- [Godeke2006] Godeke, A. (2006). A review of the properties of Nb3Sn and their variation with A15 composition, morphology and strain state. *Supercond. Sci. Technol.* 19:R68. doi:10.1088/0953-2048/19/8/R02. arXiv version cond-mat/0606303 read.
- [Harker2014] Harker, M., O'Leary, P. (2014). Regularized reconstruction of a surface from its measured gradient field: algorithms for spectral, Tikhonov, constrained, and weighted regularization. *J. Math. Imaging Vis.* doi:10.1007/s10851-014-0505-4. arXiv 1308.4292v1 read; equation numbers may differ from the journal version.
- [Iecks2018] Iecks et al. (2018). Designing a microstructural array associated with hardness of dual-phase Cu-Zn alloy using investment casting. *Materials Research*. doi:10.1590/1980-5373-mr-2017-1059.
- [Jacobs2017] Jacobs, T. D. B., Junge, T., Pastewka, L. (2017). Quantitative characterization of surface topography using spectral analysis. *Surf. Topogr.: Metrol. Prop.* doi:10.1088/2051-672X/aa51f8. Author manuscript read; PDF pages.
- [Newbury2014] Newbury, D. E., Ritchie, N. W. M. (2014, online). Performing elemental microanalysis with high accuracy and high precision by SEM/SDD-EDS. *J. Mater. Sci.*, pp. 493–518. doi:10.1007/s10853-014-8685-2. Journal pages.
- [Pudasaini2023] Pudasaini, U., Eremeev, G. V., Cheban, S. (2023). First results from nanoindentation of vapor diffused Nb3Sn films on Nb. arXiv:2307.08757. doi:10.48550/arXiv.2307.08757.
- [Scheuerlein2007] Scheuerlein, C., et al. (2007). Hardness and tensile strength of multifilamentary metal–matrix composite superconductors for the Large Hadron Collider (LHC). *J. Mater. Sci.*, pp. 4298ff. doi:10.1007/s10853-006-0633-3.
- [Slowko2013] Słówko, W., Krysztof, M. (2013). Detector system for three-dimensional imaging in the variable pressure/environmental SEM. *Acta Phys. Pol. A* 123:877–879. doi:10.12693/APhysPolA.123.877.
- [Villarrubia1997] Villarrubia, J. S. (1997). Algorithms for scanned probe microscope image simulation, surface reconstruction, and tip estimation. *J. Res. NIST* 102:425. doi:10.6028/jres.102.030.
- [Wang2026] Wang et al. (2026). Physics-embedded neural computational electron microscopy for quantitative 4D nanometrology (ECLIPS). arXiv:2601.07311. doi:10.48550/arXiv.2601.07311. Preprint, not peer reviewed; the SI was not available.
- [Young2011] Young et al. (2011). The use of the PeakForce quantitative nanomechanical mapping AFM-based method for high-resolution Young's modulus measurement of polymers. *Meas. Sci. Technol.* 22:125703. doi:10.1088/0957-0233/22/12/125703. Accepted manuscript read.
- [Zhang2021] Zhang, S., Weng, Y., Ma, C. (2021). Quantitative nanomechanical mapping of polyolefin elastomer at nanoscale with atomic force microscopy. *Nanoscale Res. Lett.* 16:113. doi:10.1186/s11671-021-03568-1.
- [Ziatdinov2022] Ziatdinov, M., et al. (2022). Bayesian active learning for scanning probe microscopy: from Gaussian processes to hypothesis learning. *ACS Nano*. doi:10.1021/acsnano.2c05303. Author manuscript read; manuscript page numbers.

### ABSTRACT (qualitative use only)

**Specific values seen:**

- [XDB] Thompson, A. C., et al. *X-Ray Data Booklet*, Table 1-2, LBNL. https://xdb.lbl.gov/. Specific table rows (Cu, Zn, Ta) were seen verbatim in search snippets of reproductions; the full document was not read.
- [QD-FusionScope-web] Quantum Design FusionScope product information (vendor web page), seen via search snippet. Used only for the FIRE acronym.

**Four-quadrant BSE topography and integration:**

- [Beil1990] Beil, W., Carlsen, I. C. (1990). Surface reconstruction from stereoscopy and "shape from shading" in SEM images. *J. Microscopy*. doi:10.1111/j.1365-2818.1990.tb02953.x.
- [Carli2011] Carli, L., et al. (2011). Uncertainty evaluation for three-dimensional scanning electron microscope reconstructions based on the stereo-pair technique. *Meas. Sci. Technol.* 22:035103. doi:10.1088/0957-0233/22/3/035103. Stereo, not 4Q-BSE.
- [Durou2007] Durou, J.-D., Falcone, M., Sagona, M. (2007). Numerical methods for shape-from-shading: a new survey with benchmarks. *CVIU*. doi:10.1016/j.cviu.2007.09.003.
- [FrankotChellappa1988] Frankot, R. T., Chellappa, R. (1988). A method for enforcing integrability in shape from shading algorithms. *IEEE TPAMI*. doi:10.1109/34.3909.
- [Giardino2023] Giardino, Menon, Janner (2023). Regularization techniques for 3D surface reconstruction from four quadrant backscattered electron detector images. *Ultramicroscopy*. doi:10.1016/j.ultramic.2023.113746.
- [Kaczmarek1998] Kaczmarek, D. (1998). *Optica Applicata* (six p-i-n diode BSE topography). Open access; no DOI recorded.
- [Lebiedzik1979] Lebiedzik, J. (1979). An automatic topographical surface reconstruction in the SEM. *Scanning* 2(4):230–237. doi:10.1002/sca.4950020405. Metadata only.
- [Miyamoto2014] Miyamoto, A., et al. (2014). *Meas. Sci. Technol.* 25:105402 (SEM photometric stereo, de-shadowing). doi:10.1088/0957-0233/25/10/105402.
- [Neggers2021] Neggers, J., et al. (2021). Principal image decomposition for multi-detector backscatter electron topography reconstruction. *Ultramicroscopy*. doi:10.1016/j.ultramic.2020.113200.
- [Neggers2022] Neggers, J., et al. (2022). A generic topography reconstruction method based on multi-detector backscattered electron images. *Strain*. doi:10.1111/str.12416.
- [PaluszynskiSlowko2005] Paluszyński, J., Słówko, W. (2005). Surface reconstruction with the photometric method in SEM. *Vacuum* 78:533. doi:10.1016/j.vacuum.2005.01.081.
- [PaluszynskiSlowko2009] Paluszyński, J., Słówko, W. (2009). *J. Microscopy* 233:10. doi:10.1111/j.1365-2818.2008.03090.x. Uses an SE detector.
- [Pintus2008] Pintus, R., Podda, S., Vanzi, M. (2008). An automatic alignment procedure for a four-source photometric stereo technique applied to scanning electron microscopy. *IEEE Trans. Instrum. Meas.* doi:10.1109/TIM.2007.911580.
- [ReimerBongelerDesai1987] Reimer, L., Böngeler, R., Desai, V. (1987). Shape from shading using multiple detector signals in scanning electron microscopy. *Scanning Microscopy* 1(3):963–973. https://digitalcommons.usu.edu/microscopy/vol1/iss3/10.
- [ReimerStelter1987] Reimer, L., Stelter, D. (1987). Monte Carlo calculations of electron emission at surface edges. *Scanning Microscopy* (USU Digital Commons).
- [Renner2022] Renner et al. (2022). *Additive Manufacturing* (four-detector electron-optical topography, calibrated gradient model). doi:10.1016/j.addma.2022.103172.
- [Sartipi2019] Sartipi et al. (2019). Scanning electron microscope 3D surface reconstruction via optimization. *Microsc. Microanal.* doi:10.1017/S1431927619001855.
- [Shi2018] Shi, Roux, et al. (2018). Measuring topographies from conventional SEM acquisitions. *Ultramicroscopy*. doi:10.1016/j.ultramic.2018.04.006.
- [Wassink1991] Wassink, D. A., Raski, J. Z., Levitt, J. A., Hildreth, D., Ludema, K. C. (1991). Surface topographical and compositional characterization using backscattered electron methods. *Scanning Microscopy* 5(4):919–926. https://digitalcommons.usu.edu/microscopy/vol5/iss4/2.

**Correlative AFM–SEM and registration:**

- [Arat2023] Arat et al. (2023). *Microsc. Microanal.* meeting abstract (FusionScope). doi:10.1093/micmic/ozad067.1007.
- [Durmaz2026] Durmaz et al. (2026). *Front. Mater.* (foundation matchers, cross-modal microscopy registration). doi:10.3389/fmats.2026.1815017.
- [GuizarSicairos2008] Guizar-Sicairos, M., Thurman, S. T., Fienup, J. R. (2008). Efficient subpixel image registration algorithms. *Opt. Lett.* 33(2):156–158. doi:10.1364/OL.33.000156.
- [HaberModersitzki2006] Haber, E., Modersitzki, J. (2006). Normalized-gradient-field registration of multimodal images. MICCAI 2006, LNCS. doi:10.1007/11866763_89. Title paraphrased; check it via the DOI.
- [Maes1997] Maes, F., et al. (1997). Multimodality image registration by maximization of mutual information. *IEEE Trans. Med. Imaging*. doi:10.1109/42.563664.
- [Novotna2020] Novotná, V., et al. (2020). *Microscopy Today* (LiteScope / CPEM). doi:10.1017/S1551929520000875.
- [Winhold2018] Winhold, M., et al. (2018). *Microsc. Microanal.* (GETec AFSEM). doi:10.1017/S1431927618010097.
- [Wu2026] Wu et al. (2026). *Nanomaterials* (correlative SEM–AFM review). doi:10.3390/nano16191199.

**EDS, AFM and Nb3Sn:**

- [Forslund2014] Forslund (2014). KTH thesis (Cu40Zn duplex brass). No DOI.
- [GonzalezMartinez2012] González-Martínez et al. (2012). *Nanoscale Res. Lett.* 7:174 (feedback artifacts in PSD). doi:10.1186/1556-276X-7-174.
- [Pinard2020] Pinard, P. T., et al. (2020). *IOP Conf. Ser.: Mater. Sci. Eng.* 891:012020 (standardless EDS accuracy). doi:10.1088/1757-899X/891/1/012020.
- [Sanner2021] Sanner, A., et al. (2021). *Appl. Surf. Sci. Adv.* (scale-dependent roughness). doi:10.1016/j.apsadv.2021.100190.
- [Tarantini2014] Tarantini, C., et al. (2014). *Supercond. Sci. Technol.* 27:065013 (RRP sub-element composition, barrier). doi:10.1088/0953-2048/27/6/065013.
- [Wagner2016] Wagner, Mueller (2016). High-resolution nanochemical mapping of soft materials. *Microscopy Today*. doi:10.1017/S1551929516000298.

**Measurement planning:**

- [Kalinin2021] Kalinin, S. V., et al. (2021). *ACS Nano* (machine learning / active learning in SPM). doi:10.1021/acsnano.1c02104.
- [Kandel2023] Kandel, S., et al. (2023). *Nat. Commun.* 14 (FAST, AI-driven sparse scanning). doi:10.1038/s41467-023-40339-1.
- [Kelley2020] Kelley, K. P., et al. (2020). *Small* (sparse spiral scanning plus GP). doi:10.1002/smll.202002878.
- [Slautin2025] Slautin, B. N., et al. (2025). *Digital Discovery* (co-optimizing measurement cost). doi:10.1039/D4DD00391H.

### UNVERIFIED-LEAD (do not cite without checking)

- **Reuter (1972)** η(Z) polynomial: η = −0.0254 + 0.016Z − 1.86×10⁻⁴Z² + 8.3×10⁻⁷Z³. Used only in "our calculation" of α/β contrast; the source was not retrieved, and search did not confirm the coefficients.
- **Rose criterion / threshold contrast:** n > (5/C)². A standard textbook result (Goldstein et al.), not checked here.
- **Cu–Zn phase limits** (α up to about 35–39 wt% Zn, β about 45–50 wt% Zn): phase diagram not retrieved. The mean-Z values in Section 0 assume these limits.
- **Nb Kα ≈ 16.6 keV, Sn Kα ≈ 25 keV, Sn Lα ≈ 3.44 keV:** not confirmed in this session. The conclusion that K lines are not excited at 15 kV does not depend on the exact values.
