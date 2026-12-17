# AFM findings: noise floor, artifacts, tip limits, roughness and segmentation

## Verification status (docs/findings/verification.md, response in verification_response.md)

* **Confirmed:** vendor channels are per-line detrends; the wire "60um" file is the 20 µm scan; pit **405 ± 10 nm**.
* **With caveat:** broad step **260 ± 30 nm** (305 nm is a box median); FIRE domains **≈ 25 nm (17-33)**; noise ±25 %.
* **Corrected:** z-scale stated once (§3.2: topography 20-27 % below z-sensor on brass, ~20 % broad, 3-8 % FIRE).
* **Overturned:** adhesion 0.6× as LDPE support ([Zhang2021] says the opposite); assignment undetermined (§6.2).

## 0. Summary

* **Noise floor.** The noise floor is the trace/retrace disagreement on flat ground, divided by √2 to
  give the noise of one pass. It is 2.0 nm for polymer FIRE, 3.2 nm for polymer broad, 4.2 nm for
  brass, 5.4 nm for polymer contact and 21 nm for the wire. The wire's large value comes from a
  long-wavelength error that depends on scan direction. These values move by about ±25 % with the
  definition of "flat ground" (independent check: 2.6 / 2.5 / 3.6 / 5.5 / 16.7 nm, verification.md
  row 19). The mean of the two passes is better than that. A second, independent scan of the same wire area agrees with the first to 12.9 nm RMS.
* **Vendor "processed" channels.** These are a straight line fitted to every scan line and subtracted,
  with no feature masking. They are reproduced to 1e-6 nm. This processing takes 45-50 nm off the
  brass pit (deepest pixel 415 → 362 nm, §3.3). It removes 70-75 % of the polymer broad step:
  canonical raw step **260 ± 30 nm** (region median inside − outside, mask and leveling varied;
  verification.md row 18) against 68-77 nm in the vendor export. The 305 → 97 nm pair in §3.3 is a
  box-median definition of the same step. **Use the raw channels.**
* **Artifacts found**:
  - a settling transient at the start of every frame: the first 0.3–1.8 µm of rows are offset by
    83–184 nm;
  - parachuting in contact mode: on downhill slopes steeper than 10°, 83–100 % of pixels show the tip
    off the surface;
  - a feedback lag of 1–3.5 ms;
  - a contact-mode polymer frame whose last quarter is 2–3× noisier;
  - creep on the wire that depends on scan direction;
  - a z-scale disagreement: the topography channel reads **20-27 % below the z-sensor** on brass
    and about 20 % below on polymer broad (height regressions), 3-8 % below on FIRE fine (§3.2).
  - **Not found:** abrupt tip-change jumps larger than 8σ, other than two steps of 3–4 nm on brass.
* **Brass pit.** The AFM reaches the bottom of the pit. Canonical depth **405 ± 10 nm** (raw AFM,
  deepest point, two-pass mean, masked line leveling): 415 nm with the start-transient rows, 404 nm
  without, 399-406 nm in the independent check. The nominal tip fits with no hold-up. The bluntest
  tip that is still consistent with the image would sit at most 14 nm above the floor.
* **Polymer.**
  - Domain count and size: 67 soft regions in the stiffness map, median 0.90 µm across. 40 of them
    protrude, by a median of 25 nm (core median above a 3 µm background; canonical **≈ 25 nm,
    17-33 nm depending on the definition**).
  - Contrast: their stiffness is 0.33× the matrix (95 % CI of the per-domain median 0.32–0.40), and
    their adhesion 0.6×.
  - Load dependence: in contact mode the same domains are **18-33 nm lower** than in FIRE, depending
    on the height definition (§7; verification.md row 21). In contact mode they stand at most about
    10 nm proud.
  - Assignment: **undetermined.** Lower stiffness fits LDPE-rich domains, but lower adhesion
    conflicts with [Zhang2021], which reports LDPE as the more adhesive phase. The two cues point
    in opposite directions on uncalibrated FIRE data, so neither phase is assigned (§6.2).
* **Wire.** Raised plateaus cover 63 % of the area and stand 221 ± 4 nm above a rough low network. On
  flat ground the tapping phase does **not** separate the two materials: the contrast there is
  0.013 rad, against 0.235 rad of trace/retrace phase noise.
* **The "60 µm" wire AFM image is mislabeled.** It is the 20 µm scan stored with a 60 µm extent.
  `fimi.io` passes that wrong extent on (§3.1).

---

## 1. What was measured

**Basic terms.**

* **AFM (atomic force microscope):** a sharp tip on a flexible cantilever is scanned over the
  surface.
* **Feedback loop:** moves the sample up and down (the *z piezo*) to keep the tip–surface interaction
  constant.
* **Topography (height):** the recorded z position.

**Scan geometry.**

* **Fast axis:** the direction of each scan line.
* **Slow axis:** the direction in which successive lines step.
* **Trace / retrace:** every line is scanned forward (trace) and then backward (retrace). This gives
  two images of the same area, about 1 s apart. Their difference is the most direct repeatability
  test there is.

**Imaging modes.**

* **Contact mode:** the tip is dragged in contact. Feedback holds the cantilever *deflection* at the
  *setpoint*.
* **Tapping mode:** the cantilever oscillates near resonance. Feedback holds the oscillation
  *amplitude* at the setpoint.
* **Phase:** the lag of the oscillation behind the drive. It is sensitive to energy dissipation, and
  so to material, but also to slope.
* **FIRE:** Quantum Design's force-curve mode. At every pixel the tip is pushed in and pulled off.
  Height, *stiffness* (slope of force vs indentation) and *adhesion* (pull-off force) are recorded.

| scan [`provenance.scan_geometry`] | mode | line rate | tip speed | P / I gain | setpoint | probe | field, pixels | frame time |
|---|---|---|---|---|---|---|---|---|
| brass main | contact | 0.5 Hz | 24.0 µm/s | 0.4 / 0.4 | 14.5 nm | QDM-S300-nano, k = 11.8 N/m | 24.0 µm, 500² (48.1 nm) | 16.7 min |
| polymer fine, contact | contact | 1 Hz | 44.0 µm/s | 0.4 / 0.4 | 14.6 nm | same | 22.0 µm, 500² (44.1 nm) | 8.3 min |
| polymer fine, FIRE | FIRE | 0.25 Hz | 11.0 µm/s | 0.3 / 0.3 | 29.4 nm | same | 22.0 µm, 500² | 33.3 min |
| polymer broad | FIRE | 0.25 Hz | 11.0 µm/s | 0.3 / 0.3 | 30.2 nm | same | 22.0 µm, 500² | 33.3 min |
| wire 20 µm | tapping | 0.5 Hz | 20 µm/s | 1 / 1.5 | 39.7 nm (free amplitude 55.2 nm) | QDM-S115-nano, k = 132 N/m | 20.0 µm, 500² (40.1 nm) | 16.7 min |

The probe metadata gives a 5 nm tip radius and, for the S300, a 35° half-angle.

**Scan direction.** This was established from the native X/Y position-sensor channels and holds for
every scan:

* The fast axis is x, along the image columns.
* The trace runs +x. The retrace runs −x but is stored left to right.
* Row 0 is the first line acquired, at the lowest stage y.
* The two passes are offset in y by less than 0.21 nm [`x_/y_trace_minus_retrace_nm`].

**Inputs used.**

* Raw (unprocessed) trace and retrace for every scan.
* The polymer broad export holds only the vendor-processed channels, and the wire 20 µm export only
  a processed retrace. For both, the raw passes were read from the native `.fsexp` HDF5 containers
  [`datasets`].

---

## 2. Noise floor and repeatability

### 2.1 Trace vs retrace

**Method.** The two passes are offset along the fast axis because the feedback and the position
sensor lag. The offset was found by minimizing the RMS difference, and each pass was shifted by half
of it. Both passes were leveled the same way. Then d = trace − retrace was formed.

[`trace_retrace.<scan>`]

| scan | pass offset dx (nm) | RMS d, all (nm) | RMS d, slope < 2° (nm) | robust σ of d (nm) | **single-pass noise** (nm) | 99th pct of abs(d) (nm) | RMS d, 0.1–0.4 µm wavelengths (nm) |
|---|---|---|---|---|---|---|---|
| brass main | −184 | 10.1 | 6.0 | 6.5 | **4.2** | 31.8 | 1.4–1.5 |
| polymer fine, contact | −368 | 13.2 | 7.6 | 5.8 | **5.4** | 54.8 | 1.0–2.0 |
| polymer fine, FIRE | −54 | 4.6 | 2.9 | 3.0 | **2.0** | 9.7 | 1.4–1.8 |
| polymer broad (FIRE) | −29 | 6.5 | 4.5 | 4.4 | **3.2** | 18.5 | 0.8–1.1 |
| wire 20 µm (tapping) | −78 | 31.9 | 29.8 | 32.8 | **21.0** | 74.3 | 2.8–3.8 |

**What each column means.**

* "Single-pass noise" is the flat-ground RMS of d divided by √2. It assumes the two passes have
  independent noise.
* The uncertainty of the *mean* of the two passes is about RMS(d)/2. That is 2.3 nm for FIRE and
  5.1 nm for brass.
* The last column is the RMS of d in octave bands of wavelength [`bands`]. At short wavelengths
  every scan is a few nm. Most of the disagreement is at long wavelengths: line offsets, bow and
  creep.

**Removing the long-wavelength part.**

| scan | RMS d after removing a quadratic bow (nm) | RMS d, high-passed below 1 µm (nm) |
|---|---|---|
| brass | 8.1 | 7.1 |
| polymer fine, contact | 12.8 | 12.5 |
| polymer fine, FIRE | 4.2 | 4.0 |
| polymer broad | 4.9 | 3.4 |
| wire | 20.0 | 16.3 |

[`rms_after_bow_removal_nm`, `rms_highpass_lt1um_nm`]

**Disagreement vs local slope** [`rms_vs_slope`]. It grows steeply with slope:

* brass: 6.0 nm (< 2°), 13.5 (5–10°), 27.7 (10–20°), 43.8 (20–30°), 85 nm (> 45°);
* polymer contact: 7.6 → 111 nm;
* FIRE: 2.9 nm, 4.7 (10–20°), 20 (30–45°), 59 nm (> 45°);
* wire: about 30 nm at every slope up to 30°, then 57 nm above 45°.

So on edges the error is several times the flat-ground noise.

**Disagreement through the frame** (RMS d per quarter of rows, in acquisition order)
[`rms_diff_by_frame_quarter_nm`]:

* brass 17.4 / 5.9 / 6.3 / 5.7 nm. The first quarter holds the pit and the start transient.
* **polymer contact 12.2 / 9.3 / 6.3 / 20.5 nm.** In the last quarter the robust σ rises from about
  4.5 to 12.9 nm. The trace − retrace map (`tr_polymer_fine_contact.png`) shows ringing stripes
  around every domain there, so the imaging got worse late in the frame. Possible causes are tip
  contamination or wear; the cause is not known.
* polymer broad: the last quarter is 8.7 nm, from the raised region (§6.3).
* wire: flat at 31–34 nm.

**Maps.**

* `tr_<scan>_{mean,diff,localrms}_um.npy`: mean height, d, and the 5 × 5 px local RMS of d.
* `tr_<scan>.png`: d map, d vs slope, d vs wavelength, and the alignment cost curve.

### 2.2 Feedback lag

**How dx splits.** dx is the total trace/retrace offset. The X position sensor alone accounts for
48 nm (brass), 63 (contact), 32 (FIRE), 32 (broad) and 47 nm (wire). The rest, divided by two for
each pass, is the lag of the z feedback [`z_feedback_lag_nm`, `z_feedback_lag_ms`].

| scan | z-feedback lag per pass |
|---|---|
| brass | 68 nm ≈ 2.8 ms |
| polymer contact | 153 nm ≈ 3.5 ms |
| FIRE | 11 nm ≈ 1.0 ms |
| broad | 2 nm |
| wire | 15 nm ≈ 0.8 ms |

**Consequence.** In the stored image each pass's features sit half of dx downstream: about 90 nm in
brass and 180 nm in polymer contact. The mean of the two aligned passes, which is what
`ground_truth()` returns, removes this displacement. A single pass, such as the vendor's one exported
wire retrace, does not.

### 2.3 Independent repeat scans: a second repeatability number

[`repeat`]

**Wire.** The native container holds an earlier scan of the same 20 µm area (1000 × 1000 px,
binned 2 × 2 for this comparison).

* Registered offset to the exported scan: (dy, dx) = (0.034, 0.099) µm.
* Scan-to-scan RMS difference of the two means: **12.9 nm**, and 12.8 nm after removing a bow.
* Relative height scale: 0.995.

This is much smaller than the 31.9 nm trace/retrace RMS. The large wire disagreement is
direction-dependent and mostly cancels in the mean of the two passes. Its structure fits z-piezo
creep and hysteresis: it changes sign with scan direction, and 28 nm of it lies at wavelengths of
10–20 µm. The difference map (`repeat_independent_scans.png`) is concentrated on the edges of the
plateaus.

**Polymer fine, contact mode vs FIRE** (§7).

* RMS difference on background: **5.2 nm**.
* RMS difference over the whole field: 14.4 nm. This larger value is dominated by real,
  load-dependent differences at the domains.

---

## 3. Vendor processing, leveling and artifacts

### 3.1 What the vendor "processed" channels are

[`provenance.vendor_processing`, `provenance.wire_60um_identity`]

* **"Detrend Mode 1, order 1".** A straight line is fitted to each scan line and subtracted, over
  every pixel with no masking.
  - Brass, both polymer fine scans and polymer broad are reproduced exactly from the raw data, with
    a residual of ≤ 3e-6 nm.
  - The wire 20 µm export is also reproduced this way, from the native raw data.
* **Wire "60 µm" AFM.** It is the 20 µm Region 3 raw retrace with a plane removed.
  - Correlation 0.999999 and RMS difference 0.13 nm.
  - It is stored with a **60 µm extent**.
  - The vendor's correlation parameters are scale 1/3 and offset (24.19, 37.08) µm. That offset is
    exactly the nominal origin difference between the 20 µm and 60 µm fields.
* **Consequences.**
  - `ground_truth('wire', '60um')` raises an error that says this.
  - **`io.py` gives `60um/afm_*` a 60 µm extent. That is wrong.** These channels should be dropped,
    or given the 20 µm extent (registration agent, please note).

### 3.2 Artifacts

[`leveling.<scan>`, `trace_retrace.<scan>`]

**Frame-start transient.**

* What: the height of the first rows creeps toward a steady level, as the z piezo settles at the
  start of a frame.
* Size per scan (rows of the start transient, and the offset of row 0 from rows 20–60):

  | scan | rows | length | row-0 offset |
  |---|---|---|---|
  | brass | 38 | 1.83 µm | −184 nm |
  | contact | 13 | 0.57 µm | −104 nm |
  | FIRE | 14 | 0.62 µm | −96 nm |
  | broad | 28 | 1.23 µm | −83 nm |
  | wire | 8 | 0.32 µm | −143 nm |

* Handling:
  - Line leveling removes the offset.
  - `ground_truth()` still flags these rows (`line_artifact`), because creep can also distort them
    *within* a row.
  - The roughness section drops them.
* Note: the deepest pixel of the brass pit lies in row 35, inside this transient (§4).

**Line offsets.**

* Row-to-row offsets after the plane is removed, excluding the first 20 rows: 9.6 nm (brass),
  2.1 nm (contact), 3.0 nm (FIRE), 5.6 nm (broad), 21.2 nm (wire) [`line_offset_std_excl_first20_nm`].
* Slow-axis bow, peak to peak: 85 nm (brass), 22 (contact), 39 (FIRE), 19 (broad), 90 nm (wire).

**Tip-change jumps.**

* Test: a persistent step present in *both* passes at the same row, larger than 8σ of the row
  steps.
* Result: only two, both on brass, at rows 321 and 390, of −3.6 and −4.3 nm.
* No scan shows a large tip change in mid-frame. The big steps in the first rows belong to the
  start transient, not to tip changes.

**Parachuting (the tip losing contact on a downhill edge).**

* Mechanism: the feedback cannot lower the sample fast enough, so the tip leaves the surface. The
  image then shows a straight z ramp instead of the real wall.
* Direct test: the error signal, the feedback's deviation from setpoint, is pinned at its
  free-cantilever value while the tip is off the surface. That value is +setpoint in contact mode
  and (free amplitude − setpoint) in tapping mode. Pixels within 90 % of it count as lost contact
  [`leveling.<scan>.lost_contact`].
* Results, split by downhill and uphill in each pass's own scan direction:

  | scan | lost contact, downhill > 10° | lost contact, uphill > 10° | lost contact, flat |
  |---|---|---|---|
  | brass, trace / retrace | 83 % / 85 % | 0.2 % / 0.1 % | 0.1 % / 0.05 % |
  | polymer contact, trace / retrace | 100 % / 98 % | 0 % | 0 % |
  | wire (tapping), trace / retrace | 0.5 % / 0.4 % | 0 % | 0 % |

* **In both contact-mode scans essentially every downhill slope steeper than 10° in a single pass
  is a free-fall ramp, not the surface.** Tapping mode on the wire hardly parachutes.
* The edge profiles (`artifact_edge_profiles.png`) show the classic straight ramp with a flat,
  saturated error signal.
  - Brass: in the retrace, on the pit wall.
  - Wire: on the steepest trench.
* The mean of the two passes still mixes in the bad pass. `ground_truth()` therefore flags these
  pixels as `lost_contact`: 4.7 % of brass, 0.3 % of wire.
* Indirect check, the trace error relative to the mean on downhill vs uphill pixels
  [`downhill_uphill`]: polymer contact +10.2 nm vs +2.8 nm. The asymmetry has the expected sign.

**Scanner nonlinearity at the line ends.**

* Peak X-position nonlinearity [`x_nonlinearity_peak_nm`]: 21 nm (brass), 35 (contact), 9 (FIRE,
  broad), **292 nm (wire)**.
* On the wire, the x step per column collapses over the last 12 columns as the scanner turns
  around. Those columns are flagged as `edge`.

**z scale.**

* The topography channel and the separate z-sensor channel disagree in scale [`z_scale_check`].
  The ratio was bracketed between the forward and the reverse regression.
* Topography per z-sensor unit, start-transient rows excluded, plane-leveled heights (forward /
  reverse regression), and in parentheses fast-axis gradients (forward / reverse):
  - brass 0.732 / 0.746 (0.801 / 0.804), correlation 0.99;
  - polymer broad 0.797 / 0.804 (0.900 / 0.903), correlation 1.00;
  - FIRE fine 0.939 / 0.970 (0.923 / 0.923), correlation 0.98;
  - contact fine 1.04 / 1.17 (0.98 / 0.98), correlation 0.94 (low relief, poorly determined).
* **Canonical statement: the topography channel reads 20-27 % below the z-sensor on brass, about
  20 % on polymer broad (10 % by the gradient estimator) and 3-8 % on FIRE fine.** The independent
  check found 22-24 % (brass) and 20-21 % (broad) (verification.md row 20). Earlier versions of this
  file said "21 %" in one place and "15-20 %" in others, and gave the FIRE ratio as 1.00-1.12; that
  ratio included the start-transient rows.
* Without a calibrated step height we cannot tell which channel is right. If the z-sensor is
  right, true heights are the topography × k with k = 1/ratio: brass k ∈ [1.00, 1.37], broad
  [1.00, 1.25], FIRE fine [1.00, 1.08] (`fimi.calibrate.afm_z_scale_bracket`). The task2 gain
  uncertainty carries half of that range as a ±1σ term.
* **Absolute heights carry this as an unresolved systematic.** Repeatability numbers and
  comparisons within one channel do not.
* The deflection sensitivity flagged as uncalibrated in the metadata does not enter the topography
  channel. It enters only the deflection, error and force channels.

### 3.3 Leveling: what to use, and when line flattening destroys relief

**Definitions.**

* **Leveling:** removing the sample tilt and scanner artifacts from the height map.
* **Plane:** one tilted plane for the whole image.
* **Masked:** fitted only to *background* pixels. Features are excluded by iterative 2.5σ clipping
  of the residual (`robust_background_mask`).
* **Line flattening:** a separate correction for every scan line.
* **Median of differences:** the offset step between neighboring lines is the median of their
  pixel-by-pixel difference. Features that are not elongated along x are ignored, because they
  hardly move the median.

**Schemes in `afm.LEVEL_SCHEMES`:**

* `plane`
* `plane_masked`
* `poly2_masked`
* `poly3_masked`
* `lines_median_diff_masked`: masked plane, then median-of-differences row offsets on background
  pixels only.
* `vendor_line_linear`

**Default.** `lines_median_diff_masked` is the default for `ground_truth()` and the roughness
section. The row offsets are computed once on the mean of the two passes and subtracted from both,
so leveling does not enter trace − retrace. This is tested in
`test_line_leveling_does_not_enter_trace_retrace_difference`.

**Damage done by leveling** [`leveling.leveling_damage`]:

| quantity | plane | plane, masked | poly2, masked | lines, masked | **vendor per-line linear** |
|---|---|---|---|---|---|
| brass pit, deepest pixel (nm) | −418 | −460 | −423 | −415 | **−362** |
| brass, background of the rows through the pit (nm) | +18.5 | −14.5 | +2.6 | 0.0 | **+35.6** |
| polymer broad, raised-box median − low-box median (nm; box definition, see §6.3 and the canonical 260 ± 30 nm) | 173 | 305 | 193 | 313 | **97** |

**When each scheme fails.**

* **Vendor per-line fit.** It lifts every row that crosses the pit by about 36 nm and makes the pit
  45-50 nm shallower. It removes 70-75 % of the polymer broad step (box medians 305 → 97 nm here;
  canonical raw region-median step 260 ± 30 nm).
* **Unmasked plane and polynomials** also distort large features.
* **Plane, masked (−460 nm).** This value is too deep: it includes the start-transient offset at
  row 35.
* **When to use line flattening.** Only with a feature mask. Never on the wire if the aim is the
  height *difference* between its two phases: high and low regions alternate along every line, and
  any per-line fit trades one against the other.
* **Roughness changes with the scheme** (§5). Full-field Sq of polymer broad ranges from 38 nm
  (poly3) to 86 nm (lines masked).

Figure: `leveling_comparison.png`.

---

## 4. Tip-shape limits

**How the tip limits the image.** The image is the surface *dilated* by the tip: every point of the
image is the highest contact between the tip and the surface. Narrow trenches therefore look
shallower and narrower than they are, and narrow bumps look wider.

**Blind tip estimation.** Villarrubia's blind tip estimation derives, from the image itself, the
*bluntest tip consistent with the image*. The real tip can only be sharper. So it gives a guaranteed
lower bound on how deep the tip reached. Settings: 13 × 13 px window; threshold equal to the
single-pass noise. Sensitivity was checked with thresholds of 0 and 3σ.

**Reachable depth vs trench width** [`tip.<scan>`]:

| trench width | brass | polymer contact | FIRE | broad | wire | nominal 35° cone (≈ 45 nm pixels) |
|---|---|---|---|---|---|---|
| 2 px (≈ 0.09 µm) | 3 nm (0–7) | 0 (0–4) | 4 (0–6) | 4 (0–7) | 3 (0–24) | 59 nm |
| 4 px (≈ 0.18 µm) | 16 (7–20) | 7 (0–12) | 16 (12–18) | 25 (19–28) | 64 (22–85) | 122 |
| 6 px (≈ 0.27 µm) | 26 (18–31) | 18 (7–24) | 35 (31–37) | 37 (31–40) | 99 (57–120) | 185 |
| 12 px (≈ 0.53 µm) | 60 (51–64) | 44 (33–50) | 116 (111–118) | 79 (73–82) | 173 (131–194) | 374 |

Brackets give the range for thresholds of 3σ and 0σ. Real pixel sizes: brass 48 nm, polymer 44 nm,
wire 40 nm.

**How to read this table.** The images contain few sharp peaks, so these bounds are weak, much
blunter than the nominal tip. They are not evidence of a blunt tip. They are what the data can
*prove*. In practice:

* **Brass scratches** are 0.12 µm wide (median) and 9 nm deep (§6.1). That is at the scale where
  only a few nm of depth is guaranteed. Treat scratch depths as lower bounds and widths as upper
  bounds.
* **Fraction of pixels flagged as tip-limited:** 1.9 % (brass), 1.3 % (contact), 4.5 % (FIRE),
  2.6 % (broad), 2.9 % (wire). "Tip-limited" means the image minus its erosion by the blind tip
  exceeds 2× the noise; erosion is the tightest reconstruction of the surface possible with that
  tip.
* **Pixels steeper than 45°:** 0.1–0.3 % everywhere except the wire, at 4.4 %. The nominal tip
  sidewall is at 55° (90° − 35°). Above that slope the image shows the tip, not the surface.

**Does the AFM reach the bottom of the brass pit?** Yes, to within about 15 nm.
[`tip.brass_pit`, `tip_and_pit.png`]

* **Depth.**
  - Deepest point of the mean of the two passes: **415 nm**.
  - Outside the 38 start-transient rows: 404 nm.
  - The two passes differ at the bottom: trace −452 nm, retrace −408 nm. The RMS trace − retrace on
    the pit floor is 48 nm.
* **Leveling.** The depth also depends on the scheme: 362–460 nm (§3.3).
* **Geometry.** The pit walls are gentle.
  - The steepest fast-axis wall is 29° (p95 of the 2-D slope 27°). The nominal tip sidewall is 55°.
  - Width at 90 % of the depth: 0.70 µm. The nominal cone needs only 0.06 µm there.
  - Width at half depth: 2.0 µm.
* **Fit test.** Place a tip with its apex on the imaged floor and ask how far the imaged walls hold
  it up (this is the dilation of the image at the deepest pixel).
  - **Nominal 35° cone:** held up 0 nm.
  - **Bluntest admissible tip:** held up 14 nm.
  - So with the nominal tip the bottom is fully reached. With the worst-case tip, at most the last
    14 nm of a V-shaped bottom could be missing.
* **Caveats.**
  - The pit touches the top edge of the frame (rows 0–143), so its area (≥ 25.5 µm²) and volume are
    lower bounds.
  - Its deepest pixel lies in the start transient. Line leveling corrects that transient; the
    404 nm figure avoids it.
  - Parachuting affects one wall in each pass (§3.2). The *walls* are uncertain by up to about 74 nm
    (p95 of the blind-tip erosion correction). The floor is not affected.

---

## 5. Roughness: scale-aware metrics

**Definitions (ISO 25178 areal parameters).** All are computed on the leveled height z, which has
mean 0.

* **Sa:** mean of abs(z).
* **Sq:** RMS of z.
* **Sz:** highest peak to lowest valley.
* **Ssk:** skewness. Negative means pits dominate; positive means peaks dominate.
* **Sku:** kurtosis. 3 for a Gaussian; larger for spiky surfaces.
* **Sdq:** RMS slope.
* **Sdr:** extra surface area relative to the flat projection, in %.

**Uncertainty.** Each value is given as value ± u (sd s).

* **u** = abs(metric(trace) − metric(retrace))/2. This is measurement repeatability.
* **sd** = standard deviation over the four quadrants. This is spatial variability, not an error of
  the full-field value.

**Preparation.** Rows of the start transient and columns lost to alignment were removed. Leveling:
masked plane plus masked line offsets. "Background" excludes the masked features: the pit,
particles, domains and the raised region.

[`roughness.<scan>.full_field`, `.background_only`]

| scan | Sa (nm) | Sq (nm) | Sz (nm) | Ssk | Sku | Sdq (°) | Sdr (%) |
|---|---|---|---|---|---|---|---|
| brass, full | 13.7 ± 1.0 (sd 11.5) | 35.2 ± 1.7 (21.5) | 499 ± 30 | −6.9 ± 0.1 | 59 ± 0.6 | 4.8 ± 0.6 | 0.35 ± 0.06 |
| brass, background | 6.2 ± 0.8 (0.6) | 7.7 ± 1.0 (0.7) | 39 ± 9 | −0.14 ± 0.11 | 2.7 ± 0.1 | 3.7 ± 0.2 | 0.21 ± 0.02 |
| polymer contact, full | 6.6 ± 0.1 (2.3) | 11.9 ± 0.2 (5.2) | 217 ± 4 | 2.6 ± 0.8 | 27 ± 4 | 4.2 ± 0.2 | 0.26 ± 0.03 |
| polymer contact, background | 3.5 ± 0.03 (0.3) | 4.4 ± 0.1 (0.3) | 22 ± 12 | 0.2 ± 0.9 | 2.7 ± 0.9 | 2.3 ± 0.2 | 0.08 ± 0.02 |
| polymer FIRE, full | 8.9 ± 0.1 (4.3) | 19.5 ± 0.1 (9.8) | 373 ± 2 | 6.0 ± 0.1 | 58 ± 2 | 6.6 ± 0.01 | 0.60 ± 0.00 |
| polymer FIRE, background | 2.7 ± 0.2 (0.5) | 3.4 ± 0.2 (0.6) | 16 ± 0.7 | −0.1 ± 0.1 | 2.7 ± 0.1 | 2.4 ± 0.01 | 0.08 ± 0.00 |
| polymer broad, full | 53.1 ± 0.2 (20.6) | 85.8 ± 0.1 (26.4) | 555 ± 6 | 2.8 ± 0.03 | 10.1 ± 0.2 | 6.3 ± 0.01 | 0.57 ± 0.00 |
| polymer broad, background | 9.2 ± 0.2 (1.8) | 11.4 ± 0.1 (1.9) | 62 ± 1 | 0.5 ± 0.1 | 2.7 ± 0.2 | 5.2 ± 0.03 | 0.41 ± 0.01 |
| wire, full | 86.5 ± 2.8 (9.6) | 104.6 ± 3.6 (11.3) | 808 ± 12 | −1.0 ± 0.02 | 3.8 ± 0.02 | 23.8 ± 0.4 | 7.9 ± 0.2 |

For the wire, the local Sq in 1 µm windows is 14.2 nm on the high plateaus and 44.7 nm in the low
network [`segmentation.wire_20um.height_classes`]. Its "background" mask is not meaningful.

**Roughness depends on the window** [`sq_vs_window_plane_per_tile`; median Sq over non-overlapping
tiles, each tile plane-leveled; `roughness_scale.png`, right panel]:

| tile side | brass | polymer contact | FIRE | broad | wire |
|---|---|---|---|---|---|
| ≈ 0.25 µm | 1.6 nm | 0.6 | 0.9 | 1.4 | 5.5 |
| ≈ 1 µm | 3.4 | 3.2 | 2.0 | 4.6 | 29.7 |
| ≈ 4 µm | 4.8 | 6.2 | 9.5 | 11.3 | 71.5 |
| ≈ 16 µm | 42.4 (includes the pit) | 9.3 | 17.6 | 46.4 | 97.6 |

* An Sq value without its window and leveling is not meaningful.
* At 0.25 µm, the polymer and brass values approach the instrument's short-wavelength noise of
  1–2 nm (§2.1). They are upper bounds on real roughness at that scale.
* The 16–84 % spread across tiles is large; it is stored in `Sq_p16_p84_nm`. Local Sq maps at 0.5,
  1, 2 and 5 µm are in `localSq_<scan>_<w>um.npy` and `local_roughness_<scan>.png`.

**Full-field Sq depends on leveling** [`by_leveling_full_field`]:

| scan | Sq range across the six schemes |
|---|---|
| brass | 31.9–39.0 nm |
| polymer contact | 11.3–14.2 |
| FIRE | 18.8–21.9 |
| broad | 38.0–85.8 |
| wire | 98.8–111.4 |

**Correlation length.** The correlation length is the distance over which heights stay correlated.
It comes from two functions computed along the fast axis:

* **HHCF:** the mean squared height difference at a lateral separation r. It was fitted with
  2σ²(1 − exp(−(r/ξ)^(2α))), where ξ is the correlation length and α the roughness exponent.
* **ACF:** the autocorrelation function. Its 1/e length is given as a second measure.

| scan | ξ (µm) | α | ACF 1/e length (µm) |
|---|---|---|---|
| polymer contact | 0.43 ± 0.04 | 1.0 (at the bound) | 0.41 |
| FIRE | 0.47 ± 0.001 | 0.89 | 0.45 |
| wire | 1.27 ± 0.10 | 0.70 | 1.24 |
| brass | 2.9 | 0.75 | 1.89 |
| broad | 11.4 ± 0.7 | 0.69 | 3.35 |

* Brass ξ is dominated by the pit.
* Broad ξ is more than half the field and is not reliable.
* Radially averaged PSDs, normalized so that their integral equals the mean square height, are in
  `psd_<scan>.npy` (k in 1/µm, C in µm⁴).

---

## 6. AFM-only segmentation

### 6.1 Brass (`seg_brass.png`, labels in `seg_brass_labels.npy`)

[`segmentation.brass`]

**Pit (or recessed / pulled-out inclusion).**

* Method: hysteresis threshold, with a core deeper than 150 nm grown out to −40 nm, on the
  line-leveled map.
* Result: one object. Depth 415 nm. Area ≥ 24.8 µm², axes ≥ 7.8 × 4.6 µm, oriented −37°. It is
  truncated by the frame edge. Volume ≥ 3.9 µm³.
* No other depressions deeper than 60 nm.

**Scratches.**

* Method: Sato valley filter; components more than 0.8 µm long with eccentricity above 0.97.
* Result: 38 segments, 60 µm total length, 1.3 % of the area.
  - Depth (median along each segment): median 9.3 nm (p10–p90 8.2–11.2).
  - Maximum depth: median 14.5 nm.
  - Width: median 0.12 µm (p10–p90 0.09–0.17).
  - Length: median 1.06 µm.
* Orientations fall into two families 75–90° apart (`orientation_hist_deg`).
* These widths are where the guaranteed tip reach is only 3–16 nm (§4). Depths are lower bounds.

**Protrusions.**

* Method: height above a 1 µm rolling background > max(8 nm, 4σ).
* Result: 30 protrusions (16 more in or near the pit were excluded).
  - Size: median equivalent diameter 0.35 µm.
  - Height: median maximum 37 nm (p10–p90 26–90).

**Two-level test (a polishing step between two brass phases).**

* Method: pit, scratches, protrusions and transient rows removed; cubic leveling. A
  two-component Gaussian mixture fitted to the remaining height distribution, raw and smoothed over
  0.3 µm.
* Result: the distribution is unimodal (right panel). The best two-component split puts the means
  only 2.9 nm apart, with component widths of 3.8–6.5 nm. The "upper" class breaks into 22
  fragments instead of forming coherent regions.
* **No second polishing level of more than about 3 nm is detectable in this field.**
* Note: BIC always prefers more components on large non-Gaussian samples, so the BIC value alone
  says nothing.

### 6.2 Polymer, fine field (FIRE; `seg_polymer_fine.png`, labels in `seg_polymer_fine_labels.npy`)

[`segmentation.polymer_fine`]

**Mechanical segmentation.** Otsu threshold on log10 FIRE stiffness, at log10 = 4.43 (in nN/µm):

* **67 soft regions**, 9.6 % of the area.
* Equivalent diameter: median 0.90 µm (p10–p90 0.48–1.28).

**Classified by topography** (core height above a 3 µm rolling background):

* 40 raised, median height **25 nm** (p10–p90 14–35);
* 23 containing parts more than 60 nm high;
* 4 flat;
* 0 depressed.

**Topography alone.**

* Method: rolling-ball background, de-biased so it passes through the noise mode, threshold 6.5 nm.
* Results:
  - **41 protruding domains** (≤ 60 nm): equivalent diameter median 1.07 µm (0.41–1.50), maximum
    height median 31 nm (14–43), mean height median 16 nm.
  - **16 tall objects** (> 60 nm): maximum height median 146 nm (75–279).
  - **21 round depressions**: median diameter 0.85 µm, depth median 23 nm.
* The depressions have matrix-like stiffness (log10 4.73 vs matrix 4.74) and matrix-like adhesion
  (375 vs 380 nN). They are holes or dimples *in the matrix material*, not the soft phase.

**Overlap between stiffness and topography** [`overlap`]:

* 96.6 % of soft pixels lie inside raised topography objects.
* Dice 0.60. Topography objects also include halos around the tall particles.
* 47 objects matched within 0.3 µm.
* Centroid offset (dy, dx) = (−0.013, −0.009) µm, scatter 0.06 / 0.04 µm. The FIRE channels are
  co-registered with the topography to better than one pixel.

**Mechanical contrast**, domain cores (41 protruding domains) vs matrix [`contrast`]:

| | trace | retrace | per-domain median (p10–p90) | 95 % bootstrap CI of the median |
|---|---|---|---|---|
| stiffness ratio | 0.327 | 0.328 | 0.35 (0.27–0.54) | 0.32–0.40 |
| adhesion ratio | 0.57 | 0.60 | 0.60 (0.46–0.76) | 0.56–0.66 |

* Matrix: apparent stiffness 54.7 N/m, adhesion 380 nN.
* Domain cores: 17.8 N/m and 222 nN.
* The tall objects are also soft (log10 4.31) and have low adhesion (157 nN).

**Caveats on these values.**

* Uncalibrated. The matrix's apparent contact stiffness is 4.6× the lever's nominal 11.8 N/m.
  When the sample is much stiffer than the lever, the lever does most of the bending. The
  stiffness ratio is then compressed toward 1, and real contrast is larger than measured.
* The absolute values also depend on the uncalibrated deflection sensitivity, the tip radius,
  the load and the local slope.

**PS vs LDPE: undetermined.**

* The film is labeled "LDE-PS". Textbook Young's moduli: about 3 GPa for glassy PS, about
  0.1–0.3 GPa for LDPE.
* What fits LDPE-rich domains in a PS-rich matrix:
  - The minority, round domains are about 3× softer.
  - In contact mode they are flush with the surface (median 2 nm), but in FIRE they protrude by
    17 nm on the same 41 domains (§7). The higher, continuous contact-mode load compresses them
    more.
* What conflicts with it: the domains are also **less** adhesive (0.6× the matrix). [Zhang2021],
  measuring the Bruker PS/LDPE kit with calibrated PeakForce QNM, reports LDPE as the *more*
  adhesive phase (literature.md §5.2). An earlier version of this file counted the low adhesion as
  support for LDPE-rich domains; it is evidence against, or at best not evidence (verification.md
  row 22). Adhesion on uncalibrated FIRE data also depends on tip contamination and contact
  geometry, so this conflict does not decide the assignment the other way either.
* Conclusion: the soft-phase identity is **not assigned**. Stiffness points to LDPE, adhesion points
  away from it.
* What this does not show in any case: chemical identity. Contrast in stiffness and adhesion can also
  come from crystallinity, molecular weight, surface contamination or contact geometry.
* What would confirm it:
  - calibrated nanomechanics: calibrated deflection sensitivity and spring constant, a stiffer lever
    and a tip-radius reference, with PS and LDPE reference films;
  - selective dissolution, for example a short room-temperature THF rinse that removes PS but not
    LDPE, then re-imaging the same area;
  - chemical mapping such as AFM-IR, or Raman (PS aromatic bands near 1000 and 1600 cm⁻¹).
* EDS cannot separate the two: both are C and H.

**Stiffness banding.**

* A periodic modulation is present in the matrix stiffness.
  - Fine field: period 1.84 µm, wave vector along x.
  - Broad field: period 5.34 µm at −14°.
* The banding is the same in both passes: band-pass correlation 0.97 (fine) and 0.98 (broad).
* It anticorrelates with band-passed topography: −0.72 and −0.53.
* It is not a set of straight stripes locked to the scan line: the column profiles of the two frame
  halves correlate only 0.26 and −0.36.
* Interpretation: this fits sample structure, such as banded spherulites of the semicrystalline
  component or surface undulation. It also fits a coupling of topography into stiffness.
* Unresolved. Polarized optical microscopy, or rescanning at 90°, would decide.

### 6.3 Polymer, broad field (`seg_polymer_broad.png`, mask in `seg_polymer_broad_raised_region.npy`)

[`segmentation.polymer_broad`]

**Raised region (the "large boundary").**

* Method: two-class GMM threshold on height, largest component, holes filled.
* Result: lower-left corner, **10.5 %** of the field.

**Step height.**

* Median inside minus median outside (eroded 10 px), each pass plane-leveled on the low region:
  **255 ± 2 nm**. The ± is trace vs retrace.
* The raised region is not flat: interquartile range 170–308 nm.
* Its brightest part sits 305–313 nm above the low region under masked leveling (§3.3).

**Boundary.**

* Length 15.5 µm.
* Slopes at the edge: median 4.9°, p95 79°. The steep parts carry the tip/feedback caveats.

**Mechanics, raised region vs outside.**

* Stiffness ratio 0.81 (95 % CI 0.80–0.81).
* Adhesion ratio 0.82 (0.81–0.82).
* The raised region is slightly softer and less adhesive.

**Mechanical and topographic boundaries differ.** The low-adhesion region (Otsu) covers 24 % of the
field, extends from the raised region along the central channel, and overlaps the topographic region
with Dice 0.61 only (`adhesion_region_vs_topography_region`).

### 6.4 Wire (`seg_wire.png`, mask in `seg_wire_high_region.npy`)

[`segmentation.wire_20um`]

**Height classes.**

* Method: two-component GMM on height smoothed over 0.15 µm.
* Result: **high plateaus cover 63 %**.
* **Relief high − low: 221 ± 4 nm** (± is trace vs retrace).
* Local Sq at 1 µm: 14.2 nm on the plateaus, 44.7 nm in the low network. The low network is
  granular and rough; the plateaus are smooth with straight scratch-like lines.

**Pattern at the filament scale.**

* The plateaus split, by watershed, into **34 units** of median equivalent diameter **3.0 µm**
  (p10–p90 2.5–4.0).
* ACF 1/e length: 1.24 µm.

**Which phase is hard?** The AFM cannot decide; two readings fit the data.

* (a) Polishing relief usually leaves the harder phase standing proud. On that reading the plateaus
  are the hard phase.
* (b) Smooth plateaus carrying scratches look like a ductile phase (Cu or bronze). A granular, rough
  low network looks like a fine-grained brittle intermetallic.
* EDS on the registered field (Nb and Sn vs Cu) will decide.

**Phase channel.**

* Wrapping:
  - The exported retrace runs −3.13 to +3.12 rad. Three pixels are wrapped past −π.
  - Unwrapped, the range is −3.22 to −1.91 rad.
  - The trace (native, processed) was unwrapped the same way, and the two were averaged.
* Phase per height class:
  - Overall medians: −2.698 rad (high) vs −2.613 rad (low).
  - **On flat pixels (slope < 5°): −2.709 vs −2.696 rad, a difference of only 0.013 rad.**
* Phase correlates with slope magnitude (r = 0.51) and with height (−0.34).
* The trace − retrace phase RMS is 0.235 rad.
* **Conclusion: the phase contrast between the classes is mostly topographic crosstalk.** On flat
  ground the phase does not separate the two phases at this precision.
* Unexplained: the leftmost 2.5 µm of columns read 0.095 rad higher, in both passes (+0.11 trace,
  +0.07 retrace).

---

## 7. Polymer FIRE vs contact-mode topography (independent repeatability)

[`repeat.polymer_contact_vs_fire`, `segmentation.polymer_fine.domain_height_contact_vs_fire`,
`fire_to_contact_similarity_on_registered_grid`; `repeat_independent_scans.png`]

**Registration.** Both scans were line-leveled on masked background and registered by
translation.

* Offset (dy, dx) = **(−0.036, −0.044) µm**. The nominal stage offset is dy = +0.011 µm.
* A similarity transform fitted to 34 matched objects: scale 0.9987, rotation 0.41°, residual
  0.21 µm RMS.

**Height agreement.**

* RMS difference on background: **5.2 nm**. This is comparable to the within-scan figures (FIRE
  4.6 nm, contact 13.2 nm), and is the second, independent repeatability number.
* Over the whole field: 14.4 nm.

**Domains.** On the domains the two modes disagree systematically, not randomly. Core heights above
a 3 µm background, n = 41:

* FIRE 17.4 nm, contact 2.0 nm (medians);
* FIRE − contact 18.3 nm (p10–p90 6.8–26.0).
* With the independent check's definition (Otsu-stiffness domains with p95 ≤ 60 nm, n = 34), FIRE
  core median 27.5 nm, p95 32.5 nm; contact core −5 nm, p95 7.8 nm; FIRE − contact 25-33 nm
  (verification.md row 21). **Stated as a range: contact mode shows the domains 18-33 nm lower than
  FIRE.**

**Consequence.** **Polymer heights depend on the load at the level of tens of nm.** The domain height
is not a pure geometric quantity. Use FIRE, the lower and intermittent load, as the reference
(`ground_truth('polymer', 'fine')` does). Treat 18-33 nm as the method dependence of soft-domain
heights.

---

## 8. `ground_truth()`: for scoring BSD height and picking roughness regions

```python
from fimi.afm import ground_truth, REASON_BITS
gt = ground_truth("brass", "main")      # also ("polymer","fine") [FIRE; source="afm" for contact],
                                        #      ("polymer","broad"), ("wire","20um")
gt.height        # (500, 500) float64, µm. Leveled mean of the aligned trace and retrace; background median 0
gt.uncertainty   # (500, 500) float64, µm, 1 sigma = sqrt((local RMS of d / 2)^2 + u_tip^2); no z-scale term
gt.valid         # (500, 500) bool: no reason bit set
gt.reasons       # (500, 500) uint8 bitmask, legend in gt.reason_bits:
                 #  1 edge (alignment margin or scanner-turnaround column)   2 disagree (|d| > 4 sigma)
                 #  4 steep (> 45 deg)   8 tip_limited (image - erosion > 2 x noise)
                 # 16 line_artifact (start-transient rows, rows with abnormal d)
                 # 32 parachute_zone (3 px downstream of a drop > 30 deg)
                 # 64 lost_contact (error signal at the free-cantilever value)
gt.pixel_um      # (dx, dy) µm
gt.extent        # (x0, x1, y0, y1) nominal stage µm; row 0 = y0 = first line, column 0 = x0
gt.source, gt.info   # info: noise numbers, alignment, tip estimate, reason fractions, valid fraction
```

[`ground_truth.<field>`; `gt_<field>_{height_um,uncertainty_um,reasons}.npy`; `ground_truth.png`]

| field | valid fraction | median uncertainty | p95 uncertainty | largest invalid reasons |
|---|---|---|---|---|
| brass/main | 0.84 | 2.3 nm | 9.0 nm | line_artifact 12 % (start transient), lost_contact 4.7 % |
| polymer/fine (FIRE) | 0.93 | 1.4 nm | 4.5 nm | tip_limited 4.0 %, line_artifact 2.6 % |
| polymer/broad | 0.90 | 1.7 nm | 7.4 nm | line_artifact 5.6 %, tip_limited 2.4 % |
| wire/20um | 0.82 | 14.0 nm | 38.0 nm | parachute_zone 12 %, steep 4.2 % |

**Notes.**

* Each call takes about 5 s.
* `ground_truth('wire', '60um')` raises `ValueError` (§3.1). For the 60 µm field, use the 20 µm map
  placed at offset (24.19, 37.08) µm and scale 1/3.
* The uncertainty does not include the z-scale question (§3.2: topography reads 20-27 % below the
  z-sensor on brass, about 20 % on broad, 3-8 % on FIRE fine). For a BSD-vs-height *correlation*
  it does not matter. For an absolute *slope* it does.
* For regions in which to measure roughness, the safest places are `valid` pixels away from edges:
  the brass background, the polymer matrix, and the polymer broad low region. The wire's flat
  plateau interiors are acceptable if the ±16 nm mean uncertainty is acceptable.

---

## 9. Where AFM height should not be trusted

1. **Downhill walls in contact mode** (brass, polymer contact). In a single pass the tip is off the
   surface. Use the mean, and expect wall errors of tens of nm.
2. **The first 0.3–1.8 µm of rows** of every frame (start transient).
3. **Wire heights at the ~30 nm level over long distances.** There is direction-dependent creep.
   Use the trace/retrace mean, which repeats between scans to 12.9 nm.
4. **The last quarter of the contact-mode polymer frame.** The feedback rings.
5. **Anything narrower than about 0.2 µm.** Scratch widths and depths, and gaps between tall
   particles, are tip-limited in the worst case.
6. **Absolute z scale.** The two z channels disagree by 20-27 % (brass), about 20 % (broad) and 3-8 %
   (FIRE fine) (§3.2).
7. **Soft-phase heights.** These depend on the load (FIRE vs contact differ by 18-33 nm, §7).
   **Absolute FIRE stiffness and adhesion** are uncalibrated; ratios are more robust, but are
   compressed.
8. **Single exported passes**, such as the wire retrace. They carry half the lateral lag (40–180 nm)
   and all of the direction-dependent error. The vendor per-line leveling distorts the relief.

## 10. Open questions

* Which z channel is correctly scaled? A step-height standard imaged in the same session would
  settle it.
* Is the polymer stiffness banding sample structure or crosstalk? Polarized light microscopy, or
  rescanning at 90°, would settle it.
* Which wire phase is the harder one? EDS on the registered field would settle it.
* What degraded the contact-mode polymer frame late in the scan: tip contamination or the sample?

---

## Glossary

* **Adhesion (FIRE):** the pull-off force when the tip is withdrawn from the surface; uncalibrated
  here.
* **AFM (atomic force microscope):** scans a sharp tip on a cantilever over a surface and records
  the height.
* **Blind tip estimation:** derives from the image itself the bluntest tip that could have produced
  it, which gives a guaranteed lower bound on the tip's reach.
* **Contact mode:** the tip is dragged in contact, with constant cantilever deflection.
* **Creep / hysteresis:** the piezo's slow drift after a move, and its direction-dependent response.
* **Deflection sensitivity:** converts the measured deflection signal into nm of cantilever
  bending.
* **Dilation / erosion:** the image is the surface dilated by the tip; erosion is the best possible
  reconstruction of the surface.
* **Error signal:** the difference between the setpoint and the measured deflection or amplitude.
  It stays near zero while the feedback keeps up.
* **Fast / slow axis:** the direction of a scan line / the direction in which lines step.
* **Feedback (P / I gains):** the controller that moves z to hold the setpoint. Gains that are too
  low make it lag; gains that are too high make it ring.
* **FIRE:** Quantum Design's force-curve mapping mode. It records height, stiffness and adhesion at
  every pixel.
* **HHCF / ACF / PSD:** the height-height correlation function, the autocorrelation function and
  the power spectral density. Each describes roughness as a function of lateral scale.
* **Leveling / line flattening:** removing tilt or bow / removing a separate offset or line from
  each scan line.
* **Median of differences:** a line-flattening method that uses the median step between
  neighboring lines, so that it ignores compact features.
* **Parachuting:** on a downhill edge the tip falls off the surface faster than the feedback can
  follow. The image shows a straight ramp.
* **Phase (tapping):** the lag of the cantilever oscillation behind the drive. It mixes material
  dissipation with slope.
* **Piezo / z scanner:** the actuator that moves the sample in x, y and z.
* **Sa, Sq, Sz, Ssk, Sku, Sdq, Sdr:** ISO 25178 areal roughness parameters (§5).
* **Setpoint:** the deflection (contact) or amplitude (tapping) that the feedback holds constant.
* **Stiffness (FIRE):** the slope of force vs indentation from each force curve; uncalibrated here.
* **Tapping mode:** the cantilever oscillates near resonance and touches the surface once per
  cycle; feedback holds the amplitude.
* **Trace / retrace:** the forward and backward pass of every scan line.
