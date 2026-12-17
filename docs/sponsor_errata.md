# Notes on the FusionScope hackathon data package

For the maintainers of the brass, polymer and superconducting-wire packages dated 2026-12-02.

Thank you for a rich and carefully documented dataset. While registering every channel against
every other, we found the points below. Each one lists what we observed, the evidence and how to
reproduce it, the likely cause where we can tell, and a suggested fix. Points 4 and 6 are the two
we believe are errors. Point 3 is a processing step the sidecars record but whose effect on feature
depths is not described. Points 1, 2, 5 and 7 are caveats your README and metadata already state;
we include them only to give a measured size. Commands assume this
repository with the package unpacked under `data/qd/` (see the README). Paths in the package are
given relative to each sample's `data/<Sample>/` folder.

## 1. Stage coordinates disagree between instruments by up to 20 µm

**Observed.** Channels placed by their saved stage coordinates do not overlap. The brass AFM scan
lies 12.0 µm from its nominal position on the SE image. Other offsets: brass EDS 4.6 µm, polymer
fine SE 15 kV 8.8 µm, FIRE 5.3 µm, contact AFM 5.1 µm, polymer broad AFM 2.4 µm, wire EDS 1.6 µm,
and the wire "20 µm" AFM file 19.5 µm.

**Evidence.** Masked cross-correlation on tiles, with the model chosen by spatial hold-out. The 1σ
error budget per pair is 0.02-0.35 µm, and 0.58 µm for brass EDS. The brass AFM needs an affine with
scale errors of 1.75 % and 0.55 % and a shear of −0.029, not only a shift. Reproduce with
`.venv/bin/python -I scripts/run_registration.py`; results in `outputs/registration/transforms.json`,
overlays in `outputs/registration/*_overlay.png`; independent check `scripts/verify/v_registration.py`.

**Likely cause.** The SEM, EDS and AFM record positions in their own frames, without a shared
offset calibration in the exported metadata.

**Suggested fix.** Publish a measured transform per channel (for example from a fiducial or an
image-based registration), with its uncertainty. Until then, state in the README that nominal
coordinates can be off by up to 20 µm.

## 2. The vendor brass AFM-on-SE overlay is about 2.3 µm off

**Observed.** `SEM_BSD_AFM/afm_height_trace_processed_feature_aligned_to_sem.npy` places the AFM
(2.12, 0.83) µm away from the measured registration at its own anchor point, 2.28 µm in total.

**Evidence.** The metadata anchor maps AFM pixel (280, 70) to SE pixel (360, 270), a shift of
(8.434, −5.480) µm. The measured transform gives (10.555, −6.306) µm at the same point, with a 1σ
budget of 0.08 µm. The verification pass found (−2.10, +0.88) µm by its own method. Figure 1a of the
write-up shows both placements; `outputs/registration/brass_afm_trace_to_se_zoom.png` shows the
contours.

**Likely cause.** One landmark pair, which may not mark the same physical point in the two images,
and a translation model that cannot carry the measured scale and shear.

**Suggested fix.** Derive the overlay from many tiles or landmarks and report a residual. Our
transform is in `transforms.json` under `pairs.brass.afm_trace_to_se`.

## 3. The "processed" AFM channels remove real relief

**Observed.** Every "processed" AFM channel equals the raw pass minus a straight line fitted to each
scan line over all pixels ("Detrend Mode 1, order 1"). On rows that cross a deep feature, the fit
lifts the whole row.

**Evidence.** The detrend reproduces the processed files from the raw passes to ≤ 3e-6 nm. Brass
(`afm_height_trace_processed.tif` vs `afm_height_trace_acquired.tif`): the pit is about 0.41 µm deep in
raw topography data (0.36-0.46 µm across the two passes and leveling choices); processing removes 45-50 nm of it and lifts rows through the pit by about 36 nm. Polymer
broad (`broad_area/SEM_BSD_AFM/afm_topography_trace.tif`): the raised-region step is 260 ± 30 nm in
the raw passes from the native container, against 68-77 nm in the export, a loss of 70-75 %.
Reproduce with `.venv/bin/python -I scripts/run_afm.py` (`outputs/afm/`); check with
`scripts/verify/v_afm.py`.

**Likely cause.** Per-line leveling without masking, a common default that is safe on flat
samples and not on samples with features of hundreds of nanometers.

**Suggested fix.** Export the raw trace and retrace for every scan (the polymer broad export has
only processed channels), and use masked or plane leveling for the processed channels. Name the
leveling method in each sidecar file.

## 4. The two wire AFM files show the same 20 µm area

**Observed.** `AFM_SEM_EDS/afm_topography_retrace_60um_500px.tif` is not a 60 µm scan. It is the
20 µm Region 3 raw retrace with a plane removed, stored with a 60 µm extent.

**Evidence.** Against the native raw retrace: correlation 0.999999, RMS difference 0.13 nm.
Registered against the SE image, the file needs a scale of 0.333. The "20 µm" file
(`afm_topography_retrace_20um_500px.tif`) sits 19.5 µm from its nominal position. Reproduce with
`scripts/run_afm.py` (`provenance.wire_60um_identity` in `outputs/afm/summary.json`) and
`scripts/run_registration.py`.

**Likely cause.** An export that took the extent from the 60 µm SE field instead of the AFM scan.

**Suggested fix.** Correct the extent in the sidecar to 20 µm, or replace the file with the intended
60 µm scan if one exists. Check the stage origin of the 20 µm file.

## 5. The brass EDS element maps are L-line maps

**Observed.** `EDS/eds_Cu_element_map.tif` and `eds_Zn_element_map.tif` follow the Cu L and Zn L
lines (near 0.93 and 1.01 keV), not the K lines.

**Evidence.** Fitted from the spectral cube, our Cu L map correlates with the vendor Cu map at
r 0.99 and our Cu K map at r 0.74. For Zn the values are 0.99 and 0.74. The difference matters at
the inclusion: the Cu L yield there drops to 0.76 of the surroundings, the Cu K yield only to 0.94,
because soft X-rays are absorbed more along the exit path through the rim of the pit. Zn L also
lies above the Cu L3 edge, so a Zn fraction from L lines is not linear in composition. Reproduce with
`.venv/bin/python -I scripts/run_eds.py` (`outputs/eds/`); check with `scripts/verify/eds_brass.py`.

**Likely cause.** The L lines give more counts, which may be why the mapping software chose them.

**Suggested fix.** Name the line in each map's sidecar, and provide K-line maps as well. The K lines
are less sensitive to topography and absorption.

## 6. The polymer element maps do not show their elements

**Observed.** None of the auto-identified maps in `fine_area/EDS/element_map_*.tif` shows the
element it is named for.

**Evidence.** The "Al" map tracks the Si K peak (r 0.98 against a Si K net map from the cube). The
"Si" map does not (r ≈ −0.02). The N, Ne, Mg, Sc, Fe, Co, Ni, Zn, Rh and Xe maps are noise.
Carbon and oxygen are present in the spectrum (C K about 1 count per pixel) but have no map.
Reproduce with `scripts/run_eds.py`; check with `scripts/verify/eds_polymer.py` and
`eds_polymer_cwindow.py`.

**Likely cause.** Automatic peak identification assigned the strong Si K peak from the substrate to
Al and matched noise to other elements.

**Suggested fix.** Replace the auto-identified set with maps for Si K, C K and O K, with the energy
windows stated, and flag maps with too few counts to interpret.

## 7. The vendor BSD height is in model units, not micrometers

**Observed.** The BSD height channels (`SEM_BSD_AFM/height_shape_from_shading_processed.tif` for
brass, `bsd_height_*.tif` for polymer) carry the unit "µm", but they differ from AFM height by a
factor that depends on the field.

**Evidence.** Each vendor height equals a Frankot-Chellappa integral of the quadrant difference,
scaled by a Lambertian geometric factor, plus a quadratic (r 0.99999, 0.998 and 0.99997 for brass,
polymer fine and polymer broad). Against AFM in the 0.5-8 µm band the vendor height needs a factor
of 0.78 on brass, 1.78 on polymer fine and 0.50 on polymer broad. Reproduce with `scripts/run_bsd.py`
and `scripts/run_task2.py` (`vendor_factor` in `outputs/task2/parts/q3.json`); check with
`scripts/verify/v_bsd_vendor.py`.

**Likely cause.** The conversion from detector signal to slope depends on the sample and beam
conditions, and the model uses one fixed factor.

**Suggested fix.** Label the unit as model units and say that a per-sample calibration against AFM
is needed for absolute heights.

## Smaller notes

- **Quadrant names.** The opposite detector pairs are NW/NE and SW/SE (integrability error 0.02,
  0.04 and 0.33 for this pairing, against 0.26, 0.28 and 0.41 for NE/SW and NW/SE). The vendor's own
  azimuth table (NW 45°, NE 225°, SW 135°, SE 315°) agrees; only the names suggest a compass
  layout. A sentence in the README would prevent the mistake.
- **AFM z-scale.** The topography channel reads 20-27 % below the z-sensor channel on brass and
  polymer broad, and 3-8 % below on the polymer fine FIRE scan. If the topography channel is the
  calibrated one, a note saying so would help users choose.

We are happy to share code or numbers for any of these points.
