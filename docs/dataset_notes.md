# Dataset notes: Quantum Design FusionScope package (problem 1.22)

Working notes on what is in `data/qd/` and how to read it. The package is the sponsor's
"internal review package, not a public release": **`data/` is gitignored and must stay out of the
repository.** Use `fimi.io.load_sample(name)`; do not hard-code paths.

The task statement is `data/qd/brass/FusionScope_Hackathon_Brass_Dataset_20261202/Challenge_Summary.md`
(same file in each sample folder); the per-sample `README.md` next to it lists files and caveats.
`outputs/manifest.csv` lists every array with shape, range and NaN fraction.

## The four tasks and how they are judged

1. Explain the contrast: is a feature compositional, topographic, or both?
2. Predict surface geometry from the four BSD quadrant signals; compare with AFM and with the saved
   BSD reconstruction.
3. From a natural-language request (example: "Find Cu-rich regions with notable surface relief and
   recommend where to measure roughness"), find the features, rank them, recommend measurements.
4. Transfer the workflow across brass, polymer and wire; say which signals support each conclusion
   and how confidence changes across channels and scales.

Judged on: feature detection/segmentation, EDS-supported material classification, agreement of
predicted geometry with AFM, cross-modal reasoning, efficiency of the recommended measurement plan,
stated evidence and uncertainty.

## Channels (keys as returned by `load_sample`)

| sample / field | channels | grid | pixel |
|---|---|---|---|
| brass `main` | `se`, `bsd_ne/nw/se/sw`, `bsd_comp`, `bsd_height` (vendor shape-from-shading, um) | 1000² | 27.9 nm, 27.87 um field |
| brass `main` | `afm_trace`, `afm_retrace` (processed, um), `*_raw` (acquired) | 500² | 48.1 nm, 24.0 um field |
| brass `main` | `eds_Cu`, `eds_Zn` maps; spectral cube 90x90x2048 (`Sample.eds_cube()`), 10 eV/bin, 0-20.5 keV | 90² | 449 nm, 40 um field |
| brass `survey` | `se` only, different location | 1000² | 30 nm |
| polymer `fine` | `sem_se_7p5kV`, `sem_se_15kV`, `bsd_ne/nw/se/sw`, `bsd_composition`, `bsd_height_shape_from_shading` | 1000² | 40 nm, 40 um field |
| polymer `fine` | `afm_topography_*`, `fire_topography_*`, `fire_stiffness_*` (nN/um), `fire_adhesion_*` (nN), `fire_error_*` | 500² | 44 nm, 22 um field |
| polymer `fine` | `eds_<El>` vendor maps (auto-identified, mostly noise); spectral cube 90x90x2048, 0.5 s/pixel, 15 kV | 90² | 449 nm |
| polymer `broad` | `sem_se`, BSD quadrants, `bsd_composition`, `bsd_height`, AFM topography, FIRE stiffness/adhesion | 1000² / 500² | 34 nm / 44 nm |
| wire `60um` | `se` (4000², 15 nm), `eds_Cu/Nb/Sn/Ta` (1000², normalized 0-1), `afm_topography_retrace` (500², 120 nm) | | 60 um field |
| wire `20um` | `afm_topography_retrace`, `afm_phase_retrace` (rad) nested in the 60 um field | 500² | 40 nm |
| wire `700um` | `se`, `eds_Al/C/Cu/N/Nb/O/Si/Sn`: a separate experiment, not registrable to the 60 um field | 1000² | 0.70 um |

No BSD quadrants and no spectral cube exist for the wire. `composition_raw` and
`height_shape_from_shading_raw` for brass are all-NaN (use the `_processed` versions, which the
loader does). BSD channels have a few NaN pixels (0.2-0.5 %).

## Coordinates

Each channel carries `extent = (x0, x1, y0, y1)` in um from the saved stage/scan coordinates:
x0,y0 is the first column/row, x1,y1 the last, image origin upper-left, no rotation.

**Stage coordinates are nominal and wrong by micrometers for every cross-instrument pair.** Do not
compare channels pixelwise with `fimi.io.resample` at zero shift. Use the measured transforms:

```python
from fimi.registration import registered
afm_on_se = registered(s["main/afm_trace"], s["main/se"], s)   # NaN outside the AFM footprint
```

Measured offsets from nominal (details, uncertainties and grades in `docs/findings/registration.md`
and `outputs/registration/transforms.json`):

| pair | offset from nominal | 1-sigma budget | grade |
|---|---|---|---|
| brass AFM -> SE | 12.0 um (affine: x scale +1.75 %, shear) | 0.08 um | good |
| brass EDS -> SE | 4.6 um | 0.58 um (one landmark) | usable |
| polymer fine FIRE -> SE | 5.3 um | 0.07 um | good |
| polymer fine AFM -> SE | 5.1 um | 0.35 um | usable |
| polymer fine SE 15 kV -> SE 7.5 kV | 8.8 um and -0.81 deg (nominal says 0.1 um) | 0.10 um | usable |
| polymer fine BSD -> SE | 0.45 um (separate saved regions, not one raster) | 0.24 um | usable |
| polymer fine EDS | not registrable (no unique match) | | unreliable |
| polymer broad AFM/FIRE -> SE | 2.4 um | 0.23 um | good |
| wire EDS -> SE | 1.6 um | 0.06 um | good |
| wire AFM -> SE | see below | 0.10 um | good |

The vendor's brass overlay (`metadata/cross_modal_registration.json`, one landmark) is itself about
2.3 um off; its derived products are loaded with the `vendor_` prefix for comparison only and must
not be used as truth. The vendor EDS-on-SE maps use nominal coordinates (4.6 um off).

**Wire AFM files are mislabeled.** `60um/afm_topography_retrace` and `20um/afm_*` are two scans
of the same area, about 20 um wide (0.889 pixel-for-pixel correlation). The "60um" file carries the
SE field's 60 um extent, 3x too large; the "20um" file has the right size but sits 19.5 um from
its true position. The registration affines correct both. There is no 60 um AFM map.

Brass SE and BSD share one raster to 0.05 um. The wire 700 um field cannot be located relative to
the 60 um field.

## Caveats stated by the sponsor

- BSD quadrant and reconstruction data are experimental; heights are comparative, not metrology.
- EDS maps are stored signal, not calibrated concentration. Brass maps are in "%" as reported by
  the instrument software, with values around 1e-5: treat as relative.
- Polymer EDS contrast is weak and includes Si-substrate signal; FIRE stiffness and adhesion are
  uncalibrated and exploratory.
- AFM probe sensitivity is flagged `Calibrated: false` in the brass experiment info.
