"""Contrast-explainer VLM data: one rendering function for simulated and real features, plus the
labeling rule, prompt/answer builders and a measured-statistics rule baseline.

Purpose
-------
A small vision-language model is shown the fast electron channels of ONE feature (SE, BSD sum,
BSD slope x / y; optionally a coarse EDS map and an AFM height map) and answers in JSON whether
the feature's contrast is topographic, compositional, both or undetermined, with evidence and a
next measurement. It is trained on simulated scenes (`fimi.sim`) and tested on the real feature
tables (`fimi.features`). The model must never see a rendering difference between the two worlds,
so both go through exactly one function, `render_feature`.

    from fimi import vlm_data as V
    imgs, info = V.render_feature(channels, mask, pixel_um)      # channels: {label: 2-D array}
    # imgs: [(label, uint8 256x256)] in V.CHANNELS order; info: crop geometry and noise levels

Channel conventions (identical for both worlds)
------------------------------------------------
"SE"           secondary-electron image (any units).
"BSD sum"      `BSDResult.contrast` of `fimi.bsd.reconstruct` (offset-corrected common-mode
               fractional contrast), NaN where any quadrant is NaN.
"BSD slope x/y" `BSDResult.slope_x / slope_y` of `fimi.bsd.reconstruct` with its defaults
               (geometry fitted to the data, no leak correction, gain 1 = uncalibrated units).
               Simulated quadrants go through the very same call (`bsd_result_from_quadrants`), not
               the simulator's true slopes.
"EDS"          one composition coordinate on the work grid (simulation: B/(A+B) counts; brass:
               Zn K fraction; wire: Nb/(Nb+Cu) of the normalized maps), upsampled bilinearly from
               its native grid. Its native noise and pixel are passed in `noise`.
"AFM height"   leveled AFM height (simulation only in this project; the real test set never shows
               it).

Rendering (`render_feature`)
----------------------------
1. Square crop centered on the feature's bounding box: side = max(CONTEXT x the longer bbox side,
   MIN_CROP_PX) native pixels, capped at the larger field dimension. Parts outside the field and
   NaN pixels are filled with the crop median (they render as mid-gray / zero slope).
2. Resample to OUT_PX x OUT_PX (256; a multiple of 32 that gives 64 visual tokens per image in
   Qwen3.5 on both HF and llama.cpp, docs/findings/vlm_pipeline.md s. 2). Downsampling uses a
   Gaussian anti-alias filter (sigma 0.42 sqrt(f^2 - 1) native px, f = side / 256) then bilinear
   interpolation; upsampling is bilinear.
3. Robust per-crop gray mapping, symmetric about the crop median:
   value = 0.5 + 0.5 (x - median) / hr, hr = max(P99.5 |x - median|, NOISE_FLOOR x sigma_display).
   sigma_display is the crop's own noise (MAD of vertical first differences of the native crop,
   / max(1, f)), or for coarse channels (EDS) the native noise given in `noise` scaled by the ratio of
   display to native pixel. The floor keeps a pure-noise crop at low contrast, so the gray level
   carries the signal-to-noise ratio and not only the shape. 8-bit gray PNGs.

Labeling rule (`label_feature`; simulated scenes only)
-------------------------------------------------------
Every quantity is computed from the simulator's KNOWN maps on the crop at display resolution, never
from what a reconstruction happens to show (see `sim_feature_evidence`). Inside = feature mask
grown by max(1, f) px; ring = annulus outside it (gap max(2, 2f) px, width max(4, 4f) px).

Relief (T), per channel group shown:
  * AFM height: relief = |P10 or P90 inside - median ring| of the true height (side of the median
    difference). Visible if relief >= max(3 x AFM noise, 2 nm, 2 x ring roughness) and the feature is
    >= 2 AFM pixels wide.  Tested-absent if relief < max(AFM noise, ring roughness) and width >= 0.2 um.
  * BSD slopes: signal s_T = K_true x (P90 inside - P90 ring) of |grad h| after blurring h with the
    simulated PSF and the display filter (true relief only: the composition-to-slope leak is NOT
    counted). Noise sigma_s = the reconstruction's own slope-noise estimate / max(1, f).
    In the BSD height band (minor width W_LO..W_HI = 0.25..8 um, task2_geometry.md: 0.5-8 um
    wavelengths) relief is visible if s_T >= 3 sigma_s; outside the band only if s_T >= 6 sigma_s.
    Tested-absent if s_T < sigma_s and the feature is in band.
  * SE only (no slopes, no AFM): relief is WEAK evidence if the noise-free topographic SE signal
    (tilt + edge terms) >= 5 x SE noise. SE never establishes absence and never establishes
    composition (it cannot attribute contrast).
Composition (C):
  * BSD sum: intrinsic composition contrast c_I (true eta without the polymer film-thickness term,
    blurred like the signal) against the confounds the simulator knows: film thickness c_K
    (-k x film, polymer scenes) and the topographic sum terms c_T (tilt yield, shadowing, edge,
    directional shading: the noise-free sum divided by its composition factor). Visible if
    |c_I| >= 3 sigma_c and |c_I| >= |c_K| + |c_T| (material contrast dominates). Confounded (not
    testable) if |c_I| >= 3 sigma_c but the confounds are larger, or if the confounds alone exceed
    3 sigma_c. Tested-absent if |c_I| < sigma_c and |c_K| + |c_T| < sigma_c (flat sum) and the
    feature is >= 0.15 um wide; anything in between is "faint" (untestable).
  * EDS: intrinsic fraction contrast (eta -> B fraction, X-ray blur, EDS binning, upsampling) against
    the Poisson noise per EDS pixel scaled to the display pixel. Visible if >= 3 sigma; tested-absent
    if < 1 sigma and the feature is >= 2 x max(EDS pixel, X-ray range) wide.
Verdict: relief yes = visible (strong) or weak; composition yes = visible.  both / topography /
composition / undetermined accordingly (a single-cause call is allowed when the other cause is
untestable, as in fimi.features).
Confidence: undetermined -> low; any weak positive -> low; every positive at >= 2x its threshold
and (single cause) the other cause tested-absent -> high; otherwise medium.
Next measurement (enumerated): high confidence -> none_needed; feature under 4 native pixels wide ->
higher_mag_bsd; sum contrast confounded by film thickness -> afm_scan (measured relief predicts the
thickness contrast); relief open and composition settled -> afm_scan if outside the BSD band, else
afm_lines_fused_with_bsd; composition open and relief settled (including a sum confounded by
tilt/shadowing, which EDS fractions are immune to) -> eds_point (< 2 um) / eds_map; both open ->
afm_scan if the sum shows confounded contrast, eds_point/eds_map if composition could not be tested
for lack of a sum/EDS channel, else (nothing visible) higher_mag_bsd below 0.5 um and
afm_lines_fused_with_bsd above.

Simulator v2 (configs/sim_v2.json; round two, docs/findings/vlm_contrast_explainer_v2.md)
-----------------------------------------------------------------------------------------
The rule is unchanged; v2's sum-darkening terms land in the confounds, not in c_I:
  * relief darkening (exp(-a G_r(|grad h|)) on all four quadrants) is part of the simulator's
    noise-free common-mode contrast, so it is inside c_T (the topographic sum terms);
  * tall polymer particles and, on polymer, long-wavelength relief and broad steps are film: the
    gauge k is taken exactly from `Scene.film_k` (`film_coefficient_v2`) and their darkening is c_K;
  * composition crosstalk into the quadrupole, charging, gain fields and line artifacts change the
    measured quadrants only (nuisances; the slope signal is still the true-relief signal);
  * a "broad_step" feature (step edge wider than the crop) is an ordinary topographic candidate.
With a v1 config nothing changes (film_coefficient, same meta keys): the round-one data reproduce.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field as dc_field, asdict

import numpy as np
from scipy import ndimage as ndi

OUT_PX = 256
CONTEXT = 2.5                 # crop side = CONTEXT x longer bbox side (feature fills the middle ~40 %)
MIN_CROP_PX = 64              # at least this many native pixels per crop side
NOISE_FLOOR = 8.0             # display half-range >= NOISE_FLOOR x display noise sigma

CHANNELS = ("SE", "BSD sum", "BSD slope x", "BSD slope y", "EDS", "AFM height")
GROUPS = {"SE": ("SE",), "SUM": ("BSD sum",), "SLOPES": ("BSD slope x", "BSD slope y"),
          "EDS": ("EDS",), "AFM": ("AFM height",)}
CLASSES = ("topography", "composition", "both", "undetermined")
CONFIDENCES = ("high", "medium", "low")
NEXT_MEASUREMENTS = ("afm_scan", "afm_lines_fused_with_bsd", "eds_point", "eds_map", "higher_mag_bsd",
                     "none_needed")

# labeling-rule constants (documented in the module docstring and docs/findings/vlm_contrast_explainer.md)
W_LO_UM, W_HI_UM = 0.25, 8.0  # BSD slope/height band on feature minor width (0.5-8 um wavelengths)
T_MARGIN, T_MARGIN_OUT = 3.0, 6.0
SE_MARGIN = 5.0
C_MARGIN = 3.0
EDS_MARGIN = 3.0
SUM_MIN_UM = 0.15             # sum-image edge sharpness (fimi.features RESOLUTION_UM bsd_sum)
AFM_TIP_UM = 0.2
RELIEF_MIN_NM = 2.0
HIGH_MARGIN = 2.0             # positives at >= 2x their threshold for "high"
UNDERSAMPLED_PX = 4.0
EDS_POINT_MAX_UM = 2.0

SAMPLE_DESCRIPTIONS = {"brass": "polished metal alloy", "polymer": "polymer film on Si",
                       "wire": "polished composite wire cross-section"}
SIM_KIND_DESCRIPTION = {"metal": "polished metal alloy", "polymer": "polymer film on Si",
                        "composite": "polished composite wire cross-section"}
UNSPECIFIED = "unspecified sample"


# ----------------------------------------------------------------------------- geometry

def mask_geometry(mask: np.ndarray, px: float) -> dict:
    """Area, equivalent diameter, major/minor axis (um), elongation and bbox (r0, r1, c0, c1;
    exclusive ends) of a boolean mask. Same moment formula as `fimi.features._geometry`."""
    rr, cc = np.nonzero(mask)
    n = rr.size
    if n == 0:
        raise ValueError("empty mask")
    x, y = cc.astype(float), -rr.astype(float)
    mx, my = x.mean(), y.mean()
    if n >= 3:
        cxx, cyy = ((x - mx) ** 2).mean() + 1 / 12, ((y - my) ** 2).mean() + 1 / 12
        cxy = ((x - mx) * (y - my)).mean()
    else:
        cxx = cyy = 1 / 12
        cxy = 0.0
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = math.sqrt(max(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1 / 12)
    return {"area_um2": n * px * px, "equiv_diam_um": 2 * math.sqrt(n / math.pi) * px,
            "major_um": 4 * math.sqrt(l1) * px, "minor_um": 4 * math.sqrt(l2) * px,
            "elongation": math.sqrt(l1 / l2), "n_px": int(n),
            "bbox": (int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)}


def crop_box(bbox, shape) -> tuple[int, int, int]:
    """(r0, c0, side) of the square crop centered on bbox (r0, r1, c0, c1). May extend past the field."""
    r0, r1, c0, c1 = bbox
    side = int(math.ceil(max(CONTEXT * max(r1 - r0, c1 - c0), MIN_CROP_PX)))
    side = min(side, max(shape))
    cr, cc = 0.5 * (r0 + r1), 0.5 * (c0 + c1)
    return int(round(cr - side / 2)), int(round(cc - side / 2)), side


def extract(a: np.ndarray, r0: int, c0: int, side: int, fill=np.nan) -> np.ndarray:
    """side x side window of `a` starting at (r0, c0); outside the array -> fill."""
    out = np.full((side, side), fill, dtype=float)
    ny, nx = a.shape
    ra, rb = max(r0, 0), min(r0 + side, ny)
    ca, cb = max(c0, 0), min(c0 + side, nx)
    if rb > ra and cb > ca:
        out[ra - r0: rb - r0, ca - c0: cb - c0] = a[ra:rb, ca:cb]
    return out


def display_factor(side: int) -> float:
    return side / OUT_PX


def display_sigma_px(f: float) -> float:
    """Gaussian anti-alias sigma (native px) applied before downsampling by f (0 if f <= 1)."""
    return 0.42 * math.sqrt(f * f - 1) if f > 1 else 0.0


def noise_sigma(a: np.ndarray) -> float:
    """Per-pixel white-noise sigma from the MAD of vertical first differences (robust to features
    covering a minority of the pixels; insensitive to fast-axis (x) noise correlation)."""
    d = np.diff(np.asarray(a, float), axis=0)
    d = d[np.isfinite(d)]
    if d.size < 10:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))


def _fill_median(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    ok = np.isfinite(a)
    if ok.all():
        return a
    med = float(np.median(a[ok])) if ok.any() else 0.0
    return np.where(ok, a, med)


def resample(a: np.ndarray, out_px: int = OUT_PX) -> np.ndarray:
    """Native square crop -> out_px x out_px (anti-aliased bilinear; NaN filled with the median)."""
    a = _fill_median(a)
    f = a.shape[0] / out_px
    s = display_sigma_px(f)
    if s > 0.05:
        a = ndi.gaussian_filter(a, s, mode="nearest")
    # bilinear sampling at output pixel centers
    c = (np.arange(out_px) + 0.5) * f - 0.5
    rr, cc = np.meshgrid(c, c, indexing="ij")
    return ndi.map_coordinates(a, [rr, cc], order=1, mode="nearest")


def to_uint8(img: np.ndarray, sigma_display: float) -> np.ndarray:
    med = float(np.median(img))
    dev = np.abs(img - med)
    hr = max(float(np.percentile(dev, 99.5)), NOISE_FLOOR * (sigma_display if np.isfinite(sigma_display) else 0.0), 1e-12)
    v = 0.5 + 0.5 * (img - med) / hr
    return np.clip(np.round(v * 255), 0, 255).astype(np.uint8)


def render_feature(channels: dict, mask: np.ndarray, pixel_um: float, noise: dict | None = None,
                   bbox=None, return_crops: bool = False) -> tuple[list, dict]:
    """THE rendering function for simulated and real features.

    channels  {label: 2-D array on the work grid} for the channels to SHOW (labels from CHANNELS);
              all arrays share the grid of `mask`.
    mask      boolean feature mask on the same grid (only its bounding box is used for the crop).
    pixel_um  work-grid pixel (um).
    noise     optional {label: (sigma_native, native_pixel_um)} for channels whose native grid is
              coarser than the work grid (EDS). Others: sigma estimated from the crop itself.
    Returns ([(label, uint8 OUT_PX x OUT_PX)] in CHANNELS order, info)."""
    if bbox is None:
        bbox = mask_geometry(mask, pixel_um)["bbox"]
    shape = mask.shape
    r0, c0, side = crop_box(bbox, shape)
    f = display_factor(side)
    out, sig, crops = [], {}, {}
    for lab in CHANNELS:
        if lab not in channels:
            continue
        crop = extract(np.asarray(channels[lab], float), r0, c0, side)
        if noise and lab in noise:
            s_nat, px_nat = noise[lab]
            s_disp = s_nat / max(1.0, f * pixel_um / px_nat)
        else:
            s_disp = noise_sigma(crop) / max(1.0, f)
        img = resample(crop)
        out.append((lab, to_uint8(img, s_disp)))
        sig[lab] = float(s_disp)
        if return_crops:
            crops[lab] = crop
    info = {"r0": r0, "c0": c0, "side_px": side, "f": f, "fov_um": side * pixel_um, "sigma_display": sig}
    if return_crops:
        info["crops"] = crops
        info["mask_crop"] = extract(mask.astype(float), r0, c0, side, fill=0.0) > 0.5
    return out, info


# ----------------------------------------------------------------------------- BSD (same code path for both worlds)

def bsd_result_from_quadrants(quadrants: np.ndarray, pixel_um: float):
    """`fimi.bsd.reconstruct` with its defaults on simulated quadrants (4, ny, nx) in QUADRANTS order."""
    from fimi import bsd
    fd = bsd.FieldData("sim", "sim", np.asarray(quadrants, float), None, None, None, (pixel_um, pixel_um), None)
    return bsd.reconstruct(None, None, fd=fd)


def bsd_display_channels(r) -> dict:
    """The three BSD channels shown to the model, from a BSDResult (real or simulated)."""
    bad = r.model.bad
    return {"BSD sum": np.where(bad, np.nan, r.contrast), "BSD slope x": np.asarray(r.slope_x, float),
            "BSD slope y": np.asarray(r.slope_y, float)}


def upsample_coarse(coarse: np.ndarray, b: int, shape) -> np.ndarray:
    """Coarse map whose pixel k covers fine pixels [k b, (k+1) b) -> fine grid, bilinear between
    coarse pixel centers, edge-extended."""
    ny, nx = shape
    rr = (np.arange(ny) + 0.5) / b - 0.5
    cc = (np.arange(nx) + 0.5) / b - 0.5
    R, C = np.meshgrid(rr, cc, indexing="ij")
    return ndi.map_coordinates(_fill_median(coarse), [R, C], order=1, mode="nearest")


# ----------------------------------------------------------------------------- inside / ring

def inside_ring(mask: np.ndarray, f: float) -> tuple[np.ndarray, np.ndarray]:
    """Feature 'inside' (mask grown by max(1, f) px) and background ring on a native crop."""
    d = ndi.distance_transform_edt(~mask)
    d_in = max(1.0, round(f))
    gap = max(2.0, round(2 * f))
    w = max(4.0, round(4 * f))
    inside = d <= d_in
    ring = (d > d_in + gap) & (d <= d_in + gap + w)
    if ring.sum() < 8:                       # feature fills the crop: use whatever is outside
        ring = d > d_in
    return inside, ring


def _p(a, m, q):
    v = a[m & np.isfinite(a)]
    return float(np.percentile(v, q)) if v.size else float("nan")


def _med(a, m):
    v = a[m & np.isfinite(a)]
    return float(np.median(v)) if v.size else float("nan")


def _blur(a, s):
    return ndi.gaussian_filter(_fill_median(a), s, mode="nearest") if s > 0.05 else _fill_median(a)


# ----------------------------------------------------------------------------- evidence and labels

@dataclass
class FeatureEvidence:
    """Channel-independent known quantities of one simulated feature at display resolution.
    Signals and noises in the same units per pair; NaN = not computable."""
    minor_um: float
    major_um: float
    pixel_um: float
    slope_signal: float          # K_true x relief slope excess (reconstruction units)
    slope_noise: float           # display-pixel slope noise (reconstruction units)
    se_topo: float               # noise-free topographic SE excess (relative units)
    se_comp: float               # noise-free compositional SE contrast (relative units)
    se_noise: float
    comp_intr: float             # intrinsic composition sum contrast (signed, fraction)
    comp_thick: float            # film-thickness sum contrast (signed)
    comp_topo: float             # topographic sum terms (signed)
    sum_noise: float
    eds_intr: float              # intrinsic EDS fraction contrast (signed)
    eds_noise: float
    eds_res_um: float            # max(EDS pixel, X-ray range)
    afm_relief_nm: float         # signed relief (median side)
    afm_bg_nm: float             # ring roughness (robust sd)
    afm_noise_nm: float
    afm_px_um: float

    def as_dict(self):
        return {k: (round(v, 6) if isinstance(v, float) and np.isfinite(v) else (None if isinstance(v, float) else v))
                for k, v in asdict(self).items()}


def _grade(m: float) -> str:
    return "strong" if m >= 3 else "clear"


def label_feature(ev: FeatureEvidence, shown_groups) -> dict:
    """Honest label for one feature given the channel groups shown (subset of GROUPS keys).
    Returns contrast_cause, confidence, evidence (short strings naming channels), next_measurement
    and the intermediate states/margins (for analysis)."""
    shown = set(shown_groups)
    w = ev.minor_um
    in_band = W_LO_UM <= w <= W_HI_UM
    evidence = []
    # ---------------- relief
    t_state, t_margin, t_how = "untestable", 0.0, ""
    if "AFM" in shown and np.isfinite(ev.afm_relief_nm):
        rel = abs(ev.afm_relief_nm)
        thr = max(3 * ev.afm_noise_nm, RELIEF_MIN_NM, 2 * ev.afm_bg_nm)
        wide = w >= 2 * ev.afm_px_um
        if rel >= thr and wide:
            t_state, t_margin, t_how = "strong", rel / thr, "afm"
            evidence.append(f"AFM height: {'raised' if ev.afm_relief_nm > 0 else 'recessed'}, {_grade(rel / thr)}")
        elif rel < max(ev.afm_noise_nm, ev.afm_bg_nm, 1.0) and w >= AFM_TIP_UM:
            t_state, t_how = "absent", "afm"
            evidence.append("AFM height: flat within noise")
        else:
            evidence.append("AFM height: relief at the noise/tip limit")
    if "SLOPES" in shown and t_state != "strong":
        z = ev.slope_signal / ev.slope_noise if ev.slope_noise > 0 else 0.0
        thr = T_MARGIN if in_band else T_MARGIN_OUT
        if z >= thr:
            t_state, t_margin, t_how = "strong", z / thr, "slopes"
            evidence.append(f"BSD slope x/y: relief signal, {_grade(z / thr)}")
        elif z < 1.0 and in_band:
            if t_state != "absent":
                t_state, t_how = "absent", "slopes"
            evidence.append("BSD slope x/y: flat within noise")
        elif not in_band:
            evidence.append("BSD slope x/y: " + ("feature below the resolvable size" if w < W_LO_UM
                                                 else "feature wider than the BSD slope band"))
        else:
            evidence.append("BSD slope x/y: faint, below the noise margin")
    if "SE" in shown and t_state == "untestable" and not ({"SLOPES", "AFM"} & shown):
        z = ev.se_topo / ev.se_noise if ev.se_noise > 0 else 0.0
        if z >= SE_MARGIN:
            t_state, t_margin, t_how = "weak", z / SE_MARGIN, "se"
            evidence.append("SE: edge/tilt contrast only (no slope or height channel)")
    # ---------------- composition
    c_state, c_margin, c_how, confounded, confound_by = "untestable", 0.0, "", False, ""
    c_untested_for_lack = not ({"SUM", "EDS"} & shown)
    if "EDS" in shown and np.isfinite(ev.eds_intr) and ev.eds_noise > 0:
        z = abs(ev.eds_intr) / ev.eds_noise
        if z >= EDS_MARGIN:
            c_state, c_margin, c_how = "strong", z / EDS_MARGIN, "eds"
            evidence.append(f"EDS: {'enriched' if ev.eds_intr > 0 else 'depleted'}, {_grade(z / EDS_MARGIN)}")
        elif z < 1.0 and w >= 2 * ev.eds_res_um:
            c_state, c_how = "absent", "eds"
            evidence.append("EDS: no change")
        elif w < 2 * ev.eds_res_um:
            evidence.append("EDS: feature at or below EDS resolution")
        else:
            evidence.append("EDS: faint")
    if "SUM" in shown and np.isfinite(ev.comp_intr) and ev.sum_noise > 0:
        zi = abs(ev.comp_intr) / ev.sum_noise
        conf_abs = abs(ev.comp_thick) + abs(ev.comp_topo)
        zc = conf_abs / ev.sum_noise
        if zi >= C_MARGIN and abs(ev.comp_intr) >= conf_abs:
            if c_state != "strong" or zi / C_MARGIN > c_margin:
                c_state, c_margin, c_how = "strong", zi / C_MARGIN, "sum"
            evidence.append(f"BSD sum: {'brighter' if ev.comp_intr > 0 else 'darker'}, {_grade(zi / C_MARGIN)}")
        elif zi >= C_MARGIN or zc >= C_MARGIN:
            confounded = True
            tot = ev.comp_intr + ev.comp_thick + ev.comp_topo
            confound_by = "thickness" if abs(ev.comp_thick) >= abs(ev.comp_topo) else "relief"
            what = "film thickness" if confound_by == "thickness" else "relief (tilt/shadow)"
            evidence.append(f"BSD sum: {'brighter' if tot > 0 else 'darker'}, explained by {what}")
        elif zi < 1.0 and zc < 1.0 and w >= SUM_MIN_UM:
            if c_state == "untestable":
                c_state, c_how = "absent", "sum"
            evidence.append("BSD sum: no contrast")
        else:
            evidence.append("BSD sum: faint")
    if "SE" in shown and t_how != "se":
        zt = ev.se_topo / ev.se_noise if ev.se_noise > 0 else 0.0
        zc = abs(ev.se_comp) / ev.se_noise if ev.se_noise > 0 else 0.0
        if zt >= SE_MARGIN:
            evidence.append("SE: edge/tilt contrast")
        elif zc >= SE_MARGIN:
            evidence.append("SE: contrast without edge signature")
        elif not evidence:
            evidence.append("SE: no clear contrast")
    if w < W_LO_UM and ({"SLOPES", "SUM"} & shown):
        evidence.append(f"size {w:.2g} um: below the BSD slope band")
    # ---------------- verdict
    t_yes = t_state in ("strong", "weak")
    c_yes = c_state == "strong"
    cause = ("both" if t_yes and c_yes else "topography" if t_yes else "composition" if c_yes else "undetermined")
    if cause == "undetermined":
        conf = "low"
    elif t_state == "weak":
        conf = "low"
    else:
        pos = ([t_margin] if t_yes else []) + ([c_margin] if c_yes else [])
        other_absent = (cause == "both" or (cause == "topography" and c_state == "absent")
                        or (cause == "composition" and t_state == "absent"))
        conf = "high" if (min(pos) >= HIGH_MARGIN and other_absent) else "medium"
    # ---------------- next measurement
    t_open = t_state in ("weak", "untestable") or (t_state == "strong" and t_margin < HIGH_MARGIN)
    c_open = c_state == "untestable" or (c_state == "strong" and c_margin < HIGH_MARGIN)
    eds_kind = "eds_point" if w < EDS_POINT_MAX_UM else "eds_map"
    if conf == "high":
        nxt = "none_needed"
    elif w < UNDERSAMPLED_PX * ev.pixel_um:
        nxt = "higher_mag_bsd"
    elif confounded and c_state != "strong" and confound_by == "thickness":
        nxt = "afm_scan"
    elif t_open and not c_open:
        nxt = "afm_scan" if not in_band else "afm_lines_fused_with_bsd"
    elif c_open and not t_open:
        nxt = eds_kind
    elif confounded:
        nxt = "afm_scan"
    elif c_untested_for_lack and not t_open:
        nxt = eds_kind
    elif c_untested_for_lack:
        nxt = eds_kind if t_state != "untestable" or "SLOPES" in shown or "AFM" in shown else "afm_scan"
    else:
        nxt = "higher_mag_bsd" if w < 0.5 else ("afm_scan" if not in_band else "afm_lines_fused_with_bsd")
    if not evidence:
        evidence.append("no channel shows a clear signal")
    return {"contrast_cause": cause, "confidence": conf, "evidence": evidence[:4], "next_measurement": nxt,
            "t_state": t_state, "c_state": c_state, "t_margin": round(float(t_margin), 3),
            "c_margin": round(float(c_margin), 3), "confounded": confounded, "confound_by": confound_by,
            "in_band": in_band}


def answer_json(lab: dict) -> str:
    obj = {"contrast_cause": lab["contrast_cause"], "confidence": lab["confidence"], "evidence": lab["evidence"],
           "next_measurement": lab["next_measurement"]}
    return json.dumps(obj, separators=(",", ":"))


# ----------------------------------------------------------------------------- prompt

# The prompts below keep the spelling 'centre'/'centred': the fine-tuned models were trained on these exact
# strings, so changing a letter would change what the reported scores were measured on.
LEADS = (
    "Is the contrast of the central feature topographic, compositional, both, or undetermined from these channels?",
    "What causes this feature's contrast: surface relief (topography), a material difference (composition), both, or can it not be decided from the channels given?",
    "Explain the contrast of the centred feature: topography, composition, both or undetermined?",
    "Judging only from the channels shown, classify the origin of the central feature's contrast.",
    "Decide whether the central feature's contrast comes from topography, composition, both, or is undetermined with these signals.",
    "Which mechanism produces the contrast of the feature in the middle of the images?",
    "From these channels alone, attribute the contrast of the feature at the centre.",
    "Classify the cause of contrast for the feature at the image centre.",
)
CHANNEL_LINES = ("Channels shown: {shown}. Not available: {missing}.",
                 "Available images: {shown}. Missing: {missing}.",
                 "You are given {shown}; {missing} were not acquired.")
FORMAT = ('Reply with only a JSON object: {"contrast_cause": "topography|composition|both|undetermined", '
          '"confidence": "high|medium|low", "evidence": [short strings, each naming a channel], '
          '"next_measurement": "afm_scan|afm_lines_fused_with_bsd|eds_point|eds_map|higher_mag_bsd|none_needed"}.')


def size_phrase(geo: dict) -> str:
    if geo["elongation"] > 2.0:
        return f"about {geo['minor_um']:.2g} um wide and {geo['major_um']:.2g} um long"
    return f"about {geo['equiv_diam_um']:.2g} um across"


def build_question(shown_labels, sample_desc: str, fov_um: float, geo: dict, rng: np.random.Generator) -> str:
    shown = [c for c in CHANNELS if c in shown_labels]
    missing = [c for c in CHANNELS if c not in shown_labels] or ["none"]
    ctx = (f"Sample: {sample_desc}. Field of view {fov_um:.2g} um; the feature at the centre is {size_phrase(geo)}."
           if rng.random() < 0.5 else
           f"{sample_desc[0].upper() + sample_desc[1:]}, {fov_um:.2g} um field of view; central feature {size_phrase(geo)}.")
    ch = CHANNEL_LINES[rng.integers(len(CHANNEL_LINES))].format(shown=", ".join(shown), missing=", ".join(missing))
    lead = LEADS[rng.integers(len(LEADS))]
    return f"{ctx}\n{ch}\n{lead}\n{FORMAT}"


def stable_rng(key: str) -> np.random.Generator:
    """Deterministic generator from a string (real features: same prompt wording every run)."""
    return np.random.default_rng(int(hashlib.sha1(key.encode()).hexdigest()[:12], 16))


# ----------------------------------------------------------------------------- measured statistics (rule baseline)

def measured_stats(crops: dict, mask: np.ndarray, f: float, sigma: dict) -> dict:
    """Feature statistics from the DISPLAYED channels (native crops, display blur), identical for
    simulated and real features. crops: {label: native crop}; mask: native crop mask; sigma:
    display noise per label (from render_feature info). Returns z-scores (NaN if a channel is not shown):
      slope_z  (P90 inside - P90 ring) of |slope| / display slope noise
      sum_z    (median inside - median ring) of the sum / display noise (signed)
      eds_z, se_z  likewise (signed)."""
    s = display_sigma_px(f)
    inside, ring = inside_ring(mask, f)
    out = {"slope_z": float("nan"), "sum_z": float("nan"), "eds_z": float("nan"), "se_z": float("nan")}
    if "BSD slope x" in crops and "BSD slope y" in crops:
        sx, sy = _blur(crops["BSD slope x"], s), _blur(crops["BSD slope y"], s)
        sx -= _med(sx, ring); sy -= _med(sy, ring)
        mag = np.hypot(sx, sy)
        sn = math.hypot(sigma["BSD slope x"], sigma["BSD slope y"]) / math.sqrt(2)
        out["slope_z"] = (_p(mag, inside, 90) - _p(mag, ring, 90)) / max(sn, 1e-12)
    for lab, key in (("BSD sum", "sum_z"), ("EDS", "eds_z"), ("SE", "se_z")):
        if lab in crops:
            a = _blur(crops[lab], s)
            out[key] = (_med(a, inside) - _med(a, ring)) / max(sigma[lab], 1e-12)
    return out


def rule_predict(st: dict, thr: dict) -> str:
    """Simple threshold rule on the measured statistics (thresholds fitted on simulated TRAINING
    data only, scripts/vlm/fit_rule_baseline.py):
      relief      = slope_z >= thr['t']
      composition = (|sum_z| >= thr['c'] and slope_z < thr['r'] x |sum_z|) or |eds_z| >= thr['e']."""
    sz = st.get("slope_z", float("nan"))
    t = bool(np.isfinite(sz) and sz >= thr["t"])
    c = False
    su = st.get("sum_z", float("nan"))
    if np.isfinite(su) and abs(su) >= thr["c"] and (not np.isfinite(sz) or sz < thr["r"] * abs(su)):
        c = True
    ez = st.get("eds_z", float("nan"))
    if np.isfinite(ez) and abs(ez) >= thr["e"]:
        c = True
    return "both" if t and c else "topography" if t else "composition" if c else "undetermined"


# ----------------------------------------------------------------------------- simulated scenes

@dataclass
class SimTruth:
    """Known maps and scalars of one simulated acquisition needed by the labeling rule."""
    pixel_um: float
    height: np.ndarray           # um
    eta_intr: np.ndarray         # eta without the film-thickness term
    film_eta: np.ndarray         # film-thickness part of eta (-k (film - median))
    topo_sum: np.ndarray         # noise-free sum contrast with the composition factor divided out
    se_topo: np.ndarray          # noise-free SE with eta = 1
    se_full: np.ndarray          # noise-free SE
    eds_intr: np.ndarray | None  # noise-free intrinsic B fraction on the scene grid (upsampled)
    psf_px: float
    comp_blur_px: float
    K_true: float
    slope_noise_px: float        # reconstruction slope noise per native pixel
    sum_noise_px: float          # reconstruction sum-contrast noise per native pixel
    se_noise_px: float
    eds_noise: float             # per EDS pixel (fraction units)
    eds_px_um: float
    eds_res_um: float
    afm_noise_nm: float
    afm_px_um: float
    extra: dict = dc_field(default_factory=dict)


def film_coefficient(scene) -> float:
    """k of eta -= k (film - median(film)) in fimi.sim.scene_polymer, recovered from the background
    pixels (no feature within 1 um, so soft domain edges are excluded): eta - 1 = -k (film - median).
    0 for scenes without the film term (metal, composite, rough, mixture)."""
    if scene.kind != "polymer" or scene.film is None or not np.any(scene.film):
        return 0.0
    film = scene.film - np.median(scene.film)
    bgm = ndi.distance_transform_edt(scene.feature_id == 0) > max(1.0 / scene.pixel_um, 3)
    x, y = film[bgm], scene.eta[bgm] - 1.0
    if x.size < 50 or np.std(x) < 1e-9:
        return 0.0
    return float(-np.sum(x * y) / np.sum(x * x))


def film_coefficient_v2(scene) -> float:
    """Simulator v2 (configs/sim_v2.json): the gauge k is stored on the scene (`Scene.film_k`), so it
    is used exactly instead of being regressed from the background. Under v2 the film also holds the
    tall polymer particles and, on polymer, the long-wavelength relief and broad steps; eta carries
    -k x each of them, so eta_intr = eta - film_eta keeps only the material contrast. 0 for scenes
    without the gauge term (every kind but polymer)."""
    if scene.kind != "polymer" or scene.film is None or not np.any(scene.film):
        return 0.0
    return float(getattr(scene, "film_k", 0.0) or 0.0)


SUBSETS = {   # name: (channel groups shown, sampling weight)
    "se_sum_slopes": (("SE", "SUM", "SLOPES"), 0.26),
    "se_sum_slopes_eds": (("SE", "SUM", "SLOPES", "EDS"), 0.18),
    "se_eds": (("SE", "EDS"), 0.12),
    "se": (("SE",), 0.08),
    "se_sum": (("SE", "SUM"), 0.06),
    "sum_slopes": (("SUM", "SLOPES"), 0.05),
    "se_slopes": (("SE", "SLOPES"), 0.04),
    "se_sum_eds": (("SE", "SUM", "EDS"), 0.05),
    "se_sum_slopes_afm": (("SE", "SUM", "SLOPES", "AFM"), 0.06),
    "se_afm": (("SE", "AFM"), 0.03),
    "all": (("SE", "SUM", "SLOPES", "EDS", "AFM"), 0.04),
    "sum_slopes_eds": (("SUM", "SLOPES", "EDS"), 0.03),
}


def labels_for_groups(groups) -> list[str]:
    return [c for c in CHANNELS if any(c in GROUPS[g] for g in groups)]


def simulate_for_vlm(rng: np.random.Generator, cfg: dict, kind: str, n: int = 512, rotation_shift=None) -> dict:
    """One simulated acquisition prepared for the VLM: display channels on the scene grid (BSD
    through `fimi.bsd.reconstruct`), the SimTruth for labeling, the scene, and per-channel native
    noise for coarse channels. rotation_shift=(lo, hi): detector rotation drawn from +-[lo, hi] deg
    (outside the training range) instead of the config range."""
    from fimi import sim
    P = sim.sample_params(cfg, rng)
    if rotation_shift:
        tab = cfg["detector"]["azimuth_table_deg"]
        rot = float(rng.choice([-1.0, 1.0]) * rng.uniform(*rotation_shift))
        P["rotation_deg"] = rot
        P["azimuth_deg"] = {q: tab[q] + rot + rng.normal(0, cfg["detector"]["per_quadrant_jitter_deg"])
                            for q in sim.QUADRANTS}
    scene = sim.make_scene(kind, n, P["pixel_um"], cfg, rng)
    q, aux = sim.render_bsd(scene, P, cfg, rng)
    A = sim.sample_aux_params(cfg, rng)
    se = sim.render_se(scene, A["se"], rng)
    eds = sim.render_eds(scene, A["eds"], rng)
    afm = sim.simulate_afm(scene, A["afm"], rng)
    r = bsd_result_from_quadrants(q, scene.pixel_um)
    p = scene.pixel_um
    # display channels
    ch = {"SE": se}
    ch.update(bsd_display_channels(r))
    A_, B_ = A["eds"]["elements"]
    tot = eds[A_] + eds[B_]
    frac = np.where(tot > 0, eds[B_] / np.maximum(tot, 1), np.nan)
    b = int(eds["bin"])
    ch["EDS"] = upsample_coarse(frac, b, scene.shape)
    ch["AFM height"] = afm["height"]
    eds_px = b * p
    noise = {"EDS": (noise_sigma(frac), eds_px)}
    # truth for labels
    v2 = bool(cfg.get("v2"))
    k = film_coefficient_v2(scene) if v2 else film_coefficient(scene)
    film_eta = -k * (scene.film - np.median(scene.film)) if k else np.zeros_like(scene.eta)
    eta_intr = scene.eta - film_eta
    C = ndi.gaussian_filter(scene.eta, P["comp_blur_px"]) if P["comp_blur_px"] > 0.05 else scene.eta
    t = (1 + aux["contrast_true"]) / (C / np.median(C))
    topo_sum = t / np.median(t) - 1
    flat = sim.Scene(scene.kind, p, scene.height, np.ones_like(scene.eta), scene.cause, scene.feature_id,
                     scene.features, scene.film)
    se_clean = dict(A["se"], snr=1e12)
    dummy = np.random.default_rng(0)
    se_full = sim.render_se(scene, se_clean, dummy)
    se_topo = sim.render_se(flat, se_clean, dummy)
    e = A["eds"]
    fb = np.clip(e["matrix_fraction_b"] + e["fraction_b_per_eta"] * (eta_intr - 1), 0, 1)
    fb = ndi.gaussian_filter(fb, e["xray_range_um"] / p / 2.355)
    ny, nx = (scene.shape[0] // b) * b, (scene.shape[1] // b) * b
    fbin = fb[:ny, :nx].reshape(ny // b, b, nx // b, b).mean((1, 3))
    f0 = float(e["matrix_fraction_b"])
    T = SimTruth(pixel_um=p, height=scene.height, eta_intr=eta_intr, film_eta=film_eta, topo_sum=topo_sum,
                 se_topo=se_topo, se_full=se_full, eds_intr=upsample_coarse(fbin, b, scene.shape),
                 psf_px=float(P["psf_sigma_px"]), comp_blur_px=float(P["comp_blur_px"]), K_true=float(aux["K_true"]),
                 slope_noise_px=float(r.info["slope_noise_per_px_per_gain"]),
                 sum_noise_px=float(r.model.noise["mode"]["common"] / 2.0),
                 se_noise_px=1.0 / float(A["se"]["snr"]),
                 eds_noise=math.sqrt(f0 * (1 - f0) / float(e["counts_per_pixel"])), eds_px_um=eds_px,
                 eds_res_um=max(eds_px, float(e["xray_range_um"])), afm_noise_nm=float(A["afm"]["noise_nm"]),
                 afm_px_um=float(A["afm"]["afm_pixel_um"]),
                 extra={"k_film": k, "snr": float(P["snr"]), "rotation_deg": float(P["rotation_deg"]),
                        "se_snr": float(A["se"]["snr"]), "leak": float(np.hypot(*P["leak_w"])),
                        "geometry_rotation_deg": r.geometry.rotation_deg})
    if v2:    # v2 nuisance draws, for analysis only (the v1 meta keeps its keys)
        V2P = P.get("v2", {})
        T.extra.update({"sim": "v2", "relief_strength": float(V2P.get("relief_strength", 0.0)),
                        "relief_range_um": float(V2P.get("relief_range_um", 0.0)),
                        "comp_quad_w": float(V2P.get("comp_quad_w", 0.0)),
                        "gain_field_amplitude": float(V2P.get("gain_field_amplitude", 0.0)),
                        "line_row_sigma": float(V2P.get("line_row_sigma", 0.0))})
    return {"scene": scene, "channels": ch, "noise": noise, "truth": T, "params": P, "aux_params": A}


def scene_candidates(scene, rng: np.random.Generator, n_ghost: int = 2, n_bump: int = 0) -> list[dict]:
    """Candidate features of a simulated scene: every table feature (mask = feature-id map) of
    6 px .. 50 % of the field, plus pseudo-features. [{"type", "mask", "sim_cause"}]."""
    out = []
    npx = scene.height.size
    for ft in scene.features:
        m = scene.feature_id == ft["id"]
        a = int(m.sum())
        if 6 <= a <= 0.5 * npx:
            out.append({"type": ft["type"], "mask": m, "sim_cause": ft["cause"]})
    for pf in pseudo_features(scene, rng, n_ghost, n_bump):
        out.append({**pf, "sim_cause": "pseudo"})
    return out


def sim_feature_evidence(T: SimTruth, mask_full: np.ndarray, crop: tuple[int, int, int]) -> FeatureEvidence:
    """Known quantities of one feature on its display crop (see module docstring)."""
    r0, c0, side = crop
    f = display_factor(side)
    s_d = display_sigma_px(f)
    p = T.pixel_um
    m = extract(mask_full.astype(float), r0, c0, side, fill=0.0) > 0.5
    inside, ring = inside_ring(m, f)
    geo = mask_geometry(mask_full, p)
    # relief slope signal (true height, PSF + display blur)
    h = extract(T.height, r0, c0, side)
    hb = _blur(h, math.hypot(T.psf_px, s_d))
    gy, gx = np.gradient(hb, p)
    g = np.hypot(gx, gy)
    valid = np.isfinite(h)
    excess = max(0.0, _p(g, inside & valid, 90) - _p(g, ring & valid, 90))
    # step-like relief whose own edge reaches into the ring (plateaus, mounds): the relief over an
    # edge no sharper than the blur or a quarter of the feature width, if it stands out of the ring
    # roughness (2 robust sd) and exceeds RELIEF_MIN_NM
    hd = _blur(h, s_d)
    dmed = _med(hd, inside & valid) - _med(hd, ring & valid)
    rext = abs(_p(hd, inside & valid, 90 if dmed >= 0 else 10) - _med(hd, ring & valid))
    rv0 = hd[ring & valid]
    bg0 = float(1.4826 * np.median(np.abs(rv0 - np.median(rv0)))) if rv0.size > 5 else 0.0
    L = max(2.355 * math.hypot(T.psf_px, s_d) * p, 0.25 * geo["minor_um"], 2 * p)
    step = rext / L if (rext >= 2 * bg0 and rext * 1000 >= RELIEF_MIN_NM) else 0.0
    s_t = T.K_true * max(excess, step)
    # composition terms on the sum (signal blur = comp blur + PSF + display)
    sc = math.sqrt(T.psf_px ** 2 + T.comp_blur_px ** 2 + s_d ** 2)
    ei = _blur(extract(T.eta_intr, r0, c0, side), sc)
    ek = _blur(extract(T.film_eta, r0, c0, side), sc)
    tt = _blur(extract(T.topo_sum, r0, c0, side), math.hypot(T.psf_px, s_d))
    ok = inside & valid, ring & valid
    c_i = _med(ei, ok[0]) - _med(ei, ok[1])
    c_k = _med(ek, ok[0]) - _med(ek, ok[1])
    c_t = _med(tt, ok[0]) - _med(tt, ok[1])
    # SE (display blur only)
    st = _blur(extract(T.se_topo, r0, c0, side), s_d)
    sf = _blur(extract(T.se_full, r0, c0, side), s_d)
    ref = _med(st, ok[1])
    se_t = max(0.0, _p(np.abs(st - ref), ok[0], 90) - _p(np.abs(st - ref), ok[1], 90))
    comp_se = sf - st
    se_c = _med(comp_se, ok[0]) - _med(comp_se, ok[1])
    # EDS
    if T.eds_intr is not None:
        ed = _blur(extract(T.eds_intr, r0, c0, side), s_d)
        eds_c = _med(ed, ok[0]) - _med(ed, ok[1])
        eds_n = T.eds_noise / max(1.0, f * p / T.eds_px_um)
    else:
        eds_c, eds_n = float("nan"), float("nan")
    # AFM relief (true height, display blur)
    ha = _blur(h, s_d) * 1000.0
    d = _med(ha, ok[0]) - _med(ha, ok[1])
    ext = _p(ha, ok[0], 90 if d >= 0 else 10) - _med(ha, ok[1])
    rv = ha[ok[1]]
    bg = float(1.4826 * np.median(np.abs(rv - np.median(rv)))) if rv.size > 5 else float("nan")
    return FeatureEvidence(
        minor_um=geo["minor_um"], major_um=geo["major_um"], pixel_um=p,
        slope_signal=s_t, slope_noise=T.slope_noise_px / max(1.0, f),
        se_topo=se_t, se_comp=se_c, se_noise=T.se_noise_px / max(1.0, f),
        comp_intr=c_i, comp_thick=c_k, comp_topo=c_t, sum_noise=T.sum_noise_px / max(1.0, f),
        eds_intr=eds_c, eds_noise=eds_n, eds_res_um=T.eds_res_um,
        afm_relief_nm=float(ext), afm_bg_nm=bg, afm_noise_nm=T.afm_noise_nm, afm_px_um=T.afm_px_um)


def pseudo_features(scene, rng: np.random.Generator, n_ghost: int, n_bump: int) -> list[dict]:
    """Detections that are not in the simulator's table: 'ghost' ellipses at random places (what a
    detector finds in noise or texture) and 'rough_bump' ellipses on extrema of the smoothed height
    (roughness bumps/dips). Returns [{"type", "mask"}]; labels come from the same rule."""
    ny, nx = scene.height.shape
    p = scene.pixel_um
    yy, xx = np.mgrid[0:ny, 0:nx]
    occupied = scene.feature_id > 0
    out = []

    def ellipse(cy, cx, a, b, th):
        X, Y = xx - cx, yy - cy
        u = X * np.cos(th) + Y * np.sin(th)
        v = -X * np.sin(th) + Y * np.cos(th)
        return (u / a) ** 2 + (v / b) ** 2 <= 1.0

    for _ in range(n_ghost):
        a = float(np.exp(rng.uniform(np.log(0.05), np.log(3.0)))) / p
        b = a / rng.uniform(1.0, 3.0)
        a, b = max(a, 1.5), max(b, 1.5)
        m = ellipse(rng.uniform(0, ny), rng.uniform(0, nx), a, b, rng.uniform(0, np.pi))
        if m.sum() >= 6 and (m & occupied).sum() <= 0.2 * m.sum():
            out.append({"type": "ghost", "mask": m})
    if n_bump:
        sc = float(np.exp(rng.uniform(np.log(0.08), np.log(2.0)))) / p
        hs = ndi.gaussian_filter(scene.height, max(sc / 2, 0.7))
        hp = hs - ndi.gaussian_filter(scene.height, max(3 * sc, 2.0))
        loc = (ndi.maximum_filter(np.abs(hp), size=int(max(3, 2 * sc))) == np.abs(hp))
        cand = np.argwhere(loc)
        if len(cand):
            order = np.argsort(-np.abs(hp[loc]))[: 4 * n_bump]
            pick = rng.permutation(order)[:n_bump]
            for k in pick:
                cy, cx = cand[k]
                r = max(sc * rng.uniform(0.6, 1.4), 1.5)
                m = ellipse(cy, cx, r, r / rng.uniform(1.0, 1.8), rng.uniform(0, np.pi))
                if m.sum() >= 6:
                    out.append({"type": "rough_bump", "mask": m})
    return out
