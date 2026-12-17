"""Cross-modal feature table: find features, measure them in every channel, explain their contrast.

Task 1 ("is a feature's contrast compositional, topographic, or both?") and Task 4 ("transfer the
workflow across brass, polymer and wire; which signals support each conclusion; how confidence
changes across channels and scales") of problem 1.22, delivered as one per-feature evidence table.

    from fimi.features import build_features, load_features
    df, labels = build_features("brass", "main")     # also ("polymer","fine"), ("polymer","broad"), ("wire","60um")
    df, labels = load_features("brass", "main")      # cached by scripts/run_features.py

Frames and coordinates
----------------------
Every map is put on a *work grid* that is the field's reference SE raster (brass ``main/se``,
polymer ``fine/sem_se_7p5kV`` and ``broad/sem_se``, wire ``60um/se``) or, for the 4000 x 4000 wire
SE, that raster binned 4 x 4 (60 nm pixels; features are >= 0.3 um). Every other channel goes
through ``fimi.registration.registered`` (measured transforms, never nominal stage coordinates).
Table coordinates (``cx_um`` ... ``bbox_y1_um``) are nominal stage um in the reference raster's
frame, so ``ref_channel.world_to_pixel(cx_um, cy_um)`` gives reference pixels. ``cx_um, cy_um`` is
the centroid, which for a ring, a branched scratch or a multi-part mask lies outside the feature
(``centroid_in_mask`` False); ``site_x_um, site_y_um`` is the pole of inaccessibility of the mask
(`inner_point`), always inside it, ``site_radius_um`` from the mask's edge: markers and point or
line measurements go there.
``border_dist_um`` and ``bsd_edge_dist_um`` give the gap between the mask and the border of the
field / the edge of the BSD data (0 = the feature touches or crosses it and is cut off there).
``bsd_sq_nm`` uses only Sq windows that lie inside the BSD data (`sq_map`); ``bsd_sq_coverage`` is the
share of the mask that has one. The label image
(int32, 0 = background, value = row index + 1) is saved on the full reference raster. Discrete
features are painted over phase regions, so a region's label covers the region minus the discrete
features inside it (its measurements use the same pixels).

Heights are signed relative to the local surroundings (negative = depression): a plane is fitted
to a ring around the feature and subtracted. ``*_height_nm`` is the peak relief (2nd/98th
percentile of the plane-referenced, lightly smoothed map, on the side of the median relief);
``*_relief_mean_nm`` (added column) is the median relief, which the inference uses.

Evidence and inference (summary; details in `infer` and docs/findings/task1_task4_contrast.md)
-------------------------------------------------------------------------------------------------
Two binary latent properties per feature: T = "the feature has surface relief beyond the local
background" and C = "the feature differs in material (elemental composition, mean Z, or phase)
from its surroundings". Each measured signal is turned into a z-score against an empirical null
(the same mask and ring placed at random background positions) and then into a likelihood ratio
with a fixed, documented shape (`likelihood_ratio`). Items bearing on T are multiplied, then the
group total is clipped; the same for C. A modality that cannot resolve the feature (feature
narrower than its pixel, interaction volume, tip limit or registration error) may only add
positive evidence ("cannot say no"); a modality that does not cover the feature adds nothing.
Priors are leave-one-out base rates of T and C among same-kind features whose evidence was
resolvable (hierarchical fallback: field, then 0.5). Output probabilities:
p_topography = P(T)(1-P(C)), p_composition = (1-P(T))P(C), p_both = P(T)P(C),
p_undetermined = (1-P(T))(1-P(C)) (contrast explained by neither: artifact, charging,
contamination or a spurious detection). ``contrast_cause`` is the most probable of the four, or
"undetermined" if none reaches 0.5. ``confidence`` is that largest probability.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "features"

FIELDS = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "60um")]

# reference raster of each field (the registration reference frame) and work-grid binning
REFERENCE = {("brass", "main"): "main/se", ("polymer", "fine"): "fine/sem_se_7p5kV",
             ("polymer", "broad"): "broad/sem_se", ("wire", "60um"): "60um/se"}
WORK_BIN = {("wire", "60um"): 4}  # work-grid binning of the reference raster (wire 15 nm -> 60 nm); others 1

# AFM ground truth (fimi.afm.ground_truth field) and the channel whose registered frame it lives in
AFM_SOURCE = {("brass", "main"): ("main", "main/afm_trace_raw"),
              ("polymer", "fine"): ("fine", "fine/fire_topography_trace"),
              ("polymer", "broad"): ("broad", "broad/afm_topography_trace"),
              ("wire", "60um"): ("20um", "20um/afm_topography_retrace")}
FIRE_CHANNELS = {("polymer", "fine"): "fine", ("polymer", "broad"): "broad"}
SE_EXTRA = {("polymer", "fine"): {"se15": "fine/sem_se_15kV"}}
BSD_FIELDS = {("brass", "main"), ("polymer", "fine"), ("polymer", "broad")}
EDS_FIELD = {("brass", "main"): "main", ("polymer", "fine"): "fine", ("wire", "60um"): "60um"}

SQ_WINDOW_UM = 1.0              # window of the local roughness Sq reported in afm_sq_nm / bsd_sq_nm
SQ_MIN_VALID = 0.98             # an Sq window counts only if >= this fraction of its pixels hold data (sq_map)
BEAM_KV = {("brass", "main"): 15.0, ("polymer", "fine"): 7.5, ("polymer", "broad"): 7.5, ("wire", "60um"): 15.0}

# Physical lateral resolution of each modality (um), before registration error. Sources:
#  bsd_height: lower edge of the band where BSD slopes are integrable and above noise
#              (docs/findings/bsd.md section 3: 0.5-8 um brass and polymer fine, 1-8 um broad).
#  bsd_sum   : 0.15 um, the edge sharpness of the sum image (sets the detection floor only).
#  bsd       : the larger of the BSE escape footprint (~0.3 x Kanaya-Okayama range: 0.95 um brass at
#              15 kV, 1.8-2.1 um PS/LDPE at 7.5 kV; docs/literature.md s. 0) and the 0.5 um lower
#              edge of the band where BSD slopes carry height information (task2_geometry.md s. 2.2:
#              no skill below 0.5 um; brass scratches 8 nm deep in AFM are invisible to BSD height).
#              A narrower feature gets "cannot say" from the BSD, not "no". BSD heights of features
#              wider than BSD_HEIGHT_MAX_UM are flagged (bsd_height_in_band = False).
#  afm       : ~0.2 um, below which widths and depths are tip-limited (docs/findings/afm.md s. 4, 9).
#  eds       : brass 0.9 um (2 x 2 px needed for a 2-sigma phase call, X-ray range ~0.4 um,
#              eds.md); wire 0.5 um (15 kV X-ray range, eds.md; maps are 60 nm px); polymer: the
#              Si-K X-ray footprint is ~2.9 um and the map is not registrable (registration.md).
#  fire      : as AFM.
RESOLUTION_UM = {
    ("brass", "main"): {"se": 0.06, "bsd_sum": 0.15, "bsd": 0.5, "bsd_height": 0.5, "afm": 0.2, "eds": 0.9},
    ("polymer", "fine"): {"se": 0.08, "se15": 0.08, "bsd_sum": 0.15, "bsd": 0.55, "bsd_height": 0.5, "afm": 0.2,
                          "fire": 0.2, "eds": 2.9},
    ("polymer", "broad"): {"se": 0.07, "bsd_sum": 0.15, "bsd": 0.6, "bsd_height": 0.5, "afm": 0.2, "fire": 0.2},
    ("wire", "60um"): {"se": 0.06, "afm": 0.2, "eds": 0.5},
}
# EDS on the polymer could not be registered (registration.md): nominal placement only, +-10 um.
POLYMER_EDS_NOMINAL_SIGMA_UM = 10.0
BSD_HEIGHT_MAX_UM = 8.0         # BSD height unreliable above this lateral scale (task2_geometry.md)


# ----------------------------------------------------------------------------- small utilities

def _robust_sd(a) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def _bin(a: np.ndarray, b: int) -> np.ndarray:
    if b == 1:
        return np.asarray(a, float)
    ny, nx = a.shape
    a = np.asarray(a[: ny // b * b, : nx // b * b], float)
    return np.nanmean(a.reshape(ny // b, b, nx // b, b), axis=(1, 3))


def sq_map(height: np.ndarray, px: float, window_um: float = SQ_WINDOW_UM) -> np.ndarray:
    """Local roughness Sq (fimi.afm.local_roughness, plane-leveled square windows) of a map whose data
    need not reach the array border, e.g. a channel registered onto the work grid.

    local_roughness fills missing pixels with the map median, so a window that reaches past the edge of
    the data sees a step that is not on the sample (polymer fine: median BSD Sq 13 nm within 0.5 um of
    the BSD edge against 2.2 nm elsewhere), and it blanks only the windows cut by the *array* border.
    Here a window counts only if >= SQ_MIN_VALID of its pixels hold data: everything within half a
    window of the data edge is NaN, isolated missing pixels are tolerated as before."""
    from fimi.afm import local_roughness
    v = np.isfinite(height)
    sq = local_roughness(height, px, window_um)
    w = max(3, int(round(window_um / px)) | 1)                 # the window local_roughness uses
    frac = ndi.uniform_filter(v.astype(float), w, mode="constant", cval=0.0)
    return np.where(v & (frac >= SQ_MIN_VALID - 1e-9), sq, np.nan)


def inner_point(pix: np.ndarray, shape) -> tuple[int, int, float]:
    """(row, col, radius in pixels) of the pole of inaccessibility of a pixel set: the mask pixel farthest
    from the mask's own edge (center of its largest inscribed circle); among equally deep pixels the one
    nearest the centroid. Unlike the centroid it is always a pixel of the mask (rings, branched and
    multi-part masks), so it is where a marker or a point measurement belongs. The array border counts
    as an edge, so the point also keeps away from the border of the field."""
    rr, cc = np.unravel_index(np.asarray(pix), shape)
    r0, c0 = int(rr.min()), int(cc.min())
    m = np.zeros((int(rr.max()) - r0 + 3, int(cc.max()) - c0 + 3), bool)
    m[rr - r0 + 1, cc - c0 + 1] = True
    d = ndi.distance_transform_edt(m)
    cand = np.argwhere(d >= d.max() - 1e-9)
    cen = np.array([rr.mean() - r0 + 1, cc.mean() - c0 + 1])
    k = int(np.argmin(((cand - cen) ** 2).sum(1)))
    return int(cand[k, 0]) + r0 - 1, int(cand[k, 1]) + c0 - 1, float(d.max())


def data_edge_distance(cover: np.ndarray) -> np.ndarray:
    """Per pixel, the gap in pixels to the nearest pixel outside a channel's data footprint (the coverage
    mask with its holes filled, so isolated missing pixels are not an edge; beyond the array counts as
    outside): 0 for pixels outside the footprint and for footprint pixels adjacent to its edge."""
    foot = ndi.binary_fill_holes(np.asarray(cover, bool))
    d = ndi.distance_transform_edt(np.pad(foot, 1, constant_values=False))[1:-1, 1:-1]
    return np.clip(d - 1.0, 0.0, None)


def _derived_channel(like, name: str, data: np.ndarray, extent=None, field: str | None = None):
    """A fimi.io.Channel carrying `data` (no file), in `like`'s frame unless `field`/`extent` given."""
    from fimi.io import Channel
    ch = Channel(like.sample, field or like.field, name, "derived", Path(f"<features:{name}>"), "",
                 tuple(extent if extent is not None else like.extent), note="fimi.features work array")
    ch.__dict__["data"] = np.asarray(data)
    return ch


def work_grid(sample, fld: str):
    """(reference channel, work channel, bin factor). The work channel has the reference's key,
    so `registered(src, work, sample)` uses the reference frame."""
    ref = sample[REFERENCE[(sample.name, fld)]]
    b = WORK_BIN.get((sample.name, fld), 1)
    if b == 1:
        return ref, ref, 1
    x0, x1, y0, y1 = ref.extent
    ny, nx = ref.shape
    dx, dy = (x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)
    nbx, nby = nx // b, ny // b
    ext = (x0 + (b - 1) / 2 * dx, x0 + ((nbx - 1) * b + (b - 1) / 2) * dx,
           y0 + (b - 1) / 2 * dy, y0 + ((nby - 1) * b + (b - 1) / 2) * dy)
    from fimi.io import Channel
    work = Channel(ref.sample, ref.field, ref.name, ref.kind, ref.path, ref.units, ext, note=f"{b}x{b} binned reference")
    work.__dict__["data"] = _bin(ref.data, b)
    return ref, work, b


def _transforms():
    from fimi.registration import load_transforms
    return load_transforms()


def reg_sigma(sample: str, key: str, transforms=None, local: bool = True) -> float:
    """Pixelwise 1-sigma registration budget (um) of channel `key` against the reference raster."""
    from fimi.registration import frame_of
    t = transforms or _transforms()
    try:
        _, fr = frame_of(sample, key, t)
    except KeyError:
        return float("nan")
    if fr.get("reference"):
        return 0.0
    if fr.get("affine_um") is None:
        return float("nan")
    if local and fr.get("pixelwise_error_budget_with_local_um") is not None:
        return float(fr["pixelwise_error_budget_with_local_um"])
    v = fr.get("pixelwise_error_budget_um")
    return float(v) if v is not None else float("nan")


def _reg(src, work, sample, data=None, order=1, local=True, min_grade="usable"):
    from fimi.registration import registered
    return registered(src, work, sample, data=data, order=order, local=local, min_grade=min_grade)


# ----------------------------------------------------------------------------- calibrated BSD height

def calibrated_bsd_height(sample, fld: str, r=None, transforms=None) -> dict:
    """AFM-calibrated BSD height (um) and 1-sigma (um) on the BSD grid, from
    `fimi.calibrate.calibrated_bsd_height(sample, field, gain="afm")` (Task 2) with the leak-correction
    setting of fimi.calibrate.LEAK_CORRECTION_RULE (OFF on every field; no AFM used to choose it).

    The gain and its relative uncertainty come from one place, the task2 calibration record
    (fimi.calibrate.gain_record, outputs/task2/summary.json). If that record or the task2 error model is
    missing this raises fimi.calibrate.CalibrationMissing: run scripts/run_task2.py first (or
    scripts/run_all.py, which runs the steps in order). There is no fallback gain fit, so running
    features before or after task2 can no longer give different gain sigmas.

    Returns {"height_um", "sigma_um", "gain", "gain_sigma" (relative 1-sigma, task2 total),
    "gain_sigma_components", "source", "r", "leak"} (r: the BSDResult whose slopes this module uses)."""
    from fimi import bsd
    from fimi.calibrate import calibrated_bsd_height as _external, default_leak_correction, gain_record
    from fimi.io import load_sample
    s = load_sample(sample) if isinstance(sample, str) else sample
    leak = bool(default_leak_correction(s.name, fld))
    rec = gain_record(s.name, fld)                     # raises CalibrationMissing (no silent fallback)
    if r is None:
        r = bsd.reconstruct(s, fld, leak_correction=leak)
    out = _external(s.name, fld, gain="afm", leak_correction=leak)
    if np.shape(out.height_um) != r.height.shape:
        raise RuntimeError(f"calibrated height shape {np.shape(out.height_um)} != BSD grid {r.height.shape}")
    gs = float(out.gain_info["gain_rel_sigma_total"])
    if not np.isclose(gs, rec["gain_rel_sigma_total"]) or not np.isclose(out.gain, rec["gain"]):
        raise RuntimeError(f"gain / sigma of {s.name}/{fld} disagree with the task2 record: "
                           f"{out.gain}, {gs} vs {rec['gain']}, {rec['gain_rel_sigma_total']}")
    return {"height_um": np.asarray(out.height_um, float), "sigma_um": np.asarray(out.sigma_um, float),
            "gain": float(out.gain), "gain_sigma": gs,
            "gain_sigma_components": {k: rec[k] for k in ("gain_rel_sigma_halves", "gain_rel_sigma_registration",
                                                          "gain_rel_sigma_eiv", "gain_rel_sigma_z_scale") if k in rec},
            "leak": leak, "polarity": out.polarity, "leak_correction_external": out.leak_correction,
            "notes": list(out.notes or []), "source": "fimi.calibrate.calibrated_bsd_height (task2 gain record)", "r": r}


# ----------------------------------------------------------------------------- the co-registered stack

@dataclass
class Stack:
    """All channels of one field on the work grid (see module docstring)."""
    sample: str
    field: str
    ref: Any                      # reference Channel (full resolution)
    work: Any                     # work-grid Channel (ref itself, or binned)
    bin: int
    px: float                     # work pixel (um)
    maps: dict                    # name -> (ny, nx) float array on the work grid (NaN = no data)
    cover: dict                   # modality -> bool coverage mask on the work grid
    res: dict                     # modality -> physical resolution (um)
    reg: dict                     # modality -> registration 1-sigma (um) against the reference
    eds: dict = dc_field(default_factory=dict)   # EDS-grid arrays (flattened) + "index" map on work grid
    info: dict = dc_field(default_factory=dict)

    @property
    def shape(self):
        return self.work.shape


def build_stack(sample: str, fld: str, verbose: bool = True) -> Stack:
    """Load every modality of one field and put it on the work grid through measured transforms."""
    from fimi.io import load_sample
    s = load_sample(sample)
    t = _transforms()
    ref, work, b = work_grid(s, fld)
    px = abs(work.pixel_size[0])
    key = (sample, fld)
    maps: dict = {}
    cover: dict = {}
    reg: dict = {}
    info: dict = {"reference": ref.key, "bin": b, "work_px_um": px, "beam_kV": BEAM_KV[key]}
    log = (lambda *a: print(f"[features {sample}/{fld}]", *a)) if verbose else (lambda *a: None)

    # --- SE (reference) and extra SE frames
    maps["se"] = np.asarray(work.data, float)
    cover["se"] = np.isfinite(maps["se"])
    reg["se"] = 0.0
    for name, k in SE_EXTRA.get(key, {}).items():
        maps[name] = _reg(s[k], work, s)
        cover[name] = np.isfinite(maps[name])
        reg[name] = reg_sigma(sample, k, t)
    # --- BSD
    if key in BSD_FIELDS:
        log("BSD reconstruct + calibration")
        cal = calibrated_bsd_height(s, fld, transforms=t)
        r = cal["r"]
        g = r.grid
        att = r.attribution["energy"]
        slope = np.hypot(r.slope_x, r.slope_y)
        hard = ((r.flags & __import__("fimi.bsd", fromlist=["HARD_FLAGS"]).HARD_FLAGS) > 0).astype(float)
        for name, arr, order in (("bsd_contrast", r.contrast, 1), ("bsd_slope", slope, 1),
                                 ("bsd_sx", r.slope_x, 1), ("bsd_sy", r.slope_y, 1),
                                 ("bsd_height", cal["height_um"], 1), ("bsd_height_sigma", cal["sigma_um"], 1),
                                 ("bsd_hard", hard, 0), ("bsd_E_comp", att["composition"], 1),
                                 ("bsd_E_slope", att["slope"], 1), ("bsd_E_total", att["total"], 1)):
            maps[name] = _reg(g, work, s, data=np.where(r.model.bad, np.nan, arr) if order == 1 else arr, order=order)
        # common-mode contrast predicted from slope magnitude alone (binned medians over the field):
        # tilt-dependent yield and edge darkening; used to ask whether relief explains the sum contrast
        maps["bsd_sum_pred"] = _reg(g, work, s, data=_sum_from_slope(r.contrast, slope, r.valid, r.pixel_size_um[0]))
        cover["bsd"] = np.isfinite(maps["bsd_contrast"])
        reg["bsd"] = reg_sigma(sample, g.key, t)
        info["bsd"] = {"calibration_source": cal["source"], "gain": cal["gain"], "gain_rel_sigma": cal["gain_sigma"],
                       "leak_correction": cal.get("leak", r.info["leak"]["applied"]),
                       "gain_corr": cal.get("corr"), "leak_w": r.info["leak"]["w"], "leak_applied": r.info["leak"]["applied"],
                       "geometry_azimuths": getattr(r.geometry, "azimuth_deg", None),
                       "slope_noise_per_px": r.info["slope_noise_per_px_per_gain"] * abs(r.gain),
                       "contrast_noise_per_px": float(r.model.noise["mode"]["common"] / 2.0)}
    # --- AFM ground truth (+ local roughness) and FIRE
    afm_fld, afm_key = AFM_SOURCE[key]
    from fimi import afm as afmmod
    log("AFM ground truth")
    gt = afmmod.ground_truth(sample, afm_fld)
    src = s[afm_key]
    apx = abs(gt.pixel_um[0])
    hz = np.where(np.isfinite(gt.height), gt.height, np.nan)
    sq = afmmod.local_roughness(hz, apx, SQ_WINDOW_UM)
    gx, gy = afmmod.slope_maps(np.where(np.isfinite(hz), hz, np.nanmedian(hz)), apx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    maps["afm_height"] = _reg(src, work, s, data=hz)
    maps["afm_sigma"] = _reg(src, work, s, data=gt.uncertainty)
    maps["afm_valid"] = _reg(src, work, s, data=gt.valid.astype(float), order=0)
    maps["afm_sq"] = _reg(src, work, s, data=sq)
    maps["afm_slope_deg"] = _reg(src, work, s, data=slope_deg)
    cover["afm"] = np.isfinite(maps["afm_height"])
    reg["afm"] = reg_sigma(sample, afm_key, t)
    info["afm"] = {"source": gt.source, "valid_fraction": gt.info.get("valid_fraction"), "pixel_um": apx,
                   "single_pass_noise_nm": gt.info.get("single_pass_noise_nm")}
    if key in FIRE_CHANNELS:
        f = FIRE_CHANNELS[key]
        logk, adh = [], []
        for d in ("trace", "retrace"):
            ks, ka = f"{f}/fire_stiffness_{d}", f"{f}/fire_adhesion_{d}"
            k = np.asarray(s[ks].data, float)
            logk.append(_reg(s[ks], work, s, data=np.log10(np.where(k > 0, k, np.nan))))
            adh.append(_reg(s[ka], work, s))
        maps["fire_logk"] = np.nanmean(np.stack(logk), 0) if np.isfinite(logk[1]).any() else logk[0]
        maps["fire_adh"] = np.nanmean(np.stack(adh), 0) if np.isfinite(adh[1]).any() else adh[0]
        cover["fire"] = np.isfinite(maps["fire_logk"])
        reg["fire"] = reg_sigma(sample, f"{f}/fire_stiffness_trace", t)
    # --- EDS
    eds: dict = {}
    if key in EDS_FIELD:
        eds = _eds_stack(s, key, work, t, maps, cover, reg, info, log)
    res = dict(RESOLUTION_UM[key])
    return Stack(sample, fld, ref, work, b, px, maps, cover, res, reg, eds, info)


def _sum_from_slope(contrast, slope, valid, px, nbins: int = 24) -> np.ndarray:
    """Common-mode contrast expected from slope magnitude alone: binned medians of the contrast
    against |slope| over the whole field (robust to a minority of composition features, which sit
    at low slope), interpolated; zero-slope level removed. Both inputs smoothed at 1.5 px. The
    contrast is high-passed first (minus its 3-um Gaussian low-pass) so that a large region that is
    both dark and sloped (polymer broad: the thick mound) cannot teach the curve that slope means
    dark: edge and tilt effects are local, region-scale material contrast is not."""
    lp = _smooth_nan(np.where(valid, contrast, np.nan), valid & np.isfinite(contrast), 3.0 / abs(px))
    c = ndi.gaussian_filter(np.nan_to_num(contrast - lp), 1.5)
    sl = ndi.gaussian_filter(np.nan_to_num(slope), 1.5)
    m = valid & np.isfinite(contrast) & np.isfinite(slope)
    edges = np.unique(np.quantile(sl[m], np.linspace(0, 1, nbins + 1)))
    idx = np.clip(np.digitize(sl[m], edges) - 1, 0, len(edges) - 2)
    med = np.array([np.median(c[m][idx == i]) if (idx == i).sum() > 50 else np.nan for i in range(len(edges) - 1)])
    ctr = 0.5 * (edges[:-1] + edges[1:])
    ok = np.isfinite(med)
    pred = np.interp(sl, ctr[ok], med[ok])
    return pred - med[ok][0]


def _eds_stack(s, key, work, t, maps, cover, reg, info, log) -> dict:
    """EDS class probabilities on the work grid, plus an EDS-pixel index map so that per-feature
    EDS statistics are computed on the native EDS pixels with coverage weights."""
    from fimi import eds as edsmod
    sample, fld = key
    efld = EDS_FIELD[key]
    log("EDS classify")
    cl = edsmod.classify(s, efld)
    H, W = cl.labels.shape
    idx = np.arange(H * W, dtype=float).reshape(H, W)
    out = {"legend": list(cl.legend), "shape": (H, W), "prob": cl.prob.reshape(len(cl.legend), -1)}
    ch = cl.to_channel("index", idx)
    if sample == "polymer":
        # not registrable (registration.md): nominal footprint only, no per-pixel use
        x0, x1, y0, y1 = cl.extent
        wx, wy = work.pixel_to_world(*np.meshgrid(np.arange(work.shape[1]), np.arange(work.shape[0])))
        m = POLYMER_EDS_NOMINAL_SIGMA_UM
        cover["eds"] = (wx > min(x0, x1) + m) & (wx < max(x0, x1) - m) & (wy > min(y0, y1) + m) & (wy < max(y0, y1) - m)
        reg["eds"] = POLYMER_EDS_NOMINAL_SIGMA_UM
        out["registered"] = False
        info["eds"] = {"legend": out["legend"], "registered": False,
                       "note": "polymer fine EDS: no registration transform (registration.md); nominal +-10 um"}
        return out
    ind = _reg(ch, work, s, order=0)
    maps["eds_index"] = ind
    cover["eds"] = np.isfinite(ind)
    reg["eds"] = reg_sigma(sample, ch.key, t)
    out["registered"] = True
    for k, name in enumerate(cl.legend):
        maps[f"eds_p{k}"] = _reg(cl.to_channel(f"p{k}", cl.prob[k]), work, s, order=1)
    lab = np.full(work.shape, np.nan)
    ii = np.isfinite(ind)
    lab[ii] = cl.labels.ravel()[ind[ii].astype(int)]
    maps["eds_label"] = lab
    if sample == "brass":
        mp = cl.maps
        out["coord"] = np.asarray(mp["zn_fraction"], float).ravel()
        out["coord_sigma"] = np.asarray(mp["zn_fraction_sigma"], float).ravel()
        out["coord_name"] = "Zn K fraction Zn/(Cu+Zn)"
        out["yield"] = np.asarray(mp["total_counts"], float).ravel()
        out["yield_poisson"] = True
        minor = {}
        for el in ("Pb_M", "Mn_K", "Fe_K", "S_K", "Si_K", "Al_K", "O_K", "Sn_L"):
            p = ROOT / "outputs" / "eds" / f"brass_minor_{el}_net.npy"
            if p.exists():
                a = np.load(p)
                if a.shape == (H, W):
                    minor[el] = a.astype(float).ravel()
        out["minor"] = minor
        info["eds"] = {"legend": out["legend"], "registered": True, "coord": out["coord_name"],
                       "minor_elements": sorted(minor), "minor_source": "outputs/eds/brass_minor_*_net.npy (run_eds.py)"}
        maps["eds_coord"] = _gather(out["coord"], ind)
    else:  # wire: normalized vendor maps, no counts
        f = cl.maps
        nb, cu, sn = (np.asarray(f[e], float).ravel() for e in ("Nb", "Cu", "Sn"))
        out["coord"] = nb / (nb + cu + 1e-3)
        out["coord_sigma"] = None
        out["coord_name"] = "Nb/(Nb+Cu) of normalized maps (no counts)"
        out["yield"] = nb + cu + sn
        out["yield_poisson"] = False
        out["minor"] = {"Ta": np.asarray(f["Ta"], float).ravel(), "Sn": sn}
        info["eds"] = {"legend": out["legend"], "registered": True, "coord": out["coord_name"],
                       "note": "vendor normalized maps: no Poisson sigma; sigma from pixel scatter"}
        maps["eds_coord"] = _gather(out["coord"], ind)
    return out


def _gather(flat: np.ndarray, ind: np.ndarray) -> np.ndarray:
    out = np.full(ind.shape, np.nan)
    ii = np.isfinite(ind)
    out[ii] = flat[ind[ii].astype(int)]
    return out


# ----------------------------------------------------------------------------- detection

DETECT_SCALES_UM = (0.08, 0.2, 0.5, 1.2, 3.0)   # Gaussian sigma of the difference-of-Gaussians (surround 3x)
COARSE_UM = 1.0                 # scales >= this find extended features; finer scales find compact ones
Z_CORE, Z_GROW = 5.0, 2.5       # hysteresis on the noise-normalized DoG response (robust z)
H_SPLIT = 3.0                   # dynamic (in z) a local maximum needs to seed its own object
REGION_AREA_UM2 = 40.0          # larger candidates are regions (painted under discrete features)
HALO_UM = 0.5                   # a candidate lying >= 60 % within this of a larger feature joins it (rims, halos)
LINE_MIN_LEN_UM, LINE_MIN_ELONG = 1.0, 5.0

# detection channels: map name -> (detected_in tag, modality, mask priority: lower wins the mask)
DETECT_CHANNELS = {
    "se": ("se", "se", 0), "bsd_contrast": ("bsd_sum", "bsd_sum", 0), "se15": ("se15", "se15", 1),
    "afm_height": ("afm", "afm", 2), "fire_logk": ("fire_stiffness", "fire", 3), "fire_adh": ("fire_adhesion", "fire", 3),
    "bsd_height": ("bsd_height", "bsd_height", 4), "eds_coord": ("eds_ratio", "eds", 5),
}
LINE_CHANNELS = ("se", "bsd_contrast", "afm_height")


@dataclass
class Cand:
    tag: str                      # detected_in key
    modality: str
    priority: int
    polarity: int                 # +1 bright / raised / stiff / high ratio, -1 the opposite, 0 class region
    pix: np.ndarray               # flat indices on the work grid
    scale_um: float
    peak_z: float
    shape: str = "blob"           # blob | line | region | hotspot
    label: str = ""               # class name for class regions / element for hotspots


def _smooth_nan(a: np.ndarray, valid: np.ndarray, sigma_px: float) -> np.ndarray:
    """Normalized (NaN-aware) Gaussian smoothing; large sigmas run on a block-reduced grid."""
    x = np.where(valid, a, 0.0)
    w = valid.astype(float)
    k = int(sigma_px // 4) if sigma_px > 8 else 1
    if k > 1:
        ny, nx = a.shape
        py, px_ = (-ny) % k, (-nx) % k
        xs = np.pad(x, ((0, py), (0, px_)), mode="edge").reshape((ny + py) // k, k, (nx + px_) // k, k).sum((1, 3))
        ws = np.pad(w, ((0, py), (0, px_)), mode="edge").reshape((ny + py) // k, k, (nx + px_) // k, k).sum((1, 3))
        num = ndi.gaussian_filter(xs, sigma_px / k, mode="nearest")
        den = ndi.gaussian_filter(ws, sigma_px / k, mode="nearest")
        sm = num / np.maximum(den, 1e-9)
        sm = ndi.zoom(sm, k, order=1, mode="nearest", grid_mode=True)[:ny, :nx]
        return sm
    num = ndi.gaussian_filter(x, sigma_px, mode="nearest")
    den = ndi.gaussian_filter(w, sigma_px, mode="nearest")
    return num / np.maximum(den, 1e-9)


def dog_z(a: np.ndarray, valid: np.ndarray, sigma_px: float, ratio: float = 3.0) -> np.ndarray:
    """Difference of Gaussians (center sigma, surround ratio*sigma) in units of its robust SD over
    the valid area: a local-contrast significance map at one scale. NaN outside `valid`."""
    d = _smooth_nan(a, valid, sigma_px) - _smooth_nan(a, valid, ratio * sigma_px)
    v = valid & ndi.binary_erosion(valid, iterations=max(1, int(sigma_px)))
    sd = _robust_sd(d[v]) if v.sum() > 100 else _robust_sd(d[valid])
    z = d / (sd if sd > 0 else 1.0)
    return np.where(valid, z, np.nan)


def _components(mask: np.ndarray, min_px: int):
    lab, n = ndi.label(mask)
    if n == 0:
        return []
    objs = ndi.find_objects(lab)
    out = []
    for i, sl in enumerate(objs, 1):
        sub = lab[sl] == i
        if sub.sum() < min_px:
            continue
        rr, cc = np.nonzero(sub)
        out.append(np.ravel_multi_index((rr + sl[0].start, cc + sl[1].start), mask.shape))
    return out


def _blob_candidates(st: Stack, mapname: str) -> list[Cand]:
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    from skimage.filters import apply_hysteresis_threshold
    tag, mod, prio = DETECT_CHANNELS[mapname]
    a = st.maps[mapname]
    valid = np.isfinite(a)
    if valid.sum() < 1000:
        return []
    res = st.res.get(mod, st.res.get("se"))
    # imaging channels: pixel-limited detection floor; integrated BSD height and EDS: resolution-limited
    smin = max(1.5 * st.px, 0.5 * res) if mod in ("bsd_height", "eds") else 1.5 * st.px
    scales = [s for s in DETECT_SCALES_UM if s >= smin * 0.999]
    zs = {s: dog_z(a, valid, s / st.px) for s in scales}
    out = []
    for pol in (1, -1):
        fine = [s for s in scales if s < COARSE_UM]
        coarse = [s for s in scales if s >= COARSE_UM]
        # coarse: extended features, one component per connected hysteresis region (union of coarse scales)
        big = []
        if coarse:
            envc = np.nanmax(np.stack([pol * zs[s] for s in coarse]), 0)
            envc = np.nan_to_num(envc, nan=0.0)
            hm = apply_hysteresis_threshold(envc, Z_GROW, Z_CORE)
            for pix in _components(hm, int(max(8, 3.0 / st.px ** 2))):        # >= 3 um^2
                big.append(Cand(tag, mod, prio, pol, pix, coarse[int(np.argmax([np.nanmax(pol * zs[s].flat[pix]) for s in coarse]))],
                                float(envc.flat[pix].max()), "blob"))
        small = []
        if fine:
            env = np.nan_to_num(np.nanmax(np.stack([pol * zs[s] for s in fine]), 0), nan=0.0)
            hm = apply_hysteresis_threshold(env, Z_GROW, Z_CORE)
            if hm.any():
                mk, _ = ndi.label(h_maxima(np.clip(env, 0, 200), H_SPLIT) & hm)
                lab = watershed(-env, mk, mask=hm)
                objs = ndi.find_objects(lab)
                for i, sl in enumerate(objs, 1):
                    if sl is None:
                        continue
                    sub = lab[sl] == i
                    rr, cc = np.nonzero(sub)
                    pix = np.ravel_multi_index((rr + sl[0].start, cc + sl[1].start), lab.shape)
                    pk = env.flat[pix].max()
                    smax = fine[int(np.argmax([np.nanmax(pol * zs[s].flat[pix]) for s in fine]))]
                    if pk < Z_CORE or pix.size < max(4, int(0.25 * np.pi * (smax / st.px) ** 2)):
                        continue
                    small.append(Cand(tag, mod, prio, pol, pix, smax, float(pk), "blob"))
        # a coarse object that is a cluster of >= 3 fine objects covering >= 40 % of it is dropped
        # (the fine objects are the features); otherwise it absorbs the fine objects inside it
        keep_small = np.ones(len(small), bool)
        own = np.zeros(a.size, np.int32)
        for j, c in enumerate(small):
            own[c.pix] = j + 1
        for c in big:
            ids, cnt = np.unique(own[c.pix], return_counts=True)
            inside = [(i - 1, n) for i, n in zip(ids, cnt) if i > 0 and n >= 0.5 * small[i - 1].pix.size]
            cover = sum(n for _, n in inside) / c.pix.size
            if len(inside) >= 3 and cover >= 0.4:
                continue
            for i, _ in inside:
                keep_small[i] = False
            out.append(c)
        out += [c for c, k in zip(small, keep_small) if k]
    return [r for r in (_refine(a, valid, c, st.px) for c in out) if r is not None]


def _refine(a: np.ndarray, valid: np.ndarray, c: Cand, px: float) -> Cand | None:
    """Half-maximum mask: inside the candidate's footprint grown by one detection scale, keep the
    connected pixels whose lightly smoothed contrast against the surrounding ring is >= half of
    the candidate's peak contrast and that touch the candidate; holes filled."""
    ny, nx = a.shape
    rr, cc = np.unravel_index(c.pix, a.shape)
    grow = max(2, int(round(c.scale_um / px)))
    pad = grow + max(3, int(round(0.5 / px)))
    r0, r1, c0, c1 = max(0, rr.min() - pad), min(ny, rr.max() + pad + 1), max(0, cc.min() - pad), min(nx, cc.max() + pad + 1)
    sub = a[r0:r1, c0:c1]
    v = valid[r0:r1, c0:c1]
    m0 = np.zeros(sub.shape, bool); m0[rr - r0, cc - c0] = True
    m0 = ndi.binary_fill_holes(m0)            # an edge-response annulus stands for the whole object
    sig = max(1.0, 0.15 * c.scale_um / px)
    sm = _smooth_nan(sub, v, sig)
    d = ndi.distance_transform_edt(~m0)
    ring = v & (d > grow) & (d <= pad)
    if ring.sum() < 8:
        ring = v & ~m0
    if ring.sum() < 4:
        return c
    x = c.polarity * (sm - np.median(sm[ring]))
    peak = np.percentile(x[m0 & v], 95)
    if not np.isfinite(peak) or peak <= 2 * _robust_sd(sm[ring]):     # e.g. a DoG side lobe
        return None
    m = (x >= 0.5 * peak) & v & (d <= grow)
    lab, n = ndi.label(m)
    keep = np.unique(lab[m0 & m])
    keep = keep[keep > 0]
    if keep.size == 0:
        return None
    m = ndi.binary_fill_holes(np.isin(lab, keep))
    r2, c2 = np.nonzero(m)
    if r2.size < 4:
        return None
    return Cand(c.tag, c.modality, c.priority, c.polarity, np.ravel_multi_index((r2 + r0, c2 + c0), a.shape),
                c.scale_um, c.peak_z, c.shape, c.label)


def _line_candidates(st: Stack, mapname: str) -> list[Cand]:
    from skimage.filters import sato, apply_hysteresis_threshold
    tag, mod, prio = DETECT_CHANNELS[mapname]
    a = st.maps[mapname]
    valid = np.isfinite(a)
    if valid.sum() < 1000:
        return []
    res = st.res.get(mod, 0.1)
    sig = [s / st.px for s in (0.04, 0.08) if s >= 0.5 * res] or [max(1.0, 0.5 * res / st.px)]
    x = np.where(valid, a, np.nanmedian(a))
    x = x - _smooth_nan(x, valid, 1.0 / st.px)                 # remove > ~1 um background
    r = sato(x, sigmas=sig, black_ridges=True, mode="reflect")
    v = valid & ndi.binary_erosion(valid, iterations=5)
    med, sd = np.median(r[v]), _robust_sd(r[v])
    z = np.where(v, (r - med) / (sd if sd > 0 else 1.0), 0.0)
    hm = apply_hysteresis_threshold(z, 3.0, 6.0)
    out = []
    for pix in _components(hm, 8):
        g = _geometry(pix, st.shape, st.px)
        if g["major_um"] >= LINE_MIN_LEN_UM and g["elongation"] >= LINE_MIN_ELONG:
            out.append(Cand(tag, mod, prio, -1, pix, sig[0] * st.px, float(z.flat[pix].max()), "line"))
    return out


LEVEL_CHANNELS = ("afm_height", "bsd_contrast")
LEVEL_D = 2.5                   # Ashman D (robust) needed to call a surface two-level


def _level_candidates(st: Stack, mapname: str) -> list[Cand]:
    """Two-level surfaces (a raised film region, plateaus vs network): Otsu split of the
    0.5-um-smoothed, plane-leveled map, accepted when the two levels are separated by Ashman
    D = sqrt(2)|m1 - m2| / sqrt(s1^2 + s2^2) >= LEVEL_D (medians, robust SDs) and the minority level
    holds >= 5 % of the covered area; connected pieces of either level
    >= REGION_AREA_UM2 / 4 become region candidates labeled 'high level' / 'low level'."""
    from skimage.filters import threshold_otsu
    a = st.maps.get(mapname)
    if a is None:
        return []
    tag, mod, prio = DETECT_CHANNELS[mapname]
    v = np.isfinite(a)
    if v.sum() < 1000:
        return []
    yy, xx = np.nonzero(v)
    A = np.stack([np.ones(yy.size), xx, yy], 1)
    coef, *_ = np.linalg.lstsq(A, a[v], rcond=None)
    lev = np.full(a.shape, np.nan)
    lev[v] = a[v] - A @ coef
    sm = _smooth_nan(lev, v, max(1.0, 0.5 / st.px))
    x = sm[v]
    t = threshold_otsu(x)
    hi = x > t
    if min(hi.mean(), 1 - hi.mean()) < 0.05:
        return []
    eta = math.sqrt(2) * abs(np.median(x[hi]) - np.median(x[~hi])) / math.hypot(_robust_sd(x[hi]), _robust_sd(x[~hi]))
    if not eta >= LEVEL_D:
        return []
    out = []
    for pol, m in ((1, v & (sm > t)), (-1, v & (sm <= t))):
        m = ndi.binary_opening(m, iterations=2)
        for pix in _components(m, int(0.25 * REGION_AREA_UM2 / st.px ** 2)):
            out.append(Cand(tag, mod, prio, pol, pix, 0.5, float(eta), "region",
                            "high level" if pol > 0 else "low level"))
    return out


def _class_candidates(st: Stack) -> list[Cand]:
    """Connected components of each EDS class (registered label map) >= 2 um^2: phase regions."""
    if "eds_label" not in st.maps:
        return []
    lab = st.maps["eds_label"]
    legend = st.eds["legend"]
    out = []
    for k, name in enumerate(legend):
        m = lab == k
        m = ndi.binary_opening(m, iterations=2)
        holes = ndi.binary_fill_holes(m) & ~m                 # isolated other-class EDS pixels
        hl, nh = ndi.label(holes)
        if nh:
            sizes = ndi.sum(holes, hl, np.arange(1, nh + 1))
            m |= np.isin(hl, 1 + np.flatnonzero(sizes * st.px ** 2 < 2.0))
        for pix in _components(m, int(2.0 / st.px ** 2)):
            p = st.maps[f"eds_p{k}"].flat[pix]
            anomalous = any(w in name.lower() for w in ("anomal", "low signal", "void"))
            out.append(Cand("eds_class", "eds", 5, -1 if anomalous else 0, pix, st.res["eds"], float(np.nanmean(p)),
                            "blob" if anomalous else "region", name))
    return out


def _hotspot_candidates(st: Stack) -> list[Cand]:
    """Minor-element hot spots on the native EDS grid (3x3 pooled, robust z >= 5 against the
    field), mapped to the work grid through the EDS index map."""
    if "eds_index" not in st.maps or not st.eds.get("minor") or not st.eds.get("yield_poisson"):
        return []                      # needs count-based maps (brass cube); normalized maps have no noise model
    H, W = st.eds["shape"]
    ind = st.maps["eds_index"]
    out = []
    for el, flat in st.eds["minor"].items():
        a = flat.reshape(H, W)
        pooled = ndi.uniform_filter(a, 3, mode="nearest")
        z = (pooled - np.median(pooled)) / max(_robust_sd(pooled), 1e-12)
        pk = (z >= 5.0) & (z == ndi.maximum_filter(z, 5))
        for r0, c0 in zip(*np.nonzero(pk)):
            rr, cc = np.meshgrid(np.arange(max(0, r0 - 1), min(H, r0 + 2)), np.arange(max(0, c0 - 1), min(W, c0 + 2)), indexing="ij")
            ids = np.ravel_multi_index((rr.ravel(), cc.ravel()), (H, W))
            pix = np.flatnonzero(np.isin(ind, ids.astype(float)))
            if pix.size >= 4:
                out.append(Cand(f"eds_{el.split('_')[0]}", "eds", 5, 1, pix, st.res["eds"], float(z[r0, c0]), "hotspot",
                                el.split("_")[0]))
    return out


def _geometry(pix: np.ndarray, shape, px: float) -> dict:
    """Area, centroid, equivalent diameter, axes, elongation and orientation of a pixel set.
    Orientation: major axis, degrees counter-clockwise from image +x with image-up positive
    (as displayed), in (-90, 90]."""
    rr, cc = np.unravel_index(pix, shape)
    n = pix.size
    x, y = cc.astype(float), -rr.astype(float)
    mx, my = x.mean(), y.mean()
    if n >= 3:
        cxx, cyy, cxy = ((x - mx) ** 2).mean() + 1 / 12, ((y - my) ** 2).mean() + 1 / 12, ((x - mx) * (y - my)).mean()
    else:
        cxx = cyy = 1 / 12; cxy = 0.0
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    l1 = tr / 2 + math.sqrt(max(tr ** 2 / 4 - det, 0)); l2 = max(tr / 2 - math.sqrt(max(tr ** 2 / 4 - det, 0)), 1 / 12)
    ang = 0.5 * math.degrees(math.atan2(2 * cxy, cxx - cyy))
    return {"area_um2": n * px * px, "equiv_diam_um": 2 * math.sqrt(n / math.pi) * px,
            "major_um": 4 * math.sqrt(l1) * px, "minor_um": 4 * math.sqrt(l2) * px,
            "elongation": math.sqrt(l1 / l2), "orientation_deg": ang if ang > -90 else ang + 180,
            "row": float(rr.mean()), "col": float(cc.mean()),
            "r0": int(rr.min()), "r1": int(rr.max()), "c0": int(cc.min()), "c1": int(cc.max())}


@dataclass
class Feature:
    pix: np.ndarray
    tier: str                      # "discrete" | "region"
    members: list                  # Cand list
    kind: str = ""
    subkind: str = ""

    @property
    def tags(self) -> list:
        return sorted({c.tag for c in self.members})

    def polarity(self, tag: str) -> int:
        p = [c.polarity * c.peak_z for c in self.members if c.tag == tag]
        return int(np.sign(sum(p))) if p else 0


def candidates(st: Stack) -> list[Cand]:
    """Every channel's candidates (blobs at all scales and both polarities, dark lines, EDS class
    regions, EDS minor-element hot spots)."""
    out = []
    for name in DETECT_CHANNELS:
        if name in st.maps:
            out += _blob_candidates(st, name)
    for name in LINE_CHANNELS:
        if name in st.maps:
            out += _line_candidates(st, name)
    for name in LEVEL_CHANNELS:
        out += _level_candidates(st, name)
    out += _class_candidates(st)
    out += _hotspot_candidates(st)
    return out


def merge(st: Stack, cands: list[Cand]) -> list[Feature]:
    """Merge candidates across channels and scales into features (one row per physical feature).

    Regions (class regions, or any candidate >= REGION_AREA_UM2) merge with each other at IoU >= 0.3.
    Discrete candidates are taken in mask priority (SE/BSD sum, then AFM, FIRE, BSD height, EDS)
    and by strength; a candidate joins every existing feature that it overlaps by >= 30 % of the
    smaller of the two (with a size ratio <= 10, or when it lies >= 70 % inside the feature);
    otherwise its unclaimed pixels (>= 50 % of it) start a new feature. The first (finest) channel
    sets the mask; later channels only add their tag."""
    n = int(np.prod(st.shape))
    area = lambda c: c.pix.size * st.px ** 2
    regions_c = [c for c in cands if c.shape == "region" or area(c) >= REGION_AREA_UM2]
    discrete_c = [c for c in cands if not (c.shape == "region" or area(c) >= REGION_AREA_UM2)]
    feats: list[Feature] = []
    # --- regions
    owner = np.zeros(n, np.int32)
    is_level = lambda c: c.label in ("high level", "low level")
    # a two-level surface already represented by EDS class regions (wire plateaus = Nb cores) only
    # tags those regions; otherwise the level is a region of its own and is placed first
    cls = np.zeros(n, bool)
    for c in regions_c:
        if c.tag == "eds_class":
            cls[c.pix] = True
    absorbed = {id(c) for c in regions_c if is_level(c) and cls[c.pix].mean() >= 0.5}
    rank = lambda c: (0 if is_level(c) and id(c) not in absorbed else 2 if id(c) in absorbed else 1)
    for c in sorted(regions_c, key=lambda c: (rank(c), c.priority, -c.pix.size)):
        ids, cnt = np.unique(owner[c.pix], return_counts=True)
        if id(c) in absorbed:
            # a level already represented by (class) regions: tag the regions it mostly contains
            for i, k in zip(ids, cnt):
                if i and (k >= 0.5 * feats[i - 1].pix.size or k >= 0.3 * c.pix.size):
                    feats[i - 1].members.append(c)
            continue
        hit = False
        for i, k in zip(ids, cnt):
            if i == 0:
                continue
            f = feats[i - 1]
            iou = k / (c.pix.size + f.pix.size - k)
            if iou >= 0.3 and not any(m.tag == c.tag for m in f.members):     # never merge within one channel
                f.members.append(c); hit = True
        if not hit:
            new = c.pix[owner[c.pix] == 0]
            if new.size >= 0.5 * c.pix.size:
                feats.append(Feature(new, "region", [c])); owner[new] = len(feats)
    nreg = len(feats)
    # --- discrete
    own = np.zeros(n, np.int32)
    order = sorted(discrete_c, key=lambda c: (c.priority, c.shape != "line", -c.pix.size))
    halo_px = max(1, int(round(HALO_UM / st.px)))
    for c in order:
        ids, cnt = np.unique(own[c.pix], return_counts=True)
        matched = []
        for i, k in zip(ids, cnt):
            if i == 0:
                continue
            f = feats[i - 1]
            ratio = max(c.pix.size, f.pix.size) / max(1, min(c.pix.size, f.pix.size))
            if k >= 0.3 * min(c.pix.size, f.pix.size) and (ratio <= 10 or k >= 0.7 * c.pix.size):
                matched.append(f)
        if not matched:                     # rim / halo of a larger feature (e.g. SE edge brightness)
            rr, cc = np.unravel_index(c.pix, st.shape)
            hpad = halo_px + int(0.6 / st.px)
            r0, r1 = max(0, rr.min() - hpad), min(st.shape[0], rr.max() + hpad + 1)
            c0, c1 = max(0, cc.min() - hpad), min(st.shape[1], cc.max() + hpad + 1)
            crop = own.reshape(st.shape)[r0:r1, c0:c1]
            for i in np.unique(crop):
                if i == 0 or feats[i - 1].pix.size < c.pix.size:
                    continue
                d = ndi.distance_transform_edt(crop != i)
                hp = max(halo_px, 0.25 * 2 * math.sqrt(feats[i - 1].pix.size / math.pi))   # 0.25 x its diameter
                if (d[rr - r0, cc - c0] <= hp).mean() >= 0.6:
                    matched.append(feats[i - 1])
        if matched:
            for f in matched:
                f.members.append(c)
            continue
        new = c.pix[own[c.pix] == 0]
        if new.size >= 0.5 * c.pix.size and new.size >= 4:
            feats.append(Feature(new, "discrete", [c])); own[new] = len(feats)
    # regions lose the pixels of discrete features inside them
    disc = own > 0
    for f in feats[:nreg]:
        f.pix = f.pix[~disc[f.pix]]
    return [f for f in feats if f.pix.size >= 4]


# ----------------------------------------------------------------------------- measurement

N_NULL = 24                    # random background placements per feature and statistic
AFM_TIP_SCAN = {("brass", "main"): "brass_main", ("polymer", "fine"): "polymer_fine_fire",
                ("polymer", "broad"): "polymer_broad", ("wire", "60um"): "wire_20um"}
FIRE_FLAT_DEG = 10.0           # FIRE ratios for the inference use feature pixels flatter than this (AFM slope)


def _tip_profile(key) -> tuple[np.ndarray, np.ndarray] | None:
    p = ROOT / "outputs" / "afm" / "summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text()).get("tip", {}).get(AFM_TIP_SCAN[key], {})
    prof = d.get("blind", {}).get("profile")
    if not prof:
        return None
    return (np.array([q["trench_width_um"] for q in prof]), np.array([q["reachable_depth_nm"] for q in prof]))


def _reach_nm(width_um: float, prof) -> float:
    """Depth (nm) the conservative (blind-estimated) tip is guaranteed to reach in a trench of
    this width; linear extrapolation beyond the tabulated widths."""
    if prof is None:
        return float("nan")
    w, d = prof
    if width_um <= w[-1]:
        return float(np.interp(width_um, w, d))
    return float(d[-1] + (width_um - w[-1]) * (d[-1] - d[-2]) / (w[-1] - w[-2]))


class _Geo:
    """Per-feature pixel sets on the work grid: mask M, dilated mask S, rings at given gaps."""

    def __init__(self, st: Stack, label: np.ndarray, fid: int, other: np.ndarray, g: dict):
        self.st, self.fid, self.g = st, fid, g
        self.px = st.px
        ny, nx = label.shape
        self.d = g["minor_um"]
        pad = int(np.ceil(min(8.0, max(2.0, 1.5 * g["equiv_diam_um"])) / st.px)) + 4
        self.r0, self.r1 = max(0, g["r0"] - pad), min(ny, g["r1"] + pad + 1)
        self.c0, self.c1 = max(0, g["c0"] - pad), min(nx, g["c1"] + pad + 1)
        lab = label[self.r0:self.r1, self.c0:self.c1]
        self.fm = lab == fid
        self.oth = other[self.r0:self.r1, self.c0:self.c1] & ~self.fm
        self.dout = ndi.distance_transform_edt(~self.fm) * st.px
        self.din = ndi.distance_transform_edt(self.fm) * st.px
        self.shape = lab.shape
        self.full = (ny, nx)

    def _idx(self, m):
        rr, cc = np.nonzero(m)
        return rr + self.r0, cc + self.c0

    def inside(self, grow_um: float = 0.0, erode_um: float = 0.0):
        if grow_um > 0:
            return self._idx(self.dout <= grow_um)
        if erode_um > 0:
            return self._idx(self.din > erode_um)
        return self._idx(self.fm)

    def ring(self, gap_um: float, width_um: float):
        gap = max(gap_um, 2 * self.px)
        m = (self.dout > gap) & (self.dout <= gap + width_um) & ~self.oth
        if m.sum() < 8:                       # crowded: allow other features' surroundings
            m = (self.dout > gap) & (self.dout <= gap + width_um)
        return self._idx(m)


def _ring_width(g: dict, tier: str) -> float:
    if tier == "region":
        return 1.5
    return float(np.clip(0.5 * g["equiv_diam_um"], 0.3, 3.0))


def _shift(idx, dy, dx, full):
    r, c = idx[0] + dy, idx[1] + dx
    ok = (r >= 0) & (r < full[0]) & (c >= 0) & (c < full[1])
    return r[ok], c[ok], ok.mean() if ok.size else 0.0


def _null(stat, M, R, full, busy, valid, rng, n=N_NULL, max_try=240):
    """Statistic evaluated at random translations of (M, R) that keep M on valid background
    (>= 80 % valid, <= 10 % on other features). Returns the array of null values."""
    if M[0].size == 0:
        return np.array([])
    h = M[0].max() - M[0].min() + 1
    w = M[1].max() - M[1].min() + 1
    if h > 0.5 * full[0] or w > 0.5 * full[1]:
        return np.array([])
    vals = []
    for _ in range(max_try):
        dy = int(rng.integers(-M[0].min(), full[0] - M[0].max()))
        dx = int(rng.integers(-M[1].min(), full[1] - M[1].max()))
        if abs(dy) < h and abs(dx) < w:
            continue
        mr, mc, fm = _shift(M, dy, dx, full)
        if fm < 0.95 or busy[mr, mc].mean() > 0.1 or valid[mr, mc].mean() < 0.8:
            continue
        rr, rc, fr = _shift(R, dy, dx, full)
        if fr < 0.8 or valid[rr, rc].mean() < 0.8:
            continue
        v = stat((mr, mc), (rr, rc))
        if np.isfinite(v):
            vals.append(v)
        if len(vals) >= n:
            break
    return np.array(vals)


def _med(a, idx, cap=20000):
    v = a[idx]
    v = v[np.isfinite(v)]
    if v.size > cap:
        v = v[:: v.size // cap + 1]
    return float(np.median(v)) if v.size else float("nan")


def _plane_relief(h, M, R, cap=4000):
    """h - plane fitted to the ring R, evaluated on M (plane from up to `cap` ring pixels)."""
    rv = h[R]
    ok = np.isfinite(rv)
    if ok.sum() < 6:
        return None
    rr, rc, rv = R[0][ok], R[1][ok], rv[ok]
    if rv.size > cap:
        s = slice(None, None, rv.size // cap + 1)
        rr, rc, rv = rr[s], rc[s], rv[s]
    A = np.stack([np.ones(rv.size), rc - rc.mean(), rr - rr.mean()], 1)
    coef, *_ = np.linalg.lstsq(A, rv, rcond=None)
    res_sd = float(np.std(rv - A @ coef))
    plane_M = coef[0] + coef[1] * (M[1] - rc.mean()) + coef[2] * (M[0] - rr.mean())
    return h[M] - plane_M, res_sd, rv.size


def _eds_weights(ind_map, M):
    """EDS pixel ids and coverage weights (fraction of each EDS pixel inside M)."""
    v = ind_map[M]
    v = v[np.isfinite(v)].astype(np.int64)
    if v.size == 0:
        return np.array([], np.int64), np.array([])
    ids, cnt = np.unique(v, return_counts=True)
    return ids, cnt.astype(float)


def measure(st: Stack, feats: list[Feature], label: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """Evidence columns for every feature (see the module docstring and TABLE_COLUMNS)."""
    key = (st.sample, st.field)
    maps, px = st.maps, st.px
    full = st.shape
    disc = np.isin(label, [i + 1 for i, f in enumerate(feats) if f.tier == "discrete"])
    other = ndi.binary_dilation(disc, iterations=2)
    busy = ndi.binary_dilation(label > 0, iterations=2)
    busy_disc = other
    prof = _tip_profile(key)
    rng0 = np.random.default_rng(seed)
    slope_floor = 0.0
    if "bsd_slope" in maps:          # spatially correlated slope shading: SD of 2-um block means
        bk = max(1, int(round(2.0 / px)))
        a = maps["bsd_slope"]
        ny, nx = (a.shape[0] // bk) * bk, (a.shape[1] // bk) * bk
        blocks = np.nanmean(a[:ny, :nx].reshape(ny // bk, bk, nx // bk, bk), axis=(1, 3))
        slope_floor = _robust_sd(blocks[np.isfinite(blocks)])
    # derived maps
    smooth = {k: ndi.gaussian_filter(np.nan_to_num(maps[k], nan=np.nanmedian(maps[k])), 1.0)
              for k in ("afm_height", "bsd_height") if k in maps}
    for k in smooth:
        smooth[k] = np.where(np.isfinite(maps[k]), smooth[k], np.nan)
    if "bsd_contrast" in maps:
        maps.setdefault("bsd_residual", maps["bsd_contrast"] - maps["bsd_sum_pred"])
        if "bsd_sq" not in maps:
            maps["bsd_sq"] = sq_map(maps["bsd_height"], px, SQ_WINDOW_UM)   # windows wholly inside the BSD data
    eds_on = bool(st.eds.get("registered"))
    pp_eds = None
    if eds_on:
        H, W = st.eds["shape"]
        ind = maps["eds_index"]
        pp_eds = np.bincount(ind[np.isfinite(ind)].astype(np.int64), minlength=H * W).astype(float)
        pp_eds = float(np.median(pp_eds[pp_eds > 0]))          # work pixels per EDS pixel
        minor_sd = {el: _robust_sd(a) for el, a in st.eds.get("minor", {}).items()}
    rows = []
    for i, f in enumerate(feats):
        fid = i + 1
        g = _geometry(f.pix, full, px)
        geo = _Geo(st, label, fid, other if f.tier == "discrete" else disc, g)
        rng = np.random.default_rng(seed * 100003 + fid)
        w_um = g["minor_um"]
        row: dict = {"_fid": fid, "tier": f.tier}
        M = geo.inside()
        rw = _ring_width(g, f.tier)
        busy_here = busy_disc if f.tier == "discrete" else busy
        # ---------------- coverage
        def cov(name):
            a = maps.get(name)
            return float(np.isfinite(a[M]).mean()) if a is not None and M[0].size else 0.0
        covs = {"afm": cov("afm_height"), "bsd": cov("bsd_contrast"), "fire": cov("fire_logk"),
                "se15": cov("se15")}
        if "eds" in st.cover:
            covs["eds"] = float(st.cover["eds"][M].mean())
        else:
            covs["eds"] = 0.0

        def stat_pair(name, fn, Mi, Ri, valid_name=None, null=True):
            a = maps[name]
            val = fn(Mi, Ri)
            nv = np.array([])
            if null and f.tier == "discrete" or (null and Mi[0].size < 0.1 * a.size):
                valid = np.isfinite(maps[valid_name or name])
                nv = _null(fn, Mi, Ri, full, busy_here, valid, rng)
            sd = float(np.std(nv, ddof=1)) if nv.size >= 8 else float("nan")
            return val, sd, int(nv.size)

        # ---------------- SE (and SE 15 kV)
        gap = max(2 * px, 0.15 * g["equiv_diam_um"]) if f.tier == "discrete" else 2 * px
        R = geo.ring(gap, rw)
        for nm, col in (("se", "se"), ("se15", "se15")):
            if nm not in maps or (nm != "se" and covs.get(nm, 0) < 0.5):
                continue
            a = maps[nm]
            fn = lambda Mi, Ri, a=a: (_med(a, Mi) - _med(a, Ri)) / abs(_med(a, Ri))
            v, sdn, nn = stat_pair(nm, fn, M, R)
            sm = _robust_sd(a[R]) / max(abs(_med(a, R)), 1e-12) * math.sqrt(1.5708 / max(M[0].size / 4, 1) + 1.5708 / max(R[0].size / 4, 1))
            row[f"{col}_contrast"] = v
            row[f"{col}_contrast_sigma"] = float(np.nanmax([sm, sdn]))
        # ---------------- BSD
        if "bsd_contrast" in maps and covs["bsd"] >= 0.5:
            sreg = st.reg["bsd"]
            Rb = geo.ring(max(gap, 2 * sreg), rw)
            a = maps["bsd_contrast"]
            fn = lambda Mi, Ri, a=a: _med(a, Mi) - _med(a, Ri)
            v, sdn, nn = stat_pair("bsd_contrast", fn, M, Rb)
            sm = st.info["bsd"]["contrast_noise_per_px"] * math.sqrt(1.5708 / max(M[0].size, 1) + 1.5708 / max(Rb[0].size, 1))
            row["bsd_sum_contrast"], row["bsd_sum_contrast_sigma"] = v, float(np.nanmax([sm, sdn]))
            # predicted from slopes alone, and the residual
            row["bsd_sum_pred_contrast"] = _med(maps["bsd_sum_pred"], M) - _med(maps["bsd_sum_pred"], Rb)
            ar = maps["bsd_residual"]
            fr = lambda Mi, Ri, a=ar: _med(a, Mi) - _med(a, Ri)
            v, sdn, _ = stat_pair("bsd_residual", fr, M, Rb)
            row["bsd_sum_residual"], row["bsd_sum_residual_sigma"] = v, float(np.nanmax([sm, sdn]))
            # slope excess over feature + rim
            grow = max(px, 0.1 * g["equiv_diam_um"], sreg)
            S = geo.inside(grow_um=grow)
            Rs = geo.ring(grow + max(gap, sreg), rw)
            asl = maps["bsd_slope"]
            fs = lambda Mi, Ri, a=asl: float(np.nanmean(a[Mi]) - np.nanmean(a[Ri]))
            v, sdn, _ = stat_pair("bsd_slope", fs, S, Rs)
            sn = st.info["bsd"]["slope_noise_per_px"] * math.sqrt(1 / max(S[0].size, 1) + 1 / max(Rs[0].size, 1))
            row["bsd_slope_excess"], row["bsd_slope_excess_sigma"] = v, float(np.nanmax([math.hypot(sn, slope_floor), sdn]))
            Es, Et = maps["bsd_E_slope"][S], maps["bsd_E_total"][S]
            row["bsd_slope_energy"] = float(np.nansum(Es) / np.nansum(Et)) if np.nansum(Et) > 0 else float("nan")
            row["bsd_hard_frac"] = float(np.nanmean(maps["bsd_hard"][S]))
            # calibrated BSD height: plane-referenced relief
            hb = maps["bsd_height"]
            def frel(Mi, Ri, h=hb):
                pr = _plane_relief(h, Mi, Ri)
                return float(np.nanmedian(pr[0])) if pr is not None else float("nan")
            v, sdn, _ = stat_pair("bsd_height", frel, M, Rb)
            pr = _plane_relief(hb, M, Rb)
            prs = _plane_relief(smooth["bsd_height"], M, Rb)
            if pr is not None:
                sig_px = np.nanmedian(maps["bsd_height_sigma"][M])
                sm = math.sqrt(sig_px ** 2 / max(1, M[0].size / 25) + pr[1] ** 2 / max(1, pr[2] / 25))
                row["bsd_relief_mean_nm"] = v * 1e3
                row["bsd_relief_sigma_nm"] = float(np.nanmax([sm, sdn])) * 1e3
                pk = np.nanpercentile(prs[0], 2) if v < 0 else np.nanpercentile(prs[0], 98)
                if f.tier == "region":
                    pk = v
                ug = st.info["bsd"].get("gain_rel_sigma", 0.0)
                ug = ug if ug is not None and np.isfinite(ug) else 0.0
                row["bsd_height_nm"] = float(pk) * 1e3
                row["bsd_height_sigma_nm"] = math.sqrt(sig_px ** 2 + pr[1] ** 2 + (ug * pk) ** 2) * 1e3
                row["bsd_relief_sigma_nm"] = math.hypot(row["bsd_relief_sigma_nm"], ug * v * 1e3)
                row["bsd_height_in_band"] = bool(st.res.get("bsd_height", 0.5) <= w_um <= BSD_HEIGHT_MAX_UM)
            sq = maps["bsd_sq"][M]
            sq = sq[np.isfinite(sq)]
            row["bsd_sq_coverage"] = float(sq.size / max(1, M[0].size))   # share of the mask with a counted window
            if sq.size:
                nwin = max(1.0, g["area_um2"] / SQ_WINDOW_UM ** 2)
                row["bsd_sq_nm"] = float(np.median(sq)) * 1e3
                row["bsd_sq_sigma_nm"] = math.sqrt(float(np.nanmedian(maps["bsd_height_sigma"][M])) ** 2 / 2
                                                   + (float(np.std(sq)) / math.sqrt(nwin)) ** 2) * 1e3
        # ---------------- AFM
        # discrete: plane through the ring, relief on the mask. regions: the step across the boundary,
        # inner band (<= 1.5 um inside) vs outer ring, both restricted to AFM-valid pixels.
        if f.tier == "region" and covs["afm"] < 0.5:
            Mb = geo.inside()
            band = geo.din[geo.fm] <= 1.5
            Mb = (Mb[0][band], Mb[1][band])
            if np.isfinite(maps["afm_height"][Mb]).mean() >= 0.5 and Mb[0].size >= 25:
                covs["afm"] = max(covs["afm"], 0.5)        # boundary well covered even if interior is not
        if covs["afm"] >= 0.5:
            sreg = st.reg["afm"]
            Ra = geo.ring(max(gap, 2 * sreg), rw)
            if f.tier == "region":
                band = geo.din[geo.fm] <= 1.5
                M = (M[0][band], M[1][band])
            ha = maps["afm_height"]
            if f.tier == "region":
                def frel(Mi, Ri, h=ha):
                    return _med(h, Mi) - _med(h, Ri)
            else:
                def frel(Mi, Ri, h=ha):
                    pr = _plane_relief(h, Mi, Ri)
                    return float(np.nanmedian(pr[0])) if pr is not None else float("nan")
            v, sdn, _ = stat_pair("afm_height", frel, M, Ra)
            pr = _plane_relief(ha, M, Ra)
            prs = _plane_relief(smooth["afm_height"], M, Ra)
            if f.tier == "discrete" and prs is not None:
                # extreme relief (2nd / 98th percentile of the lightly smoothed residual, on the side of
                # the median) against the same statistic at random background placements
                q = 2 if v < 0 else 98
                def fpk(Mi, Ri, h=smooth["afm_height"], q=q):
                    pr_ = _plane_relief(h, Mi, Ri)
                    return float(np.nanpercentile(pr_[0], q)) if pr_ is not None and np.isfinite(pr_[0]).any() else float("nan")
                pkv = fpk(M, Ra)
                nv = _null(fpk, M, Ra, full, busy_here, np.isfinite(ha), rng)
                if nv.size >= 8 and np.isfinite(pkv):
                    row["afm_peak_z"] = float((pkv - np.mean(nv)) / max(np.std(nv, ddof=1), SYS["afm_nm"] * 1e-3))
            # registration term: relief with the mask moved by +-1 sigma in x and y
            sh = int(round(sreg / px))
            regv = []
            if sh >= 1:
                for dy, dx in ((sh, 0), (-sh, 0), (0, sh), (0, -sh)):
                    mr, mc, _ = _shift(M, dy, dx, full)
                    rr_, rc_, _ = _shift(Ra, dy, dx, full)
                    regv.append(frel((mr, mc), (rr_, rc_)))
            sreg_term = float(np.nanstd(regv)) if len(regv) >= 2 else 0.0
            if pr is not None:
                sig_px = float(np.nanmedian(maps["afm_sigma"][M]))
                sm = math.sqrt(sig_px ** 2 / max(1, M[0].size / 9) + pr[1] ** 2 / max(1, pr[2] / 25) + sreg_term ** 2)
                row["afm_relief_mean_nm"] = v * 1e3
                row["afm_relief_sigma_nm"] = float(np.nanmax([sm, sdn])) * 1e3
                pk = np.nanpercentile(prs[0], 2) if v < 0 else np.nanpercentile(prs[0], 98)
                if f.tier == "region":            # regions: report the step itself
                    pk = v
                row["afm_height_nm"] = float(pk) * 1e3
                row["afm_height_sigma_nm"] = (math.sqrt(sig_px ** 2 + pr[1] ** 2 + sreg_term ** 2) * 1e3
                                              if f.tier != "region" else row["afm_relief_sigma_nm"])
                row["afm_valid_frac"] = float(np.nanmean(maps["afm_valid"][M]))
                reach = _reach_nm(w_um, prof)
                row["afm_tip_reach_nm"] = reach
                row["afm_tip_limited"] = bool(f.tier != "region" and v < 0 and np.isfinite(reach)
                                              and abs(pk) * 1e3 >= 0.8 * reach)
                row["afm_aspect"] = abs(pk) / max(0.5 * g["equiv_diam_um"], px)
            sq = maps["afm_sq"][M]
            sq = sq[np.isfinite(sq)]
            if sq.size:
                nwin = max(1.0, g["area_um2"] / SQ_WINDOW_UM ** 2)
                row["afm_sq_nm"] = float(np.median(sq)) * 1e3
                row["afm_sq_sigma_nm"] = math.sqrt(float(np.nanmedian(maps["afm_sigma"][M])) ** 2 / 2
                                                   + (float(np.std(sq)) / math.sqrt(nwin)) ** 2) * 1e3
            row["afm_slope_p90_deg"] = float(np.nanpercentile(maps["afm_slope_deg"][M], 90))
        M = geo.inside()
        # ---------------- FIRE
        if "fire_logk" in maps and covs["fire"] >= 0.5:
            sreg = st.reg["fire"]
            Rf = geo.ring(max(gap, 2 * sreg), rw)
            lk, ad = maps["fire_logk"], maps["fire_adh"]
            slope = maps["afm_slope_deg"]
            core = geo.inside(erode_um=max(px, 0.5 * sreg))
            if core[0].size:
                keep = slope[core] < FIRE_FLAT_DEG
                core = (core[0][keep], core[1][keep])
            fk = lambda Mi, Ri, a=lk: _med(a, Mi) - _med(a, Ri)
            fa = lambda Mi, Ri, a=ad: math.log10(max(_med(a, Mi), 1e-9) / max(_med(a, Ri), 1e-9))
            row["stiffness_ratio"] = 10 ** fk(M, Rf)
            row["adhesion_ratio"] = 10 ** fa(M, Rf)
            row["fire_core_px"] = int(core[0].size)
            if core[0].size >= 5:
                v, sdn, _ = stat_pair("fire_logk", fk, core, Rf)
                sm = _robust_sd(lk[Rf]) * math.sqrt(1.5708 / core[0].size + 1.5708 / max(Rf[0].size, 1))
                row["fire_logk_core"], row["fire_logk_sigma"] = v, float(np.nanmax([sm, sdn]))
                v, sdn, _ = stat_pair("fire_adh", fa, core, Rf)
                sm = _robust_sd(np.log10(np.clip(ad[Rf], 1e-9, None))) * math.sqrt(1.5708 / core[0].size + 1.5708 / max(Rf[0].size, 1))
                row["fire_logadh_core"], row["fire_logadh_sigma"] = v, float(np.nanmax([sm, sdn]))
                row["stiffness_ratio_sigma"] = row["stiffness_ratio"] * math.log(10) * row["fire_logk_sigma"]
                row["adhesion_ratio_sigma"] = row["adhesion_ratio"] * math.log(10) * row["fire_logadh_sigma"]
        # ---------------- EDS
        if eds_on and covs["eds"] >= 0.5:
            sreg = st.reg["eds"]
            Me = geo.inside(grow_um=sreg)
            Re = geo.ring(sreg + max(gap, sreg), max(rw, 1.0))
            ids, wts = _eds_weights(ind, Me)
            wts = wts / pp_eds
            ed = st.eds
            if ids.size:
                pv = (ed["prob"][:, ids] * wts).sum(1) / wts.sum()
                k = int(np.argmax(pv))
                row["eds_class"], row["eds_prob"] = ed["legend"][k], float(pv[k])
                row["eds_px"] = float(wts.sum())
                coord, csig = ed["coord"], ed.get("coord_sigma")
                def fe(Mi, Ri, a=coord):
                    i1, w1 = _eds_weights(ind, Mi); i2, w2 = _eds_weights(ind, Ri)
                    if i1.size == 0 or i2.size == 0:
                        return float("nan")
                    return float((a[i1] * w1).sum() / w1.sum() - (a[i2] * w2).sum() / w2.sum())
                v, sdn, _ = stat_pair("eds_index", fe, Me, Re)
                i2, w2 = _eds_weights(ind, Re)
                w1 = wts * pp_eds
                if csig is not None:
                    # weighted mean over unique EDS pixels, weights = coverage: var = sum w^2 s^2 / (sum w)^2
                    sm = math.sqrt((((csig[ids] * w1) ** 2).sum() / w1.sum() ** 2) + (((csig[i2] * w2) ** 2).sum() / w2.sum() ** 2)) if i2.size else float("nan")
                else:
                    sdr = _robust_sd(coord[i2]) if i2.size > 3 else float("nan")
                    sm = sdr * math.sqrt(1 / max(1.0, wts.sum() / 14) + 1 / max(1.0, w2.sum() / pp_eds / 14))
                row["eds_contrast"] = v
                row["eds_contrast_poisson_sigma"] = sm if csig is not None else float("nan")
                row["eds_contrast_sigma"] = float(np.nanmax([sm, sdn])) if np.isfinite(sm) or np.isfinite(sdn) else float("nan")
                row["eds_contrast_quantity"] = ed["coord_name"]
                y = ed["yield"]
                def fy(Mi, Ri, a=y):
                    i1, w1_ = _eds_weights(ind, Mi); i2_, w2_ = _eds_weights(ind, Ri)
                    if i1.size == 0 or i2_.size == 0:
                        return float("nan")
                    return float((a[i1] * w1_).sum() / w1_.sum() / ((a[i2_] * w2_).sum() / w2_.sum()) - 1)
                v, sdn, _ = stat_pair("eds_index", fy, Me, Re)
                if ed.get("yield_poisson"):
                    m1 = (y[ids] * w1).sum() / w1.sum(); m2 = (y[i2] * w2).sum() / w2.sum()
                    s1 = math.sqrt((y[ids] * w1 ** 2).sum()) / w1.sum(); s2 = math.sqrt((y[i2] * w2 ** 2).sum()) / w2.sum()
                    sm = (m1 / m2) * math.sqrt((s1 / m1) ** 2 + (s2 / m2) ** 2)
                else:
                    sm = float("nan")
                row["eds_yield_change"] = v
                row["eds_yield_sigma"] = float(np.nanmax([sm, sdn]))
                # minor elements (new element?)
                zs = {}
                for el, a in ed.get("minor", {}).items():
                    m1 = (a[ids] * w1).sum() / w1.sum(); m2 = (a[i2] * w2).sum() / w2.sum() if i2.size else np.nan
                    sd = minor_sd.get(el, np.nan)
                    n1 = max(1.0, w1.sum() / pp_eds); n2 = max(1.0, w2.sum() / pp_eds)
                    zs[el.split("_")[0]] = float((m1 - m2) / (sd * math.sqrt(1 / n1 + 1 / n2))) if sd > 0 else float("nan")
                if zs:
                    row["eds_minor_z"] = json.dumps({k: round(v, 2) for k, v in zs.items()})
                    zmax = max(zs.values())
                    row["eds_minor_zmax"] = zmax
                    row["eds_minor_n"] = len(zs)
                    row["eds_new_element"] = ",".join(sorted(k for k, v in zs.items() if v >= 5.0))
        row["_covs"] = covs
        row["_geo"] = g
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- kinds

MATRIX_MIN_FRAC = 0.20          # polymer fields: unassigned pixels >= this fraction become a 'matrix' row


def _has(f: Feature, tag: str, pol: int | None = None, shape: str | None = None) -> bool:
    return any(c.tag == tag and (pol is None or c.polarity == pol) and (shape is None or c.shape == shape)
               for c in f.members)


def _labels(f: Feature) -> list[str]:
    return [c.label for c in f.members if c.label]


def _sign(row, v, s, k=2.0):
    a, b = _f(row, v), _f(row, s)
    return int(np.sign(a)) if np.isfinite(a) and np.isfinite(b) and abs(a) > k * b else 0


def assign_kind(st: Stack, f: Feature, row: dict | None = None) -> tuple[str, str]:
    """Kind and subkind from the feature's appearance across channels (the rules below are the whole
    vocabulary). Dark/bright/raised/sunk come from the measured contrast signs when a measurement
    row is given (|value| > 2 sigma), else from the detection polarities. Kinds are names only:
    the inference never uses them."""
    g = _geometry(f.pix, st.shape, st.px)
    labs = _labels(f)
    hot = sorted({c.label for c in f.members if c.shape == "hotspot" and c.label not in CONTAM_LINES})
    line = any(c.shape == "line" for c in f.members) or (g["elongation"] >= LINE_MIN_ELONG and g["minor_um"] <= 0.6)
    if row is not None:
        se_s = _sign(row, "se_contrast", "se_contrast_sigma")
        bs_s = _sign(row, "bsd_sum_contrast", "bsd_sum_contrast_sigma")
        af_s = _sign(row, "afm_relief_mean_nm", "afm_relief_sigma_nm", 3.0)
    else:
        se_s, bs_s, af_s = f.polarity("se"), f.polarity("bsd_sum"), f.polarity("afm")
    lead = bs_s if bs_s else se_s                 # BSD sum (material-sensitive) leads when it has a sign
    dark, bright = lead < 0, lead > 0
    bipolar = (_has(f, "se", 1) and _has(f, "se", -1)) or (_has(f, "bsd_sum", 1) and _has(f, "bsd_sum", -1))
    raised, sunk = af_s > 0, af_s < 0
    soft = _has(f, "fire_stiffness", -1) or _has(f, "fire_adhesion", -1)
    s = st.sample
    if f.tier == "region":
        if s == "brass":
            for nm in ("alpha", "beta"):
                if any(l.startswith(nm) for l in labs):
                    return "phase_region", nm
            return ("dark_region" if dark else "bright_region" if bright else "region"), ""
        if s == "wire":
            if any("Nb filament" in l for l in labs):
                return "filament", "Nb core (EDS)"
            if any("Cu matrix" in l for l in labs):
                return "cu_matrix", ""
            if any("boundary" in l for l in labs):
                return "boundary", "filament/matrix (EDS mixed)"
            return ("plateau" if "high level" in labs else "network" if "low level" in labs else "region"), ""
        # polymer
        if "high level" in labs and _has(f, "afm"):
            return "raised_region", ""
        if ("high level" in labs and _has(f, "bsd_sum")) or "low level" in labs:
            return "matrix", ""
        if g["elongation"] >= 3 and bright:
            return "boundary", "bright band"
        return ("dark_region" if dark else "bright_region" if bright else "region"), ""
    # discrete features
    if s == "brass" and ("anomalous" in " ".join(labs) or (g["area_um2"] >= 5.0 and (sunk or (dark and not raised)))):
        return "pit", "large"
    if hot:
        return "particle", "EDS " + "+".join(hot)
    if s == "brass":
        if raised and g["area_um2"] >= 5.0:
            return "raised_area", ""
        if line:
            return "scratch", ""
        if sunk or (dark and not raised):
            return "small_pit", ""
        if bright or raised:
            return "particle", ""
        return "spot", ""
    if s == "wire":
        if line:
            return "gap", ""
        if dark or sunk:
            return "void", ""
        return ("particle" if bright or raised else "spot"), ""
    # polymer
    if line:
        return "line", ""
    if bipolar or (raised and not soft and bright):
        return "tall_particle", ""
    if st.field == "fine":
        if dark or soft:
            return "domain", "dark/soft"
        if bright:
            return "bright_disc", ""
        if raised:
            return "afm_bump", ""
        if sunk:
            return "afm_dimple", ""
        return "spot", ""
    if bright:
        return "particle", ""
    if soft:
        return "soft_spot", ""
    if dark:
        return "dark_spot", ""
    if raised:
        return "afm_bump", ""
    if sunk:
        return "afm_dimple", ""
    return "spot", ""


def detect(st: Stack) -> tuple[list[Feature], np.ndarray]:
    """Candidates -> merged features -> kinds; plus the label image on the work grid."""
    feats = merge(st, candidates(st))
    lab = paint(st.shape, feats)
    if st.sample == "polymer":
        free = np.flatnonzero(lab.ravel() == 0)
        if free.size >= MATRIX_MIN_FRAC * lab.size:
            have = [f for f in feats if f.tier == "region" and "matrix" == assign_kind(st, f)[0]]
            if have:                       # extend the level-defined matrix to the rest of the film
                have[0].pix = np.union1d(have[0].pix, free)
            else:
                feats.append(Feature(free, "region", [Cand("unassigned", "none", 9, 0, free, 0, 0, "region",
                                                           "unassigned film")]))
            lab = paint(st.shape, feats)
    for f in feats:
        f.kind, f.subkind = assign_kind(st, f)
        if any(c.label == "unassigned film" for c in f.members):
            f.kind, f.subkind = "matrix", "unassigned pixels"
    return feats, lab


def paint(shape, feats: list[Feature]) -> np.ndarray:
    """int32 label image, value = row index + 1; discrete features painted over regions."""
    lab = np.zeros(int(np.prod(shape)), np.int32)
    for tier in ("region", "discrete"):
        for i, f in enumerate(feats):
            if f.tier == tier:
                lab[f.pix] = i + 1
    return lab.reshape(shape)


# ----------------------------------------------------------------------------- inference
#
# Two latent yes/no questions per feature:
#   T  "the surface has relief at this feature"            (topography)
#   C  "the material under the beam differs here"          (composition, density or buried
#                                                            thickness: anything that is not surface shape)
# Each evidence item turns a measured signal-to-noise ratio z into a likelihood ratio
#   LR(z) = p(z | effect) / p(z | no effect)
# with p(z | no effect) = half-normal(1) (two-sided null; for a maximum over n channels the
# distribution of the maximum of n half-normals) and p(z | effect) = exponential with mean
# LAMBDA_Z (effects of any size up to ~20 sigma are plausible a priori). One item's log-LR is
# clipped to [log 1/10, log 20], each question's summed log-LR to [log 1/20, log 50], so no
# single channel or pile of correlated channels can claim certainty.
#   * a modality that does not cover the feature contributes nothing ("cannot say");
#   * a modality that covers it but cannot resolve it (feature narrower than its resolution
#     combined with twice its registration error) contributes only LR >= 1: it may report a
#     difference it sees, but its silence is not evidence of absence.
# Prior odds 1:1 (P = 0.5) for both questions. infer(priors=True) instead uses the leave-one-out
# base rate of the same kind in the same field (shrunk to 0.5 with 2 pseudo-counts, clipped to
# [0.1, 0.9]); that variant is a sensitivity check only, not used for the table.

# Verdict rule: a cause is established when its posterior is >= DECIDE_YES. 'topography' = relief
# established and composition either less likely than not (P_C < 0.5) or not testable at all (then
# confidence = P_T and verdict_basis says so); 'composition' symmetrically; 'both' = both
# established; otherwise 'undetermined' (confidence = the largest of the four joint probabilities,
# i.e. how close the best option came).
DECIDE_YES = 0.8
LAMBDA_Z = 6.0
# Channel response probability q: given that the cause is present, the chance that this particular
# channel shows it (a material difference need not change the Zn fraction, the modulus or the mean Z).
# Effective likelihood ratio q * LR + (1 - q): a silent channel lowers the odds only mildly unless
# the channel is one that must respond (relief seen by a resolving AFM tip).
ITEM_Q = {"afm_relief": 0.9, "afm_peak": 0.9, "bsd_slope": 0.7, "eds_yield_drop": 1.0,
          "eds_ratio": 0.5, "eds_new_element": 0.5, "fire_mech": 0.5, "bsd_sum_residual": 0.5}
ITEM_CLIP = (math.log(1 / 10), math.log(20))
GROUP_CLIP = (math.log(1 / 20), math.log(50))
SYS = {"afm_nm": 2.0, "bsd_slope": 0.0, "eds_brass": 0.003, "eds_wire": 0.02, "fire_log10": 0.03,
       "bsd_resid": 0.003, "bsd_resid_rel": 0.3}
CONTAM_LINES = ("C", "O")       # soft lines: absorption/take-off dominated, not counted as a "new element"
# Minor lines that overlap a major line of the sample: in the vendor-normalized maps a change of the
# major element moves the minor map, so the minor line alone cannot establish a new element. Its LR
# is capped at OVERLAP_LR_CAP (effective LR 0.5 x 3 + 0.5 = 2, P_C 0.67 < DECIDE_YES on its own) and
# the row gets a verdict_flag. (docs/findings/verification.md problem 10: 22 wire verdicts rested on Ta.)
OVERLAP_LINES = {"wire": {"Ta": "Ta L-alpha (8.146 keV) lies 98 eV from Cu K-alpha (8.048 keV), unresolved at "
                                "EDS resolution, so the normalized Ta map follows Cu"}}
OVERLAP_LR_CAP = 3.0
# Samples whose EDS maps are vendor-normalized (no counts): a composition verdict carried by one minor
# line alone gets a low-confidence verdict_flag (verification.md row 49 / problem 10). Not capped: on the
# wire Sn is a real constituent; the flag tells the reader the call rests on one normalized map.
NORMALIZED_EDS_SAMPLES = ("wire",)
SUPPORT_LR_MIN = 1.5            # an item with effective LR below this does not count as independent support
# Withholding AFM also removes the BSD sum-residual test, whose applicability is judged from AFM.
MODALITY_ITEMS = {"afm": ("afm_relief", "afm_peak", "fire_mech", "bsd_sum_residual"), "eds": ("eds_ratio", "eds_new_element", "eds_yield_drop"),
                  "bsd_slope": ("bsd_slope", "bsd_sum_residual")}


def _halfnorm(z):
    return math.sqrt(2 / math.pi) * math.exp(-0.5 * z * z)


def _max_halfnorm(z, n):
    from scipy.stats import norm
    return n * 2 * norm.pdf(z) * (2 * norm.cdf(z) - 1) ** (n - 1)


def _z_from_log_sf(log_p: float) -> float:
    """z with log(norm.sf(z)) = log_p, stable for any log_p <= 0 (norm.isf(exp(log_p)) underflows
    for log_p < about -745, i.e. z > 38.5). Asymptotic start + Newton steps on logsf below -700."""
    from scipy.stats import norm
    if log_p > -700:
        return float(norm.isf(math.exp(log_p)))
    z = math.sqrt(-2.0 * log_p - math.log(-4.0 * math.pi * log_p))
    for _ in range(4):
        f = float(norm.logsf(z)) - log_p
        d = -math.exp(float(norm.logpdf(z)) - float(norm.logsf(z)))      # d logsf / dz
        z -= f / d
    return float(z)


def sidak_z(z: float, n: int, one_sided: bool = True) -> float:
    """Equivalent single-test z of the largest of n z-scores (look-elsewhere correction):
    p_family = 1 - (1 - p_single)^n, converted back to a z of the same sidedness.

    Computed in log space (norm.logsf; log p_family = log n + log p when p < 1e-12), so a large z
    stays large: the plain form underflowed for z > 37.5 (p_single = 0 -> z = inf -> LR set to the
    0.1 floor; docs/findings/verification.md row 47 / problem 8)."""
    from scipy.stats import norm
    z = float(z)
    if n <= 1 or not np.isfinite(z):
        return z
    lp = float(norm.logsf(z)) if one_sided else math.log(2.0) + float(norm.logsf(abs(z)))
    lp = min(lp, 0.0)
    p = math.exp(lp)
    if p < 1e-12:
        log_pf = math.log(n) + lp                                   # 1-(1-p)^n = n p (1 + O(n p))
    else:
        log_pf = math.log(-math.expm1(n * math.log1p(-min(p, 1 - 1e-16))))
    if not one_sided:
        log_pf -= math.log(2.0)
    return _z_from_log_sf(min(log_pf, math.log(0.5) if not one_sided else 0.0))


def lr_from_z(z: float, n: int = 1, resolvable: bool = True, one_sided: bool = False) -> float:
    """Likelihood ratio of 'effect' vs 'no effect' for a z-score: p1 exponential(mean LAMBDA_Z) over
    p0 half-normal(1) of |z| (two-sided) or of max(z, 0) (one-sided). n > 1: z is the largest of n
    and is first converted to its look-elsewhere-equivalent single z (sidak_z). Evaluated as a
    log-ratio, so neither density underflows; LR rises monotonically with z up to the item clip."""
    z = float(z)
    if math.isnan(z):
        return z
    if n > 1:
        z = sidak_z(z, n, one_sided)
    z = max(z, 0.0) if one_sided else abs(z)
    if not np.isfinite(z):
        log_lr = ITEM_CLIP[1]
    else:
        log_p1 = -z / LAMBDA_Z - math.log(LAMBDA_Z)
        log_p0 = 0.5 * math.log(2 / math.pi) - 0.5 * z * z
        log_lr = float(np.clip(log_p1 - log_p0, ITEM_CLIP[0], ITEM_CLIP[1]))
    lr = math.exp(log_lr)
    return max(lr, 1.0) if not resolvable else lr


def _f(row, k):
    v = row.get(k, np.nan)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _b(row, k):
    v = row.get(k, False)
    return bool(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else False


def evidence_items(row: dict, sample: str) -> list[dict]:
    """Every evidence item available for one table row: question, item, z, LR, note."""
    out = []

    def add(q, item, z, n=1, res=True, note="", lr=None):
        if lr is None:
            if not np.isfinite(z):
                return
            lr = lr_from_z(z, n, res)
        out.append({"q": q, "item": item, "z": float(z) if np.isfinite(z) else None, "lr": float(lr),
                    "resolvable": bool(res), "note": note})

    # T: AFM relief
    if _b(row, "in_afm") and np.isfinite(_f(row, "afm_relief_mean_nm")):
        r, s = _f(row, "afm_relief_mean_nm"), _f(row, "afm_relief_sigma_nm")
        z = r / math.hypot(s, SYS["afm_nm"])
        tl = " (tip-limited: depth is a lower bound)" if _b(row, "afm_tip_limited") else ""
        add("T", "afm_relief", z, res=_b(row, "resolvable_afm"),
            note=f"AFM relief {r:+.1f} +/- {s:.1f} nm (peak {_f(row, 'afm_height_nm'):+.0f} nm){tl}")
    if _b(row, "in_afm") and np.isfinite(_f(row, "afm_peak_z")):
        z = _f(row, "afm_peak_z")
        add("T", "afm_peak", z, res=_b(row, "resolvable_afm"),
            note=f"AFM extreme relief {_f(row, 'afm_height_nm'):+.0f} nm vs background placements (z {z:+.1f})")
    # T: BSD slope excess (gain-free: needs no AFM)
    if _b(row, "in_bsd") and np.isfinite(_f(row, "bsd_slope_excess")):
        v, s = _f(row, "bsd_slope_excess"), _f(row, "bsd_slope_excess_sigma")
        z = v / s if s > 0 else np.nan
        add("T", "bsd_slope", z if z > 0 else 0.0 if np.isfinite(z) else np.nan, res=_b(row, "resolvable_bsd"),
            note=f"BSD quadrant slope excess {v:+.4f} +/- {s:.4f} (z {z:+.1f})")
    # T: EDS yield drop with unchanged ratio and no new element (shadowed cavity), brass only
    if _b(row, "in_eds") and sample == "brass" and np.isfinite(_f(row, "eds_yield_change")):
        y, ys = _f(row, "eds_yield_change"), _f(row, "eds_yield_sigma")
        zr = _f(row, "eds_contrast") / max(_f(row, "eds_contrast_sigma"), 1e-12)
        zy = y / ys if ys > 0 else np.nan
        if np.isfinite(zy) and zy < -3 and abs(zr) < 2 and not str(row.get("eds_new_element") or ""):
            add("T", "eds_yield_drop", zy, lr=4.0,
                note=f"all X-ray lines drop together ({100 * y:+.1f} %, z {zy:+.1f}) with unchanged Zn fraction")
    # C: EDS ratio (Zn fraction / Nb fraction)
    if _b(row, "in_eds") and _b(row, "resolvable_eds") and np.isfinite(_f(row, "eds_contrast")):
        c, s = _f(row, "eds_contrast"), _f(row, "eds_contrast_sigma")
        sysv = SYS["eds_brass"] if sample == "brass" else SYS["eds_wire"]
        z = c / math.hypot(s, sysv)
        add("C", "eds_ratio", z, res=_b(row, "resolvable_eds"),
            note=f"EDS {row.get('eds_contrast_quantity')} {c:+.4f} +/- {s:.4f} vs surroundings")
    # C: new element (max over minor lines, C and O excluded). A line that overlaps a major line of
    # the sample (OVERLAP_LINES) cannot by itself establish a new element: its LR is capped.
    mz = row.get("eds_minor_z")
    if _b(row, "in_eds") and isinstance(mz, str) and mz:
        d = {k: v for k, v in json.loads(mz).items() if k not in CONTAM_LINES and v is not None and np.isfinite(v)}
        if d:
            res = _b(row, "resolvable_eds")
            el, z = max(d.items(), key=lambda kv: kv[1])
            lr = lr_from_z(z, len(d), res, one_sided=True)
            note = f"strongest minor line {el} z {z:+.1f} (max over {len(d)} lines, look-elsewhere corrected)"
            ov = OVERLAP_LINES.get(sample, {})
            flag = None
            if el in ov:
                clean = {k: v for k, v in d.items() if k not in ov}
                lr_cap = min(lr, OVERLAP_LR_CAP)
                if clean:
                    el2, z2 = max(clean.items(), key=lambda kv: kv[1])
                    lr2 = lr_from_z(z2, len(d), res, one_sided=True)
                else:
                    lr2 = -1.0
                if lr2 >= lr_cap:
                    el, z, lr = el2, z2, lr2
                    note = (f"strongest non-overlapping minor line {el} z {z:+.1f} (max over {len(d)} lines, "
                            f"look-elsewhere corrected; {', '.join(sorted(ov))} not used alone: overlaps a major line)")
                else:
                    flag = f"{el}_overlap"
                    note += f"; LR capped at {OVERLAP_LR_CAP:g}: {ov[el]}"
                    lr = lr_cap
            out.append({"q": "C", "item": "eds_new_element", "z": float(z), "resolvable": res, "lr": lr, "note": note,
                        "flag": flag})
    # C: FIRE mechanics on the flat core
    if _b(row, "in_afm") and np.isfinite(_f(row, "fire_logk_core")):
        zk = _f(row, "fire_logk_core") / math.hypot(_f(row, "fire_logk_sigma"), SYS["fire_log10"])
        za = _f(row, "fire_logadh_core") / math.hypot(_f(row, "fire_logadh_sigma"), SYS["fire_log10"])
        z = float(np.nanmax([abs(zk), abs(za)]))
        add("C", "fire_mech", z, n=2, res=_b(row, "resolvable_afm") and _f(row, "fire_core_px") >= 5,
            note=f"FIRE stiffness x{_f(row, 'stiffness_ratio'):.2f} (z {zk:+.1f}), adhesion x{_f(row, 'adhesion_ratio'):.2f} (z {za:+.1f})")
    # C: BSD sum contrast not explained by slopes (only where the slope model applies)
    # Applies only where AFM shows the surface is gentle and the tip could have seen deeper relief
    # (otherwise unresolved pits/steps darken the sum image by trapping, which the tilt model omits).
    if _b(row, "in_bsd") and np.isfinite(_f(row, "bsd_sum_residual")):
        aspect, reach, pk = _f(row, "afm_aspect"), _f(row, "afm_tip_reach_nm"), abs(_f(row, "afm_height_nm"))
        ok = (_b(row, "resolvable_bsd") and _b(row, "in_afm") and _f(row, "bsd_hard_frac") < 0.05
              and np.isfinite(aspect) and aspect < 0.1 and not _b(row, "afm_tip_limited")
              and (not np.isfinite(reach) or reach >= 3 * pk))
        r, s, p = _f(row, "bsd_sum_residual"), _f(row, "bsd_sum_residual_sigma"), _f(row, "bsd_sum_pred_contrast")
        thick = ""
        if sample == "polymer":
            # film on Si: thickness (= relief) also darkens the sum; only the remainder can be material
            if not np.isfinite(_f(row, "bsd_sum_residual_thick")):
                ok = False
            else:
                tp = _f(row, "bsd_thickness_pred")
                r, s = _f(row, "bsd_sum_residual_thick"), _f(row, "bsd_sum_residual_thick_sigma")
                thick = f", film-thickness-predicted {tp:+.4f}"
        z = r / math.sqrt(s ** 2 + SYS["bsd_resid"] ** 2 + (SYS["bsd_resid_rel"] * p) ** 2)
        if ok:
            add("C", "bsd_sum_residual", z, res=True,
                note=f"BSD sum contrast {_f(row, 'bsd_sum_contrast'):+.4f}, slope-predicted {p:+.4f}{thick}, "
                     f"unexplained {r:+.4f} (z {z:+.1f})")
    return out


def _cannot_say(row: dict) -> list[str]:
    out = []
    for m in ("afm", "eds", "bsd"):
        if not _b(row, f"in_{m}"):
            out.append(f"{m.upper()}: not covered (cannot say)")
        elif not _b(row, f"resolvable_{m}"):
            out.append(f"{m.upper()}: covers but cannot resolve (width {_f(row, 'minor_axis_um'):.2f} um vs needed "
                       f"{_f(row, f'res_needed_{m}_um'):.2f} um); absence of contrast is not evidence")
    return out


def infer(df: pd.DataFrame, drop: tuple = (), priors: bool = False) -> pd.DataFrame:
    """Posterior P_T, P_C and verdict columns. drop: modalities withheld ('afm', 'eds', 'bsd_slope')."""
    df = df.copy()
    dropped = {it for m in drop for it in MODALITY_ITEMS[m]}
    logs = []
    for _, row in df.iterrows():
        items = [it for it in evidence_items(row.to_dict(), row["sample"]) if it["item"] not in dropped]
        for it in items:
            q = ITEM_Q.get(it["item"], 1.0)
            it["lr_eff"] = q * float(np.clip(it["lr"], *np.exp(ITEM_CLIP))) + (1 - q)
        lt = sum(math.log(it["lr_eff"]) for it in items if it["q"] == "T")
        lc = sum(math.log(it["lr_eff"]) for it in items if it["q"] == "C")
        logs.append((float(np.clip(lt, *GROUP_CLIP)), float(np.clip(lc, *GROUP_CLIP)), items))
    lt = np.array([x[0] for x in logs]); lc = np.array([x[1] for x in logs])
    sig = lambda x: 1 / (1 + np.exp(-x))
    pt0, pc0 = sig(lt), sig(lc)
    prior_t = np.full(len(df), 0.5); prior_c = np.full(len(df), 0.5)
    if priors and len(df):
        has_t = np.array([any(it["q"] == "T" and it["resolvable"] for it in x[2]) for x in logs])
        has_c = np.array([any(it["q"] == "C" and it["resolvable"] for it in x[2]) for x in logs])
        kinds = df["kind"].to_numpy()
        for arr, p0, has in ((prior_t, pt0, has_t), (prior_c, pc0, has_c)):
            for i in range(len(df)):
                sel = (kinds == kinds[i]) & has
                sel[i] = False
                arr[i] = np.clip((p0[sel].sum() + 2 * 0.5) / (sel.sum() + 2), 0.1, 0.9)
    logit = lambda p: np.log(p / (1 - p))
    PT, PC = sig(lt + logit(prior_t)), sig(lc + logit(prior_c))
    df["p_T"], df["p_C"], df["prior_T"], df["prior_C"] = PT, PC, prior_t, prior_c
    df["logLR_T"], df["logLR_C"] = lt, lc
    df["p_topography"] = PT * (1 - PC)
    df["p_composition"] = (1 - PT) * PC
    df["p_both"] = PT * PC
    df["p_undetermined"] = (1 - PT) * (1 - PC)
    P = df[["p_topography", "p_composition", "p_both", "p_undetermined"]].to_numpy()
    t_tested = np.array([any(it["q"] == "T" and it["resolvable"] for it in x[2]) for x in logs], bool)
    c_tested = np.array([any(it["q"] == "C" and it["resolvable"] for it in x[2]) for x in logs], bool)
    cause, conf, basis = [], [], []
    for i in range(len(df)):
        ty, tn = PT[i] >= DECIDE_YES, PT[i] <= 1 - DECIDE_YES and t_tested[i]
        cy, cn = PC[i] >= DECIDE_YES, PC[i] <= 1 - DECIDE_YES and c_tested[i]
        if ty and cy:
            cause.append("both"); conf.append(P[i, 2]); basis.append("both tested")
        elif ty and (PC[i] < 0.5 or not c_tested[i]):
            cause.append("topography")
            conf.append(P[i, 0] if c_tested[i] else PT[i])
            basis.append("composition tested" if c_tested[i] else "composition not testable at this size/coverage")
        elif cy and (PT[i] < 0.5 or not t_tested[i]):
            cause.append("composition")
            conf.append(P[i, 1] if t_tested[i] else PC[i])
            basis.append("relief tested" if t_tested[i] else "relief not testable at this size/coverage")
        else:
            cause.append("undetermined"); conf.append(P[i].max())
            basis.append("neither cause established" if (tn and cn) else "evidence insufficient")
    df["contrast_cause"] = cause
    df["confidence"] = conf
    df["verdict_basis"] = basis
    df["relief_tested"], df["composition_tested"] = t_tested, c_tested
    # rows whose composition evidence includes a capped overlapping EDS line (OVERLAP_LINES)
    # and composition verdicts carried by a single minor line of a vendor-normalized map (NORMALIZED_EDS_SAMPLES)
    vf = []
    for (a, b, items), c, smp in zip(logs, cause, df["sample"]):
        fl = sorted({it["flag"] for it in items if it.get("flag") and it["lr_eff"] > 1.0})
        txt = []
        if fl:
            txt.append(("composition verdict " if c in ("composition", "both") else "composition evidence ")
                       + "includes " + ", ".join(fl) + f" (LR capped at {OVERLAP_LR_CAP:g}; overlapping X-ray line)")
        sup = [it for it in items if it["q"] == "C" and it["lr_eff"] >= SUPPORT_LR_MIN]
        if (c in ("composition", "both") and smp in NORMALIZED_EDS_SAMPLES and len(sup) == 1
                and sup[0]["item"] == "eds_new_element"):
            m = re.search(r"line (\w+) z", sup[0]["note"])
            txt.append(f"single_minor_line: composition verdict rests on one minor line ({m.group(1) if m else '?'}) "
                       "of a vendor-normalized EDS map; low confidence")
        vf.append("; ".join(txt))
    df["verdict_flag"] = vf
    ev = []
    for (row_i, row), (a, b, items) in zip(df.iterrows(), logs):
        lines = [f"{it['q']} {it['item']}: {it['note']} -> LR {it['lr']:.2g} (effective {it['lr_eff']:.2g})"
                 + ("" if it["resolvable"] else " (unresolved: counted only if > 1)") for it in items]
        lines += _cannot_say(row.to_dict())
        lines.append(f"prior P_T {row['prior_T']:.2f}, P_C {row['prior_C']:.2f} (kind base rate, leave-one-out)"
                     if priors else "prior 0.5/0.5")
        lines.append(f"posterior P_T {row['p_T']:.2f}, P_C {row['p_C']:.2f}")
        if drop:
            lines.append("withheld: " + ", ".join(drop))
        ev.append(json.dumps(lines))
    df["evidence"] = ev
    return df


# ----------------------------------------------------------------------------- table

CONTRACT_COLUMNS = [
    "feature_id", "sample", "field", "kind", "cx_um", "cy_um", "bbox_x0_um", "bbox_x1_um", "bbox_y0_um",
    "bbox_y1_um", "area_um2", "equiv_diam_um", "elongation", "orientation_deg", "detected_in", "in_afm",
    "in_eds", "in_bsd", "se_contrast", "bsd_sum_contrast", "bsd_slope_energy", "bsd_height_nm",
    "bsd_height_sigma_nm", "afm_height_nm", "afm_height_sigma_nm", "afm_sq_nm", "afm_sq_sigma_nm", "bsd_sq_nm",
    "bsd_sq_sigma_nm", "eds_class", "eds_prob", "eds_contrast", "eds_contrast_sigma", "stiffness_ratio",
    "adhesion_ratio", "resolvable_afm", "resolvable_eds", "resolvable_bsd", "reg_sigma_um", "p_topography",
    "p_composition", "p_both", "p_undetermined", "contrast_cause", "confidence", "evidence"]


def _tag_key(st: Stack, tag: str) -> str:
    key = (st.sample, st.field)
    if tag == "se":
        return st.ref.key
    if tag == "se15":
        return SE_EXTRA[key]["se15"]
    if tag in ("bsd_sum", "bsd_height"):
        return f"{st.field}/{tag}(bsd_nw,ne,sw,se)"
    if tag == "afm":
        return AFM_SOURCE[key][1]
    if tag == "fire_stiffness":
        return f"{FIRE_CHANNELS[key]}/fire_stiffness_trace"
    if tag == "fire_adhesion":
        return f"{FIRE_CHANNELS[key]}/fire_adhesion_trace"
    if tag.startswith("eds_"):
        el = tag[4:]
        return f"{EDS_FIELD[key]}/eds_{'class' if el in ('class', 'ratio') else el}"
    return tag


def assemble(st: Stack, feats: list[Feature], meas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ny, nx = st.shape
    bsd_gap = data_edge_distance(st.cover["bsd"]) if "bsd" in st.cover else None
    for i, (f, (_, m)) in enumerate(zip(feats, meas.iterrows())):
        g = m["_geo"]
        covs = m["_covs"]
        x, y = st.work.pixel_to_world(g["col"], g["row"])
        # geometry the centroid cannot give: a point guaranteed inside the mask, and how close the mask
        # comes to the border of the field and to the edge of the BSD data (0 = it touches or crosses it)
        prr, pcc = np.unravel_index(f.pix, st.shape)
        sr, sc, srad = inner_point(f.pix, st.shape)
        sx, sy = st.work.pixel_to_world(sc, sr)
        cr, cc_ = int(round(g["row"])), int(round(g["col"]))
        geo_extra = {"site_x_um": float(sx), "site_y_um": float(sy), "site_radius_um": float(srad * st.px),
                     "centroid_in_mask": bool(((prr == cr) & (pcc == cc_)).any()),
                     "border_dist_um": float(min(prr.min(), pcc.min(), ny - 1 - prr.max(), nx - 1 - pcc.max()) * st.px),
                     "bsd_edge_dist_um": float(bsd_gap[prr, pcc].min() * st.px) if bsd_gap is not None else float("nan")}
        xa, ya = st.work.pixel_to_world(np.array([g["c0"] - 0.5, g["c1"] + 0.5]), np.array([g["r0"] - 0.5, g["r1"] + 0.5]))
        r = {"feature_id": f"{st.sample}_{st.field}_{i + 1:04d}", "sample": st.sample, "field": st.field,
             "kind": f.kind, "subkind": f.subkind, "tier": f.tier, "label_value": i + 1,
             "cx_um": float(x), "cy_um": float(y),
             "bbox_x0_um": float(min(xa)), "bbox_x1_um": float(max(xa)),
             "bbox_y0_um": float(min(ya)), "bbox_y1_um": float(max(ya)),
             "area_um2": g["area_um2"], "equiv_diam_um": g["equiv_diam_um"], "elongation": g["elongation"],
             "orientation_deg": g["orientation_deg"], "major_axis_um": g["major_um"], "minor_axis_um": g["minor_um"],
             "detected_in": ",".join(sorted({_tag_key(st, t) for t in f.tags})),
             "detected_tags": ",".join(f.tags), "n_detections": len(f.members),
             "afm_coverage": covs["afm"], "eds_coverage": covs["eds"], "bsd_coverage": covs["bsd"],
             "in_afm": covs["afm"] >= 0.5, "in_eds": covs["eds"] >= 0.5, "in_bsd": covs["bsd"] >= 0.5}
        r.update(geo_extra)
        for k, v in m.items():
            if not k.startswith("_") and k != "tier":
                r[k] = v
        # resolvability: minor width vs resolution combined with twice the registration error
        w = g["minor_um"]
        regs = []
        for mod, res_key, cov in (("afm", "afm", r["in_afm"]), ("eds", "eds", r["in_eds"]),
                                  ("bsd", "bsd", r["in_bsd"])):
            sreg = st.reg.get("fire" if mod == "afm" and "afm" not in st.reg else mod, np.nan)
            res = st.res.get(res_key, np.nan)
            need = math.hypot(res, 2 * sreg) if np.isfinite(sreg) and np.isfinite(res) else np.nan
            r[f"reg_sigma_{mod}_um"] = sreg
            r[f"res_needed_{mod}_um"] = need
            r[f"res_ratio_{mod}"] = w / need if np.isfinite(need) else np.nan
            r[f"resolvable_{mod}"] = bool(cov and np.isfinite(need) and w >= need)
            if cov and np.isfinite(sreg):
                regs.append(sreg)
        if r["in_eds"] and st.sample == "polymer":
            r["eds_note"] = "polymer EDS has no registration transform (nominal +-10 um): cannot be used per feature"
        r["reg_sigma_um"] = max(regs) if regs else 0.0
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in CONTRACT_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df


THICK_MIN_N = 8


def thickness_correction(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Polymer film on Si: the BSD sum darkens where the film is thicker (fewer substrate BSE;
    task2_geometry.md s. 2.6 finds ~ -1 % per 6 nm pixel-wise). Calibrate contrast per nm of AFM
    relief on this field's mechanically matrix-like features (FIRE stiffness ratio 0.8-1.25, not
    domains, tall particles or the matrix row; Theil-Sen), then subtract k x relief from the
    slope-corrected sum residual. What is left is the BSD contrast that neither slope nor film
    thickness explains, the only part that can speak for a material difference."""
    from scipy.stats import theilslopes
    info = {}
    if df["sample"].iloc[0] != "polymer" or "bsd_sum_residual" not in df:
        return df, info
    sel = (df.in_afm & df.resolvable_afm & df.bsd_sum_residual.notna() & df.afm_relief_mean_nm.notna()
           & ~df.kind.isin(["domain", "tall_particle", "matrix", "soft_spot"])
           & df.get("stiffness_ratio", pd.Series(np.nan, index=df.index)).between(0.8, 1.25))
    d = df[sel]
    info["n_calibration"] = int(len(d))
    if len(d) < THICK_MIN_N:
        info["note"] = f"fewer than {THICK_MIN_N} matrix-like features in AFM: no thickness correction"
        return df, info
    k, b0, lo, hi = theilslopes(d.bsd_sum_residual, d.afm_relief_mean_nm)
    info.update({"k_per_nm": float(k), "k_ci95": [float(lo), float(hi)], "intercept": float(b0),
                 "nm_per_percent": float(-0.01 / k) if k else None,
                 "r": float(np.corrcoef(d.bsd_sum_residual, d.afm_relief_mean_nm)[0, 1]),
                 "kinds": d.kind.value_counts().to_dict()})
    df = df.copy()
    has = df.afm_relief_mean_nm.notna() & df.bsd_sum_residual.notna()
    pred = k * df.afm_relief_mean_nm
    df["bsd_thickness_pred"] = np.where(has, pred, np.nan)
    df["bsd_sum_residual_thick"] = np.where(has, df.bsd_sum_residual - pred, np.nan)
    ks = 0.5 * (hi - lo) / 1.96
    df["bsd_sum_residual_thick_sigma"] = np.where(
        has, np.hypot(df.bsd_sum_residual_sigma, np.hypot(ks * df.afm_relief_mean_nm, k * df.afm_relief_sigma_nm)), np.nan)
    df["bsd_thickness_k_per_nm"] = k
    return df, info


def write_csv_atomic(df: pd.DataFrame, path: Path, keep_existing_columns: bool = True) -> None:
    """Write a table so a concurrent reader never sees a partial file: write <name>.tmp-<pid> in the
    same directory, then os.replace. Columns present in the existing file but absent from df are kept
    (as empty columns at the end), so no column a reader relies on disappears or is renamed."""
    import os
    path = Path(path)
    if keep_existing_columns and path.exists():
        try:
            old = list(pd.read_csv(path, nrows=0).columns)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            old = []
        missing = [c for c in old if c not in df.columns]
        if missing:
            df = df.copy()
            for c in missing:
                df[c] = np.nan
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def save_npy_atomic(arr: np.ndarray, path: Path) -> None:
    """np.save through a temporary file in the same directory + os.replace (atomic on one filesystem)."""
    import os
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def build_features(sample: str, field: str, verbose: bool = True, stack: Stack | None = None,
                   save: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """Detect, measure and attribute every feature of one field. Returns (table, label image on the
    full reference raster) and caches both in outputs/features/<sample>_<field>.csv / .npy."""
    t0 = time.time()
    st = stack if stack is not None else build_stack(sample, field, verbose=verbose)
    feats, lab = detect(st)
    if verbose:
        print(f"[features] {sample}/{field}: {len(feats)} features ({time.time() - t0:.0f} s)", flush=True)
    meas = measure(st, feats, lab)
    for f, (_, m) in zip(feats, meas.iterrows()):
        if f.kind != "matrix":
            f.kind, f.subkind = assign_kind(st, f, m.to_dict())
    df = assemble(st, feats, meas)
    df, st.info["thickness"] = thickness_correction(df)
    df = infer(df)
    mat = (df.kind == "matrix").to_numpy()
    if mat.any():      # the matrix is the reference the other features are measured against
        df.loc[mat, "contrast_cause"] = "undetermined"
        df.loc[mat, "verdict_basis"] = "matrix row: reference level; its contrast mirrors the features it surrounds"
    order = CONTRACT_COLUMNS + [c for c in df.columns if c not in CONTRACT_COLUMNS]
    df = df[order]
    full = lab if st.bin == 1 else np.kron(lab, np.ones((st.bin, st.bin), np.int32))
    full = full[: st.ref.shape[0], : st.ref.shape[1]].astype(np.int32)
    if full.shape != st.ref.shape:
        pad = np.zeros(st.ref.shape, np.int32)
        pad[: full.shape[0], : full.shape[1]] = full
        full = pad
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        write_csv_atomic(df, OUT / f"{sample}_{field}.csv")
        save_npy_atomic(full, OUT / f"{sample}_{field}_labels.npy")
    if verbose:
        print(f"[features] {sample}/{field}: done in {time.time() - t0:.0f} s", flush=True)
    return df, full


def load_features(sample: str, field: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Cached table and label image written by build_features / scripts/run_features.py."""
    p = OUT / f"{sample}_{field}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/run_features.py")
    df = pd.read_csv(p)
    for c in ("in_afm", "in_eds", "in_bsd", "resolvable_afm", "resolvable_eds", "resolvable_bsd"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    return df, np.load(OUT / f"{sample}_{field}_labels.npy")
