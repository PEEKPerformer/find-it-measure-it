"""Task 3 planner: find features that satisfy a QuerySpec, then plan the measurements that resolve them.

    from fimi.query import parse
    from fimi.planner import find, recommend
    spec = parse("Find Cu-rich regions with notable surface relief and recommend where to measure roughness")
    found = find(spec, sample="brass")            # ranked features with P(match) and the evidence used
    plan = recommend(spec, found, budget_min=20)   # AFM boxes / lines, EDS points / maps, SE frames
    print(plan.to_markdown())

Inputs (adapter, `load_feature_table`)
-------------------------------------
1. `fimi.features.load_features(sample, field)` (the cross-modal feature table, one row per physical
   feature, contract columns listed in CONTRACT_COLUMNS), or its cache under outputs/features/;
2. otherwise a *site table* (`grid_sites`): the field cut into square tiles (default 3 um), each tile
   carrying the same contract columns measured from the maps directly: BSD height with the
   Lambertian prior gain (`fimi.calibrate.calibrated_bsd_height(gain="prior")`, no AFM used), the
   registered EDS class probabilities (blurred by the EDS registration sigma), and AFM truth where
   the existing AFM scan covers the tile. Tiles have no "kind"; kind criteria are then unknown.
3. `synthetic_features` builds a fixture with the same columns for tests.

Criterion probabilities (`find`)
--------------------------------
For each criterion of the spec and each row, P(criterion satisfied):
* numeric (relief, height, depth, roughness, size, ...): P = Phi((x - t) / sigma) for "gt" (1 - that
  for "lt", the product of both for "between"), where x is the best available estimate (AFM if the
  row is inside the existing AFM scan and AFM is not hidden, else calibrated BSD, else nothing) and
  sigma its 1-sigma. Quantile thresholds (unit "quantile") are the field quantile of the same best
  estimates. Without any estimate P is the prior (1 - q for "above quantile q", 0.5 for absolute
  thresholds) and the row is flagged. The BSD value of a sliver left by the edge of the BSD data (a
  discrete feature cut by the edge, or lying on it and too small for the BSD to resolve:
  `bsd_edge_truncated`) is not an estimate of that feature and is not used: the row gets the prior.
  Roughness is Sq in the table's window (1 um on the feature table), whatever window the request
  names; the requested window sets the size of the new scans.
* material: the EDS class probability of the matching class. EDS cannot resolve features smaller than
  its resolvable size (brass 0.9 um: 2 x 2 pixels needed for a 2-sigma phase call; RESOLUTION_UM);
  for those P is shrunk halfway to the field base rate and the row is flagged. Site tables blur the
  EDS probability map by the EDS registration sigma before averaging, so tiles that straddle a phase
  boundary within registration error get intermediate probabilities automatically.
* kind / contrast_cause: the feature table's kind and p_topography/p_composition/p_both columns.
P(match) = product over required criteria (independence assumed) x product over preferred
criteria of (0.5 + 0.5 P). Coverage constraints multiply by in_afm or (1 - in_afm).

Measurement plan (`recommend`)
------------------------------
Candidate actions: AFM scan boxes (topography for roughness; FIRE for stiffness), AFM line profiles
(strips) for step heights, EDS point spectra (small EDS maps below the resolvable size), and SE
frames for higher-resolution imaging. Every box is padded by k = 2 registration sigmas of the
instrument that will execute it. Times come from the recorded metadata (`InstrumentModel`): AFM line
rate and tip speed (`afm_lineFrequency`, `afm_surfaceSpeed`, pixels per line, lines), EDS dwell
(`dwell_time`) and point-spectrum real time; the assumptions that are *not* in the metadata are in
ASSUMPTIONS and are printed in every report.

Objective (monotone submodular, greedy):
    F(S) = sum_f sum_c max_{a in S} v(a, f, c)
v(a, f, "quantity") = P(match_f) * 0.5 log2(sigma_prior^2 / sigma_post^2)  (bits about the requested
    quantity: sigma_prior is what is known now, sigma_post what action a would deliver; 0 if a does
    not cover f or f is already measured to that precision, e.g. inside the existing AFM scan);
v(a, f, c) for each criterion c = r_a(c) * H2(P_c) * prod_{c' != c} P_c'   (bits of the decision
    "does f satisfy c", r = fraction of that uncertainty the instrument removes).
Each feature's value per channel counts once (max over the selected actions), so overlapping boxes
are not double counted and one box covering several features collects all their values. Selection:
cost-benefit greedy (largest marginal gain per second within the remaining time budget) compared
with the best single action; the better of the two is returned. For budgeted monotone submodular
maximization this guarantees >= (1 - 1/e) / 2 of the optimum (Krause & Guestrin 2005,
Leskovec et al. 2007 "CELF"). When the request limits the number of sites (max_sites: "the 4 most
certain ones") the sites are instead given out in rank order: each top-ranked feature in turn gets the
action with the most information per second that informs it (`run_ranked` in `recommend`).

Placement: line profiles, point spectra and frames are centered on the feature's site point
(`site_xy`: inside the mask, unlike the centroid of a ring or a branched feature), and every footprint
is moved to lie inside the field of view (`fit_to_field`), so no profile or box starts off the image.
A box that ends at the border of the field is not padded on that side (`_covers`).

Retrospective validation (`retrospective`): hide the AFM, rank sites from SE/BSD/EDS evidence only,
reveal the AFM, and score precision@K, rank correlation, regret and AFM time to find M qualifying
sites against random sites, a uniform grid and one whole-field scan.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field as dc_field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import norm, spearmanr

from fimi.features import SQ_WINDOW_UM as FEATURE_SQ_WINDOW_UM
from fimi.query import QuerySpec, Criterion, parse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "planner"
FEATURE_CACHE = ROOT / "outputs" / "features"

FIELDS = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "60um")]
DEFAULT_FIELD = {"brass": "main", "polymer": "fine", "wire": "60um"}
REFERENCE = {("brass", "main"): "main/se", ("polymer", "fine"): "fine/sem_se_7p5kV",
             ("polymer", "broad"): "broad/sem_se", ("wire", "60um"): "60um/se"}
BSD_FIELDS = {("brass", "main"), ("polymer", "fine"), ("polymer", "broad")}

CONTRACT_COLUMNS = [
    "feature_id", "sample", "field", "kind", "cx_um", "cy_um", "bbox_x0_um", "bbox_x1_um", "bbox_y0_um",
    "bbox_y1_um", "area_um2", "equiv_diam_um", "elongation", "orientation_deg", "detected_in", "in_afm",
    "in_eds", "in_bsd", "se_contrast", "bsd_sum_contrast", "bsd_slope_energy", "bsd_height_nm",
    "bsd_height_sigma_nm", "afm_height_nm", "afm_height_sigma_nm", "afm_sq_nm", "afm_sq_sigma_nm",
    "bsd_sq_nm", "bsd_sq_sigma_nm", "eds_class", "eds_prob", "eds_contrast", "eds_contrast_sigma",
    "stiffness_ratio", "adhesion_ratio", "resolvable_afm", "resolvable_eds", "resolvable_bsd",
    "reg_sigma_um", "p_topography", "p_composition", "p_both", "p_undetermined", "contrast_cause",
    "confidence", "evidence"]

# Lateral resolution (um) below which a modality cannot call a feature (docs/findings/eds.md: brass EDS
# needs 2 x 2 pixels of 0.449 um for a 2-sigma phase call; wire maps 60 nm px, 15 kV X-ray range
# ~0.5 um; polymer EDS is not registrable; AFM ~0.2 um tip limit, docs/findings/afm.md).
RESOLUTION_UM = {"brass": {"eds": 0.9, "afm": 0.2, "bsd_height": 0.5, "se": 0.06},
                 "polymer": {"eds": 2.9, "afm": 0.2, "bsd_height": 0.5, "se": 0.08},
                 "wire": {"eds": 0.5, "afm": 0.2, "bsd_height": float("nan"), "se": 0.06}}

# AFM channel (registration frame) used for coverage/truth and for commanding new scans, per field.
AFM_KEY = {("brass", "main"): "main/afm_trace_raw", ("polymer", "fine"): "fine/fire_topography_trace",
           ("polymer", "broad"): "broad/afm_topography_trace", ("wire", "60um"): "20um/afm_topography_retrace"}
EDS_KEY = {("brass", "main"): "main/eds_Cu", ("polymer", "fine"): "fine/eds_Si", ("wire", "60um"): "60um/eds_Cu"}
# AFM noise floor of one pass (nm), docs/findings/afm.md section 0: per sample (its default field) and per
# field (polymer broad 3.2 nm, not the fine field's 2.0; docs/findings/verification.md canonical table).
AFM_NOISE_NM = {"brass": 4.2, "polymer": 2.0, "wire": 21.0}
AFM_NOISE_NM_FIELD = {("brass", "main"): 4.2, ("polymer", "fine"): 2.0, ("polymer", "broad"): 3.2, ("wire", "60um"): 21.0}


def afm_noise_nm(sample: str, field: str | None = None) -> float:
    return AFM_NOISE_NM_FIELD.get((sample, field), AFM_NOISE_NM[sample])


def afm_rel_sigma_field(sample: str, field: str | None = None) -> tuple[float, str]:
    """Relative 1-sigma of an AFM height on this field: half-width of the topography-vs-z-sensor scale
    bracket (fimi.calibrate.afm_z_scale_bracket; raises if outputs/afm/summary.json is missing), or the
    ASSUMPTIONS value where no z-sensor check exists (wire)."""
    f = field or DEFAULT_FIELD[sample]
    if (sample, f) in BSD_FIELDS:
        from fimi.calibrate import afm_z_scale_bracket
        lo, hi = afm_z_scale_bracket(sample, f)
        return float((hi - lo) / 2), f"half-width of the AFM z-scale bracket [{lo:.3f}, {hi:.3f}] (outputs/afm/summary.json)"
    return A("afm_rel_sigma"), "ASSUMPTIONS afm_rel_sigma (no z-sensor channel recorded on this field)"

# Everything below is NOT in the metadata: stated assumptions, printed in every report.
ASSUMPTIONS = {
    "afm_site_overhead_s": (60.0, "stage move + tip approach/settle per AFM site (not recorded in the metadata)"),
    "afm_max_line_rate_hz": (2.0, "upper limit on the AFM line rate for small scans (tip speed is otherwise kept "
                                  "at the recorded value)"),
    "afm_start_overscan_um": (1.0, "extra slow-axis travel at the start of each frame to discard the settling "
                                   "transient (0.3-1.8 um measured, docs/findings/afm.md)"),
    "afm_min_lines": (64, "fewest lines per AFM frame"),
    "afm_rel_sigma": (0.10, "relative 1-sigma of an AFM height/roughness measurement where no z-sensor check "
                            "exists (wire). On BSD fields the half-width of the measured topography-vs-z-sensor "
                            "bracket is used instead (planner.afm_rel_sigma_field; brass and polymer broad: "
                            "topography reads 20-26 % / 20 % below the z-sensor)"),
    "eds_point_overhead_s": (10.0, "beam move + spectrum save per EDS point"),
    "se_dwell_s": (1.0e-6, "SE dwell per pixel per average (not recorded; pixelAverages is recorded)"),
    "se_frame_overhead_s": (10.0, "magnification change + focus per SE frame"),
    "k_sigma_pad": (2.0, "scan boxes are padded by k registration sigmas on every side"),
    "default_budget_min": (30.0, "time budget when the request gives none"),
    "roughness_box_per_window": (3.0, "AFM box side = 3 x the roughness window (default window 1 um)"),
}


def A(name):
    return ASSUMPTIONS[name][0]


# =============================================================================== metadata helpers

def _walk(d, path=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _walk(v, f"{path}/{k}")
    elif isinstance(d, list) and len(d) < 64:
        for i, v in enumerate(d):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, d


def _meta_find(meta: dict, key: str):
    for p, v in _walk(meta):
        if p.split("/")[-1] == key:
            return v
    return None


@lru_cache(maxsize=4)
def _sample(name: str):
    from fimi.io import load_sample
    return load_sample(name)


@lru_cache(maxsize=1)
def _transforms():
    try:
        from fimi.registration import load_transforms
        return load_transforms()
    except Exception:  # noqa: BLE001 - planner must work without registration outputs (tests)
        return None


def _frame(sample: str, key: str):
    T = _transforms()
    if T is None:
        return None
    try:
        from fimi.registration import frame_of
        return frame_of(sample, key, T)[1]
    except Exception:  # noqa: BLE001
        return None


def reg_sigma_um(sample: str, key: str, default: float = 0.5) -> float:
    """1-sigma placement error (um) of channel `key` in the reference frame (transforms.json budget)."""
    fr = _frame(sample, key)
    if not fr:
        return default
    for k in ("pixelwise_error_budget_with_local_um", "pixelwise_error_budget_um"):
        if fr.get(k):
            return float(fr[k])
    return default


def ref_to_instrument(sample: str, key: str, x: float, y: float):
    """Reference-frame (x, y) um -> nominal stage coordinates of instrument channel `key` (the inverse of
    the measured affine). Returns (x, y, note)."""
    fr = _frame(sample, key)
    if not fr or fr.get("affine_um") is None:
        return float(x), float(y), "no measured transform: nominal coordinates"
    Aff = np.asarray(fr["affine_um"], float)
    M, t = Aff[:, :2], Aff[:, 2]
    p = np.linalg.solve(M, np.array([x, y], float) - t)
    return float(p[0]), float(p[1]), f"measured affine of frame graded {fr.get('grade')}"


# =============================================================================== instrument model

@dataclass
class AFMMode:
    name: str
    line_rate_hz: float          # recorded afm_lineFrequency
    tip_speed_um_s: float        # recorded afm_surfaceSpeed
    lines: int                   # recorded lines per frame
    samples: int                 # recorded samples per line
    size_um: float               # recorded scan width
    source: str

    @property
    def pixel_um(self) -> float:
        return self.size_um / self.samples

    @property
    def frame_time_s(self) -> float:
        return self.lines / self.line_rate_hz


@dataclass
class InstrumentModel:
    sample: str
    afm: dict                    # mode name -> AFMMode
    topo_mode: str               # mode used for roughness / step height
    stiffness_mode: str | None   # FIRE (stiffness + adhesion), if recorded on this sample
    eds_dwell_s: float           # per map pixel
    eds_pixel_um: float
    eds_point_real_s: float      # point spectrum real time
    se_pixel_averages: int
    sources: dict = dc_field(default_factory=dict)
    fusion: dict = dc_field(default_factory=dict)   # field -> fimi.calibrate.fusion_lookup(...) (BSD fields only)
    subband: dict = dc_field(default_factory=dict)  # field -> Sq (nm) the BSD cannot see (< ~0.5 um), from the AFM
    gains: dict = dc_field(default_factory=dict)    # field -> fimi.calibrate.gain_record (AFM-fitted BSD gain + sigmas)
    afm_rel: dict = dc_field(default_factory=dict)  # field -> relative 1-sigma of AFM heights (afm_rel_sigma_field)

    def afm_rel_sigma(self, field: str | None = None) -> float:
        return float(self.afm_rel.get(field or DEFAULT_FIELD[self.sample], A("afm_rel_sigma")))

    # ---- AFM
    def afm_scan(self, width_um: float, height_um: float | None = None, mode: str | None = None,
                 pixel_um: float | None = None, min_lines: int | None = None) -> dict:
        """Time of one AFM frame of width x height um (fast axis = width). Line rate from the recorded
        tip speed: f = v / (2 W), capped at ASSUMPTIONS afm_max_line_rate_hz and never below the
        recorded line rate; pixel size = recorded pixel size; lines include the start overscan."""
        m = self.afm[mode or self.topo_mode]
        H = width_um if height_um is None else height_um
        px = pixel_um or m.pixel_um
        f = max(m.line_rate_hz, min(A("afm_max_line_rate_hz"), m.tip_speed_um_s / (2.0 * width_um)))
        lines = max(int(A("afm_min_lines") if min_lines is None else min_lines), int(math.ceil(H / px)))
        over = int(math.ceil(A("afm_start_overscan_um") / px))
        samples = max(int(A("afm_min_lines")), int(math.ceil(width_um / px)))
        scan_s = (lines + over) / f
        return {"mode": m.name, "lines": lines, "overscan_lines": over, "samples_per_line": samples,
                "pixel_um": px, "line_rate_hz": f, "tip_speed_um_s": 2 * width_um * f,
                "scan_s": scan_s, "overhead_s": A("afm_site_overhead_s"),
                "time_s": scan_s + A("afm_site_overhead_s")}

    def afm_line(self, length_um: float, width_um: float, mode: str | None = None) -> dict:
        """A line profile = a narrow strip scanned along its length (fast axis along the profile), >= 8 lines."""
        return self.afm_scan(length_um, width_um, mode, min_lines=8)

    def afm_fused(self, field: str, width_um: float, mode: str | None = None) -> dict | None:
        """N sparse AFM lines across a frame, fused with the BSD height (fimi.calibrate.fuse_sparse_afm).
        N = the knee of the field's measured fusion curve (smallest N >= 3 within 15 % of the best error
        reached with <= 16 lines; fewer than 3 lines can be worse than none). Expected error = the curve's
        held-out rms at N (plane removed, all bands, measured on the recorded frame, by default with the
        field's dominant feature removed: fimi.calibrate.fusion_lookup). Time = (N + 1 discard line) at the
        line rate for this width + site overhead.

        Conditional on the measured benefit: fusion counts only if, for 3-16 lines, the same lines alone
        are worse by >= fimi.calibrate.FUSION_MIN_BENEFIT (median ratio). Otherwise the action is plain
        sparse lines (interpolated, no BSD) with the lines-only error: detail["fused"] = False and the
        plan text says the BSD added nothing measurable on this field."""
        fu = self.fusion.get(field)
        if not fu:
            return None
        curve = [(n, t, e) for n, t, e in fu["curve"] if 3 <= n <= 16]
        if not curve:
            return None
        ben = fu.get("benefit")
        if ben is None:
            from fimi.calibrate import fusion_benefit
            ben = fusion_benefit(fu["curve"], fu["afm_only"])
        use_bsd = bool(ben.get("beneficial"))
        if use_bsd:
            best = min(e for _, _, e in curve)
            n, _, rms = next(c for c in curve if c[2] <= 1.15 * best)
        else:
            ao = [(n_, t_, e_) for n_, t_, e_ in fu["afm_only"] if 3 <= n_ <= 16]
            if not ao:
                return None
            best = min(e for _, _, e in ao)
            n, _, rms = next(c for c in ao if c[2] <= 1.15 * best)
        bsd_only = next((e for nn, _, e in fu["curve"] if nn == 0), float("nan"))
        afm_only = next((e for nn, _, e in fu["afm_only"] if nn == n), float("nan"))
        fused_same_n = next((e for nn, _, e in fu["curve"] if nn == n), float("nan"))
        m = self.afm[mode or self.topo_mode]
        f = max(m.line_rate_hz, min(A("afm_max_line_rate_hz"), m.tip_speed_um_s / (2.0 * width_um)))
        scan_s = (n + 1) / f
        return {"mode": m.name, "n_lines": n, "rms_nm": float(rms), "bsd_only_rms_nm": float(bsd_only),
                "afm_only_same_n_rms_nm": float(afm_only), "fused_same_n_rms_nm": float(fused_same_n),
                "fused": use_bsd, "benefit_median_ratio": float(ben.get("median_ratio", float("nan"))),
                "benefit_threshold": float(ben.get("threshold", float("nan"))), "benefit_note": ben.get("note"),
                "curve_variant": fu.get("variant", "all"), "dominant_feature": fu.get("dominant_feature"),
                "line_rate_hz": f, "scan_s": scan_s,
                "overhead_s": A("afm_site_overhead_s"), "time_s": scan_s + A("afm_site_overhead_s"),
                "source": "fimi.calibrate.fusion_lookup (outputs/task2/summary.json), uniform placement"}

    # ---- EDS
    def eds_point(self) -> dict:
        return {"time_s": self.eds_point_real_s + A("eds_point_overhead_s"), "real_s": self.eds_point_real_s,
                "overhead_s": A("eds_point_overhead_s")}

    def eds_map(self, size_um: float) -> dict:
        n = max(2, int(math.ceil(size_um / self.eds_pixel_um)))
        return {"pixels": n, "time_s": n * n * self.eds_dwell_s + A("eds_point_overhead_s"),
                "dwell_s": self.eds_dwell_s}

    # ---- SE
    def se_frame(self, size_um: float, pixel_um: float) -> dict:
        n = int(min(2048, max(256, math.ceil(size_um / pixel_um))))
        t = n * n * A("se_dwell_s") * self.se_pixel_averages
        return {"pixels": n, "pixel_um": size_um / n, "time_s": t + A("se_frame_overhead_s"),
                "averages": self.se_pixel_averages}


# Values read from the metadata when this module was written (used when data/ is unavailable, e.g. tests);
# `instrument_model(sample)` re-reads them from the files.
_DEFAULT_AFM = {
    "brass": {"contact": AFMMode("contact", 0.5, 24.0128, 500, 500, 24.0128, "default")},
    "polymer": {"contact": AFMMode("contact", 1.0, 43.9777, 500, 500, 21.9888, "default"),
                "fire": AFMMode("fire", 0.25, 10.9944, 500, 500, 21.9888, "default")},
    "wire": {"tapping": AFMMode("tapping", 0.5, 20.0, 500, 500, 20.0, "default")},
}
_TOPO_MODE = {"brass": "contact", "polymer": "fire", "wire": "tapping"}
_AFM_META_KEYS = {"brass": {"contact": "main/afm_trace_raw"},
                  "polymer": {"contact": "fine/afm_topography_trace", "fire": "fine/fire_topography_trace"},
                  "wire": {"tapping": "20um/afm_topography_retrace"}}
_AFM_SUMMARY_STEM = {("brass", "contact"): "brass_main", ("polymer", "contact"): "polymer_fine_contact",
                     ("polymer", "fire"): "polymer_fine_fire", ("wire", "tapping"): "wire_20um"}


def default_instrument_model(sample: str) -> InstrumentModel:
    return InstrumentModel(sample, dict(_DEFAULT_AFM[sample]), _TOPO_MODE[sample],
                           "fire" if "fire" in _DEFAULT_AFM[sample] else None,
                           eds_dwell_s=0.5, eds_pixel_um={"brass": 0.449, "polymer": 0.449, "wire": 0.06}[sample],
                           eds_point_real_s=25.04, se_pixel_averages={"brass": 32, "polymer": 16, "wire": 16}[sample],
                           sources={"all": "built-in defaults (values read from the metadata at writing time)"})


@lru_cache(maxsize=4)
def instrument_model(sample: str) -> InstrumentModel:
    """Instrument timing model read from the recorded metadata (falls back to built-in defaults)."""
    im = default_instrument_model(sample)
    src = {}
    try:
        S = _sample(sample)
    except Exception as e:  # noqa: BLE001
        im.sources = {"all": f"defaults (data not readable: {e})"}
        return im
    summ = {}
    try:
        summ = json.loads((ROOT / "outputs" / "afm" / "summary.json").read_text())["provenance"]["scan_geometry"]
    except Exception:  # noqa: BLE001
        pass
    for mode, key in _AFM_META_KEYS[sample].items():
        p = {}
        if key in S:
            raw = _meta_find(S[key].meta, "meta_data_raw_0") or {}
            p = {k: raw.get(k) for k in ("afm_lineFrequency", "afm_surfaceSpeed", "samplesPerLine", "num_lines",
                                          "xStart", "xEnd")}
        if not p.get("afm_lineFrequency"):
            p = dict((summ.get(_AFM_SUMMARY_STEM.get((sample, mode)), {}) or {}).get("params", {}))
            where = "outputs/afm/summary.json provenance.scan_geometry (channel .meta lacks it)"
        else:
            where = f"{key} .meta frame_info.meta_data_raw_0"
        try:
            size = abs(float(p["xEnd"]) - float(p["xStart"]))
            im.afm[mode] = AFMMode(mode, float(p["afm_lineFrequency"]), float(p["afm_surfaceSpeed"]),
                                   int(p.get("num_lines") or 500), int(p.get("samplesPerLine") or 500), size, where)
            src[f"afm_{mode}"] = where
        except (KeyError, TypeError, ValueError):
            src[f"afm_{mode}"] = "default (metadata incomplete)"
    ek = {"brass": "main/eds_Cu", "polymer": "fine/eds_Si", "wire": "60um/eds_Cu"}[sample]
    if ek in S:
        dw = _meta_find(S[ek].meta, "dwell_time")
        if dw:
            im.eds_dwell_s = float(dw) * 1e-6
            src["eds_dwell"] = f"{ek} .meta dwell_time = {dw} us"
        im.eds_pixel_um = abs(float(S[ek].pixel_size[0]))
    if sample == "brass":
        js = list((ROOT / "data").rglob("eds_point_spectrum_counts.json"))
        if js:
            try:
                rt = _meta_find(json.loads(js[0].read_text()), "realTime")
                if rt:
                    im.eds_point_real_s = float(rt)
                    src["eds_point"] = "eds_point_spectrum_counts.json realTime"
            except Exception:  # noqa: BLE001
                pass
    rk = REFERENCE[(sample, DEFAULT_FIELD[sample])]
    pa = _meta_find(S[rk].meta, "pixelAverages") if rk in S else None
    if pa:
        im.se_pixel_averages = int(pa)
        src["se_averages"] = f"{rk} .meta pixelAverages"
    # BSD gains, fusion curves and AFM scale sigmas: from the task2 / afm outputs, one source each
    # (fimi.calibrate.gain_record, fusion_lookup, afm_z_scale_bracket). Missing -> CalibrationMissing /
    # RuntimeError is raised: run scripts/run_all.py (no silent defaults).
    from fimi.calibrate import fusion_lookup, gain_record
    for fs, ff in sorted(BSD_FIELDS):
        if fs != sample:
            continue
        im.fusion[ff] = fusion_lookup(sample, ff, placement="uniform")
        src[f"fusion_{ff}"] = (f"fimi.calibrate.fusion_lookup ({im.fusion[ff]['variant']}"
                               + (f": {im.fusion[ff]['dominant_feature']} removed" if im.fusion[ff].get("dominant_feature") else "")
                               + ")")
        v = gain_record(sample, ff)
        im.gains[ff] = {"gain": v["gain"], "prior": v["prior_1_over_K"], "rel_sigma": v["gain_rel_sigma_total"],
                        "gain_without_dominant_feature": v.get("gain_without_dominant_feature"),
                        "dominant_feature": v.get("dominant_feature")}
        src[f"gain_{ff}"] = "fimi.calibrate.gain_record (outputs/task2/summary.json)"
    for (fs, ff) in FIELDS:
        if fs == sample:
            im.afm_rel[ff], src[f"afm_rel_sigma_{ff}"] = afm_rel_sigma_field(sample, ff)
    im.sources = src
    return im


# =============================================================================== feature tables

def field_extent_um(sample: str, field: str) -> tuple | None:
    """(x_min, x_max, y_min, y_max) of the field of view in the reference frame (um): the outer edges of the
    reference raster's first and last row and column (Channel.extent holds their pixel centers, so half a
    pixel is added on each side). Feature bounding boxes are pixel-edge boxes and end exactly here for a
    feature on the border. Feature and site tables both use this frame. None when the data are not
    readable (tests on the synthetic fixture)."""
    try:
        ch = _sample(sample)[REFERENCE[(sample, field)]]
        x0, x1, y0, y1 = (float(v) for v in ch.extent)
        ny, nx = ch.shape[:2]
    except Exception:  # noqa: BLE001
        return None
    hx, hy = abs(x1 - x0) / (nx - 1) / 2, abs(y1 - y0) / (ny - 1) / 2
    return (min(x0, x1) - hx, max(x0, x1) + hx, min(y0, y1) - hy, max(y0, y1) + hy)


def _attach_extent(df: pd.DataFrame, sample: str, field: str) -> pd.DataFrame:
    ext = field_extent_um(sample, field)
    if ext is not None:
        df.attrs.setdefault("extent_um", ext)      # read by find(): recommend() keeps every action inside it
    return df


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    for c in CONTRACT_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    for c in ("in_afm", "in_eds", "in_bsd", "resolvable_afm", "resolvable_eds", "resolvable_bsd"):
        df[c] = df[c].astype("float")
    df["feature_id"] = df["feature_id"].astype(str)
    return df


def load_feature_table(sample: str, field: str, source: str = "auto", **grid_kw) -> tuple[pd.DataFrame, dict]:
    """(table, info). source: "auto" (feature table if available, else site grid), "features", "grid"."""
    info = {"sample": sample, "field": field}
    if source in ("auto", "features"):
        err = []
        try:
            from fimi.features import load_features  # type: ignore
            df, _labels = load_features(sample, field)
            info.update(source="features", detail="fimi.features.load_features")
            return _attach_extent(_ensure_columns(df.copy()), sample, field), info
        except Exception as e:  # noqa: BLE001
            err.append(f"fimi.features.load_features: {type(e).__name__}: {e}"[:200])
        for ext in ("pkl", "csv"):
            for p in sorted(FEATURE_CACHE.glob(f"{sample}_{field}*.{ext}")):
                try:
                    df = pd.read_pickle(p) if ext == "pkl" else pd.read_csv(p)
                    if {"feature_id", "cx_um", "cy_um"} <= set(df.columns):
                        info.update(source="features", detail=str(p.relative_to(ROOT)))
                        return _attach_extent(_ensure_columns(df), sample, field), info
                except Exception as e:  # noqa: BLE001
                    err.append(f"{p.name}: {e}"[:200])
        info["feature_table_errors"] = err
        if source == "features":
            raise FileNotFoundError("; ".join(err) or "no feature table")
    df = grid_sites(sample, field, **grid_kw)
    info.update(source="grid", detail=f"site grid, {grid_kw.get('tile_um', 3.0)} um tiles")
    return _attach_extent(df, sample, field), info


def synthetic_features(sample: str = "brass", field: str = "main", n: int = 40, seed: int = 0,
                       afm_box=(4.0, 20.0, 4.0, 20.0), extent=(0.0, 28.0, 0.0, 28.0)) -> pd.DataFrame:
    """Fixture with the contract columns (coordinates in a 0-28 um frame, AFM covering afm_box)."""
    rng = np.random.default_rng(seed)
    kinds = {"brass": ["pit", "particle", "phase_region", "scratch", "inclusion"],
             "polymer": ["domain", "particle", "pit", "step"],
             "wire": ["filament", "plateau", "pit", "particle"]}[sample]
    legend = {"brass": ["alpha (Cu-rich fcc)", "beta (Zn-rich bcc)", "anomalous low X-ray yield"],
              "polymer": ["hydrocarbon film over Si", "Si-K deficit", "Si-K excess"],
              "wire": ["filament/matrix boundary (mixed)", "Nb filament core", "Cu matrix"]}[sample]
    x0, x1, y0, y1 = extent
    rows = []
    for i in range(n):
        k = kinds[i % len(kinds)]
        d = float(rng.uniform(0.3, 4.0)) if k != "phase_region" else float(rng.uniform(3, 8))
        cx, cy = float(rng.uniform(x0 + 1, x1 - 1)), float(rng.uniform(y0 + 1, y1 - 1))
        el = float(rng.uniform(1, 4)) if k in ("scratch", "filament") else float(rng.uniform(1, 1.8))
        hgt = float(rng.normal(0, 40)) if k != "pit" else -float(rng.uniform(20, 400))
        sq = float(rng.lognormal(np.log(8), 0.5))
        in_afm = afm_box[0] <= cx <= afm_box[1] and afm_box[2] <= cy <= afm_box[3]
        cls = int(rng.integers(0, 3)) if k != "phase_region" else int(rng.integers(0, 2))
        pt, pc = rng.uniform(0, 1, 2)
        p4 = np.array([pt * (1 - pc), (1 - pt) * pc, pt * pc, (1 - pt) * (1 - pc)])
        causes = ["topography", "composition", "both", "undetermined"]
        bsd_h = hgt + float(rng.normal(0, 15))
        rows.append({
            "feature_id": f"S{i:03d}", "sample": sample, "field": field, "kind": k, "cx_um": cx, "cy_um": cy,
            "bbox_x0_um": cx - d / 2 * el ** 0.5, "bbox_x1_um": cx + d / 2 * el ** 0.5,
            "bbox_y0_um": cy - d / 2 / el ** 0.5, "bbox_y1_um": cy + d / 2 / el ** 0.5,
            "area_um2": math.pi * d * d / 4, "equiv_diam_um": d, "elongation": el,
            "orientation_deg": float(rng.uniform(-90, 90)), "detected_in": "se,bsd",
            "in_afm": float(in_afm), "in_eds": 1.0 if sample != "polymer" else 0.0, "in_bsd": 1.0,
            "se_contrast": float(rng.normal()), "bsd_sum_contrast": float(rng.normal()),
            "bsd_slope_energy": float(rng.uniform()), "bsd_height_nm": bsd_h, "bsd_height_sigma_nm": 15.0 + 0.3 * abs(bsd_h),
            "afm_height_nm": hgt if in_afm else np.nan, "afm_height_sigma_nm": 3.0 if in_afm else np.nan,
            "afm_sq_nm": sq if in_afm else np.nan, "afm_sq_sigma_nm": 1.0 if in_afm else np.nan,
            "bsd_sq_nm": sq * float(rng.lognormal(0, 0.3)), "bsd_sq_sigma_nm": 0.4 * sq + 2,
            "eds_class": legend[cls], "eds_prob": float(rng.uniform(0.5, 1.0)), "eds_contrast": float(rng.normal()),
            "eds_contrast_sigma": 0.3, "stiffness_ratio": float(rng.uniform(0.2, 1.2)) if sample == "polymer" else np.nan,
            "adhesion_ratio": float(rng.uniform(0.5, 2)) if sample == "polymer" else np.nan,
            "resolvable_afm": 1.0, "resolvable_eds": float(d >= RESOLUTION_UM[sample]["eds"]),
            "resolvable_bsd": float(d >= 0.5), "reg_sigma_um": 0.1,
            "p_topography": p4[0], "p_composition": p4[1], "p_both": p4[2], "p_undetermined": p4[3],
            "contrast_cause": causes[int(np.argmax(p4))], "confidence": float(p4.max()), "evidence": "synthetic"})
    return _ensure_columns(pd.DataFrame(rows))


# =============================================================================== site grid (real data)

class _Grid:
    """Duck-typed destination grid for fimi.registration.registered (a binned reference raster)."""

    def __init__(self, key, extent, shape):
        self.key, self.extent, self._shape = key, extent, shape

    @property
    def shape(self):
        return self._shape

    @property
    def pixel_size(self):
        x0, x1, y0, y1 = self.extent
        ny, nx = self._shape
        return (x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)

    def pixel_to_world(self, col, row):
        x0, x1, y0, y1 = self.extent
        ny, nx = self._shape
        return x0 + np.asarray(col) / (nx - 1) * (x1 - x0), y0 + np.asarray(row) / (ny - 1) * (y1 - y0)

    def world_to_pixel(self, x, y):
        x0, x1, y0, y1 = self.extent
        ny, nx = self._shape
        return (np.asarray(x) - x0) / (x1 - x0) * (nx - 1), (np.asarray(y) - y0) / (y1 - y0) * (ny - 1)


def _apply(Aff, x, y):
    """2x3 affine applied to scalar (x, y): grid nominal -> reference frame."""
    return float(Aff[0, 0] * x + Aff[0, 1] * y + Aff[0, 2]), float(Aff[1, 0] * x + Aff[1, 1] * y + Aff[1, 2])


def _nan_smooth(a, sigma_px):
    m = np.isfinite(a)
    if sigma_px <= 0:
        return a
    num = ndi.gaussian_filter(np.where(m, a, 0.0), sigma_px)
    den = ndi.gaussian_filter(m.astype(float), sigma_px)
    out = num / np.maximum(den, 1e-9)
    out[~m] = np.nan
    return out


def _plane_resid(z, m):
    yy, xx = np.nonzero(m)
    if yy.size < 12:
        return None
    Ad = np.c_[np.ones(yy.size), xx, yy]
    coef, *_ = np.linalg.lstsq(Ad, z[yy, xx], rcond=None)
    return z[yy, xx] - Ad @ coef


def _tile_height_stats(h, valid, r0, c0, tpx, wpx):
    """Sq (median over plane-leveled sub-windows of wpx) and relief (p98 - p2 of the plane-leveled
    tile), height (p98) and depth (-p2), all in the units of h; and the valid fraction."""
    sub = h[r0:r0 + tpx, c0:c0 + tpx]
    m = valid[r0:r0 + tpx, c0:c0 + tpx] & np.isfinite(sub)
    frac = float(m.mean()) if m.size else 0.0
    out = {"frac": frac, "sq": np.nan, "relief": np.nan, "height": np.nan, "depth": np.nan}
    if frac < 0.5:
        return out
    sqs = []
    for i in range(0, tpx - wpx + 1, wpx):
        for j in range(0, tpx - wpx + 1, wpx):
            mm = m[i:i + wpx, j:j + wpx]
            if mm.mean() < 0.7:
                continue
            r = _plane_resid(sub[i:i + wpx, j:j + wpx], mm)
            if r is not None:
                sqs.append(float(np.sqrt(np.mean(r ** 2))))
    out["sq"] = float(np.median(sqs)) if sqs else np.nan
    r = _plane_resid(sub, m)
    if r is not None:
        p2, p98 = np.percentile(r, [2, 98])
        out.update(relief=float(p98 - p2), height=float(p98), depth=float(-p2))
    return out


def _grid_and_reference(sample: str, field: str):
    S = _sample(sample)
    ref = S[REFERENCE[(sample, field)]]
    if (sample, field) in BSD_FIELDS:
        from fimi.calibrate import grid_channel
        return S, ref, grid_channel(sample, field)
    b = 4 if ref.shape[0] > 2000 else 1
    ny, nx = ref.shape[0] // b, ref.shape[1] // b
    x0, x1, y0, y1 = ref.extent
    dx, dy = ref.pixel_size
    c0 = (b - 1) / 2.0            # center of the first b x b block, in original pixels
    ext = (x0 + c0 * dx, x0 + (c0 + (nx - 1) * b) * dx, y0 + c0 * dy, y0 + (c0 + (ny - 1) * b) * dy)
    return S, ref, _Grid(ref.key, ext, (ny, nx))


def _register(S, src_key, grid, sample, data=None, order=1, local=True):
    from fimi.registration import registered
    return registered(S[src_key], grid, S, data=data, order=order, local=local, allow_nominal=False)


def _eds_maps(sample: str, field: str, S, grid, px: float) -> dict:
    """Per-pixel material probabilities on the grid (blurred by the EDS registration sigma)."""
    out = {}
    eo = ROOT / "outputs" / "eds"
    try:
        if (sample, field) == ("brass", "main"):
            prob = np.load(eo / "brass_eds_class_prob.npy")
            sig = reg_sigma_um(sample, "main/eds_Cu", 0.58)
            names = ["cu_rich", "zn_rich", "foreign_particle"]
            zn = np.load(eo / "brass_zn_fraction.npy")
            zs = np.load(eo / "brass_zn_fraction_sigma.npy")
            out["zn_fraction"] = _nan_smooth(_register(S, "main/eds_Cu", grid, sample, data=zn), sig / px)
            out["zn_fraction_sigma_px"] = _register(S, "main/eds_Cu", grid, sample, data=zs)
            key = "main/eds_Cu"
        elif (sample, field) == ("wire", "60um"):
            prob = np.load(eo / "wire60_eds_class_prob.npy")
            sig = reg_sigma_um(sample, "60um/eds_Cu", 0.06)
            names = ["boundary", "nb_rich", "cu_rich"]
            key = "60um/eds_Cu"
        else:
            return {"note": "EDS not registrable on this field (docs/findings/registration.md): no material map"}
        for k, nm in enumerate(names):
            p = _register(S, key, grid, sample, data=prob[k].astype(float))
            out[f"p_{nm}"] = _nan_smooth(p, sig / px)
        out["eds_sigma_um"] = sig
        out["legend_names"] = names
    except Exception as e:  # noqa: BLE001
        out["note"] = f"EDS maps unavailable: {type(e).__name__}: {e}"
    return out


def _afm_maps(sample: str, field: str, S, grid) -> dict:
    """AFM truth (height um, valid) and, on polymer, FIRE stiffness/adhesion, on the grid."""
    out = {}
    try:
        if (sample, field) in BSD_FIELDS:
            from fimi.calibrate import afm_on_grid
            h, s, v = afm_on_grid(sample, field)
        else:
            from fimi.afm import ground_truth
            gt = ground_truth("wire", "20um")
            h = _register(S, "20um/afm_topography_retrace", grid, sample, data=gt.height)
            v = _register(S, "20um/afm_topography_retrace", grid, sample, data=gt.valid.astype(float), order=0)
            v = np.isfinite(h) & (np.nan_to_num(v) > 0.5)
        out.update(height=h, valid=v & np.isfinite(h))
    except Exception as e:  # noqa: BLE001
        out["note"] = f"AFM truth unavailable: {type(e).__name__}: {e}"
    if sample == "polymer":
        for nm in ("stiffness", "adhesion"):
            key = f"{field}/fire_{nm}_trace"
            try:
                a = _register(S, key, grid, sample, data=S[key].data.astype(float))
                out[nm] = a
            except Exception as e:  # noqa: BLE001
                out[f"note_{nm}"] = f"{key}: {e}"
    return out


@lru_cache(maxsize=1)
def _field_maps(sample: str, field: str, smooth_um: float) -> dict:
    """Per-pixel maps on the field's grid (BSD raster, or the binned SE raster for the wire)."""
    S, ref, grid = _grid_and_reference(sample, field)
    px = abs(float(grid.pixel_size[0]))
    notes = []
    bsd_h = bsd_sig = bsd_valid = None
    if (sample, field) in BSD_FIELDS:
        from fimi.calibrate import calibrated_bsd_height
        cal = calibrated_bsd_height(sample, field, gain="prior")
        bsd_h = _nan_smooth(np.where(cal.valid, cal.height_um, np.nan), smooth_um / px)
        bsd_sig = cal.sigma_um
        bsd_valid = cal.valid & np.isfinite(bsd_h)
        notes.append(f"BSD height: fimi.calibrate.calibrated_bsd_height(gain='prior'), gain {cal.gain:.3f} = "
                     f"Lambertian prior 1/K (no AFM information)")
    afm = _afm_maps(sample, field, S, grid)
    afm_h = _nan_smooth(afm["height"], smooth_um / px) if "height" in afm else None
    # scan rectangle from the registration geometry only (no AFM value or validity)
    foot = None
    if (sample, field) in BSD_FIELDS:
        from fimi.calibrate import afm_footprint_on_grid
        foot = afm_footprint_on_grid(sample, field)
    else:
        try:
            k = AFM_KEY[(sample, field)]
            fp = _register(S, k, grid, sample, data=np.ones(S[k].shape), order=0)
            foot = np.isfinite(fp) & (np.nan_to_num(fp) > 0.5)
        except Exception as e:  # noqa: BLE001
            notes.append(f"AFM scan footprint unavailable: {e}")
    eds = _eds_maps(sample, field, S, grid, px)
    if grid.key == ref.key:
        se = ref.data.astype(float)
        if se.shape != grid.shape:
            b = se.shape[0] // grid.shape[0]
            se = se[:grid.shape[0] * b, :grid.shape[1] * b].reshape(grid.shape[0], b, grid.shape[1], b).mean((1, 3))
    else:
        se = _register(S, ref.key, grid, sample)
    se_hp = se - _nan_smooth(se, 1.0 / px * 0.19 * 2)
    se_hp = se_hp / np.nanstd(se_hp)
    Aref = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    fr = _frame(sample, grid.key)
    if fr and fr.get("affine_um") is not None:
        Aref = np.asarray(fr["affine_um"], float)
    return {"grid": grid, "px": px, "notes": notes, "bsd_h": bsd_h, "bsd_sig": bsd_sig, "bsd_valid": bsd_valid,
            "afm": afm, "afm_h": afm_h, "afm_h_raw": afm.get("height"), "afm_v": afm.get("valid"), "eds": eds, "se_hp": se_hp,
            "grid_to_ref": Aref, "footprint": foot}


def _calibration_state_hash(sample: str, field: str) -> str:
    """Short hash of everything the site table depends on outside data/: the task2 calibration records
    (gains, sigmas, leak setting) and the AFM z-scale check. A changed calibration gives a new cache file."""
    import hashlib
    from fimi.calibrate import _summary, AFM_OUT
    state = {"calibration": _summary().get("calibration", {}), "leak_rule": "off_all_fields_v1"}
    try:
        state["z"] = json.loads((AFM_OUT / "summary.json").read_text())["provenance"]["z_scale_check"]
    except (OSError, KeyError, ValueError):
        state["z"] = None
    return hashlib.md5(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()[:8]


# Columns derived from AFM measurements (heights, validity, FIRE mechanics, and anything inferred from them).
# hide_afm blanks all of them; tests/test_planner.py checks that none of them can change a hidden ranking.
AFM_DERIVED_PREFIXES = ("afm_", "fire_")
AFM_DERIVED_COLUMNS = ("in_afm", "stiffness_ratio", "adhesion_ratio", "soft_area_fraction", "eds_p_soft_phase",
                       "eds_p_stiff_phase", "p_topography", "p_composition", "p_both", "p_undetermined", "confidence",
                       "p_T", "p_C", "logLR_T", "logLR_C", "relief_tested", "bsd_thickness_pred",
                       "bsd_sum_residual_thick", "bsd_sum_residual_thick_sigma", "stiffness_ratio_sigma",
                       "adhesion_ratio_sigma", "resolvable_afm")


def afm_derived_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.startswith(AFM_DERIVED_PREFIXES) or c in AFM_DERIVED_COLUMNS]


def grid_sites(sample: str, field: str, tile_um: float = 3.0, window_um: float = 1.0, offset_um=(0.0, 0.0),
               smooth_um: float = 0.1, cache: bool = True) -> pd.DataFrame:
    """Site table: square tiles over the field with the contract columns measured from the maps.

    bsd_*: Lambertian-prior-gain BSD height (no AFM information); afm_*: AFM truth (only where the
    existing scan has valid data on >= 50 % of the tile, in_afm = 1; `afm_frac` gives the fraction); relief = p98 - p2 of the
    plane-leveled tile after a Gaussian smoothing of smooth_um (same for AFM and BSD); Sq = median
    over plane-leveled window_um sub-windows. eds_p_<material>: mean registered class probability.
    se_texture: rms of the high-passed SE signal in the tile (a cheap baseline predictor)."""
    tag = (f"v3_{sample}_{field}_t{tile_um:g}_w{window_um:g}_o{offset_um[0]:g}_{offset_um[1]:g}_s{smooth_um:g}"
           f"_{_calibration_state_hash(sample, field)}")
    cp = OUT / "cache" / f"sites_{tag}.pkl"
    if cache and cp.exists():
        return pd.read_pickle(cp)
    M = _field_maps(sample, field, smooth_um)
    grid, px, notes = M["grid"], M["px"], list(M["notes"])
    ny, nx = grid.shape
    bsd_h, bsd_sig, bsd_valid = M["bsd_h"], M["bsd_sig"], M["bsd_valid"]
    afm, afm_h, afm_v, eds, se_hp = M["afm"], M["afm_h"], M["afm_v"], M["eds"], M["se_hp"]
    foot = M["footprint"]
    Aref = M["grid_to_ref"]
    afm_key = AFM_KEY[(sample, field)]
    sig_afm = reg_sigma_um(sample, afm_key, 0.1)
    ra, ra_src = afm_rel_sigma_field(sample, field)
    n_afm = afm_noise_nm(sample, field)
    notes.append(f"AFM sigma = {ra:.3f} x value ({ra_src}) (+) noise {n_afm:g} nm / 2 (relief) or / 10 (Sq)")
    tpx = int(round(tile_um / px))
    wpx = max(5, int(round(window_um / px)))
    o_r, o_c = int(round(offset_um[1] / px)), int(round(offset_um[0] / px))
    rows = []
    for r0 in range(o_r, ny - tpx + 1, tpx):
        for c0 in range(o_c, nx - tpx + 1, tpx):
            cx, cy = _apply(Aref, *grid.pixel_to_world(c0 + (tpx - 1) / 2, r0 + (tpx - 1) / 2))
            xa, ya = _apply(Aref, *grid.pixel_to_world(c0, r0))
            xb, yb = _apply(Aref, *grid.pixel_to_world(c0 + tpx - 1, r0 + tpx - 1))
            row = {"feature_id": f"T{r0 // tpx:02d}{c0 // tpx:02d}", "tile_row": r0 // tpx, "tile_col": c0 // tpx,
                   "scan_footprint_frac": float(np.mean(foot[r0:r0 + tpx, c0:c0 + tpx])) if foot is not None else 0.0,
                   "sample": sample, "field": field, "kind": "site",
                   "cx_um": float(cx), "cy_um": float(cy), "bbox_x0_um": float(min(xa, xb)), "bbox_x1_um": float(max(xa, xb)),
                   "bbox_y0_um": float(min(ya, yb)), "bbox_y1_um": float(max(ya, yb)), "area_um2": tile_um ** 2,
                   "equiv_diam_um": tile_um, "elongation": 1.0, "orientation_deg": 0.0, "detected_in": "grid",
                   "resolvable_afm": 1.0, "resolvable_bsd": 1.0 if bsd_h is not None else 0.0,
                   "resolvable_eds": float(tile_um >= RESOLUTION_UM[sample]["eds"]), "reg_sigma_um": sig_afm,
                   "se_texture": float(np.sqrt(np.nanmean(se_hp[r0:r0 + tpx, c0:c0 + tpx] ** 2)))}
            if bsd_h is not None:
                st = _tile_height_stats(bsd_h, bsd_valid, r0, c0, tpx, wpx)
                row.update(in_bsd=float(st["frac"] >= 0.8), bsd_frac=st["frac"], bsd_sq_nm=st["sq"] * 1e3,
                           bsd_relief_nm=st["relief"] * 1e3, bsd_height_nm=st["height"] * 1e3,
                           bsd_depth_nm=st["depth"] * 1e3,
                           bsd_integrator_sigma_nm=float(np.nanmedian(bsd_sig[r0:r0 + tpx, c0:c0 + tpx])) * 1e3)
            else:
                row.update(in_bsd=0.0, bsd_frac=0.0)
            if afm_h is not None:
                st = _tile_height_stats(afm_h, afm_v, r0, c0, tpx, wpx)
                row["afm_frac"] = st["frac"]
                row["in_afm"] = float(st["frac"] >= 0.5)   # AFM values exist (computed when >= 50 % valid)
                row.update(afm_sq_nm=st["sq"] * 1e3, afm_sq_sigma_nm=math.hypot(ra * st["sq"] * 1e3, n_afm / 10),
                           afm_relief_nm=st["relief"] * 1e3, afm_relief_sigma_nm=math.hypot(ra * st["relief"] * 1e3, n_afm / 2),
                           afm_height_nm=st["height"] * 1e3, afm_depth_nm=st["depth"] * 1e3,
                           afm_height_sigma_nm=math.hypot(ra * st["height"] * 1e3, n_afm / 2) if np.isfinite(st["height"]) else np.nan)
                # full-band AFM (no 0.1 um smoothing): includes the < 0.5 um relief that BSD cannot see
                sf = _tile_height_stats(M["afm_h_raw"], afm_v, r0, c0, tpx, wpx)
                row.update(afm_sq_full_nm=sf["sq"] * 1e3, afm_relief_full_nm=sf["relief"] * 1e3,
                           afm_height_full_nm=sf["height"] * 1e3, afm_depth_full_nm=sf["depth"] * 1e3)
            else:
                row.update(in_afm=0.0, afm_frac=0.0)
            if "legend_names" in eds:
                ps = {nm: float(np.nanmean(eds[f"p_{nm}"][r0:r0 + tpx, c0:c0 + tpx])) for nm in eds["legend_names"]}
                for nm, v in ps.items():
                    row[f"eds_p_{nm}"] = v
                best = max(ps, key=lambda k: -1 if not np.isfinite(ps[k]) else ps[k])
                row.update(in_eds=float(np.isfinite(ps[best])), eds_class=best, eds_prob=ps[best],
                           eds_reg_sigma_um=eds["eds_sigma_um"])
                if "zn_fraction" in eds:
                    z = eds["zn_fraction"][r0:r0 + tpx, c0:c0 + tpx]
                    zs = eds["zn_fraction_sigma_px"][r0:r0 + tpx, c0:c0 + tpx]
                    n_eds = max(1.0, (tile_um / 0.449) ** 2)
                    row.update(zn_fraction=float(np.nanmean(z)), zn_fraction_sigma=float(np.nanmedian(zs)) / math.sqrt(n_eds))
            else:
                row["in_eds"] = 0.0
            if "stiffness" in afm and row.get("in_afm", 0) > 0:
                stf = afm["stiffness"]
                med = np.nanmedian(stf[afm_v]) if afm_v is not None else np.nanmedian(stf)
                t = stf[r0:r0 + tpx, c0:c0 + tpx] / med
                soft = np.nanmean(t < 0.6)
                row.update(stiffness_ratio=float(np.nanmedian(t)), soft_area_fraction=float(soft),
                           eds_p_soft_phase=float(np.clip(soft / 0.05, 0, 1)),
                           eds_p_stiff_phase=float(np.clip((1 - soft) - 0.9, 0, 0.1) / 0.1))
                if "adhesion" in afm:
                    ad = afm["adhesion"]
                    row["adhesion_ratio"] = float(np.nanmedian(ad[r0:r0 + tpx, c0:c0 + tpx]) / np.nanmedian(ad[afm_v]))
            rows.append(row)
    df = _ensure_columns(pd.DataFrame(rows))
    if bsd_h is not None:
        # BSD uncertainty without this field's AFM: relative sigma of the Lambertian prior gain from the OTHER
        # fields' task2 calibrations (fimi.calibrate.prior_gain_rel_sigma; raises if task2 has not been run), in
        # quadrature with a noise floor taken as half the 5th percentile of the field's tile values (the
        # flattest tiles are mostly BSD noise)
        from fimi.calibrate import prior_gain_rel_sigma
        pg = prior_gain_rel_sigma(sample, field)
        g = pg["rel_sigma"]
        for q in ("sq", "relief", "height", "depth"):
            v = df[f"bsd_{q}_nm"].to_numpy(float)
            floor = 0.5 * float(np.nanpercentile(np.abs(v), 5)) if np.isfinite(v).any() else 0.0
            df[f"bsd_{q}_sigma_nm"] = np.hypot(g * np.abs(v), floor)
            df.attrs.setdefault("bsd_noise_floor_nm", {})[q] = floor
        df.attrs["bsd_prior_gain_rel_sigma"] = pg
        notes.append(f"BSD sigma = {g:.3f} x value (prior-gain uncertainty from the task2 calibrations of "
                     f"{', '.join(pg['from_fields'])}, not this field) (+) noise floor "
                     f"{df.attrs['bsd_noise_floor_nm']['sq']:.2f} nm (Sq) / {df.attrs['bsd_noise_floor_nm']['relief']:.1f} nm "
                     f"(relief), from the flattest 5 % of tiles; no AFM of this field used")
    df.attrs["notes"] = notes + [v for k, v in {**afm, **eds}.items() if k.startswith("note") and isinstance(v, str)]
    df.attrs["tile_um"], df.attrs["window_um"] = tile_um, window_um
    if cache:
        cp.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cp)
    return df


def hide_afm(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of the table with every AFM-derived value removed (for retrospective validation): all
    afm_* columns including afm_frac (AFM validity), FIRE mechanics, and contrast-cause inferences that
    may have used AFM (AFM_DERIVED_COLUMNS). The scan footprint (scan_footprint_frac, registration
    geometry only) and the BSD / EDS / SE columns stay. On a feature table (fimi.features) the rows
    themselves and their kinds can come from AFM detections; the retrospective therefore uses site
    tables (grid_sites), whose rows are fixed tiles."""
    d = df.copy()
    for c in afm_derived_columns(d):
        if d[c].dtype == object:
            d[c] = None
        else:
            d[c] = np.nan
    d["in_afm"] = 0.0
    d["resolvable_afm"] = 0.0
    d.attrs = dict(df.attrs)
    d.attrs["afm_hidden"] = True
    return d


def truth_table(df: pd.DataFrame, band: str = "same") -> pd.DataFrame:
    """Copy where the AFM values replace the BSD estimates (for scoring the hidden-AFM ranking).
    band "same": AFM smoothed like the BSD (0.1 um Gaussian, i.e. wavelengths >~ 0.5 um, the BSD's band);
    band "full": unsmoothed AFM (all wavelengths the AFM resolves)."""
    d = df.copy()
    for q in ("sq", "relief", "height", "depth"):
        a = f"afm_{q}_nm" if band == "same" else f"afm_{q}_full_nm"
        if a in d and band == "full":
            d[f"afm_{q}_nm"] = d[a]
        if a in d:
            d[f"bsd_{q}_nm"] = d[a]
            d[f"bsd_{q}_sigma_nm"] = 1e-6
            d[f"afm_{q}_sigma_nm"] = 1e-6
    d.attrs = dict(df.attrs)
    return d


# =============================================================================== find

QUANTITY_SOURCES = {   # quantity -> [(value column, sigma column, source label, transform)]
    "relief": [("afm_relief_nm", "afm_relief_sigma_nm", "AFM"), ("bsd_relief_nm", "bsd_relief_sigma_nm", "BSD"),
               ("afm_height_nm", "afm_height_sigma_nm", "AFM|abs"), ("bsd_height_nm", "bsd_height_sigma_nm", "BSD|abs")],
    "height": [("afm_height_nm", "afm_height_sigma_nm", "AFM"), ("bsd_height_nm", "bsd_height_sigma_nm", "BSD")],
    "depth": [("afm_depth_nm", "afm_height_sigma_nm", "AFM"), ("bsd_depth_nm", "bsd_height_sigma_nm", "BSD"),
              ("afm_height_nm", "afm_height_sigma_nm", "AFM|neg"), ("bsd_height_nm", "bsd_height_sigma_nm", "BSD|neg")],
    "roughness": [("afm_sq_nm", "afm_sq_sigma_nm", "AFM"), ("bsd_sq_nm", "bsd_sq_sigma_nm", "BSD")],
    "slope": [("afm_slope_deg", None, "AFM"), ("slope_deg", None, "table")],
    "size": [("equiv_diam_um", None, "SE/BSD")],
    "area": [("area_um2", None, "SE/BSD")],
    "elongation": [("elongation", None, "SE/BSD")],
    "zn_fraction": [("zn_fraction", "zn_fraction_sigma", "EDS")],
    "stiffness_ratio": [("stiffness_ratio", None, "FIRE")],
    "adhesion_ratio": [("adhesion_ratio", None, "FIRE")],
}
DEFAULT_REL_SIGMA = {"size": 0.1, "area": 0.2, "elongation": 0.15, "stiffness_ratio": 0.1, "adhesion_ratio": 0.15,
                     "slope": 0.2}
QUANTITY_UNIT = {"relief": "nm", "height": "nm", "depth": "nm", "roughness": "nm", "slope": "deg", "size": "um",
                 "area": "um2", "elongation": "", "zn_fraction": "", "stiffness_ratio": "", "adhesion_ratio": ""}

MATERIAL_KEYS = {"cu_rich": ["alpha", "cu-rich", "cu matrix", "copper"], "zn_rich": ["beta", "zn-rich"],
                 "nb_rich": ["nb filament", "nb-rich", "nb core", "filament core"],
                 "sn_rich": ["sn-rich", "sn "], "foreign_particle": ["anomalous", "inclusion", "foreign", "particle", "pb", "mn"],
                 "soft_phase": ["soft", "ldpe"], "stiff_phase": ["stiff", "matrix", "ps"]}
# feature-table kind names (fimi.features) that count as each QuerySpec kind (substring match)
KIND_SYNONYMS = {"pit": ["pit", "depression", "hole", "dimple", "void"], "inclusion": ["inclusion", "anomalous"],
                 "particle": ["particle", "protrusion", "bump", "speck", "disc"],
                 "scratch": ["scratch", "line", "groove"],
                 "domain": ["domain", "blob", "soft_spot"], "phase_region": ["phase_region", "matrix", "dark_region"],
                 "boundary": ["boundary", "edge"], "protrusion": ["protrusion", "bump", "tall_particle", "raised"],
                 "filament": ["filament"], "plateau": ["plateau", "raised_region", "high level"],
                 # "the raised region / area" parses to kind step (fimi.query._RAISED_REGION)
                 "step": ["step", "raised_region", "raised_area", "edge"]}


BSD_EDGE_MIN_COVER = 0.9      # a discrete feature with less of its mask inside the BSD data is cut off by its edge


def bsd_edge_truncated(df: pd.DataFrame) -> np.ndarray:
    """Rows that are slivers left by the edge of the BSD data: discrete features that
      - have less than BSD_EDGE_MIN_COVER of their mask inside the BSD data (the edge cuts through them), or
      - touch the edge (feature table: bsd_edge_dist_um == 0) and are too small for the BSD to resolve
        (resolvable_bsd == 0).

    What the BSD reports for such a row is not a measurement of the feature: what is visible is the rim of
    something that continues outside the data, or a strip below the BSD resolution lying on the edge, where
    the height reconstruction has nothing on one side to refer to (polymer_fine_0009: a 0.39 um "line" on the
    left border, 63 % of its mask inside the BSD data, BSD Sq 65 nm, ranked the roughest region of the field
    with P = 1.00). Their BSD values are therefore not used for ranking (_best_estimate): the row falls back
    to the prior and is flagged. A feature the BSD resolves that merely ends at the edge keeps its values,
    and so do regions (phase regions, the matrix), which run to the border by nature. Site tiles carry
    neither column: retro_eval_sites applies its own BSD-coverage rule."""
    n = len(df)
    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy(float) if c in df else np.full(n, np.nan)
    cov, gap, res = num("bsd_coverage"), num("bsd_edge_dist_um"), num("resolvable_bsd")
    cut = np.isfinite(cov) & (cov > 0) & (cov < BSD_EDGE_MIN_COVER)      # 0: not in the BSD data at all
    cut |= np.isfinite(gap) & (gap <= 0) & np.isfinite(res) & (res <= 0)
    if "tier" in df:
        cut &= df["tier"].astype(str).to_numpy() != "region"
    return cut


def _bsd_value_dropped(df: pd.DataFrame, q: str) -> np.ndarray:
    """Rows that have a BSD value of quantity q which _best_estimate does not use (bsd_edge_truncated)."""
    has = np.zeros(len(df), bool)
    for col, _scol, lab in QUANTITY_SOURCES.get(q, []):
        if lab.startswith("BSD") and col in df:
            has |= np.isfinite(pd.to_numeric(df[col], errors="coerce").to_numpy(float))
    return has & bsd_edge_truncated(df)


def _best_estimate(df: pd.DataFrame, q: str):
    """(value, sigma, source) of quantity q per row: the first source in QUANTITY_SOURCES that has a value
    (AFM before BSD). BSD values of features cut off by the edge of the BSD data are skipped."""
    n = len(df)
    val = np.full(n, np.nan)
    sig = np.full(n, np.nan)
    src = np.array([""] * n, dtype=object)
    cut = bsd_edge_truncated(df)
    for col, scol, lab in QUANTITY_SOURCES.get(q, []):
        if col not in df:
            continue
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        if lab.startswith("BSD") and cut.any():
            v = np.where(cut, np.nan, v)
        s = pd.to_numeric(df[scol], errors="coerce").to_numpy(float) if scol and scol in df else np.full(n, np.nan)
        if lab.endswith("|abs"):
            v = np.abs(v)
        elif lab.endswith("|neg"):
            v = -v
        take = np.isnan(val) & np.isfinite(v)
        val[take], sig[take], src[take] = v[take], s[take], lab.split("|")[0]
    rel = DEFAULT_REL_SIGMA.get(q, 0.3)
    miss = np.isfinite(val) & ~np.isfinite(sig)
    sig[miss] = np.maximum(rel * np.abs(val[miss]), 1e-6)
    return val, np.maximum(sig, 1e-6), src


def _h2(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def _material_p(df: pd.DataFrame, mat: str, sample: str):
    n = len(df)
    col = f"eds_p_{mat}"
    flags = [[] for _ in range(n)]
    if col in df and np.isfinite(pd.to_numeric(df[col], errors="coerce")).any():
        p = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        src = "EDS map (registered, blurred by registration sigma)" if mat not in ("soft_phase", "stiff_phase") else "FIRE stiffness"
    elif mat in ("soft_phase", "stiff_phase") and np.isfinite(pd.to_numeric(df.get("stiffness_ratio"), errors="coerce")).any():
        r = pd.to_numeric(df["stiffness_ratio"], errors="coerce").to_numpy(float)
        p = norm.cdf((0.7 - r) / 0.1) if mat == "soft_phase" else norm.cdf((r - 0.7) / 0.1)
        src = "FIRE stiffness ratio"
    else:
        cls = df["eds_class"].fillna("").astype(str).str.lower().to_numpy()
        pr = pd.to_numeric(df["eds_prob"], errors="coerce").to_numpy(float)
        keys = MATERIAL_KEYS.get(mat, [mat])
        hit = np.array([any(k in c for k in keys) for c in cls])
        p = np.where(hit, pr, (1 - pr) / 2.0)
        src = "EDS class of the feature"
        if mat in ("soft_phase", "stiff_phase"):
            kinds = df["kind"].fillna("").astype(str).str.lower().to_numpy()
            p = np.where(np.array(["domain" in k for k in kinds]), 0.8 if mat == "soft_phase" else 0.2, np.nan)
            src = "feature kind (domain)"
    base = float(np.nanmean(p)) if np.isfinite(p).any() else 0.5
    for i in np.flatnonzero(~np.isfinite(p)):
        flags[i].append(f"no {mat} evidence here: prior {base:.2f}")
    p = np.where(np.isfinite(p), p, base)
    res = pd.to_numeric(df["resolvable_eds"], errors="coerce").to_numpy(float)
    if mat not in ("soft_phase", "stiff_phase"):
        small = res == 0
        if small.any():
            p = np.where(small, 0.5 * p + 0.5 * base, p)
            for i in np.flatnonzero(small):
                flags[i].append(f"smaller than EDS resolvable size ({RESOLUTION_UM[sample]['eds']} um): "
                                f"material call shrunk to prior")
    if "eds_reg_sigma_um" in df:
        sig = pd.to_numeric(df["eds_reg_sigma_um"], errors="coerce").to_numpy(float)
        amb = (p > 0.2) & (p < 0.8)
        for i in np.flatnonzero(amb):
            flags[i].append(f"{mat} ambiguous (P={p[i]:.2f}): phase boundary within the tile or within "
                            f"{sig[i]:.2f} um EDS registration sigma")
    return np.clip(p, 0, 1), src, flags


def _kind_p(df, kind):
    kinds = df["kind"].fillna("").astype(str).str.lower().to_numpy()
    if np.all(kinds == "site"):
        return np.full(len(df), 0.5), "unknown (site grid: no feature detection)", [["kind unknown (grid site)"]] * len(df)
    syn = KIND_SYNONYMS.get(kind, [kind])
    hit = np.array([any(s in k for s in syn) or k == kind for k in kinds])
    return hit.astype(float), "feature table kind", [[] for _ in kinds]


def _numeric_p(df, c: Criterion, thresholds: dict, key: str):
    val, sig, src = _best_estimate(df, c.quantity)
    flags = [[] for _ in range(len(df))]
    if c.unit == "quantile":
        good = np.isfinite(val)
        qs = [c.value] + ([c.value_max] if c.value_max is not None else [])
        ts = [float(np.quantile(val[good], q)) if good.any() else np.nan for q in qs]
        thresholds[key] = {"quantile": qs, "value": ts, "unit": QUANTITY_UNIT.get(c.quantity, ""),
                           "n": int(good.sum())}
        lo = ts[0]
        hi = ts[1] if len(ts) > 1 else np.nan
        prior_gt = 1 - c.value
    else:
        lo, hi = c.value, (c.value_max if c.value_max is not None else np.nan)
        thresholds[key] = {"value": [lo] + ([hi] if np.isfinite(hi) else []), "unit": QUANTITY_UNIT.get(c.quantity, "")}
        prior_gt = 0.5
    rel = c.relation
    z = lambda t: norm.cdf((val - t) / sig)
    if rel == "gt":
        p, prior = z(lo), prior_gt
    elif rel == "lt":
        p, prior = 1 - z(lo), 1 - prior_gt
    elif rel == "between":
        p, prior = z(lo) - z(hi), 0.5
    else:
        p, prior = np.full(len(df), np.nan), 0.5
    miss = ~np.isfinite(p)
    dropped = _bsd_value_dropped(df, c.quantity)
    cov = pd.to_numeric(df["bsd_coverage"], errors="coerce").to_numpy(float) if "bsd_coverage" in df else np.full(len(df), np.nan)
    for i in np.flatnonzero(dropped):
        flags[i].append((f"cut off by the edge of the BSD data ({100 * cov[i]:.0f} % of it covered)"
                         if np.isfinite(cov[i]) and cov[i] < BSD_EDGE_MIN_COVER else
                         "lies on the edge of the BSD data and is too small for the BSD to resolve")
                        + f": its BSD {c.quantity} is not used")
    for i in np.flatnonzero(miss):
        flags[i].append(f"no {c.quantity} measurement here: prior {prior:.2f}")
    p = np.where(miss, prior, p)
    return np.clip(p, 0, 1), val, sig, src, flags


def _cause_p(df, cause):
    col = f"p_{cause}"
    p = pd.to_numeric(df.get(col), errors="coerce").to_numpy(float) if col in df else np.full(len(df), np.nan)
    flags = [["contrast cause not inferred here: prior 0.25"] if not np.isfinite(x) else [] for x in p]
    return np.where(np.isfinite(p), p, 0.25), flags


@dataclass
class FindResult:
    spec: QuerySpec
    sample: str
    field: str
    table: pd.DataFrame
    criteria: list           # [(key, Criterion, evidence source)]
    thresholds: dict
    info: dict
    notes: list

    def top(self, n=10) -> pd.DataFrame:
        return self.table.head(n)

    @property
    def qualifying(self) -> pd.DataFrame:
        mc = self.spec.constraints.min_confidence or 0.5
        return self.table[self.table["p_match"] >= max(0.5, mc)]


def resolve_field(spec: QuerySpec, sample: str | None = None, field: str | None = None) -> tuple[str, str]:
    s = sample or (spec.scope.sample if spec.scope.sample != "any" else None) or "brass"
    f = field or (spec.scope.field if spec.scope.field not in ("any", None) else None) or DEFAULT_FIELD[s]
    if (s, f) not in FIELDS:
        f = DEFAULT_FIELD[s]
    return s, f


def find(spec: QuerySpec, table: pd.DataFrame | None = None, *, sample: str | None = None, field: str | None = None,
         source: str = "auto", hide: bool = False, **grid_kw) -> FindResult:
    """Rank the rows of a feature (or site) table by the probability that they satisfy the spec."""
    if spec.clarification_needed:
        raise ValueError(f"spec needs clarification ({spec.clarification_reason}): {spec.clarification_question}")
    s, f = resolve_field(spec, sample, field)
    info = {"sample": s, "field": f}
    if table is None:
        table, tinfo = load_feature_table(s, f, source=source, **grid_kw)
        info.update(tinfo)
    else:
        info.update(source=table.attrs.get("source", "given table"))
    df = (hide_afm(table) if hide else table.copy()).reset_index(drop=True)
    n = len(df)
    ext = table.attrs.get("extent_um")
    if ext is not None and n:
        # the rows are in the field by construction: site tiles (and synthetic rows) may overhang the nominal
        # raster edge by a fraction of a pixel, and a box must still be able to contain them
        hull = [pd.to_numeric(df[c], errors="coerce") for c in ("bbox_x0_um", "bbox_x1_um", "bbox_y0_um", "bbox_y1_um")]
        ext = (np.nanmin([ext[0], hull[0].min()]), np.nanmax([ext[1], hull[1].max()]),
               np.nanmin([ext[2], hull[2].min()]), np.nanmax([ext[3], hull[3].max()]))
    info["extent_um"] = [float(v) for v in ext] if ext is not None else None
    # window of the Sq columns: the site grid's window_um, or the feature table's (fimi.features.SQ_WINDOW_UM)
    info["sq_window_um"] = float(table.attrs.get("window_um", FEATURE_SQ_WINDOW_UM))
    crit_list = list(spec.criteria)
    if spec.goal.measurement == "step_height" and not any(c.quantity in ("relief", "height", "depth", "kind")
                                                          for c in crit_list):
        # a step/height measurement is only informative where there is relief: implicit preferred criterion
        crit_list.append(Criterion(quantity="relief", relation="gt", value=0.75, unit="quantile", strength="preferred"))
        table.attrs.setdefault("notes", [])
        info["implicit"] = "relief above the field's 75th percentile (preferred), added because a step height was requested"
    pm = np.ones(n)
    flags = [[] for _ in range(n)]
    crits, thresholds, notes = [], {}, list(table.attrs.get("notes", []))
    for i, c in enumerate(crit_list):
        key = f"c{i}"
        if c.quantity == "material":
            p, src, fl = _material_p(df, c.material, s)
        elif c.quantity == "kind":
            p, src, fl = _kind_p(df, c.kind)
        elif c.quantity == "contrast_cause":
            p, fl = _cause_p(df, c.cause)
            src = "feature table contrast inference"
        else:
            p, val, sig, srcs, fl = _numeric_p(df, c, thresholds, key)
            df[f"value_{key}"], df[f"sigma_{key}"], df[f"source_{key}"] = val, sig, srcs
            used = sorted({x for x in srcs if x})
            src = "/".join(used) if used else "none"
        if c.relation == "is_not":
            p = 1 - p
        df[f"p_{key}"] = p
        pm = pm * (p if c.strength == "required" else 0.5 + 0.5 * p)
        for j in range(n):
            flags[j] += [f"{c.describe()}: {x}" for x in fl[j]]
        crits.append((key, c, src))
    cov = spec.constraints.coverage
    ina = pd.to_numeric(df["in_afm"], errors="coerce").fillna(0).to_numpy(float)
    if cov == "within_afm":
        pm = pm * ina
    elif cov == "outside_afm":
        pm = pm * (1 - ina)
    df["p_match"] = pm
    df["flags"] = ["; ".join(x) for x in flags]
    # ranking
    rk = spec.ranking
    order = np.argsort(-pm, kind="stable")
    if rk.order_by == "property_value" and rk.quantity:
        v, _, _ = _best_estimate(df, rk.quantity)
        asc = any(c.quantity == rk.quantity and c.relation == "lt" for c in spec.criteria)
        key = np.where(np.isfinite(v), v if asc else -v, np.inf)
        order = np.lexsort((-pm, key))
        df["rank_value"] = v
    elif rk.order_by == "size":
        order = np.lexsort((-pm, -pd.to_numeric(df["equiv_diam_um"], errors="coerce").fillna(0).to_numpy()))
    elif rk.order_by == "information_per_time":
        order = np.argsort(-(pm * _h2(np.clip(pm, 0.01, 0.99)) + pm), kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    df["rank"] = np.arange(1, n + 1)
    if spec.constraints.max_sites:
        notes.append(f"max_sites = {spec.constraints.max_sites}: plan limited to that many sites")
    if "implicit" in info:
        notes.append("implicit criterion: " + info["implicit"])
    return FindResult(spec, s, f, df, crits, thresholds, info, notes)


# =============================================================================== recommend

@dataclass
class Action:
    kind: str                      # afm_scan | afm_line | eds_point | eds_map | se_frame
    center_um: tuple               # reference frame
    size_um: tuple                 # (width, height); a line: (length, strip width)
    time_s: float
    detail: dict
    features: list                 # feature ids it serves
    values: dict                   # (feature_id, channel) -> bits
    pad_um: float
    reg_sigma_um: float
    instrument_key: str
    why: str = ""
    command: dict = dc_field(default_factory=dict)
    gain_bits: float = 0.0         # marginal gain when selected
    order: int = 0

    def label(self) -> str:
        w, h = self.size_um
        if self.kind == "afm_scan":
            return f"AFM {self.detail['mode']} scan {w:.1f} x {h:.1f} um"
        if self.kind == "afm_fused":
            if not self.detail.get("fused", True):
                return (f"AFM {self.detail['mode']}: {self.detail['n_lines']} sparse lines across {w:.1f} x {h:.1f} um, "
                        f"interpolated (no BSD fusion: no measured benefit on this field)")
            return f"AFM {self.detail['mode']}: {self.detail['n_lines']} lines across {w:.1f} x {h:.1f} um, fused with BSD"
        if self.kind == "afm_line":
            return f"AFM {self.detail['mode']} line profile {w:.1f} um (strip {h:.1f} um)"
        if self.kind == "eds_point":
            return "EDS point spectrum"
        if self.kind == "eds_map":
            return f"EDS map {w:.1f} x {h:.1f} um"
        return f"SE frame {w:.1f} x {h:.1f} um"


@dataclass
class MeasurementPlan:
    spec: QuerySpec
    sample: str
    field: str
    actions: list
    budget_s: float
    objective_bits: float
    candidates: int
    method: str
    unserved: list
    assumptions: dict
    instrument_sources: dict
    notes: list
    request: str = ""

    @property
    def total_time_s(self) -> float:
        return float(sum(a.time_s for a in self.actions))

    def to_dict(self) -> dict:
        return {"request": self.request, "spec": self.spec.to_dict(), "sample": self.sample, "field": self.field,
                "budget_s": self.budget_s, "total_time_s": self.total_time_s, "objective_bits": self.objective_bits,
                "candidates": self.candidates, "method": self.method,
                "actions": [{"n": a.order, "action": a.label(), "kind": a.kind, "center_ref_um": list(a.center_um),
                             "size_um": list(a.size_um), "command": a.command, "time_s": a.time_s,
                             "detail": a.detail, "features": a.features, "gain_bits": a.gain_bits, "pad_um": a.pad_um,
                             "reg_sigma_um": a.reg_sigma_um, "why": a.why} for a in self.actions],
                "unserved": self.unserved, "assumptions": {k: v[0] for k, v in self.assumptions.items()},
                "instrument_sources": self.instrument_sources, "notes": self.notes}


GOAL_QUANTITY = {"roughness": "roughness", "step_height": "relief", "stiffness": "stiffness_ratio",
                 "composition": "zn_fraction"}
# Fraction of a criterion's decision uncertainty each action type removes (r in the objective).
RESOLVES = {
    "afm_scan": {"relief": 1.0, "height": 1.0, "depth": 1.0, "roughness": 1.0, "slope": 1.0, "kind": 0.5,
                 "contrast_cause": 0.5, "size": 0.8, "area": 0.8, "elongation": 0.8},
    "afm_line": {"relief": 0.9, "height": 0.9, "depth": 0.9, "slope": 0.8, "roughness": 0.3, "kind": 0.3},
    # sparse lines fused with BSD: band-limited (BSD has no skill below 0.5 um), so roughness only partly
    "afm_fused": {"relief": 0.8, "height": 0.8, "depth": 0.8, "slope": 0.5, "roughness": 0.4},
    "fire": {"stiffness_ratio": 1.0, "adhesion_ratio": 1.0, "soft_phase": 1.0, "stiff_phase": 1.0},
    "eds_point": {"material": 1.0, "zn_fraction": 1.0, "contrast_cause": 0.5},
    "eds_map": {"material": 1.0, "zn_fraction": 1.0, "contrast_cause": 0.5, "size": 0.3},
    "se_frame": {"kind": 0.7, "size": 0.9, "area": 0.9, "elongation": 0.9},
}


def _feature_box(r):
    return float(r.bbox_x0_um), float(r.bbox_x1_um), float(r.bbox_y0_um), float(r.bbox_y1_um)


def _goal_sigma_post(q, value, sample, kind, field=None, rel=None):
    """1-sigma (in the quantity's unit) an action of `kind` delivers for quantity q. rel: relative AFM
    scale sigma of the field (InstrumentModel.afm_rel_sigma), default the ASSUMPTIONS value."""
    v = abs(value) if np.isfinite(value) else 0.0
    rel = A("afm_rel_sigma") if rel is None else rel
    if q in ("roughness",):
        return math.hypot(rel * v, afm_noise_nm(sample, field) / 10)
    if q in ("relief", "height", "depth"):
        return math.hypot(rel * v, afm_noise_nm(sample, field) / 2)
    if q == "stiffness_ratio":
        return 0.05
    if q == "zn_fraction":
        return 0.018 / math.sqrt(50)     # point spectrum ~50x the counts of one 0.5 s map pixel
    return 0.1 * v + 1e-3


AFM_KINDS = ("afm_scan", "afm_line", "fire", "afm_fused")


def _decision_values(row, crits, akind, served_frac, sample, avoid_remeasure=True):
    """{("crit", key): bits} for criterion decisions this action informs."""
    out = {}
    ps = {k: float(row[f"p_{k}"]) for k, _, _ in crits}
    for k, c, _ in crits:
        q = c.quantity
        if avoid_remeasure and akind in AFM_KINDS and str(row.get(f"source_{k}", "")) == "AFM":
            continue      # the existing AFM already measured this; the same instrument cannot do better
        if q == "material":
            r = RESOLVES.get("fire" if akind == "fire" else akind, {}).get(c.material if akind == "fire" else "material", 0.0)
            if akind in ("eds_point", "eds_map") and c.material in ("soft_phase", "stiff_phase"):
                r = 0.0
            if akind in ("eds_point",) and float(row.get("resolvable_eds", 1) or 0) == 0:
                r *= 0.3
            if akind in ("eds_point", "eds_map") and str(row.get("kind")) == "site" and float(row.get("in_eds", 0) or 0) > 0:
                r = 0.0   # a site's material P is an area fraction under an existing map: a new spectrum cannot resolve it
        else:
            r = RESOLVES.get(akind, {}).get(q, 0.0)
            if akind == "fire":
                r = max(r, RESOLVES["afm_scan"].get(q, 0.0))
        if r <= 0:
            continue
        others = np.prod([ps[o] for o in ps if o != k]) if len(ps) > 1 else 1.0
        v = r * served_frac * float(_h2(ps[k])) * others
        if v > 1e-4:
            out[("crit", k)] = v
    return out


def _goal_value(row, q, sample, akind, served_frac, avoid_remeasure=True, sigma_post=None, field=None, rel=None):
    if q is None:
        return 0.0, None
    if avoid_remeasure and akind in AFM_KINDS and str(row.get(f"_gsrc_{q}", "")) == "AFM":
        return 0.0, None  # already measured by the existing AFM scan (re-measure only if the request allows it)
    if q == "zn_fraction" and akind not in ("eds_point", "eds_map"):
        return 0.0, None
    if q in ("roughness", "relief", "height", "depth") and akind not in ("afm_scan", "afm_line", "fire", "afm_fused"):
        return 0.0, None
    if akind == "afm_fused" and str(row.get(f"_gsrc_{q}", "")) not in ("BSD", ""):
        return 0.0, None   # fusion improves BSD-based estimates; nothing to fuse with elsewhere
    if q == "stiffness_ratio" and akind != "fire":
        return 0.0, None
    val, sig = row.get(f"_gv_{q}"), row.get(f"_gs_{q}")
    rel = A("afm_rel_sigma") if rel is None else rel
    post = _goal_sigma_post(q, val, sample, akind, field, rel) if sigma_post is None else \
        math.hypot(sigma_post, rel * (abs(val) if np.isfinite(val) else 0.0))
    if not np.isfinite(sig):
        sig = row.get(f"_gspread_{q}", 4 * post)
    bits = 0.5 * math.log2(max(1.0, (sig / post) ** 2)) if (np.isfinite(post) and sig > post) else 0.0
    bits = min(bits, 4.0)
    return float(row["p_match"]) * bits * served_frac, (val, sig, post)


def _covers(box, fb, pad, extent=None):
    """Fraction of feature f served by box: 1 if its bbox fits inside the padded-in core, or (for features
    larger than the core) if the core lies inside the feature's bbox; else 0.

    A box cannot be padded beyond the field: on a side where the box ends at the border of the field
    (`extent`, after fit_to_field) no padding is asked for, so a feature the field itself cuts off is
    served as far as the field shows it."""
    bx0, bx1, by0, by1 = box
    cx0, cx1, cy0, cy1 = bx0 + pad, bx1 - pad, by0 + pad, by1 - pad
    if extent is not None:
        ex0, ex1, ey0, ey1 = extent
        cx0 = bx0 if bx0 <= ex0 + 1e-6 else cx0
        cx1 = bx1 if bx1 >= ex1 - 1e-6 else cx1
        cy0 = by0 if by0 <= ey0 + 1e-6 else cy0
        cy1 = by1 if by1 >= ey1 - 1e-6 else cy1
    fx0, fx1, fy0, fy1 = fb
    if cx1 <= cx0 or cy1 <= cy0:
        return 0.0
    e = 1e-6       # um: a bbox that ends on the border of the field equals the box edge up to rounding
    if fx0 >= cx0 - e and fx1 <= cx1 + e and fy0 >= cy0 - e and fy1 <= cy1 + e:
        return 1.0
    if fx0 <= cx0 and fx1 >= cx1 and fy0 <= cy0 and fy1 >= cy1:
        return 1.0
    return 0.0


def _fused_post(det, q, im, field):
    """Expected 1-sigma error after sparse lines + BSD fusion: the measured fusion rms; for roughness add, in
    quadrature, the sub-0.5 um roughness the BSD cannot see (inf if unknown -> no roughness value)."""
    if q != "roughness":
        return det["rms_nm"]
    sb = im.subband.get(field, float("nan"))
    return math.hypot(det["rms_nm"], sb) if np.isfinite(sb) else float("inf")


@lru_cache(maxsize=8)
def subband_sq_nm(sample: str, field: str) -> float:
    """Roughness that BSD (and BSD fused with sparse lines) cannot see: median over AFM-covered 3 um tiles of
    sqrt(Sq_full^2 - Sq_same_band^2), where Sq_same_band is from the AFM smoothed like the BSD (0.1 um
    Gaussian, wavelengths >~ 0.5 um) and Sq_full from the unsmoothed AFM (1 um windows). NaN if unknown."""
    try:
        g = grid_sites(sample, field)
    except Exception:  # noqa: BLE001
        return float("nan")
    if "afm_sq_full_nm" not in g:
        return float("nan")
    ok = (g["afm_frac"] >= 0.9) & np.isfinite(g["afm_sq_full_nm"]) & np.isfinite(g["afm_sq_nm"])
    if ok.sum() < 5:
        return float("nan")
    d = np.sqrt(np.clip(g.loc[ok, "afm_sq_full_nm"] ** 2 - g.loc[ok, "afm_sq_nm"] ** 2, 0, None))
    return float(np.median(d))


def _afm_key_for(sample, field):
    return AFM_KEY.get((sample, field), AFM_KEY[(sample, DEFAULT_FIELD[sample])])


def site_xy(df: pd.DataFrame) -> np.ndarray:
    """(n, 2) point of each row where a marker, a point spectrum or the center of a line profile or frame
    goes: the feature table's site_x_um / site_y_um (pole of inaccessibility of the mask, always inside
    it; fimi.features.inner_point), else the centroid cx_um / cy_um (site tiles, synthetic fixtures). The
    centroid of a ring, a branched scratch or a multi-part mask lies off the feature."""
    pos = df[["cx_um", "cy_um"]].to_numpy(float).copy()
    if "site_x_um" in df and "site_y_um" in df:
        sxy = np.c_[pd.to_numeric(df["site_x_um"], errors="coerce").to_numpy(float),
                    pd.to_numeric(df["site_y_um"], errors="coerce").to_numpy(float)]
        ok = np.isfinite(sxy).all(1)
        pos[ok] = sxy[ok]
    return pos


def fit_to_field(cx: float, cy: float, W: float, H: float, extent) -> tuple:
    """(cx, cy, W, H) of a W x H footprint moved the shortest way to lie inside the field `extent`
    (x_min, x_max, y_min, y_max), and shrunk to the field first if it is larger. No extent: unchanged."""
    if extent is None:
        return cx, cy, W, H
    x0, x1, y0, y1 = extent
    W2, H2 = min(W, x1 - x0), min(H, y1 - y0)
    return (float(min(max(cx, x0 + W2 / 2), x1 - W2 / 2)), float(min(max(cy, y0 + H2 / 2), y1 - H2 / 2)),
            float(W2), float(H2))


def recommend(spec: QuerySpec, found: FindResult, *, budget_min: float | None = None,
              model: InstrumentModel | None = None, max_targets: int = 40, k_sigma: float | None = None,
              min_p: float = 0.1, request: str = "") -> MeasurementPlan:
    """Budgeted measurement plan (see the module docstring for the objective)."""
    s, f = found.sample, found.field
    im = model or instrument_model(s)
    k_sigma = A("k_sigma_pad") if k_sigma is None else k_sigma
    budget_min = budget_min or spec.constraints.time_budget_min or A("default_budget_min")
    budget = float(budget_min) * 60.0
    goal = spec.goal.measurement
    q_goal = GOAL_QUANTITY.get(goal)
    if goal == "step_height" and any(c.quantity in ("depth", "height") for c in spec.criteria):
        q_goal = next(c.quantity for c in spec.criteria if c.quantity in ("depth", "height"))
    excl = set(spec.constraints.exclude_instruments or [])
    avoid = bool(spec.constraints.avoid_remeasure)
    notes = []
    df = found.table.copy()
    df = df[df["p_match"] >= min_p] if (df["p_match"] >= min_p).any() else df.head(5)
    df = df.head(max_targets).reset_index(drop=True)
    crits = found.criteria
    # goal quantity: current estimate, its sigma, field spread (prior when nothing is known)
    if q_goal:
        val, sig, src = _best_estimate(found.table, q_goal)
        spread = float(np.nanstd(val)) if np.isfinite(val).sum() > 2 else np.nan
        v2, s2, src2 = _best_estimate(df, q_goal)
        df[f"_gv_{q_goal}"], df[f"_gs_{q_goal}"], df[f"_gsrc_{q_goal}"] = v2, s2, src2
        df[f"_gspread_{q_goal}"] = spread if np.isfinite(spread) else np.nan
    afm_key = _afm_key_for(s, f)
    eds_key = EDS_KEY.get((s, f))
    sig_afm = reg_sigma_um(s, afm_key, 0.1)
    sig_eds = reg_sigma_um(s, eds_key, 0.6) if eds_key else 0.6
    if s == "polymer":
        sig_eds = 10.0
        notes.append("polymer EDS could not be registered (docs/findings/registration.md): EDS placement +-10 um")
    mode = im.topo_mode
    akind_afm = "afm_scan"
    if goal == "stiffness":
        if im.stiffness_mode:
            mode, akind_afm = im.stiffness_mode, "fire"
        else:
            notes.append(f"no stiffness (FIRE) mode was recorded on {s}: times use the {mode} topography mode "
                         f"and stiffness cannot be measured")
    scale = spec.goal.scale_um or 1.0
    base_L = max(2.0, A("roughness_box_per_window") * scale)
    win_tab = float(found.info.get("sq_window_um") or FEATURE_SQ_WINDOW_UM)
    if q_goal == "roughness" and spec.goal.scale_um and abs(spec.goal.scale_um - win_tab) > 1e-9:
        notes.append(f"Roughness here (ranking, thresholds and the values quoted) is Sq in {win_tab:g} um windows, the "
                     f"window the evidence table was measured with. The requested {spec.goal.scale_um:g} um sets the size "
                     f"of the new scans (box side = {A('roughness_box_per_window'):g} x window). Sq depends on the window "
                     f"(fimi.afm.sq_vs_window), so the new {spec.goal.scale_um:g} um values will not equal these "
                     f"{win_tab:g} um predictions.")
    pad_afm = k_sigma * sig_afm
    cands: list[Action] = []
    pos = site_xy(df)                       # inside each feature's mask (the centroid need not be)
    extent = found.info.get("extent_um")    # every action footprint is kept inside the field
    boxes = [_feature_box(r) for r in df.itertuples()]

    def afm_box_action(members, akind):
        xs0 = min(boxes[i][0] for i in members); xs1 = max(boxes[i][1] for i in members)
        ys0 = min(boxes[i][2] for i in members); ys1 = max(boxes[i][3] for i in members)
        cx, cy = (xs0 + xs1) / 2, (ys0 + ys1) / 2
        L = max(base_L, (xs1 - xs0) + 2 * pad_afm, (ys1 - ys0) + 2 * pad_afm) if len(members) > 1 else \
            min(max(base_L + 2 * pad_afm, min((xs1 - xs0), (ys1 - ys0)) + 2 * pad_afm), 10.0 + 2 * pad_afm)
        if L > 20.0:
            return None
        return ("afm", cx, cy, L, L, akind)

    specs = set()
    if "afm" not in excl and goal in ("roughness", "stiffness", "registration", "locate_only", "high_res_imaging") \
            or ("afm" not in excl and goal == "step_height"):
        for i in range(len(df)):
            if goal == "step_height":
                d = float(df.loc[i, "equiv_diam_um"]) if np.isfinite(df.loc[i, "equiv_diam_um"]) else 2.0
                Lline = min(20.0, max(2.0, 3 * d) + 2 * pad_afm)
                specs.add(("line", float(pos[i, 0]), float(pos[i, 1]), round(Lline, 2), round(max(0.5, 4 * pad_afm), 2), "afm_line"))
                continue
            a = afm_box_action([i], akind_afm)
            if a:
                specs.add(tuple(round(x, 3) if isinstance(x, float) else x for x in a))
            # multi-feature boxes: nearest neighbors
            d = np.hypot(*(pos - pos[i]).T)
            nb = [j for j in np.argsort(d) if j != i and d[j] < 10.0][:4]
            for m in range(1, len(nb) + 1):
                a = afm_box_action([i] + nb[:m], akind_afm)
                if a and a[3] <= 12.0:
                    specs.add(tuple(round(x, 3) if isinstance(x, float) else x for x in a))
    fused_ok = ("afm" not in excl and goal in ("roughness", "step_height", "locate_only")
                and im.fusion.get(f) is not None)
    if fused_ok and q_goal == "roughness" and f not in im.subband:
        im.subband[f] = subband_sq_nm(s, f)
    if fused_ok:
        # sparse AFM lines fused with BSD over the same frames as the AFM boxes, plus one frame over every
        # BSD-only target (lines are cheap, so a wide frame is affordable)
        for i in range(len(df)):
            d = np.hypot(*(pos - pos[i]).T)
            nb = [j for j in np.argsort(d) if j != i and d[j] < 10.0][:4]
            for m_ in range(0, len(nb) + 1):
                a = afm_box_action([i] + nb[:m_], "afm_fused")
                if a and a[3] <= 12.0:
                    specs.add(("fused",) + tuple(round(x, 3) for x in a[1:5]) + ("afm_fused",))
        if q_goal and f"_gsrc_{q_goal}" in df:
            sel = [i for i in range(len(df)) if df.loc[i, f"_gsrc_{q_goal}"] == "BSD"]
        else:
            sel = list(range(len(df)))
        if sel:
            x0 = min(boxes[i][0] for i in sel) - pad_afm; x1 = max(boxes[i][1] for i in sel) + pad_afm
            y0 = min(boxes[i][2] for i in sel) - pad_afm; y1 = max(boxes[i][3] for i in sel) + pad_afm
            Lmax = max(m.size_um for m in im.afm.values())
            if max(x1 - x0, y1 - y0) <= Lmax:
                L = max(x1 - x0, y1 - y0, base_L)
                specs.add(("fused", round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3), round(L, 3), round(L, 3), "afm_fused"))
    if "eds" not in excl and goal in ("composition", "locate_only") and s != "polymer":
        for i in range(len(df)):
            if float(df.loc[i, "resolvable_eds"] or 0) > 0:
                specs.add(("eds_point", float(pos[i, 0]), float(pos[i, 1]), 0.0, 0.0, "eds_point"))
            else:
                specs.add(("eds_map", float(pos[i, 0]), float(pos[i, 1]), 3.0, 3.0, "eds_map"))
    if "se" not in excl and goal in ("high_res_imaging", "locate_only"):
        for i in range(len(df)):
            d = float(df.loc[i, "equiv_diam_um"]) if np.isfinite(df.loc[i, "equiv_diam_um"]) else 1.0
            L = max(2.0, 4 * d)
            specs.add(("se", float(pos[i, 0]), float(pos[i, 1]), round(L, 2), round(L, 2), "se_frame"))

    se_px = RESOLUTION_UM[s]["se"] / 2
    placed = set()
    for sp in sorted(specs):                 # sorted: the candidate order does not depend on the hash seed
        typ, cx, cy, W, H, akind = sp
        tx, ty = cx, cy                      # line / point targets: the site point of the feature they are for
        if typ == "eds_map":
            W = H = 3.0 + 2 * k_sigma * sig_eds
        if typ != "eds_point" and extent is not None:
            # a footprint centered on a feature near the border would start outside the field: move it inside
            # (the strip of a line profile still contains its feature's site point, which is inside the field)
            cx, cy, W, H = (round(v, 6) for v in fit_to_field(cx, cy, W, H, extent))
        geo = (typ, round(cx, 3), round(cy, 3), round(W, 3), round(H, 3), akind) \
            + ((round(tx, 6), round(ty, 6)) if typ in ("line", "eds_point") else ())
        if geo in placed:
            continue
        placed.add(geo)
        if typ == "afm":
            det = im.afm_scan(W, H, mode)
            box = (cx - W / 2, cx + W / 2, cy - H / 2, cy + H / 2)
            pad, rs, ikey = pad_afm, sig_afm, afm_key
        elif typ == "fused":
            det = im.afm_fused(f, W, mode)
            if det is None:
                continue
            if q_goal == "roughness":
                det = dict(det, post_nm=_fused_post(det, q_goal, im, f), subband_sq_nm=im.subband.get(f, float("nan")))
            box = (cx - W / 2, cx + W / 2, cy - H / 2, cy + H / 2)
            pad, rs, ikey = pad_afm, sig_afm, afm_key
        elif typ == "line":
            det = im.afm_line(W, H, mode)
            box = (cx - W / 2, cx + W / 2, cy - H / 2, cy + H / 2)
            pad, rs, ikey = pad_afm, sig_afm, afm_key
        elif typ == "eds_point":
            det = im.eds_point()
            pad, rs, ikey = k_sigma * sig_eds, sig_eds, eds_key
            box = (cx - pad, cx + pad, cy - pad, cy + pad)
        elif typ == "eds_map":
            det = im.eds_map(W)
            box = (cx - W / 2, cx + W / 2, cy - H / 2, cy + H / 2)
            pad, rs, ikey = k_sigma * sig_eds, sig_eds, eds_key
        else:
            det = im.se_frame(W, se_px)
            box = (cx - W / 2, cx + W / 2, cy - H / 2, cy + H / 2)
            pad, rs, ikey = 0.0, 0.0, REFERENCE[(s, f)]
        vals, served = {}, []
        for i, r in enumerate(df.itertuples()):
            fb = boxes[i]
            if typ == "eds_point":
                fr = 1.0 if (abs(pos[i, 0] - tx) < 1e-6 and abs(pos[i, 1] - ty) < 1e-6) else 0.0
                if fr and sig_eds > 0.5 * max(1e-3, float(r.equiv_diam_um or 0)):
                    fr = float(norm.cdf(0.5 * float(r.equiv_diam_um or 0) / sig_eds) * 2 - 1)
            elif typ == "line":
                fr = 1.0 if (abs(pos[i, 0] - tx) < 1e-6 and abs(pos[i, 1] - ty) < 1e-6) else 0.0
            else:
                fr = _covers(box, fb, pad, extent)
            if fr <= 0:
                continue
            row = df.iloc[i]
            gv, gdet = _goal_value(row, q_goal, s, akind if typ != "line" else "afm_line", fr, avoid,
                                   sigma_post=_fused_post(det, q_goal, im, f) if typ == "fused" else None,
                                   field=f, rel=im.afm_rel_sigma(f)) \
                if goal != "locate_only" else (0.0, None)
            if goal == "high_res_imaging" and typ == "se":
                # value of the image itself: resolution gain over the existing SE frame, 0.5..4 bits, x P(match)
                gv = float(row["p_match"]) * fr * float(np.clip(np.log2(RESOLUTION_UM[s]["se"] / det["pixel_um"]), 0.5, 4.0))
            if gv > 0:
                vals[(r.feature_id, "goal")] = gv
            for (_, k), v in _decision_values(row, crits, akind, fr, s, avoid).items():
                vals[(r.feature_id, k)] = v * (1.0 if goal == "locate_only" else 0.5)
            if any(key[0] == r.feature_id for key in vals):
                served.append(r.feature_id)
        if not vals:
            continue
        cands.append(Action(akind if akind not in ("fire",) else "afm_scan", (cx, cy), (W, H), float(det["time_s"]), det,
                            served, vals, pad, rs, ikey))
    # ---- greedy (cost-benefit) vs best singleton
    max_sites = spec.constraints.max_sites or 10 ** 6

    def run_greedy(ratio: bool):
        best, chosen, t_used = {}, [], 0.0
        pool = list(range(len(cands)))
        while pool and len(chosen) < max_sites:
            scores = []
            for j in pool:
                a = cands[j]
                if t_used + a.time_s > budget:
                    continue
                g = sum(max(0.0, v - best.get(k, 0.0)) for k, v in a.values.items())
                if g <= 1e-6:
                    continue
                scores.append((g / a.time_s if ratio else g, g, j))
            if not scores:
                break
            _, g, j = max(scores)
            a = cands[j]
            for k, v in a.values.items():
                best[k] = max(best.get(k, 0.0), v)
            chosen.append((j, g))
            t_used += a.time_s
            pool.remove(j)
        return chosen, float(sum(best.values()))

    def run_ranked():
        """max_sites = N ("the 4 most certain ones", "top 3 sites"): the N sites go to the highest-ranked
        features, in rank order. For each feature in turn that no chosen action serves yet, take the action
        with the largest marginal gain per second among those that inform it and fit the remaining budget;
        features nothing can inform (already measured, or no affordable action) are passed over."""
        best, chosen, t_used, done, used = {}, [], 0.0, set(), set()
        for fid in df["feature_id"]:
            if len(chosen) >= max_sites:
                break
            if fid in done:
                continue
            opts = []
            for j, a in enumerate(cands):
                if j in used or fid not in a.features or t_used + a.time_s > budget:
                    continue
                if sum(max(0.0, v - best.get(k, 0.0)) for k, v in a.values.items() if k[0] == fid) <= 1e-6:
                    continue
                g = sum(max(0.0, v - best.get(k, 0.0)) for k, v in a.values.items())
                opts.append((g / a.time_s, g, j))
            if not opts:
                continue
            _, g, j = max(opts)
            a = cands[j]
            for k, v in a.values.items():
                best[k] = max(best.get(k, 0.0), v)
            chosen.append((j, g))
            used.add(j)
            t_used += a.time_s
            done.update(a.features)
        return chosen, float(sum(best.values()))

    ranked_mode = bool(spec.constraints.max_sites)
    if ranked_mode:
        # Without this the cost-benefit greedy spends the N sites wherever a frame collects the most bits per
        # second; with near-equal P(match) that is never the top of the ranking (wire, "the 4 most certain
        # filaments": 4 SE frames, none on the top 10).
        sel, F = run_ranked()
        method = (f"sites in rank order (max_sites = {max_sites}): for each top-ranked feature the action with the "
                  f"most information per second that informs it")
    else:
        greedy, fg = run_greedy(True)
        single, fs_ = run_greedy(False)
        single = single[:1]
        f_single = sum(g for _, g in single)
        if f_single > fg:
            sel, F, method = single, f_single, "best single action (beat the cost-benefit greedy)"
        else:
            sel, F, method = greedy, fg, "cost-benefit greedy (>= (1-1/e)/2 of optimum)"
    actions = []
    lookup = df.set_index("feature_id")
    for n, (j, g) in enumerate(sel, 1):
        a = cands[j]
        a.order, a.gain_bits = n, g
        a.why = _why(a, lookup, q_goal, s, found, goal, crits, rel=im.afm_rel_sigma(f))
        if a.instrument_key:
            x, y, how = ref_to_instrument(s, a.instrument_key, a.center_um[0], a.center_um[1])
            a.command = {"frame": a.instrument_key, "x_um": round(x, 3), "y_um": round(y, 3), "via": how}
        actions.append(a)
    served = {fid for a in actions for fid in a.features}
    unserved = []
    for r in found.table.head(10).itertuples():
        if r.feature_id in served:
            continue
        why = []
        if goal in ("roughness", "step_height") and q_goal:
            vv, ss, srcs = _best_estimate(found.table[found.table.feature_id == r.feature_id], q_goal)
            if srcs[0] == "AFM":
                why.append(f"already measured by AFM ({q_goal} {vv[0]:.1f} +- {ss[0]:.1f})")
        if r.p_match < min_p:
            why.append(f"P(match) {r.p_match:.2f} below {min_p}")
        if not why and ranked_mode and len(actions) >= max_sites:
            why.append(f"the {max_sites} sites asked for (max_sites) went to higher-ranked features")
        if not why:
            why.append("lower information per minute than the selected actions within the budget")
        unserved.append({"feature_id": r.feature_id, "p_match": float(r.p_match), "reason": "; ".join(why)})
    absolute = [c for c in spec.criteria if c.quantity in ("relief", "height", "depth", "roughness")
                and c.unit != "quantile"]
    bsd_rows = q_goal and f"_gsrc_{q_goal}" in df and (df[f"_gsrc_{q_goal}"] == "BSD").any()
    if (absolute or bsd_rows) and (s, f) in BSD_FIELDS:
        g = im.gains.get(f) or {}
        gtxt = "; ".join(f"{k}: {v['gain']:.2f} vs prior {v['prior']:.2f} (+-{100 * v['rel_sigma']:.0f} %"
                         + (f"; {v['gain_without_dominant_feature']:.2f} without {v['dominant_feature']}"
                            if v.get("gain_without_dominant_feature") else "") + ")"
                         for k, v in im.gains.items() if v.get("gain")) or "n/a"
        notes.append("BSD heights are band-limited (skill only for 0.5-8 um wavelengths; none below 0.5 um, e.g. "
                     "polishing scratches) and their absolute scale depends on a field-specific gain (AFM-fitted gains "
                     f"on {s}: {gtxt}). "
                     + ("Absolute thresholds were requested: on a field or sample without AFM, run a short "
                        "fused-lines calibration scan first." if absolute else
                        "Quantile criteria are insensitive to the gain."))
    if any(c.quantity == "material" and c.material in ("soft_phase", "stiff_phase") for c in spec.criteria):
        notes.append("Soft / stiff phase = FIRE stiffness below / above 0.7 x the field median. Which phase is PS and which "
                     "LDPE has not been determined: the stiffness contrast fits the textbook expectation, but the FIRE "
                     "adhesion contrast (soft domains 0.6 x the matrix) runs against the literature report that LDPE is "
                     "the more adhesive phase (docs/findings/afm.md). Treat 'LDPE' / 'PS' in a request as soft / stiff.")
    fu = im.fusion.get(f) or {}
    if fused_ok and fu:
        from fimi.calibrate import fusion_benefit
        b = fu.get("benefit") or fusion_benefit(fu["curve"], fu["afm_only"])
        ba = fu.get("benefit_all") or {}
        notes.append(f"Sparse-AFM fusion on {f}: same lines fused with BSD vs alone, median benefit "
                     f"{b.get('median_ratio', float('nan')):.2f}x over 3-16 lines"
                     + (f" without {fu['dominant_feature']}" if fu.get("dominant_feature") else "")
                     + (f" ({ba.get('median_ratio', float('nan')):.2f}x with it)" if ba else "")
                     + (f"; {b['note']}" if b.get("note") else "")
                     + (": fusion is offered" if b.get("beneficial") else
                        ": below the threshold, so only plain sparse lines (no BSD) are offered on this field"))
    used = sum(a.time_s for a in actions)
    if budget - used > 120:
        cheapest = min((a.time_s for a in cands if a not in actions), default=float("inf"))
        notes.append(f"{(budget - used) / 60:.1f} min of the budget left unused: "
                     + (f"max_sites = {max_sites} reached" if len(actions) >= max_sites else
                        "no remaining candidate adds information (the other matching features are already measured, "
                        "or lie outside what the requested measurement can resolve)"
                        if cheapest <= budget - used or not np.isfinite(cheapest) else
                        f"the cheapest remaining candidate needs {cheapest / 60:.1f} min"))
    return MeasurementPlan(spec, s, f, actions, budget, F, len(cands), method, unserved, ASSUMPTIONS, im.sources, notes,
                           request)


def _fmt(v, s, unit):
    if not np.isfinite(v):
        return "unknown"
    if unit == "nm":
        return f"{v:.0f} +- {s:.0f} nm" if v >= 20 else f"{v:.1f} +- {s:.1f} nm"
    return f"{v:.3g} +- {s:.2g} {unit}".strip()


def _why(a: Action, lookup, q_goal, sample, found, goal, crits, rel=None) -> str:
    rel = A("afm_rel_sigma") if rel is None else rel
    parts = []
    tot = {}
    for (ff, _k), v in a.values.items():
        tot[ff] = tot.get(ff, 0.0) + v
    feats = sorted([fid for fid in a.features if fid in lookup.index and tot.get(fid, 0) > 1e-3], key=lambda x: -tot[x])
    unit = QUANTITY_UNIT.get(q_goal or "", "")
    # the Sq quoted is the table's (1 um windows on the feature table), whatever window the request asks for
    win = float(found.info.get("sq_window_um") or FEATURE_SQ_WINDOW_UM)
    for fid in feats[:3]:
        r = lookup.loc[fid]
        if a.kind == "se_frame" and (fid, "goal") in a.values:
            parts.append(f"images {fid} (P(match) = {float(r['p_match']):.2f}) at {a.detail['pixel_um'] * 1e3:.0f} nm pixels "
                         f"vs ~{RESOLUTION_UM[sample]['se'] * 1e3:.0f} nm resolution in the survey frame")
        if q_goal and (fid, "goal") in a.values:
            v, s_, src = r.get(f"_gv_{q_goal}"), r.get(f"_gs_{q_goal}"), r.get(f"_gsrc_{q_goal}")
            post = _goal_sigma_post(q_goal, v, sample, a.kind, found.field, rel) if a.kind != "afm_fused" else \
                math.hypot(a.detail.get("post_nm", a.detail["rms_nm"]), rel * abs(float(v)))
            what = {"roughness": f"Sq ({win:g} um windows)", "relief": "relief", "depth": "depth", "height": "height",
                    "stiffness_ratio": "stiffness ratio", "zn_fraction": "Zn fraction"}.get(q_goal, q_goal)
            if isinstance(src, str) and src:
                af = r.get("afm_frac", np.nan)
                where = "inside AFM coverage" if float(r.get("in_afm", 0) or 0) > 0 else (
                    f"AFM valid on only {100 * af:.0f} % of it (frame edge or invalid pixels)" if (af == af and af and af > 0.05)
                    else "outside AFM coverage")
                band = (" [BSD band 0.5-8 um only: no skill below 0.5 um]" if src == "BSD" and
                        q_goal in ("roughness", "relief", "height", "depth") else "")
                parts.append(f"{src} predicts {what} = {_fmt(float(v), float(s_), unit)}{band} at {fid} ({where}); "
                             f"this measures it to +- {post:.2g} {unit}".strip())
            else:
                parts.append(f"no estimate of {what} at {fid}; this measures it to +- {post:.2g} {unit}".strip())
        dec = [(k, v) for (ff, k), v in a.values.items() if ff == fid and k != "goal"]
        for k, v in sorted(dec, key=lambda kv: -kv[1])[:2]:
            c = next(c for kk, c, _ in crits if kk == k)
            parts.append(f"resolves '{c.describe()}' at {fid} (P = {float(r[f'p_{k}']):.2f})")
    if len(feats) > 3:
        parts.append(f"+ {len(feats) - 3} more features in the same box")
    d = a.detail
    if a.kind == "afm_scan":
        parts.append(f"{d['lines']}+{d['overscan_lines']} lines x {d['samples_per_line']} px at {d['line_rate_hz']:.2f} Hz "
                     f"({d['scan_s'] / 60:.1f} min scan + {d['overhead_s']:.0f} s approach); box padded {a.pad_um:.2f} um "
                     f"(= {A('k_sigma_pad'):g} x {a.reg_sigma_um:.2f} um registration sigma)")
    elif a.kind == "afm_fused":
        where = (f" (curve measured without {d['dominant_feature']})" if d.get("dominant_feature")
                 and d.get("curve_variant") == "without_dominant_feature" else "")
        if d.get("fused", True):
            parts.append(f"{d['n_lines']} uniformly spaced lines (+1 discarded) at {d['line_rate_hz']:.2f} Hz "
                         f"({d['scan_s']:.0f} s + {d['overhead_s']:.0f} s approach), fused with the BSD height: expected height "
                         f"error {d['rms_nm']:.1f} nm rms vs {d['bsd_only_rms_nm']:.1f} nm BSD-only and "
                         f"{d['afm_only_same_n_rms_nm']:.1f} nm for the same lines without BSD (measured fusion curve{where}; "
                         f"fusion recommended because the measured benefit, median {d.get('benefit_median_ratio', float('nan')):.2f}x "
                         f"over 3-16 lines, passes the {d.get('benefit_threshold', float('nan')):.2f}x threshold); "
                         f"also calibrates the BSD gain for this field")
        else:
            parts.append(f"{d['n_lines']} uniformly spaced lines (+1 discarded) at {d['line_rate_hz']:.2f} Hz "
                         f"({d['scan_s']:.0f} s + {d['overhead_s']:.0f} s approach), interpolated between lines: expected "
                         f"height error {d['rms_nm']:.1f} nm rms. BSD fusion is NOT recommended on this field: on the measured "
                         f"curve{where} the same lines fused with BSD gave {d.get('fused_same_n_rms_nm', float('nan')):.1f} nm, "
                         f"a median benefit of {d.get('benefit_median_ratio', float('nan')):.2f}x over 3-16 lines, below the "
                         f"{d.get('benefit_threshold', float('nan')):.2f}x threshold"
                         + (f" ({d['benefit_note']})" if d.get("benefit_note") else ""))
        if np.isfinite(d.get("subband_sq_nm", float("nan"))):
            parts.append(f"for 1 um roughness the fused map still misses the < 0.5 um band, which carries "
                         f"{d['subband_sq_nm']:.1f} nm of Sq on this field's AFM, so expected Sq error "
                         f"+- {d['post_nm']:.1f} nm; a full AFM box is needed for small-scale roughness")
    elif a.kind == "afm_line":
        parts.append(f"strip of {d['lines']}+{d['overscan_lines']} lines at {d['line_rate_hz']:.2f} Hz; "
                     f"padded {a.pad_um:.2f} um")
    elif a.kind == "eds_point":
        parts.append(f"{d['real_s']:.0f} s real time (recorded point-spectrum setting); placement sigma {a.reg_sigma_um:.2f} um")
    elif a.kind == "eds_map":
        parts.append(f"{d['pixels']}x{d['pixels']} px at {d['dwell_s']:.2f} s dwell (feature below the EDS resolvable size "
                     f"for a point call)")
    else:
        parts.append(f"{d['pixels']}^2 px, {d['averages']} averages")
    return "; ".join(parts)


# =============================================================================== report and figure

def _ref_image(sample, field):
    S = _sample(sample)
    ch = S[REFERENCE[(sample, field)]]
    img = ch.data.astype(float)
    if img.shape[0] > 2000:
        b = img.shape[0] // 1000
        img = img[:1000 * b, :1000 * b].reshape(1000, b, 1000, b).mean((1, 3))
    lo, hi = np.nanpercentile(img, [1, 99])
    return np.clip((img - lo) / (hi - lo + 1e-12), 0, 1), ch.extent


def _afm_outline(sample, field):
    key = _afm_key_for(sample, field)
    try:
        S = _sample(sample)
        ch = S[key]
        fr = _frame(sample, key)
        x0, x1, y0, y1 = ch.extent
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], float)
        if fr and fr.get("affine_um") is not None:
            Aff = np.asarray(fr["affine_um"], float)
            pts = pts @ Aff[:, :2].T + Aff[:, 2]
        return pts
    except Exception:  # noqa: BLE001
        return None


def plot_plan(plan: MeasurementPlan, found: FindResult, path: Path, n_features: int = 15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    img, ext = _ref_image(plan.sample, plan.field)
    x0, x1, y0, y1 = ext
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    ax.imshow(img, cmap="gray", extent=(x0, x1, y1, y0), interpolation="nearest")
    out = _afm_outline(plan.sample, plan.field)
    if out is not None:
        ax.plot(out[:, 0], out[:, 1], ls="--", color="#4fc3f7", lw=1.3, label="existing AFM scan")
    cmap = plt.get_cmap("viridis")
    top = found.table.head(n_features)
    for r in top.itertuples():
        c = cmap(float(r.p_match))
        ax.add_patch(Rectangle((r.bbox_x0_um, r.bbox_y0_um), r.bbox_x1_um - r.bbox_x0_um, r.bbox_y1_um - r.bbox_y0_um,
                               fill=False, ec=c, lw=1.2))
        ax.text(r.bbox_x0_um, r.bbox_y0_um, str(r.rank), color=c, fontsize=7, va="bottom")
    colors = {"afm_scan": "#ff5252", "afm_line": "#ff9100", "afm_fused": "#00e676", "eds_point": "#ffd740", "eds_map": "#ffd740",
              "se_frame": "#e040fb"}
    for a in plan.actions:
        w, h = a.size_um
        cx, cy = a.center_um
        col = colors.get(a.kind, "w")
        if a.kind == "afm_fused":
            ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ec=col, lw=1.2, ls="--"))
            n = a.detail["n_lines"]
            for yy in np.linspace(cy - h / 2, cy + h / 2, n + 2)[1:-1]:
                ax.plot([cx - w / 2, cx + w / 2], [yy, yy], color=col, lw=1.3)
        elif a.kind == "eds_point":
            ax.plot(cx, cy, "+", color=col, ms=12, mew=2)
            ax.add_patch(plt.Circle((cx, cy), a.pad_um, fill=False, ec=col, ls=":", lw=1))
        else:
            ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ec=col, lw=2.0))
            if a.pad_um > 0:
                ax.add_patch(Rectangle((cx - w / 2 + a.pad_um, cy - h / 2 + a.pad_um), w - 2 * a.pad_um, h - 2 * a.pad_um,
                                       fill=False, ec=col, lw=0.8, ls=":"))
        tx = min(max(cx + w / 2, x0 + 0.5), x1 - 1.0)
        ty = min(max(cy - h / 2, y0 + 0.6), y1 - 0.5)
        ax.text(tx, ty, f"#{a.order}", color="k", fontsize=9, fontweight="bold", clip_on=True,
                bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none", alpha=0.9))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xlabel("stage x (um, reference frame)")
    ax.set_ylabel("stage y (um)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("P(match) of ranked features (outlines, rank number)")
    t = plan.request or ""
    ax.set_title((t[:95] + "...") if len(t) > 95 else t, fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#4fc3f7", ls="--", label="existing AFM scan")]
    for k in sorted({a.kind for a in plan.actions}):
        handles.append(Line2D([], [], color=colors[k], lw=2, label=k.replace("_", " ") + " (dotted: core after pad)"))
    ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.85)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def report_markdown(plan: MeasurementPlan, found: FindResult, figure: str | None = None, n_rows: int = 10) -> str:
    sp = plan.spec
    L = [f"# Measurement plan: \"{plan.request}\"", ""]
    L += [f"**Parsed request:** {sp.summary()}", "",
          f"**Field:** {plan.sample} / {plan.field}. **Evidence table:** {found.info.get('source')} "
          f"({found.info.get('detail', '')}).", ""]
    if figure:
        L += [f"![plan]({figure})", ""]
    L += ["## Ranked features", "",
          "P(match) = product of the per-criterion probabilities (columns P1, P2, ...). Values are the best available "
          "estimate (AFM where the existing scan covers the feature, otherwise BSD with the vendor prior gain) +- 1 sigma.", ""]
    for k, c, src in found.criteria:
        th = found.thresholds.get(k)
        ths = ""
        if th and th.get("value"):
            ths = " (threshold " + ", ".join(f"{v:.3g}" for v in th["value"] if v == v) + f" {th.get('unit', '')})"
        L.append(f"- **{k}**: {c.describe()}{ths}; evidence: {src}")
    L.append("")
    cols = ["rank", "feature_id", "kind", "cx_um", "cy_um", "p_match"] + [f"p_{k}" for k, _, _ in found.criteria]
    vcols = [f"value_{k}" for k, c, _ in found.criteria if f"value_{k}" in found.table]
    head = "| " + " | ".join(["#", "id", "kind", "x, y (um)", "P(match)"] + [f"P{k[1:]}" for k, _, _ in found.criteria]
                             + [f"{k} value" for k in [v[6:] for v in vcols]] + ["in AFM", "flags"]) + " |"
    L += [head, "|" + "---|" * (head.count("|") - 1)]
    where = site_xy(found.table.head(n_rows))        # a point on the feature (its centroid can lie beside it)
    for (sx, sy), r in zip(where, found.table.head(n_rows).itertuples()):
        rd = r._asdict()
        cells = [str(r.rank), r.feature_id, str(r.kind), f"{sx:.1f}, {sy:.1f}", f"{r.p_match:.2f}"]
        cells += [f"{rd[f'p_{k}']:.2f}" for k, _, _ in found.criteria]
        for v in vcols:
            k = v[6:]
            val, sig, src = rd.get(v), rd.get(f"sigma_{k}"), rd.get(f"source_{k}")
            cells.append(f"{val:.3g} +- {sig:.2g} ({src})" if val == val and val is not None else "n/a")
        cells.append("yes" if (r.in_afm or 0) > 0 else "no")
        fl = str(r.flags)
        cells.append((fl[:140] + "...") if len(fl) > 140 else fl)
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "## Plan", "",
          f"Budget {plan.budget_s / 60:.0f} min; planned {plan.total_time_s / 60:.1f} min in {len(plan.actions)} actions "
          f"chosen from {plan.candidates} candidates; objective {plan.objective_bits:.2f} bits ({plan.method}).", ""]
    if not plan.actions:
        L += ["No action fits the budget or adds information (see notes).", ""]
    else:
        L += ["| # | action | center (ref um) | command (instrument nominal um) | time | features | gain (bits) | why |",
              "|---|---|---|---|---|---|---|---|"]
        for a in plan.actions:
            cmd = a.command
            cs = f"{cmd.get('x_um', float('nan')):.2f}, {cmd.get('y_um', float('nan')):.2f} [{cmd.get('frame', '')}]" if cmd else ""
            L.append(f"| {a.order} | {a.label()} | {a.center_um[0]:.2f}, {a.center_um[1]:.2f} | {cs} | "
                     f"{a.time_s / 60:.1f} min | {', '.join(a.features[:6])}{' ...' if len(a.features) > 6 else ''} | "
                     f"{a.gain_bits:.2f} | {a.why} |")
    L += ["", "## Not measured (top-ranked features without an action)", ""]
    for u in plan.unserved[:8]:
        L.append(f"- {u['feature_id']} (P = {u['p_match']:.2f}): {u['reason']}")
    L += ["", "## Notes and caveats", ""]
    for n in found.notes + plan.notes:
        L.append(f"- {n}")
    L.append("- Probabilities assume the criteria are independent given the evidence; quantile thresholds are taken on the "
             "same (possibly BSD-only) estimates, so they inherit the BSD's ranking errors (see the retrospective test in "
             "docs/findings/task3_planner.md).")
    L += ["", "### Timing sources", ""]
    for k, v in plan.instrument_sources.items():
        L.append(f"- {k}: {v}")
    L += ["", "### Assumptions not in the metadata", ""]
    for k, (v, why) in plan.assumptions.items():
        L.append(f"- `{k}` = {v}: {why}")
    return "\n".join(L) + "\n"


# =============================================================================== retrospective validation

def _precision(order, qual, k):
    return float(np.mean(qual[order[:k]])) if k <= len(order) else float("nan")


def _time_to_m(order, qual, m, t_site):
    hits = np.cumsum(qual[order])
    idx = np.flatnonzero(hits >= m)
    return float((idx[0] + 1) * t_site) if idx.size else float("nan")


RETRO_FOOTPRINT_MIN = 0.9      # evaluation tiles: >= 90 % inside the AFM scan rectangle (geometry only)
RETRO_BSD_MIN = 0.8            # ... and >= 80 % valid BSD
RETRO_SCORABLE_AFM_MIN = 0.5   # a ranked tile is scored if its AFM truth exists (>= 50 % valid AFM pixels)


def retro_eval_sites(sites: pd.DataFrame) -> pd.DataFrame:
    """Evaluation tiles of the retrospective, chosen WITHOUT any AFM value or validity: inside the AFM scan
    rectangle (scan_footprint_frac, registration geometry) and with valid BSD. AFM validity is used only
    afterward, to decide which ranked tiles can be scored."""
    ev = sites[(sites["scan_footprint_frac"] >= RETRO_FOOTPRINT_MIN)
               & (sites.get("bsd_frac", 1.0) >= RETRO_BSD_MIN)].reset_index(drop=True)
    ev.attrs = dict(sites.attrs)
    return ev


def retro_rank(spec, ev: pd.DataFrame, sample: str, field: str) -> tuple:
    """Rank the evaluation tiles with the AFM hidden. Returns (FindResult, order as row indices of ev)."""
    fr = find(spec, ev, sample=sample, field=field, hide=True)
    idx = {fid: i for i, fid in enumerate(ev["feature_id"])}
    return fr, np.array([idx[x] for x in fr.table["feature_id"].to_numpy()])


def _spatial_block_spearman_ci(pv, tv, rows, cols, block_tiles=2, n_boot=1000, rng=None):
    """95 % percentile interval of Spearman rho resampling square blocks of block_tiles x block_tiles tiles
    (neighboring tiles share smooth relief and are not independent)."""
    from fimi.spatial_stats import block_ids
    rng = rng or np.random.default_rng(0)
    blk = block_ids(rows, cols, block_tiles)
    ub = np.unique(blk)
    groups = [np.flatnonzero(blk == b) for b in ub]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(ub), len(ub))])
        if idx.size > 3:
            v = spearmanr(pv[idx], tv[idx])[0]
            if np.isfinite(v):
                vals.append(v)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else [float("nan")] * 2


def _dominant_overlap(sample: str, field: str, ev: pd.DataFrame, tile_um: float, offset_um) -> np.ndarray:
    """Fraction of each tile covered by the field's dominant feature (fimi.calibrate.dominant_feature_mask:
    the brass pit, the polymer-broad raised region, the polymer-fine tall particles). The mask is AFM-derived:
    it is used only to drop tiles AFTER the hidden ranking, never as a ranking input."""
    from fimi.calibrate import dominant_feature_mask
    dom = dominant_feature_mask(sample, field)
    _, _, grid = _grid_and_reference(sample, field)
    if dom.shape != tuple(grid.shape):
        raise ValueError(f"dominant-feature mask {dom.shape} is not on the planner grid {tuple(grid.shape)}")
    px = abs(float(grid.pixel_size[0]))
    tpx = int(round(tile_um / px))
    o_r, o_c = int(round(offset_um[1] / px)), int(round(offset_um[0] / px))
    out = np.zeros(len(ev))
    for i, (tr, tc) in enumerate(zip(ev["tile_row"].to_numpy(int), ev["tile_col"].to_numpy(int))):
        r0, c0 = o_r + tr * tpx, o_c + tc * tpx
        out[i] = float(np.mean(dom[r0:r0 + tpx, c0:c0 + tpx]))
    return out


def retrospective(sample: str, field: str, *, tile_um: float = 3.0, window_um: float = 1.0, ks=(3, 5), m_find: int = 3,
                  n_random: int = 2000, n_boot: int = 1000, seed: int = 0, queries: dict | None = None,
                  offsets=None, exclude_dominant: bool = False) -> dict:
    """Hide the AFM, rank sites from SE/BSD/EDS evidence, reveal the AFM and score.

    Evaluation tiles are chosen by geometry only (retro_eval_sites: >= 90 % inside the AFM scan rectangle,
    >= 80 % valid BSD); all of them are ranked with every AFM-derived column hidden (hide_afm, which also
    removes afm_frac); then the AFM is revealed and the ranked tiles that have AFM truth (>= 50 % valid AFM)
    are scored in the planner's order, the others dropped after ranking and counted (n_unscorable,
    unscorable_in_top_k). The BSD leak-correction setting, gain and its sigma use no AFM of this field
    (fimi.calibrate.LEAK_CORRECTION_RULE, Lambertian prior gain, prior_gain_rel_sigma from the other fields).

    For each query the "truth" is the same spec evaluated on the AFM values (P >= 0.5 on the truth table).
    Returns per query and per tile-grid offset: precision@K of the planner vs random sites (mean, 95 %
    interval, P(random >= planner)) and a uniform grid; Spearman rho of the predicted vs AFM value with a
    spatial block-bootstrap CI (2 x 2-tile blocks) and the same for the SE-texture baseline; regret@K; AFM
    time to find M qualifying sites (planner order, random order, grid order) and the whole-field
    alternative (one scan of the sites' bounding box).

    exclude_dominant=True: the same hidden ranking, but tiles touching the field's dominant feature
    (_dominant_overlap > 0) are also dropped after ranking, so the score shows what survives without it."""
    rng = np.random.default_rng(seed)
    im = instrument_model(sample)
    if queries is None:
        queries = default_retro_queries(sample)
    out = {"sample": sample, "field": field, "tile_um": tile_um, "window_um": window_um, "ks": list(ks), "m_find": m_find,
           "exclude_dominant_feature": bool(exclude_dominant), "queries": {}}
    box = tile_um + 2 * A("k_sigma_pad") * reg_sigma_um(sample, _afm_key_for(sample, field), 0.1)
    t_site = im.afm_scan(box)["time_s"]
    out["afm_site_time_s"] = t_site
    out["afm_site_box_um"] = box
    if offsets is None:
        h = tile_um / 2
        offsets = ((0.0, 0.0), (h, 0.0), (0.0, h), (h, h))
    for name, text in queries.items():
        spec = parse(text)
        res = []
        for off in offsets:
            sites = grid_sites(sample, field, tile_um=tile_um, window_um=window_um, offset_um=off)
            ev_all = retro_eval_sites(sites)
            if len(ev_all) < 8:
                continue
            fr, order_all = retro_rank(spec, ev_all, sample, field)
            # reveal: score the ranked tiles that have AFM truth, in the planner's order
            scor = (pd.to_numeric(ev_all["afm_frac"], errors="coerce").fillna(0).to_numpy() >= RETRO_SCORABLE_AFM_MIN)
            n_dominant = 0
            if exclude_dominant:
                dom_t = _dominant_overlap(sample, field, ev_all, tile_um, off) > 0
                n_dominant = int((dom_t & scor).sum())
                scor = scor & ~dom_t
            keep = np.flatnonzero(scor)
            if keep.size < 8:
                continue
            new_index = -np.ones(len(ev_all), int)
            new_index[keep] = np.arange(keep.size)
            order = new_index[order_all[scor[order_all]]]
            unscorable_top = {k: int((~scor[order_all[:k]]).sum()) for k in ks}
            ev = ev_all.iloc[keep].reset_index(drop=True)
            ev.attrs = dict(ev_all.attrs)
            tr = find(spec, truth_table(ev), sample=sample, field=field)
            trf = find(spec, truth_table(ev, "full"), sample=sample, field=field) if "afm_sq_full_nm" in ev else None
            truth_p = tr.table.set_index("feature_id").loc[ev["feature_id"], "p_match"].to_numpy()
            qual = truth_p >= 0.5
            qual_full = (trf.table.set_index("feature_id").loc[ev["feature_id"], "p_match"].to_numpy() >= 0.5
                         if trf is not None else None)
            n = len(ev)
            # quantity for rank correlation / regret: the first numeric criterion
            numc = [(k, c) for k, c, _ in fr.criteria if c.quantity not in ("material", "kind", "contrast_cause")]
            r = {"offset_um": list(off), "n_sites": n, "n_ranked": int(len(ev_all)), "n_unscorable": int((~scor).sum()),
                 "n_dropped_dominant_feature": n_dominant,
                 "unscorable_in_planner_top_k": unscorable_top,
                 "n_qualifying": int(qual.sum()), "base_rate": float(qual.mean())}
            perms = np.array([rng.permutation(n) for _ in range(n_random)])
            for k in ks:
                p_pl = _precision(order, qual, k)
                p_rand = qual[perms[:, :k]].mean(1)
                stride = max(1, n // k)
                grid_p = [float(np.mean(qual[np.arange(o, n, stride)[:k]])) for o in range(stride)]
                r[f"precision@{k}"] = {"planner": p_pl, "random_mean": float(p_rand.mean()),
                                       "random_95": [float(np.quantile(p_rand, 0.025)), float(np.quantile(p_rand, 0.975))],
                                       "p_random_ge_planner": float(np.mean(p_rand >= p_pl)),
                                       "grid_mean": float(np.mean(grid_p))}
                if qual_full is not None:
                    r[f"precision@{k}"]["planner_full_band"] = _precision(order, qual_full, k)
                    r[f"precision@{k}"]["random_full_band"] = float(qual_full[perms[:, :k]].mean())
            if numc:
                k0, c0 = numc[0]
                pv = fr.table.set_index("feature_id").loc[ev["feature_id"], f"value_{k0}"].to_numpy(float)
                tv = tr.table.set_index("feature_id").loc[ev["feature_id"], f"value_{k0}"].to_numpy(float)
                se = ev["se_texture"].to_numpy(float)
                ok = np.isfinite(pv) & np.isfinite(tv)
                sgn = -1 if c0.relation == "lt" else 1
                rho = float(spearmanr(pv[ok], tv[ok])[0])
                rho_se = float(spearmanr(se[ok], tv[ok])[0])
                ii = np.flatnonzero(ok)
                trow, tcol = ev["tile_row"].to_numpy(int)[ii], ev["tile_col"].to_numpy(int)[ii]
                ci_bsd = _spatial_block_spearman_ci(pv[ii], tv[ii], trow, tcol, 2, n_boot, rng)
                ci_se = _spatial_block_spearman_ci(se[ii], tv[ii], trow, tcol, 2, n_boot, rng)
                r["quantity"] = c0.quantity
                if trf is not None:
                    tvf = trf.table.set_index("feature_id").loc[ev["feature_id"], f"value_{k0}"].to_numpy(float)
                    okf = np.isfinite(pv) & np.isfinite(tvf)
                    r["spearman_bsd_vs_afm_full_band"] = float(spearmanr(pv[okf], tvf[okf])[0])
                    r["spearman_se_texture_vs_afm_full_band"] = float(spearmanr(se[okf], tvf[okf])[0])
                    r["median_ratio_bsd_over_afm_full_band"] = float(np.nanmedian(pv[okf] / tvf[okf]))
                r["spearman_bsd_vs_afm"] = {"rho": rho, "ci95": ci_bsd, "ci_method": "spatial block bootstrap, 2 x 2 tiles"}
                r["spearman_se_texture_vs_afm"] = {"rho": rho_se, "ci95": ci_se, "ci_method": "spatial block bootstrap, 2 x 2 tiles"}
                sig = fr.table.set_index("feature_id").loc[ev["feature_id"], f"sigma_{k0}"].to_numpy(float)
                z = (tv - pv) / sig
                r["stated_sigma_coverage_68"] = float(np.mean(np.abs(z[ok]) < 1))
                r["median_ratio_bsd_over_afm"] = float(np.nanmedian(pv[ok] / tv[ok]))
                for k in ks:
                    best = np.sort(sgn * tv[ok])[::-1][:k].mean() * sgn
                    got = tv[order[:k]].mean()
                    rand = np.array([tv[p[:k]].mean() for p in perms[:500]])
                    r[f"regret@{k}_{c0.quantity}"] = {"oracle_mean": float(best), "planner_mean": float(got),
                                                      "random_mean": float(rand.mean()),
                                                      "planner_regret": float(sgn * (best - got)),
                                                      "random_regret": float(sgn * (best - rand.mean()))}
            tt = {"planner": _time_to_m(order, qual, m_find, t_site)}
            tr_ = np.array([_time_to_m(p, qual, m_find, t_site) for p in perms])
            tt["random_median"] = float(np.nanmedian(tr_))
            tt["random_95"] = [float(np.nanquantile(tr_, 0.025)), float(np.nanquantile(tr_, 0.975))]
            tt["p_random_le_planner"] = float(np.nanmean(tr_ <= tt["planner"])) if np.isfinite(tt["planner"]) else float("nan")
            stride = max(1, int(round(math.sqrt(n))))
            gorders = [np.r_[np.arange(o, n, stride), np.setdiff1d(np.arange(n), np.arange(o, n, stride))] for o in range(stride)]
            tt["grid_mean"] = float(np.nanmean([_time_to_m(g, qual, m_find, t_site) for g in gorders]))
            xs = np.r_[ev["bbox_x0_um"], ev["bbox_x1_um"]]
            ys = np.r_[ev["bbox_y0_um"], ev["bbox_y1_um"]]
            Lw = max(xs.max() - xs.min(), ys.max() - ys.min())
            tt["whole_field"] = im.afm_scan(Lw)["time_s"]
            tt["whole_field_size_um"] = float(Lw)
            tt["oracle"] = m_find * t_site if qual.sum() >= m_find else float("nan")
            r["time_to_find_s"] = tt
            res.append(r)
        out["queries"][name] = {"text": text, "spec": spec.summary(), "per_offset": res, "pooled": _pool(res, ks)}
    return out


def _pool(res, ks):
    if not res:
        return {}
    P = {}
    for k in ks:
        P[f"precision@{k}_planner"] = float(np.mean([r[f"precision@{k}"]["planner"] for r in res]))
        P[f"precision@{k}_random"] = float(np.mean([r[f"precision@{k}"]["random_mean"] for r in res]))
        P[f"precision@{k}_grid"] = float(np.mean([r[f"precision@{k}"]["grid_mean"] for r in res]))
    if "spearman_bsd_vs_afm" in res[0]:
        P["spearman_bsd"] = float(np.mean([r["spearman_bsd_vs_afm"]["rho"] for r in res]))
        P["spearman_bsd_range"] = [float(min(r["spearman_bsd_vs_afm"]["ci95"][0] for r in res)),
                                   float(max(r["spearman_bsd_vs_afm"]["ci95"][1] for r in res))]
        P["spearman_se"] = float(np.mean([r["spearman_se_texture_vs_afm"]["rho"] for r in res]))
        P["sigma_coverage_68"] = float(np.mean([r["stated_sigma_coverage_68"] for r in res]))
        P["median_ratio_bsd_over_afm"] = float(np.mean([r["median_ratio_bsd_over_afm"] for r in res]))
    tt = [r["time_to_find_s"] for r in res]
    for key in ("planner", "random_median", "grid_mean", "whole_field", "oracle"):
        v = [t[key] for t in tt if np.isfinite(t[key])]
        P[f"time_{key}_min"] = float(np.mean(v)) / 60 if v else float("nan")
    if "spearman_bsd_vs_afm_full_band" in res[0]:
        P["spearman_bsd_full_band"] = float(np.mean([r["spearman_bsd_vs_afm_full_band"] for r in res]))
        P["spearman_se_full_band"] = float(np.mean([r["spearman_se_texture_vs_afm_full_band"] for r in res]))
        P["median_ratio_full_band"] = float(np.mean([r["median_ratio_bsd_over_afm_full_band"] for r in res]))
    if "planner_full_band" in res[0][f"precision@{ks[0]}"]:
        for k in ks:
            P[f"precision@{k}_planner_full_band"] = float(np.mean([r[f"precision@{k}"]["planner_full_band"] for r in res]))
            P[f"precision@{k}_random_full_band"] = float(np.mean([r[f"precision@{k}"]["random_full_band"] for r in res]))
    P["n_sites_mean"] = float(np.mean([r["n_sites"] for r in res]))
    P["n_ranked_mean"] = float(np.mean([r.get("n_ranked", r["n_sites"]) for r in res]))
    P["n_unscorable_mean"] = float(np.mean([r.get("n_unscorable", 0) for r in res]))
    P["base_rate_mean"] = float(np.mean([r["base_rate"] for r in res]))
    return P


def default_retro_queries(sample: str) -> dict:
    q = {"roughest": "Find the roughest areas (highest Sq at the 1 um scale) and recommend AFM roughness scans",
         "highest_relief": "Find areas with notable surface relief and plan AFM scans there",
         "smoothest": "Find the smoothest areas for a reference roughness scan"}
    if sample == "brass":
        q["sponsor"] = "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"
    return q
