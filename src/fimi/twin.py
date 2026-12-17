"""Replay twin: one field with its recorded AFM hidden, answering measurement requests from the recording.

This is a REPLAY OF RECORDED DATA, not a physics simulation. Nothing is synthesized: `measure` cuts the
registered, recorded AFM (or EDS) samples that lie inside the requested footprint out of the one frame the
sponsor acquired, and charges the time the existing instrument cost model (`fimi.planner.InstrumentModel`)
gives for a scan of that size. What the twin can and cannot do follows from that:

* it can answer any AFM box or line profile that lies inside the recorded AFM frame, and any EDS map inside
  the recorded EDS map (brass, wire);
* it cannot answer outside the recorded frame (`status = "no_data"`, nothing charged, logged), it has no
  tip wear, drift, thermal settling or scan-size-dependent noise, and a "new" scan of a tile returns the
  pixels of the old frame, at the old frame's pixel size and line direction.

    from fimi.twin import ReplayTwin
    tw = ReplayTwin.from_field("brass", "main")
    tw.fast_channels()                       # SE / BSD / EDS maps, no AFM
    ob = tw.measure({"kind": "afm_scan", "x_um": 12.0, "y_um": 9.0, "w_um": 3.2, "h_um": 3.2})
    ob.height_um, ob.valid, ob.time_s        # only the pixels inside that footprint

No-leak contract (tests/test_twin.py): the hidden AFM is reachable only through `measure`; an observation
contains the footprint's pixels and nothing else; `fast_channels` and `describe` do not depend on the AFM.

Coordinates: the *field frame*, um from the top-left corner of the field's raster (x along columns, y along
rows): `x_um = col * pixel_um`. `to_reference` converts to the registration reference frame of the SE image.

Positioning (`positioning=`):
  "registered"    every scan lands where it was commanded (the assumption of the existing retrospective);
  "unregistered"  every AFM scan lands at commanded + `stage_offset_um`, a constant the client does not know.
                  The observed cross-instrument offsets of this dataset are in OBSERVED_OFFSETS_UM
                  (docs/findings/registration.md): 0.05-19.5 um. The client has to find the offset from the
                  data it gets back (fimi.loop.estimate_offset) and correct its commands; the twin itself
                  never changes state because "a registration was done".
Image-registration precision (0.02-0.35 um, the planner's box padding) is not stage repeatability; the
metadata of every region says regionIsCorrelated = False.

Clock: `measure` adds AFM / EDS time; `acquire` adds the acquisition time of a fast channel
(FAST_CHANNEL_TIMES documents which numbers are recorded and which are assumed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field, replace as dc_replace
from pathlib import Path

import numpy as np

from fimi import planner as P

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "loop" / "cache"

# |offset| (um) between nominal stage coordinates and the measured registration, per cross-instrument pair
# (docs/findings/registration.md, "Offsets from nominal stage coordinates"). afm=True: an AFM frame placed in
# the SEM frame, the case an AFM scan request is in.
OBSERVED_OFFSETS_UM = [
    ("brass BSD -> SE", 0.048, False), ("brass AFM -> SE", 12.04, True), ("brass EDS -> SE", 4.56, False),
    ("polymer fine BSD -> SE 7.5 kV", 0.45, False), ("polymer SE 15 kV -> SE 7.5 kV", 8.78, False),
    ("polymer fine AFM -> SE", 5.06, True), ("polymer fine FIRE -> SE", 5.28, True),
    ("polymer fine FIRE -> AFM", 0.31, False), ("polymer broad BSD -> SE", 0.13, False),
    ("polymer broad AFM -> SE", 2.38, True), ("wire EDS -> SE", 1.59, False),
    ("wire '60um' AFM -> SE (center)", 2.00, True), ("wire '20um' AFM -> SE", 19.54, True)]

# Acquisition time of the fast channels. "recorded": from the metadata sidecars; "assumed": not recorded.
SE_DWELL_ASSUMED_S = P.A("se_dwell_s")
FAST_CHANNEL_NOTES = {
    "se": "frame = pixels x pixelAverages (recorded) x dwell per sample (NOT recorded; assumed "
          f"{SE_DWELL_ASSUMED_S * 1e6:g} us, ASSUMPTIONS se_dwell_s) + {P.A('se_frame_overhead_s'):g} s overhead (assumed)",
    "bsd": "the four BSD quadrants carry the same timeStamp and pixelAverages as the SE frame: one acquisition, no "
           "extra time when the detector is fitted (it is not part of the shipping base workflow)",
    "eds": "pixels x dwell_time (recorded: 500000 us on brass and polymer fine, 90 x 90 px = 67.5 min; the polymer "
           "eds_realTime.npy is 0.5 s per pixel). Wire: no dwell or timestamp in the sidecars: assumed equal to the "
           "recorded 67.5 min of the other two maps",
}


@dataclass
class FieldMaps:
    """Everything the twin holds for one field, on one raster. `afm_*` are the hidden recording."""
    sample: str
    field: str
    px: float                                  # um per pixel
    se_hp: np.ndarray                          # high-passed SE, unit variance (fimi.planner._field_maps)
    footprint: np.ndarray                      # AFM scan rectangle from registration geometry (no AFM values)
    bsd_h: np.ndarray | None = None            # BSD height at the Lambertian prior gain (um), 0.1 um smoothed, NaN invalid
    bsd_valid: np.ndarray | None = None
    contrast_pct: np.ndarray | None = None     # BSD sum contrast (%), offset-corrected, 0.1 um smoothed
    vendor_h: np.ndarray | None = None         # the vendor's saved shape-from-shading height (um), 0.1 um smoothed
    eds: dict = dc_field(default_factory=dict)  # name -> class probability map
    grid_to_ref: np.ndarray | None = None      # 2x3 affine: raster nominal um -> reference frame um
    grid_extent: tuple | None = None           # (x0, x1, y0, y1) nominal um of the raster's pixel centers
    se_image: np.ndarray | None = None         # SE on the raster, for display
    afm_h: np.ndarray | None = None            # HIDDEN: registered AFM height (um), unsmoothed
    afm_valid: np.ndarray | None = None        # HIDDEN
    exclude: np.ndarray | None = None          # HIDDEN (AFM-derived): the field's dominant feature mask
    meta: dict = dc_field(default_factory=dict)

    @property
    def shape(self):
        return self.se_hp.shape


def _contrast_and_vendor(sample, field, px, smooth_um):
    from fimi.calibrate import _reconstruct
    r = _reconstruct(sample, field, False)
    c = P._nan_smooth(np.where(r.valid, r.contrast * 100.0, np.nan), smooth_um / px)
    v = None
    if r.vendor_height is not None and np.isfinite(r.vendor_height).any():
        v = P._nan_smooth(np.where(np.isfinite(r.vendor_height), r.vendor_height, np.nan), smooth_um / px)
    return c, v


_MAPS: dict = {}


def load_field_maps(sample: str, field: str, smooth_um: float = 0.1, cache: bool = True) -> FieldMaps:
    """FieldMaps of a real field from the existing pipeline (fimi.planner._field_maps: the same rasters the
    site tables are computed from). Cached under outputs/loop/cache (local, derived from the sponsor data)."""
    if cache and (sample, field, smooth_um) in _MAPS:
        return _MAPS[(sample, field, smooth_um)]
    fm = _load_field_maps(sample, field, smooth_um, cache)
    if cache:
        _MAPS[(sample, field, smooth_um)] = fm
    return fm


def _load_field_maps(sample: str, field: str, smooth_um: float = 0.1, cache: bool = True) -> FieldMaps:
    tag = f"{sample}_{field}_s{smooth_um:g}_{P._calibration_state_hash(sample, field) if (sample, field) in P.BSD_FIELDS else 'nobsd'}"
    cp = CACHE / f"maps_{tag}.npz"
    if cache and cp.exists():
        z = np.load(cp, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        meta = d.pop("meta").item()
        eds = {k[4:]: d.pop(k) for k in list(d) if k.startswith("eds_")}
        opt = lambda k: d[k] if k in d else None
        return FieldMaps(sample, field, float(d["px"]), d["se_hp"], d["footprint"].astype(bool), opt("bsd_h"),
                         None if opt("bsd_valid") is None else d["bsd_valid"].astype(bool), opt("contrast_pct"),
                         opt("vendor_h"), eds, opt("grid_to_ref"), tuple(d["grid_extent"]), opt("se_image"),
                         d["afm_h"], d["afm_valid"].astype(bool),
                         None if opt("exclude") is None else d["exclude"].astype(bool), meta)
    M = P._field_maps(sample, field, smooth_um)
    px = float(M["px"])
    fm = FieldMaps(sample, field, px, np.asarray(M["se_hp"], float), np.asarray(M["footprint"], bool))
    if M["bsd_h"] is not None:
        fm.bsd_h, fm.bsd_valid = np.asarray(M["bsd_h"], float), np.asarray(M["bsd_valid"], bool)
        fm.contrast_pct, fm.vendor_h = _contrast_and_vendor(sample, field, px, smooth_um)
        from fimi.calibrate import dominant_feature_mask
        fm.exclude = np.asarray(dominant_feature_mask(sample, field), bool)
    fm.eds = {k[2:]: np.asarray(v, float) for k, v in M["eds"].items() if k.startswith("p_")}
    fm.grid_to_ref = np.asarray(M["grid_to_ref"], float)
    fm.grid_extent = tuple(float(v) for v in M["grid"].extent)
    S, ref, grid = P._grid_and_reference(sample, field)
    if grid.key == ref.key:
        se = ref.data.astype(float)
        if se.shape != tuple(grid.shape):
            b = se.shape[0] // grid.shape[0]
            se = se[:grid.shape[0] * b, :grid.shape[1] * b].reshape(grid.shape[0], b, grid.shape[1], b).mean((1, 3))
    else:
        se = P._register(S, ref.key, grid, sample)
    fm.se_image = np.asarray(se, np.float32)
    fm.afm_h = np.asarray(M["afm_h_raw"], float)
    fm.afm_valid = np.asarray(M["afm_v"], bool)
    fm.meta = {"afm_key": P.AFM_KEY[(sample, field)], "reg_sigma_um": P.reg_sigma_um(sample, P.AFM_KEY[(sample, field)], 0.1),
               "smooth_um": smooth_um, "notes": list(M["notes"])}
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        arrs = {"px": px, "se_hp": fm.se_hp, "footprint": fm.footprint, "grid_to_ref": fm.grid_to_ref,
                "grid_extent": np.asarray(fm.grid_extent), "se_image": fm.se_image, "afm_h": fm.afm_h,
                "afm_valid": fm.afm_valid, "meta": np.array(fm.meta, dtype=object)}
        for k in ("bsd_h", "bsd_valid", "contrast_pct", "vendor_h", "exclude"):
            if getattr(fm, k) is not None:
                arrs[k] = getattr(fm, k)
        arrs.update({f"eds_{k}": v for k, v in fm.eds.items()})
        np.savez_compressed(cp, **arrs)
    return fm


def fast_channel_times(sample: str, field: str, shape=None, model: P.InstrumentModel | None = None) -> dict:
    """Acquisition time (s) of each fast channel of a field and where the number comes from."""
    im = model or P.instrument_model(sample)
    out = {}
    try:
        S = P._sample(sample)
        ref = S[P.REFERENCE[(sample, field)]]
        ny, nx = ref.shape[:2]
        pa = P._meta_find(ref.meta, "pixelAverages")
        pa_src = "recorded pixelAverages" if pa else "pixelAverages not in the sidecar: instrument-model default"
        pa = int(pa or im.se_pixel_averages)
    except Exception:  # noqa: BLE001 - synthetic fields / tests
        ny, nx = shape if shape is not None else (1000, 1000)
        pa, pa_src = im.se_pixel_averages, "instrument-model default"
    t_se = ny * nx * pa * SE_DWELL_ASSUMED_S + P.A("se_frame_overhead_s")
    out["se"] = {"time_s": float(t_se), "pixels": [int(ny), int(nx)], "pixel_averages": pa, "status": "assumed dwell",
                 "source": f"{ny} x {nx} px x {pa} averages ({pa_src}) x {SE_DWELL_ASSUMED_S * 1e6:g} us (assumed) + "
                           f"{P.A('se_frame_overhead_s'):g} s (assumed)"}
    if (sample, field) in P.BSD_FIELDS:
        out["bsd"] = {"time_s": 0.0, "status": "recorded (same frame as SE)", "source": FAST_CHANNEL_NOTES["bsd"]}
    ek = P.EDS_KEY.get((sample, field))
    if ek:
        try:
            ch = P._sample(sample)[ek]
            n = int(ch.shape[0] * ch.shape[1])
            dw = P._meta_find(ch.meta, "dwell_time")
        except Exception:  # noqa: BLE001
            n, dw = 8100, None
        if dw:
            out["eds"] = {"time_s": float(n * float(dw) * 1e-6), "pixels": n, "dwell_s": float(dw) * 1e-6,
                          "status": "recorded", "source": f"{ek}: {n} px x dwell_time {dw} us"}
        else:
            out["eds"] = {"time_s": 4050.0, "pixels": n, "dwell_s": None, "status": "assumed",
                          "source": f"{ek}: no dwell or timestamp in the sidecar; assumed equal to the 67.5 min of the "
                                    f"brass and polymer-fine maps"}
    return out


@dataclass
class Observation:
    """What one request returned. Arrays cover the requested footprint only."""
    kind: str
    status: str                       # ok | no_data | declined
    request: dict
    time_s: float
    detail: dict
    origin_px: tuple = (0, 0)         # (row, col) of the REQUESTED footprint's first pixel on the field raster
    pixel_um: float = 0.0
    height_um: np.ndarray | None = None   # AFM: recorded height inside the footprint (NaN where none)
    valid: np.ndarray | None = None       # AFM: samples the AFM pipeline trusts (fimi.afm ground truth mask)
    eds: dict | None = None           # EDS map: name -> probability patch
    note: str = ""

    def summary(self) -> dict:
        d = {"kind": self.kind, "status": self.status, "time_s": round(self.time_s, 2), "request": self.request,
             "note": self.note}
        if self.height_um is not None and self.status == "ok":
            v = self.height_um[self.valid]
            d.update(pixels=list(self.height_um.shape), valid_fraction=round(float(self.valid.mean()), 3),
                     height_p2_p98_nm=[round(float(x) * 1e3, 1) for x in np.percentile(v - v.mean(), [2, 98])])
        if self.eds is not None and self.status == "ok":
            d["eds_mean_prob"] = {k: round(float(np.nanmean(v)), 3) for k, v in self.eds.items()}
        return d


class ReplayTwin:
    """One field with its AFM hidden; see the module docstring."""

    def __init__(self, maps: FieldMaps, model: P.InstrumentModel | None = None, *, positioning: str = "registered",
                 stage_offset_um=(0.0, 0.0), exclude_dominant: bool = False, min_valid: float = 0.5,
                 mode: str | None = None):
        if positioning not in ("registered", "unregistered"):
            raise ValueError(positioning)
        self.sample, self.field, self.px = maps.sample, maps.field, float(maps.px)
        self.model = model or P.default_instrument_model(maps.sample)
        self.mode = mode or self.model.topo_mode
        self.positioning = positioning
        self.min_valid = float(min_valid)
        # the twin's own copy of the maps holds no AFM-derived array
        self._maps = dc_replace(maps, afm_h=None, afm_valid=None, exclude=None)
        # hidden state (name-mangled: reachable through measure() only)
        self.__afm = None if maps.afm_h is None else np.asarray(maps.afm_h, float)
        self.__valid = None if maps.afm_valid is None else np.asarray(maps.afm_valid, bool)
        self.__offset_px = (0, 0) if positioning == "registered" else (
            int(round(stage_offset_um[1] / self.px)), int(round(stage_offset_um[0] / self.px)))
        self.__exclude = maps.exclude if (exclude_dominant and maps.exclude is not None) else None
        self.exclude_dominant = bool(exclude_dominant and maps.exclude is not None)
        self.reg_sigma_um = float(maps.meta.get("reg_sigma_um", 0.1))
        self.clock_s = 0.0
        self.log: list[dict] = []

    # ---- construction
    @classmethod
    def from_field(cls, sample: str, field: str, **kw):
        return cls(load_field_maps(sample, field), kw.pop("model", None) or P.instrument_model(sample), **kw)

    # ---- AFM-free information
    @property
    def shape(self):
        return self._maps.shape

    @property
    def size_um(self):
        ny, nx = self.shape
        return nx * self.px, ny * self.px

    def fast_channels(self) -> dict:
        """Copies of the AFM-free maps: SE, BSD height at the prior gain, BSD sum contrast, vendor height, EDS."""
        m = self._maps
        out = {"se_hp": m.se_hp.copy(), "footprint": m.footprint.copy(), "pixel_um": self.px}
        for k in ("bsd_h", "bsd_valid", "contrast_pct", "vendor_h", "se_image"):
            v = getattr(m, k)
            if v is not None:
                out[k] = v.copy()
        out["eds"] = {k: v.copy() for k, v in m.eds.items()}
        return out

    def channel_times(self) -> dict:
        return fast_channel_times(self.sample, self.field, self.shape, self.model)

    def acquire(self, channel: str) -> dict:
        """Charge the acquisition of a fast channel ("se", "bsd", "eds") to the clock and return its record."""
        t = self.channel_times()
        if channel not in t:
            raise KeyError(f"{self.sample}/{self.field} has no {channel} channel")
        self.clock_s += t[channel]["time_s"]
        rec = {"n": len(self.log) + 1, "kind": f"acquire_{channel}", "status": "ok", "time_s": t[channel]["time_s"],
               "clock_s": self.clock_s, "source": t[channel]["source"]}
        self.log.append(rec)
        return rec

    def describe(self) -> dict:
        """Fast-channel summary of the field. No AFM value, validity or statistic enters."""
        m = self._maps
        w, h = self.size_um
        ys, xs = np.nonzero(m.footprint)
        d = {"sample": self.sample, "field": self.field, "size_um": [round(w, 2), round(h, 2)], "pixel_um": self.px,
             "channels": ["se"] + (["bsd_quadrants"] if m.bsd_h is not None else []) + (["eds"] if m.eds else []),
             "afm": {"recorded_frame_field_um": [round(float(xs.min() * self.px), 2), round(float(xs.max() * self.px), 2),
                                                 round(float(ys.min() * self.px), 2), round(float(ys.max() * self.px), 2)]
                     if ys.size else None,
                     "note": "the replay can answer AFM requests inside this rectangle only (registration geometry; "
                             "no AFM value is disclosed)", "mode": self.mode,
                     "registration_sigma_um": self.reg_sigma_um},
             "positioning": self.positioning, "dominant_feature_excluded": self.exclude_dominant,
             "se_texture_rms": float(np.sqrt(np.nanmean(m.se_hp ** 2))),
             "channel_acquisition_s": {k: round(v["time_s"], 1) for k, v in self.channel_times().items()}}
        if m.bsd_h is not None:
            b = m.bsd_h[m.bsd_valid]
            d["bsd_height_prior_gain_p2_p98_nm"] = [round(float(x) * 1e3, 1) for x in np.percentile(b - b.mean(), [2, 98])]
            if m.contrast_pct is not None:
                d["bsd_sum_contrast_pct_p2_p98"] = [round(float(x), 2) for x in np.nanpercentile(m.contrast_pct, [2, 98])]
        if m.eds:
            d["eds_class_area_fraction"] = {k: round(float(np.nanmean(v)), 3) for k, v in m.eds.items()}
        return d

    def to_reference(self, x_um: float, y_um: float) -> tuple:
        """Field-frame point -> registration reference frame (um)."""
        m = self._maps
        if m.grid_extent is None or m.grid_to_ref is None:
            return float(x_um), float(y_um)
        x0, x1, y0, y1 = m.grid_extent
        ny, nx = self.shape
        gx = x0 + (x_um / self.px) / (nx - 1) * (x1 - x0)
        gy = y0 + (y_um / self.px) / (ny - 1) * (y1 - y0)
        return P._apply(m.grid_to_ref, gx, gy)

    # ---- footprints and cost
    def _footprint_px(self, x_um, y_um, w_um, h_um):
        nc, nr = max(1, int(round(w_um / self.px))), max(1, int(round(h_um / self.px)))
        c0, r0 = int(round((x_um - w_um / 2) / self.px)), int(round((y_um - h_um / 2) / self.px))
        return r0, c0, nr, nc

    def cost(self, action: dict) -> dict:
        """Time the instrument model charges for an action (no measurement is made)."""
        k = action["kind"]
        if k == "afm_scan":
            return self.model.afm_scan(float(action["w_um"]), float(action["h_um"]), self.mode)
        if k == "afm_line":
            return self.model.afm_line(float(action["length_um"]), float(action.get("width_um", 0.5)), self.mode)
        if k == "eds_map":
            px = self.model.eds_pixel_um if self.sample != "wire" else 0.449
            nx, ny = (max(2, int(math.ceil(float(action[a]) / px))) for a in ("w_um", "h_um"))
            return {"pixels": [ny, nx], "dwell_s": self.model.eds_dwell_s, "overhead_s": P.A("eds_point_overhead_s"),
                    "time_s": nx * ny * self.model.eds_dwell_s + P.A("eds_point_overhead_s"),
                    "pixel_um": px}
        raise ValueError(f"unknown action kind {k!r}")

    @staticmethod
    def _cut(arr, r0, c0, nr, nc, fill=np.nan):
        out = np.full((nr, nc), fill, dtype=float)
        ny, nx = arr.shape
        a0, a1, b0, b1 = max(r0, 0), min(r0 + nr, ny), max(c0, 0), min(c0 + nc, nx)
        if a1 > a0 and b1 > b0:
            out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = arr[a0:a1, b0:b1]
        return out

    # ---- measurement
    def measure(self, action: dict) -> Observation:
        """Answer one request from the recording and charge its time.

        action  {"kind": "afm_scan", "x_um", "y_um", "w_um", "h_um"}           box centered on (x, y)
                {"kind": "afm_line", "x_um", "y_um", "length_um", "width_um", "axis": "x" | "y"}
                {"kind": "eds_map",  "x_um", "y_um", "w_um", "h_um"}
        Optional "core": [x_um, y_um, w_um, h_um], the part of an AFM box that is the target (the rest is
        registration padding): the "is there recorded data" and dominant-feature checks look at the core only.
        Returns an Observation holding the recorded samples inside the footprint."""
        k = action["kind"]
        req = {a: (round(float(v), 4) if isinstance(v, (int, float)) else v) for a, v in action.items()
               if a not in ("why", "core")}
        det = self.cost(action)
        if k == "eds_map":
            return self._measure_eds(action, req, det)
        if k == "afm_line":
            L, W = float(action["length_um"]), float(action.get("width_um", 0.5))
            w, h = (L, W) if action.get("axis", "x") == "x" else (W, L)
        else:
            w, h = float(action["w_um"]), float(action["h_um"])
        r0, c0, nr, nc = self._footprint_px(float(action["x_um"]), float(action["y_um"]), w, h)
        dr, dc = self.__offset_px
        if self.__afm is None:
            return self._finish(Observation(k, "no_data", req, 0.0, det, (r0, c0), self.px, note="no AFM recording"))
        hgt = self._cut(self.__afm, r0 + dr, c0 + dc, nr, nc)
        val = self._cut(self.__valid.astype(float), r0 + dr, c0 + dc, nr, nc, fill=0.0) > 0.5
        val &= np.isfinite(hgt)      # height_um keeps every recorded sample; `valid` marks the trusted ones
        if action.get("core") is not None:
            cr0, cc0, cnr, cnc = self._footprint_px(*[float(v) for v in action["core"]])
        else:
            cr0, cc0, cnr, cnc = r0, c0, nr, nc
        if self.__exclude is not None:
            core = self._cut(self.__exclude.astype(float), cr0 + dr, cc0 + dc, cnr, cnc, fill=0.0)
            if core.max() > 0:
                return self._finish(Observation(
                    k, "declined", req, 0.0, det, (r0, c0), self.px,
                    note="this footprint touches the field's dominant feature, which this replay excludes; not charged"))
        cval = self._cut(self.__valid.astype(float), cr0 + dr, cc0 + dc, cnr, cnc, fill=0.0) > 0.5
        cval &= np.isfinite(self._cut(self.__afm, cr0 + dr, cc0 + dc, cnr, cnc))
        if cval.mean() < self.min_valid:
            return self._finish(Observation(
                k, "no_data", req, 0.0, det, (r0, c0), self.px,
                note=f"the recorded AFM frame covers {100 * cval.mean():.0f} % of the target (< "
                     f"{100 * self.min_valid:.0f} %): a replay cannot answer; not charged"))
        return self._finish(Observation(k, "ok", req, float(det["time_s"]), det, (r0, c0), self.px, hgt, val))

    def _measure_eds(self, action, req, det):
        m = self._maps
        r0, c0, nr, nc = self._footprint_px(float(action["x_um"]), float(action["y_um"]), float(action["w_um"]),
                                            float(action["h_um"]))
        if not m.eds:
            return self._finish(Observation("eds_map", "no_data", req, 0.0, det, (r0, c0), self.px,
                                            note="no registered EDS map on this field"))
        patch = {name: self._cut(a, r0, c0, nr, nc) for name, a in m.eds.items()}
        if not any(np.isfinite(v).mean() >= self.min_valid for v in patch.values()):
            return self._finish(Observation("eds_map", "no_data", req, 0.0, det, (r0, c0), self.px,
                                            note="outside the recorded EDS map; not charged"))
        return self._finish(Observation("eds_map", "ok", req, float(det["time_s"]), det, (r0, c0), self.px, eds=patch,
                                        note="registered class probabilities of the recorded EDS map (fimi.eds)"))

    def _finish(self, ob: Observation) -> Observation:
        self.clock_s += ob.time_s
        rec = ob.summary()
        rec.update(n=len(self.log) + 1, clock_s=round(self.clock_s, 2))
        self.log.append(rec)
        return ob

    # ---- evaluator access (scoring only; never called by a planner)
    def _evaluator_truth(self):
        """(afm height um, valid, landing offset px). For scoring code and tests ONLY: a planner that calls
        this is cheating, and tests/test_loop.py checks that fimi.loop's planner classes do not."""
        return self.__afm, self.__valid, self.__offset_px


def synthetic_maps(seed: int = 0, n: int = 360, px: float = 0.05, gain: float = 0.7, sample: str = "brass",
                   field: str = "main", thickness_nm_per_pct: float | None = None) -> FieldMaps:
    """A small synthetic field for tests (no data access): smooth relief with a rough patch; the BSD height is
    the AFM / gain plus noise, the SE texture follows the local roughness, and optionally a film-thickness
    term appears in the sum contrast."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] * px
    base = ndi.gaussian_filter(rng.normal(size=(n, n)), 0.6 / px)
    base = base / base.std() * 0.004
    amp = 1.0 + 4.0 * np.exp(-((xx - 0.7 * n * px) ** 2 + (yy - 0.3 * n * px) ** 2) / (2 * 2.5 ** 2))
    fine = ndi.gaussian_filter(rng.normal(size=(n, n)), 0.15 / px)
    fine = fine / fine.std() * 0.0015 * amp
    topo = base * amp + fine
    afm = topo
    thick = None
    if thickness_nm_per_pct is not None:
        # a film-thickness term the shading does not see (it shows in the sum contrast only)
        t = ndi.gaussian_filter(rng.normal(size=(n, n)), 1.2 / px)
        t = t / t.std() * 0.006
        afm = topo + t
        thick = t * 1e3 / thickness_nm_per_pct + rng.normal(size=(n, n)) * 0.02
    bsd = P._nan_smooth(topo / gain + ndi.gaussian_filter(rng.normal(size=(n, n)), 0.2 / px) * 0.004, 0.1 / px)
    se = ndi.gaussian_filter(rng.normal(size=(n, n)), 1.0) * amp
    se = se / se.std()
    foot = np.zeros((n, n), bool)
    foot[20:n - 20, 20:n - 20] = True
    eds = {"cu_rich": np.clip(0.5 + 0.5 * np.sin(xx / 3.0), 0, 1)}
    eds["zn_rich"] = 1 - eds["cu_rich"]
    excl = amp > 4.2
    return FieldMaps(sample, field, px, se, foot, bsd, np.ones((n, n), bool), thick, bsd * 0.4 + 0.1, eds,
                     np.array([[1.0, 0, 0], [0, 1.0, 0]]), (0.0, (n - 1) * px, 0.0, (n - 1) * px), se.astype(np.float32),
                     afm, foot.copy(), excl, {"reg_sigma_um": 0.05, "smooth_um": 0.1, "notes": ["synthetic"]})
