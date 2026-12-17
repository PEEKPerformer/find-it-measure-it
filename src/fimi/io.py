"""Unified loader for the Quantum Design FusionScope hackathon datasets (problem 1.22).

Every image channel is exposed as a `Channel` carrying its array, units and nominal stage
extent in micrometers, so that channels from different detectors can be placed on a common
grid. The three samples ship three different sidecar schemas; this module hides that.

Coordinate convention (from the vendor's registration notes): xStart/yStart map to the first
column/row, xEnd/yEnd to the last column/row, no rotation. `extent = (x0, x1, y0, y1)` in um,
with y0 the stage Y of row 0. Stage coordinates are NOMINAL: the vendor states that they do
not certify pixelwise registration. Use `fimi.registration` results for measured offsets.

    from fimi.io import load_sample, resample
    s = load_sample("brass")
    se = s["main/se"]; afm = s["main/afm_trace"]
    afm_on_se = resample(afm, se)            # NaN outside the AFM footprint
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "qd"

SAMPLE_DIRS = {
    "brass": DATA / "brass" / "FusionScope_Hackathon_Brass_Dataset_20261202" / "data" / "Brass",
    "polymer": DATA / "polymer" / "FusionScope_Hackathon_Polymer_Dataset_20261202" / "data" / "Polymer",
    "wire": DATA / "superconducting_wire" / "Wire_Dataset" / "data" / "Superconducting_Wire",
}


@dataclass
class Channel:
    sample: str
    field: str          # acquisition field, e.g. "main", "fine", "broad", "60um"
    name: str           # short channel name, e.g. "bsd_ne"
    kind: str           # se | bsd_quadrant | bsd_comp | bsd_height | afm_topo | afm_phase |
                        # fire_stiffness | fire_adhesion | fire_error | fire_topo | eds_map | derived
    path: Path
    units: str = ""
    extent: tuple[float, float, float, float] | None = None  # (x0, x1, y0, y1) um
    note: str = ""
    meta: dict = field(default_factory=dict, repr=False)

    @property
    def key(self) -> str:
        return f"{self.field}/{self.name}"

    @cached_property
    def data(self) -> np.ndarray:
        if self.path.suffix == ".npy":
            return np.load(self.path)
        return np.asarray(tifffile.imread(self.path))

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape[:2]

    @property
    def pixel_size(self) -> tuple[float, float]:
        """(dx, dy) in um per pixel (sign follows the stage axis direction)."""
        x0, x1, y0, y1 = self.extent
        ny, nx = self.shape
        return (x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)

    def world_to_pixel(self, x, y):
        """Stage (x, y) um -> fractional (col, row)."""
        x0, x1, y0, y1 = self.extent
        ny, nx = self.shape
        return (np.asarray(x) - x0) / (x1 - x0) * (nx - 1), (np.asarray(y) - y0) / (y1 - y0) * (ny - 1)

    def pixel_to_world(self, col, row):
        x0, x1, y0, y1 = self.extent
        ny, nx = self.shape
        return x0 + np.asarray(col) / (nx - 1) * (x1 - x0), y0 + np.asarray(row) / (ny - 1) * (y1 - y0)


class Sample(dict):
    """dict of key -> Channel, plus sample-level helpers."""

    def __init__(self, name: str, root: Path):
        super().__init__()
        self.name, self.root = name, root

    def add(self, ch: Channel):
        self[ch.key] = ch

    def fields(self) -> list[str]:
        return sorted({c.field for c in self.values()})

    def in_field(self, fld: str) -> dict[str, Channel]:
        return {c.name: c for c in self.values() if c.field == fld}

    def eds_cube(self):
        """Return (cube[y, x, E] memory-mapped counts, energy_eV[E], extent) or None."""
        if self.name == "brass":
            d = self.root / "EDS"
            ext = self["main/eds_Cu"].extent
        elif self.name == "polymer":
            d = self.root / "fine_area" / "EDS"
            ext = self["fine/eds_Al"].extent
        else:
            return None
        return (np.load(d / "eds_spectral_cube_counts.npy", mmap_mode="r"),
                np.load(d / "eds_spectral_energy_eV.npy"), ext)


def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def _extent_from_frame(fi: dict):
    if not fi or "xStart" not in fi:
        return None
    return (fi["xStart"], fi["xEnd"], fi["yStart"], fi["yEnd"])


def _load_brass(s: Sample):
    d = s.root / "SEM_BSD_AFM"
    table = [  # name, file stem, kind
        ("se", "sem_secondary_electron", "se"),
        ("bsd_ne", "bsd_NE", "bsd_quadrant"), ("bsd_nw", "bsd_NW", "bsd_quadrant"),
        ("bsd_se", "bsd_SE", "bsd_quadrant"), ("bsd_sw", "bsd_SW", "bsd_quadrant"),
        ("bsd_comp", "composition_processed", "bsd_comp"),
        ("bsd_height", "height_shape_from_shading_processed", "bsd_height"),
        ("afm_trace", "afm_height_trace_processed", "afm_topo"),
        ("afm_retrace", "afm_height_retrace_processed", "afm_topo"),
        ("afm_trace_raw", "afm_height_trace_acquired", "afm_topo"),
        ("afm_retrace_raw", "afm_height_retrace_acquired", "afm_topo"),
    ]
    for name, stem, kind in table:
        m = _json(d / f"{stem}.json")
        s.add(Channel("brass", "main", name, kind, d / f"{stem}.tif", m.get("units", ""),
                      _extent_from_frame(m.get("frame_info", {})), meta=m))
    se_ext = s["main/se"].extent
    # Vendor-supplied derived products (their own feature-anchored registration); keep for comparison.
    for name, stem, kind in [
        ("vendor_afm_trace_on_se", "afm_height_trace_processed_feature_aligned_to_sem", "derived"),
        ("vendor_afm_retrace_on_se", "afm_height_retrace_processed_feature_aligned_to_sem", "derived"),
    ]:
        s.add(Channel("brass", "main", name, kind, d / f"{stem}.npy", "um", se_ext,
                      note="vendor feature-anchored AFM on the SE grid", meta=_json(d / f"{stem}.json")))
    s.add(Channel("brass", "main", "vendor_bsd_height_on_afm", "derived", d / "bsd_height_on_afm_coordinate_grid.npy",
                  "um", s["main/afm_trace"].extent, note="vendor: BSD height sampled on AFM grid by stage coords"))
    e = s.root / "EDS"
    for el in ("Cu", "Zn"):
        m = _json(e / f"eds_{el}_element_map.json")
        s.add(Channel("brass", "main", f"eds_{el}", "eds_map", e / f"eds_{el}_element_map.tif", m.get("units", ""),
                      _extent_from_frame(m.get("frame_info", {})), meta=m))
        s.add(Channel("brass", "main", f"vendor_eds_{el}_on_se", "derived", e / f"eds_{el}_map_on_sem_grid.npy",
                      "", se_ext, note="vendor: EDS map resampled to SE grid by stage coords"))
    sv = s.root / "optional_survey" / "Survey"
    m = _json(sv / "sem_secondary_electron_survey.json")
    s.add(Channel("brass", "survey", "se", "se", sv / "sem_secondary_electron_survey.tif", "",
                  _extent_from_frame(m.get("frame_info", {})), note="separate location, SE only", meta=m))


def _kind_from_name(name: str) -> str:
    if name == "se" or name.startswith("sem_se") or name.startswith("se_"):
        return "se"
    if name in ("bsd_ne", "bsd_nw", "bsd_se", "bsd_sw"):
        return "bsd_quadrant"
    if name.startswith("bsd_composition"):
        return "bsd_comp"
    if name.startswith("bsd_height"):
        return "bsd_height"
    if name.startswith("afm_topography"):
        return "afm_topo"
    if name.startswith("afm_phase"):
        return "afm_phase"
    if name.startswith("fire_topography"):
        return "fire_topo"
    for k in ("stiffness", "adhesion", "error"):
        if name.startswith(f"fire_{k}"):
            return f"fire_{k}"
    return "derived"


def _load_polymer(s: Sample):
    for fld, sub in (("fine", "fine_area"), ("broad", "broad_area")):
        d = s.root / sub / "SEM_BSD_AFM"
        for tif in sorted(d.glob("*.tif")):
            if "mask" in tif.stem:
                continue
            m = _json(tif.with_suffix(".json"))
            name = tif.stem.replace("_broad", "")
            s.add(Channel("polymer", fld, name, _kind_from_name(name), tif, m.get("units", ""),
                          _extent_from_frame(m.get("source_frame_info", {})), meta=m))
    e = s.root / "fine_area" / "EDS"
    reg = _json(s.root / "metadata" / "registration_and_limitations.json")["main_field"]["eds_region"]
    ext = (reg["regionXOrigin"], reg["regionXOrigin"] + reg["regionWidth"],
           reg["regionYOrigin"], reg["regionYOrigin"] + reg["regionHeight"])
    for tif in sorted(e.glob("element_map_*.tif")):
        el = tif.stem.split("_")[-1]
        s.add(Channel("polymer", "fine", f"eds_{el}", "eds_map", tif, "", ext,
                      note="vendor auto-identified element map; most are noise, see README", meta=_json(tif.with_suffix(".json"))))


def _load_wire(s: Sample):
    d = s.root / "AFM_SEM_EDS"
    for tif in sorted(d.glob("*.tif")):
        m = _json(tif.with_suffix(".json"))
        stem = tif.stem  # e.g. eds_Cu_60um_1000px, afm_topography_retrace_20um_500px
        parts = stem.split("_")
        fld = next(p for p in parts if p.endswith("um"))
        name = "_".join(p for p in parts if not (p.endswith("um") or p.endswith("px")))
        kind = "eds_map" if name.startswith("eds_") else _kind_from_name(name)
        x0, y0 = m["region_origin_x_um"], m["region_origin_y_um"]
        ext = (x0, x0 + m["scan_width_um"], y0, y0 + m["scan_height_um"])
        note = f"{m.get('source_container', '')}; correlated_flag={m.get('region_is_correlated_flag')}"
        if fld == "60um" and kind.startswith("afm"):
            # Found independently by the AFM and registration analyses (docs/findings/afm.md,
            # registration.md): this file is an earlier scan of the same ~20 um area as the
            # "20um" file, exported with the SE field's 60 um extent. The extent is left as the
            # sidecar states it, because fimi.registration's affine for this frame is defined
            # relative to it and corrects the scale.
            note += "; MISLABELED: really a ~20 um scan, nominal extent is 3x too large, use fimi.registration"
        s.add(Channel("wire", fld, name, kind, tif, m.get("signal_units", ""), ext, note=note, meta=m))


def load_sample(name: str) -> Sample:
    """name in {'brass', 'polymer', 'wire'}."""
    s = Sample(name, SAMPLE_DIRS[name])
    {"brass": _load_brass, "polymer": _load_polymer, "wire": _load_wire}[name](s)
    return s


def resample(src: Channel, dst: Channel, shift_um=(0.0, 0.0), order: int = 1, data: np.ndarray | None = None) -> np.ndarray:
    """Sample `src` (or `data` living on src's grid) onto dst's pixel grid using stage coordinates.

    shift_um = (dx, dy) is added to src's nominal stage position (a measured registration
    correction). Pixels of dst outside src's footprint are NaN.
    """
    arr = np.asarray(src.data if data is None else data, dtype=float)
    ny, nx = dst.shape
    cols, rows = np.meshgrid(np.arange(nx), np.arange(ny))
    wx, wy = dst.pixel_to_world(cols, rows)
    sc, sr = src.world_to_pixel(wx - shift_um[0], wy - shift_um[1])
    sy, sx = arr.shape[:2]
    inside = (sc >= 0) & (sc <= sx - 1) & (sr >= 0) & (sr <= sy - 1)
    filled = np.where(np.isnan(arr), np.nanmedian(arr), arr)
    out = ndi.map_coordinates(filled, [sr, sc], order=order, mode="nearest")
    nanmask = ndi.map_coordinates(np.isnan(arr).astype(float), [sr, sc], order=0, mode="nearest") > 0
    out[~inside | nanmask] = np.nan
    return out


def overlap_extent(a: Channel, b: Channel):
    """Nominal stage overlap (x0, x1, y0, y1) of two channels, or None."""
    ax0, ax1 = sorted(a.extent[:2]); ay0, ay1 = sorted(a.extent[2:])
    bx0, bx1 = sorted(b.extent[:2]); by0, by1 = sorted(b.extent[2:])
    x0, x1, y0, y1 = max(ax0, bx0), min(ax1, bx1), max(ay0, by0), min(ay1, by1)
    return (x0, x1, y0, y1) if x1 > x0 and y1 > y0 else None


if __name__ == "__main__":
    for n in SAMPLE_DIRS:
        s = load_sample(n)
        print(f"\n== {n}: fields {s.fields()}")
        for k, c in s.items():
            ext = "(%.1f..%.1f, %.1f..%.1f)" % c.extent if c.extent else "no extent"
            print(f"  {k:38s} {c.kind:14s} {str(c.shape):12s} {c.units[:18]:18s} {ext}")
