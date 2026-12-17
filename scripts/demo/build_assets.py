"""Pre-render the demo's images once: every co-registered channel of each field as a PNG on the
feature table's work grid, a small crop of every feature in every channel, the polymer
thickness-gauge histogram, and a centroid check of the feature table against its label image.

    .venv/bin/python -I scripts/demo/build_assets.py              # all four fields, one process each
    .venv/bin/python -I scripts/demo/build_assets.py --field brass_main

Writes outputs/demo/<field>/ (ignored by git: derived from sponsor data, never leaves this machine).
Every pixel comes from fimi: the channels from fimi.features.build_stack (the same stack the feature
table was measured on, so the table's coordinates land on these images by construction), the vendor
BSD height through fimi.registration.registered, the AFM footprint through fimi.planner._afm_outline,
and the gauge from fimi.calibrate exactly as scripts/figures/fig3_contrast.py builds it (its r is
checked against outputs/task2/parts/q3.json). Each field runs in its own subprocess so its arrays
are freed before the next field loads (about 1 GB peak per field).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs" / "demo"
ASSET_VERSION = 3          # bump when the asset format changes: the server rebuilds stale assets

FIELDS = {
    "brass_main": ("brass", "main", "Brass"),
    "polymer_fine": ("polymer", "fine", "Polymer, fine"),
    "polymer_broad": ("polymer", "broad", "Polymer, broad"),
    "wire_60um": ("wire", "60um", "Superconducting wire"),
}
VENDOR_HEIGHT = {("brass", "main"): "main/bsd_height", ("polymer", "fine"): "fine/bsd_height_shape_from_shading",
                 ("polymer", "broad"): "broad/bsd_height"}
# EDS phase colors: categorical slots orange, aqua, violet (dataviz validator, all pairs, light: PASS;
# below 3:1 on white, so the map always carries a labeled legend)
EDS_COLORS = ["#f47230", "#00b894", "#6a4ce2"]
TILE = 128                 # crop tile side (px)

CHANNELS = [  # id, label, kind
    ("se", "SE", "gray"),
    ("bsd_sum", "BSD sum", "gray"),
    ("bsd_height", "BSD height (ours)", "height"),
    ("vendor_height", "Vendor height", "height"),
    ("afm_height", "AFM height", "height"),
    ("fire", "FIRE stiffness", "seq"),
    ("eds", "EDS phases", "cat"),
]


def _hex(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) for i in (0, 2, 4)]


def _lut(name):
    import matplotlib
    return (np.asarray(matplotlib.colormaps[name](np.linspace(0, 1, 256)))[:, :3] * 255).astype(np.uint8)


def _to_rgba(a, lo, hi, lut):
    """float map -> RGBA uint8 (NaN transparent)."""
    a = np.asarray(a, float)
    fin = np.isfinite(a)
    t = np.clip((np.where(fin, a, lo) - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
    idx = np.round(t * 255).astype(np.uint8)
    rgba = np.zeros(a.shape + (4,), np.uint8)
    rgba[..., :3] = lut[idx]
    rgba[..., 3] = np.where(fin, 255, 0)
    return rgba


def _cat_rgba(lab, colors):
    lab = np.asarray(lab, float)
    rgba = np.zeros(lab.shape + (4,), np.uint8)
    for k, c in enumerate(colors):
        m = lab == k
        rgba[m, :3] = _hex(c)
        rgba[m, 3] = 255
    return rgba


def _save_png(rgba, path):
    from PIL import Image
    mode = "RGBA" if rgba.shape[-1] == 4 else "RGB"
    if mode == "RGBA" and rgba[..., 3].min() == 255:
        rgba, mode = rgba[..., :3], "RGB"
    Image.fromarray(np.ascontiguousarray(rgba), mode).save(path, optimize=True)


def _pct(a, lo=1, hi=99):
    v = np.asarray(a, float)
    v = v[np.isfinite(v)]
    if v.size < 10:
        return None
    a0, a1 = np.percentile(v, (lo, hi))
    if a1 <= a0:
        a1 = a0 + 1e-9
    return float(a0), float(a1)


def _reason_eds(sample, field):
    if sample == "polymer" and field == "broad":
        return "No EDS was acquired on the broad polymer field."
    if sample == "polymer":
        from fimi.registration import load_transforms
        fr = load_transforms()["samples"]["polymer"]["frames"].get("fine_eds", {})
        return ("The polymer EDS cube could not be registered to the SE image (registration graded "
                f"{fr.get('grade', 'unreliable')}; docs/findings/registration.md), so no phase map is placed on it.")
    return ""


def channel_maps(st, sample, field):
    """{id: (array on the work grid in display units, unit, note)} for every channel that exists."""
    from fimi.registration import registered
    from fimi.io import load_sample
    out = {"se": (st.maps["se"], "a.u.", "secondary electrons, reference raster of the field")}
    if "bsd_contrast" in st.maps:
        out["bsd_sum"] = (st.maps["bsd_contrast"] * 100.0, "% contrast",
                          "sum of the four BSD quadrants, contrast against the field median (vendor offset removed)")
        out["bsd_height"] = (st.maps["bsd_height"] * 1e3, "nm",
                             "height integrated from the four BSD quadrants, gain fitted to this field's AFM "
                             "(fimi.calibrate, task2); skill only at 0.5-8 um wavelengths")
    vk = VENDOR_HEIGHT.get((sample, field))
    if vk:
        S = load_sample(sample)
        v = registered(S[vk], st.work, S, local=True, order=1)
        out["vendor_height"] = (v * 1e3, "model units x 1e3",
                                "vendor shape-from-shading height; the file says um, but it is a geometric-model unit "
                                "that differs from AFM by a field-dependent 0.5-2.2x (docs/sponsor_errata.md)")
        del S
    if "afm_height" in st.maps and np.isfinite(st.maps["afm_height"]).any():
        out["afm_height"] = (st.maps["afm_height"] * 1e3, "nm",
                             "AFM ground truth (leveled mean of raw trace and retrace, fimi.afm), placed by the "
                             "measured registration")
    if "fire_logk" in st.maps:
        out["fire"] = (st.maps["fire_logk"], "log10 nN/um", "FIRE stiffness (log10), mean of trace and retrace")
    if "eds_label" in st.maps:
        out["eds"] = (st.maps["eds_label"], "class", "EDS phase classes (fimi.eds.classify), registered")
    return out


def unavailable_reason(cid, sample, field):
    if cid in ("bsd_sum", "bsd_height", "vendor_height") and sample == "wire":
        return "No BSD quadrant images were acquired on the wire, so there is no BSD sum or BSD height."
    if cid == "fire":
        if sample == "brass":
            return "No FIRE (stiffness) scan on brass: the AFM ran in contact mode."
        if sample == "wire":
            return "No FIRE (stiffness) scan on the wire: the AFM ran in tapping mode."
    if cid == "eds":
        return _reason_eds(sample, field)
    if cid == "afm_height":
        return "No AFM scan covers this field."
    return "Not acquired on this field."


def footprint_px(st, sample, field):
    from fimi import planner as P
    pts = P._afm_outline(sample, field)
    if pts is None:
        return None
    c, r = st.work.world_to_pixel(pts[:, 0], pts[:, 1])
    return [[float(a) + 0.5, float(b) + 0.5] for a, b in zip(c, r)]


def gauge(sample, field):
    """Band-passed AFM height (nm) and BSD sum contrast (%) as run_task2.thickness_gauge and
    scripts/figures/fig3_contrast.gauge_points; returns a 2D histogram and the fit from q3.json."""
    from fimi import calibrate as C
    summ = json.loads((ROOT / "outputs" / "task2" / "summary.json").read_text())
    lk = summ["calibration"][f"{sample}/{field}"]["leak_correction"]
    r = C._reconstruct(sample, field, lk)
    px = float(r.pixel_size_um[0])
    afm, _, valid = C.afm_on_grid(sample, field)
    m = valid & np.isfinite(r.height) & np.isfinite(r.vendor_height)
    ok0 = m & ~r.model.bad
    lo, hi = C.CALIBRATION_BAND_UM
    nm_ = f"{lo:g}-{hi:g}"

    def bp(a, mm):
        return C.band_split(np.where(mm, a, 0.0), mm, px, (lo, hi))[nm_]
    sl = C._bbox(ok0, 2)
    A = bp(afm[sl], ok0[sl]) * 1e3
    Pc = bp(r.contrast[sl], ok0[sl]) * 100
    sel = ok0[sl] & np.isfinite(A) & np.isfinite(Pc)
    Pv, Av = Pc[sel], A[sel]
    C._reconstruct.cache_clear()
    q3 = json.loads((ROOT / "outputs" / "task2" / "parts" / "q3.json").read_text())["fields"][f"{sample}/{field}"]
    tg = q3["thickness_gauge"]
    r_chk = float(np.corrcoef(Pv, Av)[0, 1])
    if abs(r_chk - tg["r"]) > 1e-6:
        raise RuntimeError(f"gauge pixels differ from the canonical gauge: r {r_chk} vs {tg['r']}")
    xr, yr, nb = (-6.0, 6.0), (-60.0, 60.0), 48
    H, xe, ye = np.histogram2d(Pv, Av, bins=nb, range=(xr, yr))
    return {"x_range": xr, "y_range": yr, "bins": nb, "counts": H.T.astype(int).tolist(),   # counts[y][x]
            "n_pixels": int(Pv.size), "n_outside_range": int(Pv.size - H.sum()),
            "x_mean": float(Pv.mean()), "y_mean": float(Av.mean()), "r_check": r_chk,
            "fit": {k: tg[k] for k in ("nm_per_percent", "ci95_nm_per_percent", "r", "n_eff", "n_pixels", "band_um",
                                       "contrast_definition", "ci_method")},
            "without_dominant_feature": tg.get("without_dominant_feature", {}).get("nm_per_percent"),
            "source": "outputs/task2/parts/q3.json (fit) + fimi.calibrate band-passed maps (histogram)"}


def crop_feature(arrs, lab_w, row, st, half_um):
    """Crop window (r0, r1, c0, c1) in work pixels around a feature, clipped to the grid."""
    c, r = st.work.world_to_pixel(row.cx_um, row.cy_um)
    h = max(3, int(round(half_um / st.px)))
    ny, nx = lab_w.shape
    r0, r1 = int(round(r)) - h, int(round(r)) + h + 1
    c0, c1 = int(round(c)) - h, int(round(c)) + h + 1
    # shift the window inside the grid instead of shrinking it, so crops stay square
    if r0 < 0:
        r1, r0 = r1 - r0, 0
    if c0 < 0:
        c1, c0 = c1 - c0, 0
    if r1 > ny:
        r0, r1 = max(0, r0 - (r1 - ny)), ny
    if c1 > nx:
        c0, c1 = max(0, c0 - (c1 - nx)), nx
    return r0, r1, c0, c1


def _resize(rgba, nearest=True):
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(rgba), "RGBA")
    if im.size[0] < TILE:
        return np.asarray(im.resize((TILE, TILE), Image.NEAREST))
    return np.asarray(im.resize((TILE, TILE), Image.NEAREST if nearest else Image.BOX))


def _outline(mask_tile):
    from scipy import ndimage as ndi
    inner = mask_tile & ~ndi.binary_erosion(mask_tile)
    halo = ndi.binary_dilation(inner, iterations=1) & ~inner
    return inner, halo


def build_field(key: str):
    import pandas as pd
    from fimi.features import build_stack, load_features
    sample, field, label = FIELDS[key]
    d = OUT / key
    (d / "crops").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    st = build_stack(sample, field, verbose=False)
    print(f"[demo assets] {key}: stack {time.time() - t0:.0f} s, work grid {st.shape} at {st.px * 1e3:.1f} nm", flush=True)
    maps = channel_maps(st, sample, field)
    # drop the big intermediate maps the demo does not use, keep what it needs
    for k in list(st.maps):
        if k not in ("se", "bsd_contrast", "bsd_height", "afm_height", "fire_logk", "eds_label"):
            del st.maps[k]
    gc.collect()

    legend = list(st.eds.get("legend", [])) if "eds" in maps else []
    meta_channels = []
    for cid, clabel, ckind in CHANNELS:
        if cid not in maps:
            meta_channels.append({"id": cid, "label": clabel, "available": False,
                                  "reason": unavailable_reason(cid, sample, field)})
            continue
        a, unit, note = maps[cid]
        entry = {"id": cid, "label": clabel, "available": True, "kind": ckind, "unit": unit, "note": note,
                 "png": f"ch_{cid}.png", "coverage": float(np.isfinite(a).mean())}
        if ckind == "cat":
            rgba = _cat_rgba(a, EDS_COLORS)
            entry["legend"] = [{"name": n, "color": EDS_COLORS[i]} for i, n in enumerate(legend)]
        else:
            if ckind == "height":
                a = a - np.nanmedian(a)
                maps[cid] = (a, unit, note)
            lo, hi = _pct(a, 1, 99)
            cmap = {"gray": "gray", "height": "viridis", "seq": "magma"}[ckind]
            rgba = _to_rgba(a, lo, hi, _lut(cmap))
            entry.update(range=[lo, hi], cmap=cmap)
        _save_png(rgba, d / entry["png"])
        meta_channels.append(entry)
    del rgba
    gc.collect()

    # ---- feature crops and centroid check
    df, lab = load_features(sample, field)
    lab_w = lab[:: st.bin, :: st.bin][: st.shape[0], : st.shape[1]] if st.bin != 1 else lab
    del lab
    gc.collect()
    luts = {"gray": _lut("gray"), "viridis": _lut("viridis"), "magma": _lut("magma")}
    crops, checks = {}, []
    # label pixel coordinates per label value (one pass)
    from scipy import ndimage as ndi
    nlab = int(lab_w.max())
    idx = np.arange(1, nlab + 1)
    counts = ndi.sum_labels(np.ones_like(lab_w, dtype=float), lab_w, idx)
    rows_c = ndi.mean(np.indices(lab_w.shape)[0].astype(float), lab_w, idx)
    cols_c = ndi.mean(np.indices(lab_w.shape)[1].astype(float), lab_w, idx)
    for row in df.itertuples():
        fid = row.feature_id
        lv = int(row.label_value)
        n_px = int(counts[lv - 1]) if 0 < lv <= nlab else 0
        tc, tr = st.work.world_to_pixel(row.cx_um, row.cy_um)
        chk = {"id": fid, "kind": row.kind, "label_px": n_px, "table_col": float(tc), "table_row": float(tr),
               "table_area_px": float(row.area_um2 / st.px ** 2)}
        if n_px:
            chk.update(mask_col=float(cols_c[lv - 1]), mask_row=float(rows_c[lv - 1]),
                       offset_px=float(math.hypot(cols_c[lv - 1] - tc, rows_c[lv - 1] - tr)))
            ri, ci = int(round(tr)), int(round(tc))
            inside = 0 <= ri < lab_w.shape[0] and 0 <= ci < lab_w.shape[1] and int(lab_w[ri, ci]) == lv
            chk["centroid_inside_mask"] = bool(inside)
        checks.append(chk)
        w = row.bbox_x1_um - row.bbox_x0_um
        h = abs(row.bbox_y1_um - row.bbox_y0_um)
        field_half = 0.5 * min(st.shape) * st.px
        half_um = float(min(max(0.8, 0.75 * max(w, h)), field_half))
        r0, r1, c0, c1 = crop_feature(None, lab_w, row, st, half_um)
        mask = lab_w[r0:r1, c0:c1] == lv
        from PIL import Image
        mt = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((TILE, TILE), Image.NEAREST)) > 127
        inner, halo = _outline(mt)
        ent = {"half_um": half_um, "width_um": (c1 - c0) * st.px, "channels": {}}
        # one height scale for BSD height and AFM in this crop: AFM 1-99 % if AFM covers it (as figure 3)
        hcrop = {}
        for hk in ("bsd_height", "afm_height"):
            if hk in maps:
                a = np.asarray(maps[hk][0][r0:r1, c0:c1], float)
                if np.isfinite(a).sum() > 10:
                    hcrop[hk] = a - np.nanmedian(a)
        hlim = _pct(hcrop["afm_height"]) if "afm_height" in hcrop else (_pct(hcrop["bsd_height"]) if "bsd_height" in hcrop else None)
        for cid, clabel, ckind in CHANNELS:
            if cid not in maps:
                continue
            a = np.asarray(maps[cid][0][r0:r1, c0:c1], float)
            if np.isfinite(a).sum() < 4:
                ent["channels"][cid] = {"covered": False}
                continue
            if ckind == "cat":
                rgba = _cat_rgba(a, EDS_COLORS)
                rng = None
            elif cid in hcrop:
                lo, hi = hlim
                rgba = _to_rgba(hcrop[cid], lo, hi, luts["viridis"])
                rng = {"lo": lo, "hi": hi, "unit": "nm", "about": "crop median",
                       "shared": "afm_height" if "afm_height" in hcrop else "bsd_height"}
            else:
                if ckind == "height":
                    a = a - np.nanmedian(a)
                lo, hi = _pct(a) or (np.nanmin(a), np.nanmax(a) + 1e-9)
                cm = {"gray": "gray", "height": "viridis", "seq": "magma"}[ckind]
                rgba = _to_rgba(a, lo, hi, luts[cm])
                rng = {"lo": lo, "hi": hi, "unit": maps[cid][1], "about": "crop median" if ckind == "height" else None}
            t = _resize(rgba, nearest=(ckind == "cat")).copy()
            t[halo] = [0, 0, 0, 255]
            t[inner] = [255, 255, 255, 255]
            name = f"{fid}__{cid}.png"
            _save_png(t, d / "crops" / name)
            ent["channels"][cid] = {"covered": True, "png": f"crops/{name}", "range": rng,
                                    "coverage": float(np.isfinite(a).mean())}
        crops[fid] = ent
    (d / "crops.json").write_text(json.dumps(crops))
    (d / "checks.json").write_text(json.dumps(checks))
    print(f"[demo assets] {key}: {len(crops)} feature crops", flush=True)

    meta = {"version": ASSET_VERSION, "key": key, "sample": sample, "field": field, "label": label,
            "ref_key": st.ref.key, "bin": st.bin,
            "grid": {"nx": int(st.shape[1]), "ny": int(st.shape[0]), "px_um": float(st.px),
                     "extent": [float(v) for v in st.work.extent]},
            "channels": meta_channels, "afm_outline_px": footprint_px(st, sample, field),
            "eds_legend": legend, "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    del st, maps, lab_w
    gc.collect()
    if sample == "polymer":
        g = gauge(sample, field)
        (d / "gauge.json").write_text(json.dumps(g))
        meta["gauge"] = True
        print(f"[demo assets] {key}: gauge {g['fit']['nm_per_percent']:.2f} nm per % (r check {g['r_check']:.4f})", flush=True)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[demo assets] {key}: done in {time.time() - t0:.0f} s", flush=True)


def assets_ok(key: str) -> bool:
    p = OUT / key / "meta.json"
    try:
        return json.loads(p.read_text()).get("version") == ASSET_VERSION and (OUT / key / "crops.json").exists()
    except (OSError, ValueError):
        return False


def build_all(keys=None, force=False):
    """Build each missing (or stale, or forced) field in its own subprocess, one at a time."""
    OUT.mkdir(parents=True, exist_ok=True)
    for key in keys or FIELDS:
        if not force and assets_ok(key):
            print(f"[demo assets] {key}: up to date", flush=True)
            continue
        cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--field", key, "--in-process"]
        rc = subprocess.call(cmd, cwd=str(ROOT))
        if rc != 0:
            raise SystemExit(f"[demo assets] {key}: build failed (exit {rc})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--field", choices=list(FIELDS), action="append")
    ap.add_argument("--force", action="store_true", help="rebuild even if up to date")
    ap.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.in_process:
        for k in a.field:
            build_field(k)
        return
    build_all(a.field, force=a.force)


if __name__ == "__main__":
    main()
