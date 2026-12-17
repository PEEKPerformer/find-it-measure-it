"""Scan data/qd and write outputs/manifest.csv: one row per array with shape, stats and key sidecar fields."""
from pathlib import Path
import json, sys
import numpy as np, pandas as pd, tifffile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "qd"
rows = []
for p in sorted(DATA.rglob("*")):
    if p.suffix.lower() not in (".tif", ".npy"):
        continue
    try:
        a = tifffile.imread(p) if p.suffix.lower() == ".tif" else np.load(p, mmap_mode="r")
    except Exception as e:  # noqa
        rows.append(dict(path=str(p.relative_to(DATA)), error=str(e)[:80])); continue
    sample = p.relative_to(DATA).parts[0]
    side = p.with_suffix(".json")
    meta = json.loads(side.read_text()) if side.exists() else {}
    fi = meta.get("frame_info", {}) if isinstance(meta.get("frame_info"), dict) else {}
    r = dict(sample=sample, rel="/".join(p.relative_to(DATA).parts[2:]), shape="x".join(map(str, a.shape)), dtype=str(a.dtype))
    if a.size < 5e7:
        af = np.asarray(a, dtype=float)
        r.update(min=float(np.nanmin(af)), p50=float(np.nanmedian(af)), max=float(np.nanmax(af)), nan_frac=float(np.isnan(af).mean()))
    r.update(units=meta.get("units"), sidecar_keys=",".join(list(meta.keys())[:25]),
             xStart=fi.get("xStart"), xEnd=fi.get("xEnd"), yStart=fi.get("yStart"), yEnd=fi.get("yEnd"))
    rows.append(r)
df = pd.DataFrame(rows)
(ROOT / "outputs").mkdir(exist_ok=True)
df.to_csv(ROOT / "outputs" / "manifest.csv", index=False)
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_colwidth", 70)
print(df.drop(columns=["sidecar_keys"]).to_string(index=False))
