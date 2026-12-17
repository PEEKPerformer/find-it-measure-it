"""Follow-up: where does the small excess dispersion of the polymer C-window gross counts come from?
Run: .venv/bin/python -I scripts/verify/eds_polymer_cwindow.py"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eds_common import morans_i  # noqa: E402
from fimi.io import load_sample  # noqa: E402
OUT = Path(__file__).resolve().parents[2] / "outputs" / "verify" / "eds"
s = load_sample("polymer"); cube, e, _ = s.eds_cube(); cube = np.asarray(cube, np.float32)
tot = cube.sum(2); sp = cube.sum((0, 1))
rng = np.random.default_rng(2)
out = {}
si = cube[:, :, (e >= 1660) & (e <= 1820)].sum(2)
sir = (si - si.mean(1, keepdims=True)) / np.sqrt(si)
for nm, (lo, hi) in {"C": (240, 320), "C_narrow": (255, 300), "bg_150_220": (150, 220), "bg_340_420": (340, 420), "O": (480, 570)}.items():
    w = (e >= lo) & (e <= hi)
    g = cube[:, :, w].sum(2).astype(float)
    for norm in ("total", "flat"):
        expv = tot * (sp[w].sum() / sp.sum()) if norm == "total" else np.full_like(g, g.mean())
        r = (g - expv) / np.sqrt(expv)
        keep = np.abs(r) < 4
        out[f"{nm}_{norm}"] = {"mean": float(g.mean()), "dispersion": float(r.var()),
                                "dispersion_clip4": float(r[keep].var()), "n_gt4": int((~keep).sum()),
                                "moran": morans_i(r), "lag1_x": float(np.corrcoef(r[:, 1:].ravel(), r[:, :-1].ravel())[0, 1]),
                                "lag1_y": float(np.corrcoef(r[1:].ravel(), r[:-1].ravel())[0, 1]),
                                "r_with_Si_resid": float(np.corrcoef(r.ravel(), sir.ravel())[0, 1]),
                                "row_means_dispersion": float(np.var(r.mean(1)) * r.shape[1])}
json.dump(out, open(OUT / "polymer_cwindow.json", "w"), indent=1)
for k, v in out.items():
    print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
