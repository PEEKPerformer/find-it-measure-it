"""Diff the shadow re-run (outputs/verify/rerun_root/outputs, made by scripts/verify/rerun_chain.sh) against
the committed outputs/. Flattens JSON, compares numbers with a relative tolerance, compares CSVs cell-wise.
Writes outputs/verify/rerun_diff.json.    .venv/bin/python -I scripts/verify/v_diff_reruns.py [names...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "outputs"
B = ROOT / "outputs" / "verify" / "rerun_root" / "outputs"
FILES = {"registration": ["registration/transforms.json"],
         "afm": ["afm/summary.json"],
         "bsd": ["bsd/summary.json", "bsd/brass_main_features.csv", "bsd/polymer_fine_features.csv", "bsd/polymer_broad_features.csv"],
         "eds": ["eds/summary.json"],
         "features": ["features/summary.json", "features/brass_main.csv", "features/polymer_fine.csv",
                      "features/polymer_broad.csv", "features/wire_60um.csv"],
         "task2": ["task2/summary.json", "task2/error_model.json"],
         "planner": ["planner/retrospective.json"]}


def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{p}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, o


def cmp_json(a, b, rtol=1e-6, atol=1e-9):
    fa, fb = dict(flat(json.loads(a.read_text()))), dict(flat(json.loads(b.read_text())))
    diffs, only_a, only_b, n = [], sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa)), 0
    for k in sorted(set(fa) & set(fb)):
        x, y = fa[k], fb[k]
        n += 1
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if not (np.isclose(x, y, rtol=rtol, atol=atol) or (np.isnan(x) and np.isnan(y))):
                diffs.append((k, x, y, abs(y - x) / max(abs(x), 1e-12)))
        elif x != y and not (isinstance(x, str) and ("time" in k or "date" in k or "elapsed" in k)):
            diffs.append((k, x, y, None))
    return {"n_compared": n, "n_diff": len(diffs), "only_committed": only_a[:20], "only_rerun": only_b[:20],
            "n_only_committed": len(only_a), "n_only_rerun": len(only_b),
            "largest": sorted([d for d in diffs if d[3] is not None], key=lambda d: -d[3])[:15],
            "non_numeric": [d[:3] for d in diffs if d[3] is None][:10]}


def cmp_csv(a, b):
    da, db = pd.read_csv(a), pd.read_csv(b)
    out = {"shape_committed": list(da.shape), "shape_rerun": list(db.shape)}
    if da.shape != db.shape:
        return out
    num = da.select_dtypes("number").columns
    d = (da[num] - db[num]).abs() > 1e-6 * (da[num].abs() + 1e-9)
    d &= ~(da[num].isna() & db[num].isna())
    out["n_numeric_cells_diff"] = int(d.values.sum())
    out["cols_diff"] = d.sum()[d.sum() > 0].to_dict()
    obj = [c for c in da.columns if c not in num]
    out["n_text_cells_diff"] = int(sum((da[c].fillna("<NA>").astype(str).values != db[c].fillna("<NA>").astype(str).values).sum() for c in obj))
    if "verdict" in da or "contrast_cause" in da:
        c = "verdict" if "verdict" in da else "contrast_cause"
        out["verdict_changes"] = int((da[c].fillna("<NA>").astype(str).values != db[c].fillna("<NA>").astype(str).values).sum())
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(FILES)
    p = ROOT / "outputs" / "verify" / "rerun_diff.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    for nm in names:
        for f in FILES[nm]:
            a, b = A / f, B / f
            if not b.exists():
                res[f] = {"error": "not regenerated"}
            elif f.endswith(".json"):
                res[f] = cmp_json(a, b)
            else:
                res[f] = cmp_csv(a, b)
            print(f, json.dumps(res[f], default=str)[:1500], flush=True)
    p.write_text(json.dumps(res, indent=1, default=str))
