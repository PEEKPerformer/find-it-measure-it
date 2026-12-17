"""E6 diagnostic: can one polymer field's AFM calibrate the other's height scale?

The protocol fits a gain + plane on the fit quadrant of the same field. Here the gain is instead
fitted on the OTHER polymer field's SELECT region (both quadrants, gain + plane there) and applied as
fixed; only offset and tilts are fitted on the target's fit quadrant. Scored on SELECT folds of the
polymer fields (brass has no partner field). Not a selection candidate (kind e6_gainxfer).

    .venv/bin/python -I scripts/overnight/e6_gainxfer.py [--maps ens6_tile1024,smoke,ens3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402

POLY = {("polymer", "fine"): ("polymer", "broad"), ("polymer", "broad"): ("polymer", "fine")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="ens6_tile1024")
    a = ap.parse_args(argv)
    t0 = time.time()
    with ledger.mac_lock():
        import nnutil as N
        import perfold as PF
        import protocol as P
        from fimi import calibrate as C
        names = ["classical", "vendor"] + a.maps.split(",")

        def get(m, s, f):
            if m in ("classical", "vendor"):
                return P.baseline_preds(s, f)[m]
            return N.load_preds(m, P.fkey(s, f))["height"]

        gains = {}
        for tgt, src in POLY.items():
            afm, sig, msk = PF.select_afm(*src)
            ctx = PF.Ctx(src[0], src[1], "SELECT", "-", msk, None, afm, sig, C.pixel_um(*src), "all")
            for m in names:
                p, _, _, _ = ctx.nuisance(get(m, *src), "gain+plane")
                gains[(m, P.fkey(*tgt))] = {"gain": float(p["gain"]), "from": P.fkey(*src)}

        def builder(m):
            def b(ctx):
                if (ctx.sample, ctx.field) not in POLY:
                    return None
                return {"pred": gains[(m, ctx.key)]["gain"] * get(m, ctx.sample, ctx.field), "fit": "plane"}
            return b

        builders = {f"e6_gainxfer[{m}]": builder(m) for m in names}
        fields = tuple(POLY)
        extra = {P.fkey(s, f): {m: get(m, s, f) for m in names if m not in ("classical", "vendor")} for s, f in fields}
        ev = PF.evaluate(builders, "select", fields=fields, extra_fixed=extra)
    out = {"gains": {f"{m}->{k}": v for (m, k), v in gains.items()}, "fields": ev["fields"]}
    (P.OUT / "evals" / "e6_gainxfer.json").write_text(json.dumps(out, indent=1, default=float))
    res = {}
    for m in names:
        bm = f"e6_gainxfer[{m}]"
        res[m] = {}
        for k, fd in ev["fields"].items():
            own = fd["all"].get(m) if m not in ("classical", "vendor") else fd["all"].get(m)
            x = fd["all"].get(bm)
            res[m][k] = {"rmse_0.5-8_own_gain": own["rmse_0.5-8"] if own else None, "rmse_0.5-8_xfer_gain": x["rmse_0.5-8"],
                         "rmse_df_own_gain": own["rmse_df"] if own else None, "rmse_df_xfer_gain": x["rmse_df"],
                         "own_gain": own["gain"] if own else None, "xfer_gain": gains[(m, k)]["gain"]}
            print(f"[gainxfer] {k} {m:16s} gain own {res[m][k]['own_gain'] if own else float('nan'):.2f} xfer "
                  f"{gains[(m, k)]['gain']:.2f} | 0.5-8 RMSE own {res[m][k]['rmse_0.5-8_own_gain'] or float('nan'):.2f} xfer "
                  f"{x['rmse_0.5-8']:.2f} | total df own {res[m][k]['rmse_df_own_gain'] or float('nan'):.1f} xfer {x['rmse_df']:.1f}", flush=True)
    ledger.append({"name": "e6_gain_transfer", "family": "diagnostic", "kind": "e6_gainxfer", "status": "ok",
                   "what_changed": "E6 diagnostic: height gain fitted on the other polymer field's SELECT and applied as fixed "
                                   "(offset + tilts on the target fit quadrant); SELECT folds of the polymer fields",
                   "result": res, "wall_s": time.time() - t0})


if __name__ == "__main__":
    main()
