"""Neural BSD height on the real fields, scored against AFM next to classical integration and the
vendor's saved reconstruction.

Reads sponsor data: run as  .venv/bin/python -I scripts/eval_recon_real.py --ckpt <best.pt>

For brass main, polymer fine and polymer broad:
  1. network input from the four quadrants (fimi.nn.realdata: data-fitted detector geometry of
     fimi.bsd.reconstruct, vendor dark offset, Lambertian 1/K prior; nothing is fitted to AFM);
  2. tiled prediction -> slopes + per-pixel sigma -> weighted Poisson integration with sampled
     uncertainty (inflation factor calibrated on synthetic validation data, stored in the checkpoint);
  3. maps saved to outputs/nn/real/<sample>_<field>_*.npy (+ a figure);
  4. scoring with the shared harness fimi.calibrate.score_heights (one global gain + offset plane
     fitted on one spatial half of the AFM overlap, scored on the other, 4 folds; band-wise r and
     RMSE in nm; the AFM's own trace-retrace floor; registration-uncertainty draws), identically
     for: neural, classical (fimi.bsd.reconstruct defaults), classical_leak (same + leak
     correction) and vendor (the instrument's saved height map).
Nothing is tuned on the real data. Results are written to outputs/nn/real/eval_real.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fimi import bsd  # noqa: E402
from fimi.nn.infer import integrate, load_checkpoint, pick_device, predict, split_output  # noqa: E402
from fimi.nn.realdata import FIELDS, real_field_inputs  # noqa: E402


def score_all(preds: dict, sample: str, field: str, draws: int) -> dict:
    """Adapter to the shared AFM scoring harness (fimi.calibrate, owned by the task-2 agent)."""
    from fimi import calibrate
    return calibrate.score_heights(preds, sample, field, fit="gain+plane", holdout="spatial", n_registration_draws=draws)


def uncertainty_check(h, sd, sample, field):
    """Is the network's height sd consistent with its AFM residual? Gain + plane fitted on the left
    half of the overlap, z = residual / (gain * sd) evaluated on the right half and vice versa.
    sd describes the absolute height after plane removal; AFM noise is added in quadrature."""
    from fimi import calibrate
    afm, asig, valid = calibrate.afm_on_grid(sample, field)
    m = valid & np.isfinite(h) & np.isfinite(sd)
    yy, xx = np.mgrid[0:h.shape[0], 0:h.shape[1]]
    c = np.median(xx[m])
    out = []
    for fa, sc in ((m & (xx < c), m & (xx >= c)), (m & (xx >= c), m & (xx < c))):
        X = np.stack([h[fa], np.ones(fa.sum()), xx[fa], yy[fa]], 1)
        coef, *_ = np.linalg.lstsq(X, afm[fa], rcond=None)
        full = coef[0] * h + coef[1] + coef[2] * xx + coef[3] * yy
        e = (afm - full)[sc]
        e = e - e.mean()
        s = np.sqrt((coef[0] * sd[sc]) ** 2 + np.nan_to_num(asig[sc]) ** 2)
        z = np.abs(e) / np.maximum(s, 1e-9)
        out.append({"cov68": float(np.mean(z < 1)), "cov95": float(np.mean(z < 2)), "rms_z": float(np.sqrt(np.mean(z ** 2))),
                    "median_sd_nm": float(1000 * np.median(coef[0] * sd[sc])), "rms_resid_nm": float(1000 * np.sqrt(np.mean(e ** 2)))})
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}


def figure(name, x, pred, h, sd, preds, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(22, 11))
    v = np.nanpercentile(np.abs(x[0]), 99)
    ax[0, 0].imshow(x[0], cmap="gray", vmin=-v, vmax=v); ax[0, 0].set_title("input: linear slope x")
    ax[0, 1].imshow(pred["slope_x"], cmap="gray", vmin=-v, vmax=v); ax[0, 1].set_title("network slope x")
    ax[0, 2].imshow(np.log10(pred["sigma_x"]), cmap="magma"); ax[0, 2].set_title("network log10 sigma(slope x)")
    cause = pred["cause_prob"].argmax(0) if "cause_prob" in pred else np.zeros_like(h)
    ax[0, 3].imshow(cause, cmap="tab10", vmin=0, vmax=9)
    ax[0, 3].set_title("predicted cause (0 none, 1 topo, 2 comp, 3 both)")
    for j, k in enumerate(("neural", "classical", "vendor")):
        a = preds[k] - np.nanmedian(preds[k])
        lo, hi = np.nanpercentile(a, [1, 99])
        ax[1, j].imshow(a, cmap="viridis", vmin=lo, vmax=hi); ax[1, j].set_title(f"{k} height (own units, before AFM gain fit)")
    ax[1, 3].imshow(sd * 1000, cmap="magma"); ax[1, 3].set_title("network height sd (nm, before gain fit)")
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle(name)
    fig.tight_layout(); fig.savefig(out_png, dpi=50); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(ROOT / "outputs/nn/runs/smoke/best.pt"))
    ap.add_argument("--label", default="PRELIMINARY (smoke-test model)")
    ap.add_argument("--out", default=str(ROOT / "outputs/nn/real"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-samples", type=int, default=16, help="posterior slope draws for the height uncertainty")
    ap.add_argument("--draws", type=int, default=12, help="registration-uncertainty draws in the scoring")
    ap.add_argument("--fields", default="all", help="comma list like brass/main,polymer/fine")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = pick_device(a.device)
    model, cfg, ck = load_checkpoint(a.ckpt, dev)
    inflate = float(ck.get("calibration", {}).get("height_sd_inflation", 1.0))
    fields = FIELDS if a.fields == "all" else [tuple(f.split("/")) for f in a.fields.split(",")]
    res = {"label": a.label, "checkpoint": str(a.ckpt), "checkpoint_step": int(ck.get("step", -1)),
           "height_sd_inflation": inflate, "scoring": "fimi.calibrate.score_heights (gain+plane, spatial hold-out, 4 folds)",
           "fields": {}}
    for sample, field in fields:
        t0 = time.time()
        name = f"{sample}_{field}"
        inp = real_field_inputs(sample, field)
        x, fd, px = inp["x"], inp["fd"], inp["pixel_um"]
        valid = x[5] > 0
        o = predict(model, x, dev, tile=512, overlap=64)
        pred = split_output(o)
        integ = integrate(pred, px, valid, n_samples=a.n_samples, inflate=inflate, rng=np.random.default_rng(0))
        h, sd = integ["height"], integ["height_sd"]
        for k, v in (("slope_x", pred["slope_x"]), ("slope_y", pred["slope_y"]), ("sigma_x", pred["sigma_x"]),
                     ("sigma_y", pred["sigma_y"]), ("height_um", h), ("height_sd_um", sd)):
            np.save(out / f"{name}_{k}.npy", np.asarray(v, np.float32))
        cl = inp["classical"]
        cl_leak = bsd.reconstruct(sample, field, fd=fd, leak_correction=True)
        preds = {"neural": np.where(valid, h, np.nan), "classical": cl.height, "classical_leak": cl_leak.height}
        if fd.vendor_height is not None:
            preds["vendor"] = np.asarray(fd.vendor_height, float)
        sc = score_all(preds, sample, field, a.draws)
        unc = uncertainty_check(np.where(valid, h, np.nan), sd, sample, field)
        figure(f"{name}  [{a.label}]", x, pred, h, sd, preds, out / f"{name}_maps.png")
        res["fields"][name] = {"pixel_um": px, "K_nom": inp["K_nom"], "score": sc, "neural_uncertainty_vs_afm": unc,
                               "seconds": time.time() - t0}
        line = ", ".join(f"{k} r {v['holdout']['r']:.3f} rmse {v['holdout']['rmse_nm']:.1f} nm" for k, v in sc["methods"].items())
        print(f"{name}: {line}; AFM floor {sc.get('afm_ceiling', {}).get('rmse_nm', float('nan')):.1f} nm "
              f"({time.time() - t0:.0f} s)", flush=True)
    (out / "eval_real.json").write_text(json.dumps(res, indent=1, default=float))
    print_table(res)
    return res


def print_table(res):
    print(f"\n{res['label']}  checkpoint {res['checkpoint']} (step {res['checkpoint_step']})")
    for name, f in res["fields"].items():
        sc = f["score"]
        bands = sc["bands"]
        print(f"\n{name}: n = {sc['n_pixels']} px; hold-out r / RMSE (nm) by band; AFM floor last")
        print("  method           all            " + "  ".join(f"{b:>14s}" for b in bands))
        for k, v in sc["methods"].items():
            h = v["holdout"]
            print(f"  {k:15s} {h['r']:.3f} / {h['rmse_nm']:6.1f}  " +
                  "  ".join(f"{h['band'][b]['r']:.3f} / {h['band'][b]['rmse_nm']:5.1f}" for b in bands))
        if "afm_ceiling" in sc:
            c = sc["afm_ceiling"]
            print(f"  {'AFM floor':15s} {c['r']:.3f} / {c['rmse_nm']:6.1f}  " +
                  "  ".join(f"{c['band'][b]['r']:.3f} / {c['band'][b]['rmse_nm']:5.1f}" for b in bands))
        u = f["neural_uncertainty_vs_afm"]
        print(f"  neural height sd vs AFM residual: cov68 {u['cov68']:.2f}, cov95 {u['cov95']:.2f} "
              f"(median sd {u['median_sd_nm']:.1f} nm, rms residual {u['rms_resid_nm']:.1f} nm)")


if __name__ == "__main__":
    main()
