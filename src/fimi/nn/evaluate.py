"""Synthetic benchmark: the network vs the classical fimi.bsd reconstruction and an oracle-gain
linear model, evaluated identically on held-out simulated scenes (`outputs/sim/eval_512`).

Methods
  nn                 U-Net slopes; weighted Poisson integration with inverse predicted variance
  classical_data     fimi.bsd.reconstruct defaults (data-fitted geometry, validity weights), gain 1/K_nom
  classical_leak     same + leak correction
  classical_known    same with the (estimated) detector azimuths instead of the data fit
  oracle_linear      the linear estimator with every nuisance known: true offsets, quadrant gains,
                     azimuths and small-slope sensitivity (gain 1/K_true), Poisson integration with
                     unit weights on valid pixels
All slopes are compared after removing their mean (a field-mean tilt is unobservable), heights
after removing a plane. 'vs_afm' scores against the simulated AFM measurement with the same
gain+plane, spatial-half hold-out protocol used on real data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fimi import bsd, sim
from fimi.nn import data as D
from fimi.nn import metrics as MT
from fimi.nn.infer import integrate, load_checkpoint, pick_device, predict, split_output

ROOT = Path(__file__).resolve().parents[3]
METHODS = ("nn", "classical_data", "classical_leak", "classical_known", "oracle_linear")


def _classical(q, px, K_nom, az_est, offset):
    fd = bsd.FieldData("sim", "sim", q.astype(np.float64), None, None, None, (px, px), None)
    out = {}
    for name, kw in (("classical_data", {}), ("classical_leak", {"leak_correction": True}), ("classical_known", {"geometry": az_est})):
        r = bsd.reconstruct("sim", "sim", fd=fd, gain=1.0 / K_nom, offset=offset, **kw)
        out[name] = {"slope_x": np.nan_to_num(r.slope_x), "slope_y": np.nan_to_num(r.slope_y), "height": np.nan_to_num(r.height),
                     "hard_invalid": ~r.valid}
    return out


def _oracle_linear(q, px, true, target, valid):
    offs = np.array([true["offsets"][k] for k in bsd.QUADRANTS]); g = np.array([true["gains"][k] for k in bsd.QUADRANTS])
    qf = np.where(np.isfinite(q), q, np.nan)
    norm = (qf - offs[:, None, None]) / g[:, None, None]
    norm = np.where(np.isfinite(norm), norm, np.nanmedian(norm))
    m = norm.mean(0)
    r = norm / np.where(m > 0.02, m, 0.02) - 1            # same clamp as the network input (dark pit floors)
    M = bsd.geometry_from_azimuths(true["azimuth_deg"], "custom").M
    s = np.clip(np.tensordot(M, r, axes=1), -8 * true["K_true"], 8 * true["K_true"])
    s = s - s[:, valid].mean(1)[:, None, None]
    gain = 1.0 / float(true["K_true"])
    sx, sy = gain * s
    h = bsd.integrate_poisson(np.where(valid, sx, np.nan), np.where(valid, sy, np.nan), valid.astype(float), px, px,
                              x0=bsd.integrate_frankot_chellappa(sx, sy, px, px))
    return {"slope_x": sx, "slope_y": sy, "height": h, "oracle_gain": gain}


def benchmark(ckpt_path, n: int = 30, size: int = 512, seed: int = 54321, device="auto", n_samples: int = 8,
              out_dir: str | Path | None = None, set_path: str | Path | None = None) -> dict:
    device = pick_device(device)
    model, cfg, ck = load_checkpoint(ckpt_path, device)
    sim_cfg = sim.load_config(ROOT / cfg["sim_config"])
    es = D.ensure_set(Path(set_path) if set_path else ROOT / "outputs" / "sim" / f"eval_{size}", n, size, seed, sim_cfg, with_afm=True, full=True)
    inflate = float(ck.get("calibration", {}).get("height_sd_inflation", 1.0))
    out_dir = Path(out_dir) if out_dir else Path(ckpt_path).parent
    per_scene = []
    rel = {"slope": ([], []), "height": ([], [])}
    examples = []
    for i in range(es["x"].shape[0]):
        meta = es["metas"][i]; m = meta["meta"]; true = meta["true"]
        px = float(m["pixel_um"]); valid = es["valid"][i] > 0
        q = es["quadrants"][i]
        target = es["slope"][i].astype(np.float64)
        ht = es["height"][i].astype(np.float64)
        afm_h = es["afm"][i].astype(np.float64)
        masks = MT.masks_for(es, i)
        preds = {}
        o = predict(model, es["x"][i], device)
        p = split_output(o)
        r = integrate(p, px, valid, n_samples=n_samples, inflate=inflate, rng=np.random.default_rng(i))
        preds["nn"] = {"slope_x": p["slope_x"], "slope_y": p["slope_y"], "height": r["height"],
                       "sigma_x": p["sigma_x"], "sigma_y": p["sigma_y"], "height_sd": r["height_sd"]}
        preds.update(_classical(q, px, m["K_nom"], m["azimuth_deg_est"], m["offset_nominal"]))
        preds["oracle_linear"] = _oracle_linear(q, px, true, target, valid)
        h_true0 = MT.remove_plane(ht, valid)
        rec = {"index": i, "kind": meta["kind"], "pixel_um": px, "snr": true["snr"], "height_rms_true_nm": float(1000 * np.nanstd(h_true0[valid])),
               "slope_rms_true": float(np.sqrt(np.mean(target[:, valid] ** 2))), "methods": {}}
        for name, pr in preds.items():
            s = np.stack([pr["slope_x"], pr["slope_y"]])
            s = s - s[:, valid].mean(1)[:, None, None]
            e = s - target
            mrec = {"slope_rmse": float(np.sqrt(np.mean(e[:, valid] ** 2)))}
            for mk, mm in masks.items():
                if mk != "all" and mm.sum() >= 20:
                    mrec[f"slope_rmse_{mk}"] = float(np.sqrt(np.mean(e[:, mm] ** 2)))
            eh = MT.remove_plane(pr["height"] - ht, valid)
            mrec["height_rmse_nm"] = float(1000 * np.sqrt(np.nanmean(eh[valid] ** 2)))
            mrec["height_bands"] = MT.band_errors(np.nan_to_num(MT.remove_plane(pr["height"], valid)), np.nan_to_num(h_true0), valid, px)
            ha = MT.holdout_score(pr["height"], afm_h, valid, px)
            mrec["vs_afm_holdout_rmse_nm"] = 1000 * ha["rmse"]; mrec["vs_afm_gain"] = ha["gains"]
            mrec["vs_afm_bands"] = [{**b, "rms_err": 1000 * b["rms_err"], "rms_ref": 1000 * b["rms_ref"]} for b in ha["bands"]]
            if name == "nn":
                sig = np.stack([pr["sigma_x"], pr["sigma_y"]])
                mrec["slope_coverage"] = MT.coverage(e[:, valid], sig[:, valid])
                mrec["height_coverage"] = MT.coverage(eh, pr["height_sd"], valid)
                rel["slope"][0].append(e[:, valid].ravel()[::7]); rel["slope"][1].append(sig[:, valid].ravel()[::7])
                rel["height"][0].append(eh[valid].ravel()[::7]); rel["height"][1].append(pr["height_sd"][valid].ravel()[::7])
            if name == "oracle_linear":
                mrec["oracle_gain_over_1_over_Knom"] = pr["oracle_gain"] * m["K_nom"]     # = K_nom / K_true
            rec["methods"][name] = mrec
        per_scene.append(rec)
        if len(examples) < 3 and meta["kind"] in ("metal", "polymer", "composite") and meta["kind"] not in [x[0] for x in examples]:
            examples.append((meta["kind"], i, {k: preds[k]["height"] for k in ("nn", "classical_data", "oracle_linear")}, ht, valid,
                             preds["nn"]["height_sd"], px))
        print(f"scene {i} {meta['kind']}: " + ", ".join(f"{k} {v['height_rmse_nm']:.1f}" for k, v in rec["methods"].items()) + " nm", flush=True)
    summary = _summarize(per_scene)
    se, ss = np.concatenate(rel["slope"][0]), np.concatenate(rel["slope"][1])
    he, hs = np.concatenate(rel["height"][0]), np.concatenate(rel["height"][1])
    summary["nn_reliability_slope"] = MT.reliability(se, ss)
    summary["nn_reliability_height_um"] = MT.reliability(he, hs)
    summary["nn_coverage_slope_pooled"] = MT.coverage(se, ss)
    summary["nn_coverage_height_pooled"] = MT.coverage(he, hs)
    summary["height_sd_inflation_used"] = inflate
    summary["checkpoint"] = str(ckpt_path); summary["eval_set"] = {"n": int(es["x"].shape[0]), "size": int(es["x"].shape[-1]), "seed": seed}
    res = {"summary": summary, "per_scene": per_scene}
    (out_dir / "sim_eval.json").write_text(json.dumps(res, indent=1, default=float))
    _figures(summary, examples, out_dir)
    return res


def _summarize(per_scene):
    s = {"n_scenes": len(per_scene), "methods": {}}
    kinds = sorted({r["kind"] for r in per_scene})
    for mname in METHODS:
        rows = [r["methods"][mname] for r in per_scene]
        d = {}
        for key in ("slope_rmse", "height_rmse_nm", "vs_afm_holdout_rmse_nm", "slope_rmse_pit", "slope_rmse_shadow",
                    "slope_rmse_comp_edge", "slope_rmse_comp_only_edge"):
            v = [r[key] for r in rows if key in r]
            if v:
                d[key] = {"mean": float(np.mean(v)), "median": float(np.median(v)), "n": len(v)}
        d["height_bands_rms_err_nm_median"] = {b: float(np.median([1000 * r["height_bands"][j]["rms_err"] for r in rows]))
                                               for j, b in enumerate(MT.BAND_NAMES)}
        d["height_bands_corr_median"] = {b: float(np.nanmedian([r["height_bands"][j]["corr"] for r in rows])) for j, b in enumerate(MT.BAND_NAMES)}
        d["vs_afm_bands_corr_median"] = {b: float(np.nanmedian([r["vs_afm_bands"][j]["corr"] for r in rows])) for j, b in enumerate(MT.BAND_NAMES)}
        d["by_kind_height_rmse_nm_median"] = {k: float(np.median([r["methods"][mname]["height_rmse_nm"] for r in per_scene if r["kind"] == k])) for k in kinds}
        d["by_kind_slope_rmse_median"] = {k: float(np.median([r["methods"][mname]["slope_rmse"] for r in per_scene if r["kind"] == k])) for k in kinds}
        s["methods"][mname] = d
    nn_wins = [r["methods"]["nn"]["height_rmse_nm"] < r["methods"]["classical_data"]["height_rmse_nm"] for r in per_scene]
    s["nn_beats_classical_data_height_fraction"] = float(np.mean(nn_wins))
    s["nn_slope_coverage_median"] = {k: float(np.median([r["methods"]["nn"]["slope_coverage"][k] for r in per_scene])) for k in ("cov68", "cov95")}
    s["nn_height_coverage_median"] = {k: float(np.median([r["methods"]["nn"]["height_coverage"][k] for r in per_scene])) for k in ("cov68", "cov95")}
    s["oracle_gain_ratio_median"] = float(np.median([r["methods"]["oracle_linear"]["oracle_gain_over_1_over_Knom"] for r in per_scene]))
    return s


def _figures(summary, examples, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for j, (key, lab) in enumerate((("nn_reliability_slope", "slope"), ("nn_reliability_height_um", "height (um)"))):
        r = summary[key]
        ax[j].loglog(r["sigma_pred"], r["rmse_obs"], "o-", label="network")
        lim = [min(r["sigma_pred"] + r["rmse_obs"]), max(r["sigma_pred"] + r["rmse_obs"])]
        ax[j].plot(lim, lim, "k--", label="ideal"); ax[j].set_xlabel(f"predicted sigma, {lab}"); ax[j].set_ylabel("observed rms error")
        ax[j].set_title(f"reliability: {lab}"); ax[j].legend()
    names = list(summary["methods"])
    bands = MT.BAND_NAMES
    w = 0.8 / len(names)
    for k, nm in enumerate(names):
        v = [summary["methods"][nm]["height_bands_rms_err_nm_median"][b] for b in bands]
        ax[2].bar(np.arange(len(bands)) + k * w, v, w, label=nm)
    ax[2].set_xticks(np.arange(len(bands)) + 0.4 - w / 2); ax[2].set_xticklabels([f"{b} um" for b in bands])
    ax[2].set_yscale("log"); ax[2].set_ylabel("median band rms height error (nm)"); ax[2].legend(fontsize=8)
    ax[2].set_title("height error by wavelength band (synthetic)")
    fig.tight_layout(); fig.savefig(out_dir / "sim_eval_summary.png", dpi=80); plt.close(fig)
    if examples:
        fig, ax = plt.subplots(len(examples), 6, figsize=(24, 4.2 * len(examples)), squeeze=False)
        for i, (kind, idx, hs, ht, valid, sd, px) in enumerate(examples):
            h0 = MT.remove_plane(ht, valid) * 1000
            lo, hi = np.nanpercentile(h0, [1, 99])
            ax[i, 0].imshow(h0, vmin=lo, vmax=hi); ax[i, 0].set_title(f"{kind} #{idx}: true height (nm)")
            for j, nm in enumerate(("nn", "classical_data", "oracle_linear")):
                hp = MT.remove_plane(hs[nm], valid) * 1000
                ax[i, j + 1].imshow(hp, vmin=lo, vmax=hi); ax[i, j + 1].set_title(f"{nm}: rmse {np.sqrt(np.nanmean((hp - h0) ** 2)):.1f} nm")
            err = MT.remove_plane(hs["nn"] - ht, valid) * 1000
            e = np.nanpercentile(np.abs(err), 99)
            ax[i, 4].imshow(err, cmap="RdBu_r", vmin=-e, vmax=e); ax[i, 4].set_title("nn error (nm)")
            ax[i, 5].imshow(sd * 1000, vmin=0, vmax=e); ax[i, 5].set_title("nn predicted height sd (nm)")
            for a in ax[i]:
                a.axis("off")
        fig.tight_layout(); fig.savefig(out_dir / "sim_eval_examples.png", dpi=60); plt.close(fig)
