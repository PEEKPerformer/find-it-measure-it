"""Synthetic data: deterministic sets, a preview gallery, and the sim-vs-real realism check.

    .venv/bin/python scripts/make_synth.py sets                 # outputs/sim/val_256.*, eval_512.* (no sponsor data)
    .venv/bin/python scripts/make_synth.py preview              # outputs/sim/preview_*.png        (no sponsor data)
    .venv/bin/python -I scripts/make_synth.py realism --tag r0  # reads data/: outputs/sim/realism_<tag>.json + figures

Realism check (reads the three real BSD fields, nothing is written outside outputs/sim/):
 1. Statistics that matter for reconstruction, computed identically on real fields and on
    simulated fields with the measured parameters of that field (presets in
    configs/sim_default.json 'measured'): radial power spectra of the pair differences (dipole
    modes) and of the four-quadrant sum (common mode), histograms, curl fraction by band of the
    linear slopes, correlation of the sum with the slope magnitude, noise and its correlations.
 2. Discriminators trained to tell real 64x64 patches of the network input (channels 0-4) from
    simulated ones, tested on held-out patches (real: a spatially separate column block of each
    field; sim: separate scenes). Accuracy 0.5 = indistinguishable. Two simulated populations:
    'calibrated' (presets) and 'training' (the domain-randomized training distribution). A
    per-channel CNN and a logistic regression on hand-crafted patch statistics show what the
    discriminator keys on.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "sim"


# ----------------------------------------------------------------------------- sets / preview

def cmd_sets(a):
    from fimi import sim
    from fimi.nn import data as D
    cfg = sim.load_config()
    t = time.time()
    v = D.ensure_set(OUT / "val_256", 64, 256, 12345, cfg)
    print(f"val_256: {v['x'].shape} ({time.time() - t:.0f} s)")
    t = time.time()
    e = D.ensure_set(OUT / "eval_512", a.eval_n, 512, 54321, cfg, with_afm=True, full=True)
    print(f"eval_512: {e['x'].shape} ({time.time() - t:.0f} s)")


def cmd_preview(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fimi import bsd, sim
    cfg = sim.load_config()
    for kind in sim.SCENE_KINDS:
        rng = np.random.default_rng(7)
        o = sim.simulate(rng, 384, cfg=cfg, kind=kind, with_se=True, with_eds=True, with_afm=True)
        qm = bsd.quadrant_model(o["quadrants"].astype(float))
        t = o["truth"]
        panels = [(o["quadrants"][0], "quadrant nw", "gray"), (qm.modes["common"], "sum (common mode)", "gray"),
                  (qm.modes["dipole_a"], "nw - ne", "gray"), (qm.modes["dipole_b"], "sw - se", "gray"),
                  (1000 * t["height"], "true height (nm)", "viridis"), (1000 * o["afm"]["height"], "simulated AFM (nm)", "viridis"),
                  (t["eta"], "composition yield eta", "magma"), (t["cause"], "cause 0 bg 1 topo 2 comp 3 both", "tab10"),
                  (o["se"], "SE", "gray"), (o["eds"]["B"], "EDS element B (counts)", "magma"),
                  (t["shadow"], "min shadow visibility", "gray"), (t["slope_x"], "true dh/dx", "RdBu_r")]
        fig, ax = plt.subplots(3, 4, figsize=(16, 12.5))
        for axx, (img, title, cm) in zip(ax.ravel(), panels):
            if cm == "tab10":
                axx.imshow(img, cmap=cm, vmin=0, vmax=9, interpolation="nearest")
            else:
                lo, hi = np.nanpercentile(img, [1, 99])
                axx.imshow(img, cmap=cm, vmin=lo, vmax=hi if hi > lo else lo + 1e-9)
            axx.set_title(title, fontsize=10); axx.set_xticks([]); axx.set_yticks([])
        P = o["params"]
        fig.suptitle(f"{kind}: pixel {o['meta']['pixel_um'] * 1000:.0f} nm, SNR {P['snr']:.0f}, rotation {P['rotation_deg']:.0f} deg, "
                     f"K_true/K_nom {P['K_true'] / P['K_nom']:.2f}, leak |w| {np.hypot(*P['leak_w']):.2f}, {len(t['features'])} features")
        fig.tight_layout()
        fig.savefig(OUT / f"preview_{kind}.png", dpi=70); plt.close(fig)
        print("wrote", OUT / f"preview_{kind}.png")


# ----------------------------------------------------------------------------- realism statistics

KBINS = np.geomspace(0.05, 20.0, 33)      # cycles/um


def _psd_binned(z, pixel_um):
    from fimi.afm import radial_psd
    k, c = radial_psd(z, pixel_um)
    idx = np.digitize(k, KBINS) - 1
    out = np.full(len(KBINS) - 1, np.nan)
    for b in range(len(KBINS) - 1):
        m = idx == b
        if m.any():
            out[b] = np.mean(c[m])
    return out


def field_stats(q, x, pixel_um, crop_rows=10):
    """Statistics of one field (real or simulated) from its quadrants q (4, H, W) and network input x."""
    from scipy import ndimage as ndi
    from fimi import bsd
    q = q[:, crop_rows:]; x = x[:, crop_rows:]
    qm = bsd.quadrant_model(q.astype(float))
    modes = {k: np.where(qm.bad, 0, v) for k, v in qm.modes.items()}
    st = {"psd_dipole": np.nanmean([_psd_binned(modes["dipole_a"], pixel_um), _psd_binned(modes["dipole_b"], pixel_um)], 0),
          "psd_common": _psd_binned(modes["common"], pixel_um),
          "psd_quad": _psd_binned(modes["quadrupole"], pixel_um)}
    st["hist_common_q"] = np.percentile(modes["common"], [0.5, 2, 10, 25, 50, 75, 90, 98, 99.5]).tolist()
    st["hist_dipole_q"] = np.percentile(np.r_[modes["dipole_a"].ravel(), modes["dipole_b"].ravel()], [0.5, 2, 10, 25, 50, 75, 90, 98, 99.5]).tolist()
    sx, sy = x[0].astype(float), x[1].astype(float)
    cb = bsd.curl_fraction_bands(sx, sy, pixel_um, [1e9, 8, 4, 2, 1, 0.5, 0.25, 0])
    st["curl_by_band"] = [c["curl_fraction"] for c in cb]
    smag = ndi.gaussian_filter(np.hypot(sx, sy), 2); com = ndi.gaussian_filter(modes["common"], 2)
    st["corr_sum_slopemag"] = float(np.corrcoef(com.ravel(), smag.ravel())[0, 1])
    st["mode_noise"] = {k: float(v) for k, v in qm.noise["mode"].items()}
    hp = modes["quadrupole"] - ndi.uniform_filter(modes["quadrupole"], 5)
    st["quad_lag1_x"] = float(np.corrcoef(hp[:, 1:].ravel(), hp[:, :-1].ravel())[0, 1])
    st["quad_lag1_y"] = float(np.corrcoef(hp[1:].ravel(), hp[:-1].ravel())[0, 1])
    hpq = [a - ndi.gaussian_filter(a, 2) for a in np.nan_to_num(q.astype(float))]
    c = np.corrcoef([h[10:-10, 10:-10].ravel() for h in hpq])
    st["quadrant_noise_corr"] = float(np.mean(c[np.triu_indices(4, 1)]))
    st["slope_rms_lin"] = float(np.sqrt(np.mean(sx ** 2 + sy ** 2)))
    from fimi.nn.features import quadrant_noise
    st["quadrant_noise_est"] = dict(zip(bsd.QUADRANTS, quadrant_noise(q.astype(float)).tolist()))
    st["lognoise_const"] = float(np.median((x[4] + x[3] / np.log(10))[x[5] > 0]))
    return st


# ----------------------------------------------------------------------------- discriminators

PATCH = 64


def patches(x, stride=32, cols=None, rows_from=10):
    """64x64 patches of channels 0-4 of a network input (skip patches touching invalid pixels).
    cols = (c0, c1): only patches fully inside that column range."""
    C, H, W = x.shape
    c0, c1 = cols or (0, W)
    out = []
    for r in range(rows_from, H - PATCH + 1, stride):
        for c in range(c0, c1 - PATCH + 1, stride):
            p = x[:, r:r + PATCH, c:c + PATCH]
            if p[5].min() > 0:
                out.append(p[:5])
    return np.stack(out).astype(np.float32) if out else np.zeros((0, 5, PATCH, PATCH), np.float32)


def hand_features(P):
    """Per-patch summary statistics (names, matrix) for the interpretable discriminator."""
    from scipy.stats import kurtosis
    names, cols = [], []
    chn = ["sx", "sy", "quad", "logc", "lognoise"]
    for c in range(5):
        a = P[:, c].astype(np.float64)
        hp = a - 0.25 * (np.roll(a, 1, 1) + np.roll(a, -1, 1) + np.roll(a, 1, 2) + np.roll(a, -1, 2))
        hp = hp[:, 2:-2, 2:-2]
        cols.append(a.reshape(len(a), -1).std(1)); names.append(f"{chn[c]}_std")
        if c == 4:
            cols.append(a.reshape(len(a), -1).mean(1)); names.append("lognoise_mean")
            continue
        cols.append(hp.reshape(len(a), -1).std(1)); names.append(f"{chn[c]}_hp_std")
        v = hp.reshape(len(a), -1)
        lx = (hp[:, :, 1:] * hp[:, :, :-1]).reshape(len(a), -1).mean(1) / (v.var(1) + 1e-12)
        ly = (hp[:, 1:] * hp[:, :-1]).reshape(len(a), -1).mean(1) / (v.var(1) + 1e-12)
        cols += [lx, ly]; names += [f"{chn[c]}_hp_lag1x", f"{chn[c]}_hp_lag1y"]
        cols.append(kurtosis(a.reshape(len(a), -1), 1)); names.append(f"{chn[c]}_kurt")
        lo = a - np.stack([np.roll(a, k, 2) for k in (-2, -1, 0, 1, 2)]).mean(0)
        cols.append(np.log((a.reshape(len(a), -1).var(1) + 1e-12) / (lo.reshape(len(a), -1).var(1) + 1e-12))); names.append(f"{chn[c]}_lowhigh")
    return names, np.stack(cols, 1)


def train_cnn(Xtr, ytr, Xte, yte, channels=None, epochs=8, seed=0):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    ch = list(range(Xtr.shape[1])) if channels is None else list(channels)
    net = nn.Sequential(nn.Conv2d(len(ch), 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt = torch.from_numpy(Xtr[:, ch]); yt = torch.from_numpy(ytr.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), 64):
            idx = perm[i:i + 64]
            loss = nn.functional.binary_cross_entropy_with_logits(net(Xt[idx])[:, 0], yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = torch.sigmoid(net(torch.from_numpy(Xte[:, ch]))[:, 0]).numpy()
    return p


def balanced_acc(y, p, thr=0.5):
    yh = p > thr
    return float(0.5 * (np.mean(yh[y == 1]) + np.mean(~yh[y == 0])))


def cmd_realism(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from fimi import bsd, sim
    from fimi.nn.features import sim_inputs
    from fimi.nn.realdata import FIELDS, PRESET, real_field_inputs
    cfg = sim.load_config(a.sim_config) if a.sim_config else sim.load_config()
    seeds = [int(v) for v in str(a.seeds).split(",")]
    res = {"tag": a.tag, "sim_config": a.sim_config or "configs/sim_default.json", "seeds": seeds,
           "n_sim_fields_per_preset": a.n_sim, "sim_field_size": a.size, "stats": {}, "discriminator": {}}
    real, simc = {}, {}
    t0 = time.time()
    for s, f in FIELDS:
        key = f"{s}_{f}"
        d = real_field_inputs(s, f)
        real[key] = {"x": d["x"], "q": d["fd"].quadrants, "px": d["pixel_um"]}
        res["stats"][key] = {"real": field_stats(d["fd"].quadrants, d["x"], d["pixel_um"])}
        sims = []
        for i in range(a.n_sim):
            o = sim.simulate(np.random.default_rng([7, i, len(key)]), a.size, cfg=cfg, preset=PRESET[(s, f)])
            xs = sim_inputs(o)
            sims.append({"x": xs, "q": o["quadrants"], "px": o["meta"]["pixel_um"], "kind": o["truth"]["kind"]})
        simc[key] = sims
        res["stats"][key]["sim"] = [field_stats(z["q"], z["x"], z["px"]) for z in sims]
        print(f"stats {key}: {time.time() - t0:.0f} s", flush=True)
    # ---- discriminator data
    Xr_tr, Xr_te, Xs_tr, Xs_te = [], [], [], []
    real_te_field = []
    for key, d in real.items():
        W = d["x"].shape[-1]
        tr = patches(d["x"], cols=(0, int(0.56 * W))); te = patches(d["x"], cols=(int(0.62 * W), W))
        Xr_tr.append(tr); Xr_te.append(te); real_te_field += [key] * len(te)
        n_tr_s = max(1, int(round(0.6 * len(simc[key]))))
        for j, z in enumerate(simc[key]):
            (Xs_tr if j < n_tr_s else Xs_te).append(patches(z["x"]))
    Xr_tr, Xr_te = np.concatenate(Xr_tr), np.concatenate(Xr_te)
    Xs_tr, Xs_te = np.concatenate(Xs_tr), np.concatenate(Xs_te)
    # ---- training distribution (domain randomized) patches, drawn once
    Xs2 = []
    for i in range(a.n_train_dist):
        o = sim.simulate(np.random.default_rng([11, i]), 256, cfg=cfg)
        Xs2.append(patches(sim_inputs(o), stride=64))
    Xs2 = np.concatenate(Xs2)
    # ---- discriminators, one set per seed (the seed sets the patch balancing and the CNN
    # initialization/order; the real column split and the simulated field split are fixed).
    # Seed 0 with --full-channels reproduces the single-seed procedure of rounds r0-r3.
    per_seed = []
    for sd in seeds:
        dcal, dtr = _discriminators(Xr_tr, Xr_te, Xs_tr, Xs_te, np.asarray(real_te_field), Xs2, sd, a.full_channels,
                                    list(real), LogisticRegression, StandardScaler, roc_auc_score)
        per_seed.append({"seed": sd, "calibrated": dcal, "training_distribution": dtr})
        print(f"seed {sd}: calibrated CNN {dcal['cnn_acc']:.3f} (without lognoise {dcal['cnn_acc_without_lognoise']:.3f}, "
              f"lognoise only {dcal['cnn_acc_single_channel']['lognoise']:.3f}, logreg {dcal['logreg_acc']:.3f}); "
              f"training-distribution CNN {dtr['cnn_acc']:.3f}", flush=True)
    res["discriminator"] = dict(per_seed[0])
    res["discriminator_seeds"] = per_seed
    keys = [("calibrated", "cnn_acc"), ("calibrated", "cnn_auc"), ("calibrated", "cnn_acc_without_lognoise"),
            ("calibrated", "logreg_acc"), ("training_distribution", "cnn_acc"), ("training_distribution", "cnn_auc")]
    summ = {}
    for grp, k in keys:
        v = np.array([d[grp][k] for d in per_seed])
        summ[f"{grp}.{k}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}
    v = np.array([d["calibrated"]["cnn_acc_single_channel"]["lognoise"] for d in per_seed])
    summ["calibrated.cnn_acc_lognoise_only"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}
    res["discriminator_summary"] = summ
    print("summary:", json.dumps({k: round(v["mean"], 3) for k, v in summ.items()}), flush=True)
    # ---- figures
    _realism_figures(res, real, simc, a.tag, plt)
    (OUT / f"realism_{a.tag}.json").write_text(json.dumps(_jsonable(res), indent=1))
    print("wrote", OUT / f"realism_{a.tag}.json", f"({time.time() - t0:.0f} s)")


def _discriminators(Xr_tr, Xr_te, Xs_tr, Xs_te, real_te_field, Xs2, seed, full_channels, field_keys,
                    LogisticRegression, StandardScaler, roc_auc_score):
    rng = np.random.default_rng(seed)

    def bal(Xr, Xs):
        n = min(len(Xr), len(Xs))
        ir = rng.choice(len(Xr), n, replace=False); is_ = rng.choice(len(Xs), n, replace=False)
        return np.concatenate([Xr[ir], Xs[is_]]), np.r_[np.ones(n), np.zeros(n)], ir
    Xtr, ytr, _ = bal(Xr_tr, Xs_tr); Xte, yte, ir_te = bal(Xr_te, Xs_te)
    rtf = real_te_field[ir_te]
    p = train_cnn(Xtr, ytr, Xte, yte, seed=seed)
    dc = {"n_train": int(len(ytr)), "n_test": int(len(yte)), "cnn_acc": balanced_acc(yte, p), "cnn_auc": float(roc_auc_score(yte, p)),
          "real_recall_by_field": {k: float(np.mean(p[:len(yte) // 2][rtf == k] > 0.5)) for k in field_keys},
          "sim_recall": float(np.mean(p[len(yte) // 2:] < 0.5))}
    chn = ["sx_lin", "sy_lin", "quad", "logc", "lognoise"]
    dc["cnn_acc_single_channel"] = {chn[c]: balanced_acc(yte, train_cnn(Xtr, ytr, Xte, yte, channels=[c], seed=seed))
                                    for c in (range(5) if full_channels else [4])}
    dc["cnn_acc_without_lognoise"] = balanced_acc(yte, train_cnn(Xtr, ytr, Xte, yte, channels=[0, 1, 2, 3], seed=seed))
    names, Ftr = hand_features(Xtr); _, Fte = hand_features(Xte)
    sc = StandardScaler().fit(Ftr)
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Ftr), ytr)
    pl = lr.predict_proba(sc.transform(Fte))[:, 1]
    dc["logreg_acc"] = balanced_acc(yte, pl)
    single = []
    for j, nm in enumerate(names):
        thr_c = np.median(Ftr[:, j])
        acc_tr = balanced_acc(ytr, (Ftr[:, j] > thr_c).astype(float))
        sgn = 1 if acc_tr >= 0.5 else -1
        acc = balanced_acc(yte, ((sgn * (Fte[:, j] - thr_c)) > 0).astype(float))
        single.append((nm, acc, float(np.median(Fte[yte == 1, j])), float(np.median(Fte[yte == 0, j]))))
    single.sort(key=lambda t: -t[1])
    dc["top_single_features"] = [{"feature": n, "test_acc": acc, "median_real": mr, "median_sim": ms} for n, acc, mr, ms in single[:10]]
    half = len(Xs2) // 2
    Xtr2, ytr2, _ = bal(Xr_tr, Xs2[:half]); Xte2, yte2, _ = bal(Xr_te, Xs2[half:])
    p2 = train_cnn(Xtr2, ytr2, Xte2, yte2, seed=seed)
    names2, F2tr = hand_features(Xtr2); _, F2te = hand_features(Xte2)
    single2 = []
    for j, nm in enumerate(names2):
        thr_c = np.median(F2tr[:, j]); sgn = 1 if balanced_acc(ytr2, (F2tr[:, j] > thr_c).astype(float)) >= 0.5 else -1
        single2.append((nm, balanced_acc(yte2, ((sgn * (F2te[:, j] - thr_c)) > 0).astype(float))))
    single2.sort(key=lambda t: -t[1])
    dtr = {"n_train": int(len(ytr2)), "n_test": int(len(yte2)), "cnn_acc": balanced_acc(yte2, p2), "cnn_auc": float(roc_auc_score(yte2, p2)),
           "real_recall": float(np.mean(p2[:len(yte2) // 2] > 0.5)),
           "top_single_features": [{"feature": n, "test_acc": v} for n, v in single2[:8]]}
    return dc, dtr


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [None if not np.isfinite(v) else float(v) for v in o.ravel()]
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    return o


def _realism_figures(res, real, simc, tag, plt):
    from fimi import bsd
    kc = np.sqrt(KBINS[1:] * KBINS[:-1])
    keys = list(real)
    fig, ax = plt.subplots(len(keys), 4, figsize=(20, 4.2 * len(keys)))
    for i, key in enumerate(keys):
        st = res["stats"][key]
        for j, (nm, title) in enumerate((("psd_dipole", "PSD pair differences"), ("psd_common", "PSD sum (common)"), ("psd_quad", "PSD quadrupole"))):
            sims = np.array([s[nm] for s in st["sim"]])
            ax[i, j].loglog(kc, st["real"][nm], "k-", lw=2, label="real")
            ax[i, j].fill_between(kc, np.nanmin(sims, 0), np.nanmax(sims, 0), color="C1", alpha=0.35, label="sim (calibrated), range")
            ax[i, j].loglog(kc, np.nanmedian(sims, 0), color="C1")
            ax[i, j].set_title(f"{key}: {title}", fontsize=10); ax[i, j].set_xlabel("spatial frequency (cycles/um)")
            if j == 0:
                ax[i, j].legend(fontsize=8)
        sims = np.array([s["curl_by_band"] for s in st["sim"]])
        bands = [">8", "4-8", "2-4", "1-2", "0.5-1", "0.25-0.5", "<0.25"]
        ax[i, 3].plot(bands, st["real"]["curl_by_band"], "k-o", label="real")
        ax[i, 3].fill_between(bands, sims.min(0), sims.max(0), color="C1", alpha=0.35, label="sim range")
        ax[i, 3].set_ylim(0, 0.6); ax[i, 3].set_title(f"{key}: curl fraction by band (um); corr(sum,|s|) real {st['real']['corr_sum_slopemag']:.2f} "
                                                      f"sim {np.median([s['corr_sum_slopemag'] for s in st['sim']]):.2f}", fontsize=9)
        ax[i, 3].tick_params(axis="x", labelsize=8)
    fig.tight_layout(); fig.savefig(OUT / f"realism_{tag}_spectra.png", dpi=70); plt.close(fig)
    # side-by-side images: real crop vs one calibrated sim crop (same size)
    fig, ax = plt.subplots(len(keys), 6, figsize=(24, 4.2 * len(keys)))
    for i, key in enumerate(keys):
        for j, (src, lab) in enumerate(((real[key], "real"), (simc[key][0], "sim"))):
            qm = bsd.quadrant_model(src["q"][:, 10:410, 100:500].astype(float))
            for k, (img, nm) in enumerate(((qm.modes["common"], "sum"), (qm.modes["dipole_a"], "nw-ne"), (qm.modes["dipole_b"], "sw-se"))):
                lo, hi = np.percentile(img, [1, 99])
                ax[i, 3 * j + k].imshow(img, cmap="gray", vmin=lo, vmax=hi)
                ax[i, 3 * j + k].set_title(f"{key} {lab}: {nm}", fontsize=9); ax[i, 3 * j + k].axis("off")
    fig.tight_layout(); fig.savefig(OUT / f"realism_{tag}_images.png", dpi=60); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("sets"); p.add_argument("--eval-n", type=int, default=30)
    sp.add_parser("preview")
    p = sp.add_parser("realism"); p.add_argument("--tag", default="r0"); p.add_argument("--n-sim", type=int, default=5)
    p.add_argument("--sim-config", default=None, help="simulator config (default configs/sim_default.json)")
    p.add_argument("--seeds", default="0", help="comma-separated discriminator seeds (patch balancing + CNN init)")
    p.add_argument("--no-full-channels", dest="full_channels", action="store_false",
                   help="single-channel CNNs for lognoise only (faster)")
    p.add_argument("--size", type=int, default=1000); p.add_argument("--n-train-dist", type=int, default=240)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    {"sets": cmd_sets, "preview": cmd_preview, "realism": cmd_realism}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
