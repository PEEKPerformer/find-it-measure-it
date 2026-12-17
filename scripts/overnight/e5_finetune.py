"""E5: few-shot real-data adaptation of the reconstruction network with sparse AFM supervision.

    .venv/bin/python -I scripts/overnight/e5_finetune.py --ckpt outputs/nn/runs/full_s0/best.pt --base full_s0 \
        --mode within|lofo [--steps 400] [--lr 2e-5] [--tag e5a]

Supervision: AFM slopes on the BSD grid, from the AFM height low-passed at 0.5 um (normalized
convolution over the TRAINING pixels only, so no AFM outside them enters a target), in the region
used for training. Loss per crop: 1 - corr(pred slopes, AFM slopes) over the training pixels, both
low-passed at 0.5 um and with the crop-mean slope removed (scale-free: the scoring refits the gain),
plus 0.05 x MSE between the adapted and the frozen base model's log-variances (keeps the
integration weights). Crops of 256 px are taken anywhere around the training pixels (BSD inputs are
used everywhere; AFM only on the training pixels). Random flips with the detector-consistent input
transformation. Early stopping on a held-back strip of the training region (the outer 25 % of each
training quadrant's columns), evaluated every 25 steps.

within : for each field and each SELECT fold (fit quadrant -> scored quadrant) train on the fit
         quadrant (minus its strip); the adapted model predicts the whole field and the fold is scored
         on the other quadrant (gain + plane from the fit quadrant).
lofo   : for each field, train on the other two fields' SELECT (both quadrants, minus strips); score
         on this field's SELECT folds as usual.
select_all : (FINAL only, for a selected `within` configuration) per field, train on both SELECT
         quadrants of the same field (minus strips) and save the whole-field prediction as
         preds/<tag>__select_all; nothing is scored (SELECT would be in-sample; REPORT is scored by final.py).
The number of AFM pixels and AFM scan lines used for training is recorded in the ledger.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402
import nnutil as N  # noqa: E402
import perfold as PF  # noqa: E402
import protocol as P  # noqa: E402
from fimi import calibrate as C  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

CROP = 256
LP_UM = 0.5


def strip_split(qmask, cut_col, frac=0.25):
    """Training part and held-back strip (outer `frac` of the quadrant's columns, away from the cut)."""
    cc = np.nonzero(qmask.any(0))[0]
    lo, hi = cc.min(), cc.max()
    w = int(round((hi - lo + 1) * frac))
    xx = np.arange(qmask.shape[1])[None, :]
    if (lo + hi) / 2 < cut_col:       # quadrant left of the cut: outer side is the left edge
        strip = qmask & (xx < lo + w)
    else:
        strip = qmask & (xx > hi - w)
    return qmask & ~strip, strip


def afm_targets(sample, field, region_mask):
    """AFM slopes (dh/dx, dh/dy) on the BSD grid from AFM low-passed at LP_UM over region_mask & valid only."""
    afm, _, valid = C.afm_on_grid(sample, field)
    sel = P.region_mask(sample, field, "select")
    assert not (region_mask & ~sel).any(), "training pixels must lie in SELECT"
    m = region_mask & valid
    px = C.pixel_um(sample, field)
    h = C.lowpass(np.where(m, afm, 0.0), m, C.SIGMA_PER_WAVELENGTH * LP_UM / px)
    gy, gx = np.gradient(np.where(m, h, np.nan), px)
    mm = ndi.binary_erosion(m, iterations=2) & np.isfinite(gx) & np.isfinite(gy)
    rows = C.afm_row_map(sample, field)
    n_lines = int(np.unique(np.round(rows[mm])).size) if mm.any() else 0
    return np.stack([np.where(mm, gx, 0), np.where(mm, gy, 0)]).astype(np.float32), mm, {"afm_px": int(mm.sum()), "afm_lines": n_lines}


def gauss_kernel(sigma_px):
    r = int(np.ceil(3 * sigma_px))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma_px) ** 2)
    return torch.tensor(k / k.sum(), dtype=torch.float32)


def blur(t, k):
    """Separable Gaussian blur of (B, C, H, W), reflect padding."""
    r = (k.numel() - 1) // 2
    C_ = t.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(C_, 1, 1, 1).to(t.device)
    ky = k.view(1, 1, -1, 1).repeat(C_, 1, 1, 1).to(t.device)
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="reflect"), kx, groups=C_)
    return F.conv2d(F.pad(t, (0, 0, r, r), mode="reflect"), ky, groups=C_)


def corr_loss(pred, targ, mask, k):
    """1 - corr over masked pixels of the low-passed, crop-mean-removed slope fields (pooled x and y)."""
    p = blur(pred, k)
    m = mask[:, None].expand_as(p)
    n = m.sum((2, 3), keepdim=True).clamp_min(1)
    pm = (p * m).sum((2, 3), keepdim=True) / n
    tm = (targ * m).sum((2, 3), keepdim=True) / n
    pc = (p - pm) * m; tc = (targ - tm) * m
    num = (pc * tc).sum((1, 2, 3)); den = torch.sqrt((pc ** 2).sum((1, 2, 3)) * (tc ** 2).sum((1, 2, 3))).clamp_min(1e-12)
    return (1 - num / den).mean()


class FieldData:
    def __init__(self, sample, field, train_mask, val_mask):
        inp = N.field_inputs(sample, field)
        self.x = inp["x"]; self.az = inp["azimuth_deg"]; self.pairs = inp["pairs"]
        self.px = inp["pixel_um"]
        self.t_tr, self.m_tr, self.info_tr = afm_targets(sample, field, train_mask)
        self.t_va, self.m_va, self.info_va = afm_targets(sample, field, val_mask)
        self.k = gauss_kernel(C.SIGMA_PER_WAVELENGTH * LP_UM / self.px)
        self.key = P.fkey(sample, field)

    def crop_around(self, mask, rng):
        rr, cc = np.nonzero(mask)
        i = rng.integers(rr.size)
        H, W = mask.shape
        y0 = int(np.clip(rr[i] - rng.integers(CROP // 4, 3 * CROP // 4), 0, H - CROP))
        x0 = int(np.clip(cc[i] - rng.integers(CROP // 4, 3 * CROP // 4), 0, W - CROP))
        return y0, x0

    def window(self, mask):
        """One window covering the bounding box of mask (padded), for validation."""
        rr, cc = np.nonzero(mask)
        pad = 48
        y0, y1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, mask.shape[0])
        x0, x1 = max(cc.min() - pad, 0), min(cc.max() + pad + 1, mask.shape[1])
        return slice(y0, y1), slice(x0, x1)


def sample_batch(fds, rng, bs, device):
    xs, ts, ms = [], [], []
    for _ in range(bs):
        fd = fds[rng.integers(len(fds))]
        y0, x0 = fd.crop_around(fd.m_tr, rng)
        sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        x = fd.x[(slice(None),) + sl]; t = fd.t_tr[(slice(None),) + sl]; m = fd.m_tr[sl]
        nm = ("id", "fx", "fy", "r180")[rng.integers(4)]
        if nm != "id":
            ops, A, sign = N.dihedral(nm, fd.az, fd.pairs)
            x = N.transform_input(x, ops, A, sign)
            t2 = N._apply_ops(t, ops); tt = np.tensordot(A, t2, 1); t = tt.astype(np.float32)
            m = N._apply_ops(m, ops)
        xs.append(x); ts.append(t); ms.append(m.astype(np.float32))
    return (torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.ascontiguousarray(np.stack(ts))).to(device),
            torch.from_numpy(np.ascontiguousarray(np.stack(ms))).to(device))


@torch.no_grad()
def val_loss(model, fds, device):
    model.eval()
    ls = []
    for fd in fds:
        if not fd.m_va.any():
            continue
        sy, sx = fd.window(fd.m_va)
        x = torch.from_numpy(np.ascontiguousarray(fd.x[:, sy, sx]))[None].to(device)
        o = model(x)
        t = torch.from_numpy(np.ascontiguousarray(fd.t_va[:, sy, sx]))[None].to(device)
        m = torch.from_numpy(np.ascontiguousarray(fd.m_va[sy, sx]).astype(np.float32))[None].to(device)
        ls.append(float(corr_loss(o[:, :2], t, m, fd.k.to(device))))
    model.train()
    return float(np.mean(ls))


def finetune(base_model, fds, device, steps=400, lr=2e-5, bs=4, seed=0, log=print, eval_every=25, patience=4, decoder_only=False):
    model = copy.deepcopy(base_model).to(device).train()
    frozen = base_model.eval()
    params = [p for n, p in model.named_parameters() if (not decoder_only) or n.startswith(("up.", "head."))]
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(seed)
    best = (val_loss(model, fds, device), 0, copy.deepcopy(model.state_dict()))
    hist = [(0, best[0])]
    bad = 0
    t0 = time.time()
    for step in range(1, steps + 1):
        x, t, m = sample_batch(fds, rng, bs, device)
        o = model(x)
        with torch.no_grad():
            ob = frozen(x)
        k = fds[0].k.to(device)
        loss = corr_loss(o[:, :2], t, m, k) + 0.05 * F.mse_loss(o[:, 2:4], ob[:, 2:4])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % eval_every == 0:
            v = val_loss(model, fds, device)
            hist.append((step, v))
            if v < best[0] - 1e-4:
                best = (v, step, copy.deepcopy(model.state_dict())); bad = 0
            else:
                bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best[2]); model.eval()
    log(f"    finetune: best val {best[0]:.4f} at step {best[1]} (start {hist[0][1]:.4f}), {step} steps, {time.time() - t0:.0f} s")
    return model, {"best_val": best[0], "best_step": best[1], "start_val": hist[0][1], "history": hist, "steps_run": step}


def predict_field(model, sample, field, meta, device, n_samples=8, tile=1024, overlap=128, tta="none"):
    inp = N.field_inputs(sample, field)
    x = inp["x"]; valid = x[5] > 0
    o = N.run_model(model, x, tta=tta, device=device, tile=tile, overlap=overlap, azimuth_deg=inp["azimuth_deg"], pairs=inp["pairs"])
    pred, integ = N.integrate_pred(o, inp["pixel_um"], valid, inflate=meta["inflate"], n_samples=n_samples)
    return np.where(valid, integ["height"], np.nan), np.where(valid, integ["height_sd"], np.nan)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", required=True, help="ledger name of the base network")
    ap.add_argument("--mode", choices=["within", "lofo", "select_all"], required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--decoder-only", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--tta", default="none")
    a = ap.parse_args(argv)
    tag = a.tag or f"e5_{a.mode}[{a.base}]"
    t0 = time.time()
    row = {"name": tag, "family": "network_adapted", "kind": "e5", "ckpt": a.ckpt,
           "settings": {"mode": a.mode, "steps": a.steps, "lr": a.lr, "decoder_only": a.decoder_only, "crop": CROP, "lp_um": LP_UM,
                        "tile": a.tile, "tta": a.tta},
           "what_changed": f"E5 {a.mode}: base {a.base} fine-tuned on SELECT AFM slopes (corr loss, lr {a.lr}, <= {a.steps} steps, "
                           f"early stop on a held-back strip{', decoder only' if a.decoder_only else ''})"}
    try:
        with ledger.mac_lock():
            dev = N.device_for(a.device)
            torch.manual_seed(0)
            base, cfg, meta = N.load_any(a.ckpt, dev)
            row["ckpt_sha256"] = meta["sha256"]
            heights = {}           # (fkey, fit quadrant or "lofo") -> (height, sd)
            usage = {}
            hist = {}
            for s, f in P.FIELDS:
                k = P.fkey(s, f)
                cut = P._quadrants(s, f)[1]["cut_col"]
                if a.mode == "within":
                    for qa, qb in P.SELECT_FOLDS:
                        qm = P.quadrant(s, f, qa)
                        tr, va = strip_split(qm, cut)
                        fd = FieldData(s, f, tr, va)
                        print(f"[e5] {k} train on {qa} ({fd.info_tr['afm_px']} AFM px, {fd.info_tr['afm_lines']} lines; "
                              f"strip {fd.info_va['afm_px']} px)", flush=True)
                        model, h = finetune(base, [fd], dev, a.steps, a.lr, decoder_only=a.decoder_only)
                        heights[(k, qa)] = predict_field(model, s, f, meta, dev, tile=a.tile, tta=a.tta)
                        usage[f"{k}:{qa}"] = {"train": fd.info_tr, "strip": fd.info_va}
                        hist[f"{k}:{qa}"] = h
                        del model
                elif a.mode == "select_all":
                    fds = []
                    for qn in P.SELECT_QUADRANTS:
                        tr, va = strip_split(P.quadrant(s, f, qn), cut)
                        fds.append(FieldData(s, f, tr, va))
                    u = {"train_afm_px": sum(d.info_tr["afm_px"] for d in fds), "train_afm_lines": sum(d.info_tr["afm_lines"] for d in fds),
                         "strip_afm_px": sum(d.info_va["afm_px"] for d in fds)}
                    print(f"[e5] {k}: train on this field's SELECT ({u})", flush=True)
                    model, h = finetune(base, fds, dev, a.steps, a.lr, decoder_only=a.decoder_only)
                    heights[(k, "select_all")] = predict_field(model, s, f, meta, dev, tile=a.tile, tta=a.tta)
                    usage[f"{k}:select_all"] = u
                    hist[f"{k}:select_all"] = h
                    del model
                else:
                    fds = []
                    for s2, f2 in P.FIELDS:
                        if (s2, f2) == (s, f):
                            continue
                        cut2 = P._quadrants(s2, f2)[1]["cut_col"]
                        for qn in P.SELECT_QUADRANTS:
                            tr, va = strip_split(P.quadrant(s2, f2, qn), cut2)
                            fds.append(FieldData(s2, f2, tr, va))
                    u = {"train_afm_px": sum(d.info_tr["afm_px"] for d in fds), "train_afm_lines": sum(d.info_tr["afm_lines"] for d in fds),
                         "strip_afm_px": sum(d.info_va["afm_px"] for d in fds)}
                    print(f"[e5] {k}: train on the other fields' SELECT ({u})", flush=True)
                    model, h = finetune(base, fds, dev, a.steps, a.lr, decoder_only=a.decoder_only)
                    heights[(k, "lofo")] = predict_field(model, s, f, meta, dev, tile=a.tile, tta=a.tta)
                    usage[f"{k}:lofo"] = u
                    hist[f"{k}:lofo"] = h
                    del model
                if dev.type == "mps":
                    torch.mps.empty_cache()
            for (k, q), (h, sd) in heights.items():
                N.save_preds(f"{tag}__{q}", k, {"height": h, "height_sd": sd})
            if a.mode == "select_all":
                row.update({"status": "ok", "kind": "e5_prep", "family": "prep", "afm_usage": usage, "training": hist,
                            "what_changed": row["what_changed"] + " [select_all: maps for FINAL, not scored]"})
                row["wall_s"] = time.time() - t0
                ledger.append(row)
                return

            def builder(ctx):
                key = (ctx.key, ctx.fit_name if a.mode == "within" else "lofo")
                h, sd = heights[key]
                return h, sd
            base_maps = {}
            for s, f in P.FIELDS:
                k = P.fkey(s, f)
                bm = N.load_preds(a.base, k, ("height",))
                if "height" in bm:
                    base_maps[k] = {a.base: bm["height"]}
            ev = PF.evaluate({tag: builder}, "select", extra_fixed=base_maps)
        sel = {"region": "select", "summary": ev["summary"][tag], "fields": {}, "reference": {}}
        for k, fd in ev["fields"].items():
            d = dict(fd["all"][tag]); d["nodom"] = fd["nodom"][tag]
            sel["fields"][k] = d
            sel["reference"][k] = {"rmse_0.5-8": fd["all"]["classical"]["rmse_0.5-8"], "nodom_rmse_0.5-8": fd["nodom"]["classical"]["rmse_0.5-8"],
                                   "base_rmse_0.5-8": fd["all"].get(a.base, {}).get("rmse_0.5-8")}
        row.update({"status": "ok", "select": sel, "afm_usage": usage, "training": hist})
        (P.OUT / "evals").mkdir(parents=True, exist_ok=True)
        (P.OUT / "evals" / f"{tag}.json").write_text(json.dumps({"fields": ev["fields"], "summary": ev["summary"], "usage": usage,
                                                                "training": hist}, indent=1, default=float))
        sm = sel["summary"]
        print(f"[e5] {tag}: geo {sm['geo_ratio_all']:.3f} / nodom {sm['geo_ratio_nodom']:.3f}; " +
              ", ".join(f"{k} {v['rmse_0.5-8']:.2f} (base {sel['reference'][k]['base_rmse_0.5-8']}, classical {sel['reference'][k]['rmse_0.5-8']:.2f})"
                        for k, v in sel["fields"].items()), flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback
        row["status"] = "failed"; row["error"] = f"{type(e).__name__}: {e}"; row["traceback"] = traceback.format_exc()[-2500:]
        print(row["traceback"], file=sys.stderr)
    row["wall_s"] = time.time() - t0
    ledger.append(row)


if __name__ == "__main__":
    main()
