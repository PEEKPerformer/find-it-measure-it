"""Detection, segmentation and classification scores against independent modalities.

There are no hand labels in the sponsor package. Every score here uses one modality as the
prediction and a *different* modality as the reference, and says which:

- topographic features: fast electron channels (SE, BSD) against the registered AFM;
- brass alpha/beta: fast channels against the EDS Zn K fraction classes;
- wire constituents: SE against the vendor EDS element maps;
- polymer domains: fast channels against FIRE stiffness and AFM height.

The functions in this module are pure (arrays in, numbers out) so that they can be tested on
synthetic data (tests/test_metrics.py). The field-specific drivers are in
scripts/metrics/run_metrics.py; results and caveats are in docs/findings/metrics.md.

Conventions
-----------
- Pixel scores take boolean (or integer class) maps on one grid and an evaluation mask.
- Intervals are spatial block bootstraps: the grid is cut into square blocks, blocks are resampled
  with replacement and the statistic is recomputed from the per-block counts. Neighboring pixels
  are strongly correlated, so a pixel bootstrap would be far too narrow.
- Objects are flat-index arrays on a grid of `shape`. Matching is one-to-one (Hungarian assignment
  on the tolerance IoU); see `match_objects`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "metrics"

MATCH_MIN_SCORE = 0.2          # tolerance IoU a matched pair must reach
COVER_FRAC = 0.5               # lenient rule: share of an object's pixels within the tolerance of the other set
BLOCK_UM = 4.0                 # block side of the spatial block bootstrap (objects and pixels)
N_BOOT = 2000
SIZE_EDGES_UM = (0.0, 0.2, 0.35, 0.5, 1.0, 2.0, np.inf)     # equivalent-diameter bins of the recall curve
RELIEF_EDGES_NM = (0.0, 5.0, 10.0, 20.0, 50.0, np.inf)      # |AFM relief| bins of the recall curve
RECALL_COLLAPSE = 0.5          # recall below this counts as "collapsed"


# ----------------------------------------------------------------------------- small helpers

def robust_sd(a) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if a.size else float("nan")


def smooth_nan(a: np.ndarray, valid: np.ndarray, sigma_px: float) -> np.ndarray:
    """Normalized Gaussian smoothing that ignores pixels outside `valid`."""
    if sigma_px <= 0:
        return np.where(valid, a, np.nan)
    num = ndi.gaussian_filter(np.where(valid, a, 0.0), sigma_px, mode="nearest")
    den = ndi.gaussian_filter(valid.astype(float), sigma_px, mode="nearest")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)


def bandpass(a: np.ndarray, valid: np.ndarray, px_um: float, lo_um: float = 0.5, hi_um: float = 8.0) -> np.ndarray:
    """Difference of two normalized Gaussian low-passes with half power at wavelengths lo_um and
    hi_um (sigma = 0.1874 x wavelength, as in fimi.calibrate), computed over `valid` only."""
    k = math.sqrt(math.log(2.0)) / (math.sqrt(2.0) * math.pi)      # 0.1874
    return smooth_nan(a, valid, k * lo_um / px_um) - smooth_nan(a, valid, k * hi_um / px_um)


def block_ids(shape, block_px: int) -> np.ndarray:
    """Integer block id of every pixel of a grid cut into block_px x block_px squares."""
    ny, nx = shape
    b = max(1, int(round(block_px)))
    r = np.arange(ny) // b
    c = np.arange(nx) // b
    return (r[:, None] * (int(c.max()) + 1) + c[None, :]).astype(np.int64)


def _percentile_ci(samples, level: float = 0.95):
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    if s.size < 10:
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    return [float(np.quantile(s, a)), float(np.quantile(s, 1 - a))]


def wilson(k: int, n: int, level: float = 0.95):
    """Wilson score interval of a proportion (used only for per-bin recall, where n is small)."""
    if n == 0:
        return [float("nan"), float("nan")]
    from scipy.stats import norm
    z = norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, mid - half)), float(min(1.0, mid + half))]


def otsu(values) -> float:
    from skimage.filters import threshold_otsu
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(threshold_otsu(v))


# ----------------------------------------------------------------------------- pixel scores

def confusion(pred: np.ndarray, ref: np.ndarray, k: int, mask: np.ndarray | None = None) -> np.ndarray:
    """k x k counts, rows = prediction, columns = reference."""
    m = np.ones(pred.shape, bool) if mask is None else mask
    p, r = pred[m].astype(int), ref[m].astype(int)
    ok = (p >= 0) & (p < k) & (r >= 0) & (r < k)
    return np.bincount(p[ok] * k + r[ok], minlength=k * k).reshape(k, k)


def _binary_from_counts(tp, fp, fn, tn) -> dict:
    tp, fp, fn, tn = (np.asarray(x, float) for x in (tp, fp, fn, tn))
    with np.errstate(invalid="ignore", divide="ignore"):
        n = tp + fp + fn + tn
        dice = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        spec = tn / (tn + fp)
        acc = (tp + tn) / n
        # Dice of the complementary class, and their mean ("macro Dice"), which a constant
        # prediction cannot push above 0.5 x its single-class Dice
        dice0 = 2 * tn / (2 * tn + fp + fn)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1.0), 0.0)
    return {"dice": dice, "iou": iou, "precision": prec, "recall": rec, "specificity": spec, "accuracy": acc,
            "balanced_accuracy": 0.5 * (rec + spec), "dice_other": dice0, "macro_dice": 0.5 * (dice + np.nan_to_num(dice0)),
            "mcc": mcc, "pred_fraction": (tp + fp) / n, "ref_fraction": (tp + fn) / n}


def binary_scores(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None, block_px: int | None = None,
                  n_boot: int = N_BOOT, seed: int = 0, level: float = 0.95) -> dict:
    """Dice, IoU, precision, recall, accuracy, balanced accuracy, MCC of a boolean prediction against a
    boolean reference inside `mask`, with spatial-block-bootstrap intervals when block_px is given.

    Returns {"n", "confusion" [[tn, fn], [fp, tp]] rows = prediction (0, 1), columns = reference,
    <metric>: value, "ci": {<metric>: [lo, hi]}, "n_blocks"}."""
    pred = np.asarray(pred, bool)
    ref = np.asarray(ref, bool)
    m = np.ones(pred.shape, bool) if mask is None else np.asarray(mask, bool)
    cat = (pred.astype(np.int8) * 2 + ref.astype(np.int8))        # 0 tn, 1 fn, 2 fp, 3 tp
    cnt = np.bincount(cat[m], minlength=4).astype(float)
    tn, fn, fp, tp = cnt
    out = {k: float(v) for k, v in _binary_from_counts(tp, fp, fn, tn).items()}
    out["n"] = int(m.sum())
    out["confusion"] = [[int(tn), int(fn)], [int(fp), int(tp)]]
    if block_px:
        b = block_ids(pred.shape, block_px)[m]
        ub, inv = np.unique(b, return_inverse=True)
        per = np.zeros((ub.size, 4))
        np.add.at(per, (inv, cat[m]), 1.0)
        rng = np.random.default_rng(seed)
        draw = rng.integers(0, ub.size, size=(n_boot, ub.size))
        s = per[draw].sum(1)                                       # (n_boot, 4)
        bs = _binary_from_counts(s[:, 3], s[:, 2], s[:, 1], s[:, 0])
        out["ci"] = {k: _percentile_ci(v, level) for k, v in bs.items()}
        out["n_blocks"] = int(ub.size)
        out["block_px"] = int(block_px)
    return out


def _multiclass_from_cm(cm: np.ndarray) -> dict:
    """cm (..., k, k), rows = prediction, columns = reference."""
    cm = np.asarray(cm, float)
    n = cm.sum((-2, -1))
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    pr = cm.sum(-1)
    rf = cm.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = diag.sum(-1) / n
        pe = (pr * rf).sum(-1) / n ** 2
        kappa = (acc - pe) / (1 - pe)
        dice = 2 * diag / (pr + rf)
        rec = diag / rf
    return {"accuracy": acc, "kappa": kappa, "dice_per_class": dice, "recall_per_class": rec,
            "macro_dice": np.nanmean(dice, -1), "chance_accuracy": pe}


def multiclass_scores(pred: np.ndarray, ref: np.ndarray, k: int, mask: np.ndarray | None = None,
                      block_px: int | None = None, n_boot: int = N_BOOT, seed: int = 0, level: float = 0.95) -> dict:
    """Accuracy, Cohen's kappa and per-class Dice of an integer class map against a reference."""
    m = np.ones(pred.shape, bool) if mask is None else np.asarray(mask, bool)
    cm = confusion(pred, ref, k, m)
    res = _multiclass_from_cm(cm)
    out = {kk: (v.tolist() if np.ndim(v) else float(v)) for kk, v in res.items()}
    out["n"] = int(cm.sum())
    out["confusion"] = cm.tolist()
    if block_px:
        p, r = pred[m].astype(int), ref[m].astype(int)
        ok = (p >= 0) & (p < k) & (r >= 0) & (r < k)
        b = block_ids(pred.shape, block_px)[m][ok]
        ub, inv = np.unique(b, return_inverse=True)
        per = np.zeros((ub.size, k * k))
        np.add.at(per, (inv, p[ok] * k + r[ok]), 1.0)
        rng = np.random.default_rng(seed)
        draw = rng.integers(0, ub.size, size=(n_boot, ub.size))
        bs = _multiclass_from_cm(per[draw].sum(1).reshape(n_boot, k, k))
        out["ci"] = {"accuracy": _percentile_ci(bs["accuracy"], level), "kappa": _percentile_ci(bs["kappa"], level),
                     "macro_dice": _percentile_ci(bs["macro_dice"], level),
                     "dice_per_class": [_percentile_ci(bs["dice_per_class"][:, i], level) for i in range(k)]}
        out["n_blocks"] = int(ub.size)
        out["block_px"] = int(block_px)
    return out


# ----------------------------------------------------------------------------- objects

def objects_from_mask(mask: np.ndarray, min_px: int = 4, max_px: int | None = None) -> list[np.ndarray]:
    """Connected components (4-connectivity) of a boolean mask as flat-index arrays."""
    lab, n = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        sub = lab[sl] == i
        k = int(sub.sum())
        if k < min_px or (max_px is not None and k > max_px):
            continue
        rr, cc = np.nonzero(sub)
        out.append(np.ravel_multi_index((rr + sl[0].start, cc + sl[1].start), mask.shape))
    return out


def objects_from_labels(lab: np.ndarray, min_px: int = 4, max_px: int | None = None) -> list[np.ndarray]:
    """One object per positive integer label (instances already separated)."""
    lab = np.where(np.isfinite(lab), lab, 0).astype(np.int64)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        sub = lab[sl] == i
        k = int(sub.sum())
        if k < min_px or (max_px is not None and k > max_px):
            continue
        rr, cc = np.nonzero(sub)
        out.append(np.ravel_multi_index((rr + sl[0].start, cc + sl[1].start), lab.shape))
    return out


def object_props(pix: np.ndarray, shape, px_um: float) -> dict:
    """Centroid (row, col), area, equivalent-circle diameter and bounding box of one object."""
    rr, cc = np.unravel_index(pix, shape)
    return {"row": float(rr.mean()), "col": float(cc.mean()), "n_px": int(pix.size),
            "area_um2": float(pix.size * px_um ** 2), "d_eq_um": float(2 * math.sqrt(pix.size / math.pi) * px_um),
            "r0": int(rr.min()), "r1": int(rr.max()), "c0": int(cc.min()), "c1": int(cc.max())}


def otsu_objects(a: np.ndarray, valid: np.ndarray, min_px: int = 4, max_px: int | None = None) -> tuple[list, dict]:
    """Trivial baseline detector: one global Otsu threshold on one channel; the objects are the
    connected components of the minority side. No smoothing, no scale, no tuning."""
    t = otsu(a[valid])
    hi = valid & (a > t)
    lo = valid & (a <= t)
    side = hi if hi.sum() <= lo.sum() else lo
    return objects_from_mask(side, min_px, max_px), {"threshold": t, "minority_side": "bright" if side is hi else "dark",
                                                    "minority_fraction": float(side.sum() / max(1, valid.sum()))}


def _pair_scores(pa: np.ndarray, pb: np.ndarray, shape, tol_px: float) -> tuple[float, float, float]:
    """(tolerance IoU, raw IoU, raw Dice) of two objects. Tolerance IoU: both masks dilated by a
    disc of radius tol_px before the IoU is taken."""
    ra, ca = np.unravel_index(pa, shape)
    rb, cb = np.unravel_index(pb, shape)
    pad = int(math.ceil(tol_px)) + 1
    r0, c0 = min(ra.min(), rb.min()) - pad, min(ca.min(), cb.min()) - pad
    h = max(ra.max(), rb.max()) + pad - r0 + 1
    w = max(ca.max(), cb.max()) + pad - c0 + 1
    A = np.zeros((h, w), bool); A[ra - r0, ca - c0] = True
    B = np.zeros((h, w), bool); B[rb - r0, cb - c0] = True
    inter = float((A & B).sum())
    iou = inter / float((A | B).sum())
    dice = 2 * inter / float(A.sum() + B.sum())
    if tol_px > 0:
        Ad = ndi.distance_transform_edt(~A) <= tol_px
        Bd = ndi.distance_transform_edt(~B) <= tol_px
        tiou = float((Ad & Bd).sum()) / float((Ad | Bd).sum())
    else:
        tiou = iou
    return tiou, iou, dice


def match_objects(pred: list, ref: list, shape, tol_px: float = 1.0, min_score: float = MATCH_MIN_SCORE) -> dict:
    """One-to-one matching of predicted and reference objects.

    Rule: the score of a pair is the IoU of the two masks after each is dilated by `tol_px` (the
    registration tolerance between the two modalities). The assignment that maximizes the total
    score is found with the Hungarian algorithm; a pair counts as a match only if its score is at
    least `min_score`. Every object is matched at most once, so one large prediction lying over
    five reference objects is one true positive and four misses (under-segmentation is penalized),
    and five predictions on one reference object are one true positive and four false positives.

    Returns {"pairs": [(i_pred, j_ref, tol_iou, raw_iou, raw_dice)], "pred_matched": bool array,
    "ref_matched": bool array}."""
    npd, nrf = len(pred), len(ref)
    pm, rm = np.zeros(npd, bool), np.zeros(nrf, bool)
    if npd == 0 or nrf == 0:
        return {"pairs": [], "pred_matched": pm, "ref_matched": rm}

    def boxes(objs):
        b = np.zeros((len(objs), 4))
        for i, p in enumerate(objs):
            rr, cc = np.unravel_index(p, shape)
            b[i] = rr.min(), rr.max(), cc.min(), cc.max()
        return b
    bp, br = boxes(pred), boxes(ref)
    t = 2 * tol_px + 1
    near = ((bp[:, None, 0] - t <= br[None, :, 1]) & (bp[:, None, 1] + t >= br[None, :, 0]) &
            (bp[:, None, 2] - t <= br[None, :, 3]) & (bp[:, None, 3] + t >= br[None, :, 2]))
    S = np.zeros((npd, nrf))
    raw = {}
    for i, j in zip(*np.nonzero(near)):
        s, iou, dice = _pair_scores(pred[i], ref[j], shape, tol_px)
        if s > 0:
            S[i, j] = s
            raw[(i, j)] = (iou, dice)
    # maximize the number of valid matches first, their total score second: a valid pair is worth
    # 1 + score (in [1.2, 2]), so two valid matches always beat one
    W = np.where(S >= min_score, 1.0 + S, 0.0)
    ri, ci = linear_sum_assignment(-W)
    pairs = []
    for i, j in zip(ri, ci):
        if S[i, j] >= min_score:
            pm[i] = True; rm[j] = True
            pairs.append((int(i), int(j), float(S[i, j]), float(raw[(i, j)][0]), float(raw[(i, j)][1])))
    return {"pairs": pairs, "pred_matched": pm, "ref_matched": rm}


def coverage_hits(objs: list, other: list, shape, tol_px: float = 1.0, frac: float = COVER_FRAC) -> np.ndarray:
    """Lenient, many-to-many rule: an object is 'hit' when at least `frac` of its pixels lie within
    tol_px of any pixel of the other set. It does not penalize merged or split objects."""
    hit = np.zeros(len(objs), bool)
    if not objs or not other:
        return hit
    u = np.zeros(int(np.prod(shape)), bool)
    for p in other:
        u[p] = True
    d = ndi.distance_transform_edt(~u.reshape(shape)).ravel()
    for i, p in enumerate(objs):
        hit[i] = (d[p] <= tol_px).mean() >= frac
    return hit


def _prf(n_pred, tp_pred, n_ref, tp_ref):
    n_pred, tp_pred, n_ref, tp_ref = (np.asarray(x, float) for x in (n_pred, tp_pred, n_ref, tp_ref))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = tp_pred / n_pred
        r = tp_ref / n_ref
        f = 2 * p * r / (p + r)
    return p, r, np.where(np.isfinite(f), f, 0.0)


def detection_scores(pred_props: list, pred_hit: np.ndarray, ref_props: list, ref_hit: np.ndarray, shape,
                     block_px: int, pred_keep: np.ndarray | None = None, ref_keep: np.ndarray | None = None,
                     n_boot: int = N_BOOT, seed: int = 0, level: float = 0.95) -> dict:
    """Precision, recall and F1 with a spatial block bootstrap over objects (each object belongs to
    the block that holds its centroid). `*_keep` select the objects that count (inside the
    evaluation area); matching is done before this selection so that edge objects can match."""
    pk = np.ones(len(pred_props), bool) if pred_keep is None else np.asarray(pred_keep, bool)
    rk = np.ones(len(ref_props), bool) if ref_keep is None else np.asarray(ref_keep, bool)
    ph, rh = np.asarray(pred_hit, bool), np.asarray(ref_hit, bool)
    n_pred, tp_p, n_ref, tp_r = int(pk.sum()), int((pk & ph).sum()), int(rk.sum()), int((rk & rh).sum())
    p, r, f = _prf(n_pred, tp_p, n_ref, tp_r)
    out = {"n_pred": n_pred, "n_ref": n_ref, "tp_pred": tp_p, "tp_ref": tp_r, "precision": float(p),
           "recall": float(r), "f1": float(f)}
    bl = block_ids(shape, block_px)
    nb = int(bl.max()) + 1
    per = np.zeros((nb, 4))
    for props, keep, hit, k in ((pred_props, pk, ph, 0), (ref_props, rk, rh, 2)):
        for o, kp, h in zip(props, keep, hit):
            if not kp:
                continue
            b = bl[int(round(o["row"])), int(round(o["col"]))]
            per[b, k] += 1
            per[b, k + 1] += bool(h)
    per = per[per.sum(1) > 0]
    if len(per) >= 4:
        rng = np.random.default_rng(seed)
        s = per[rng.integers(0, len(per), size=(n_boot, len(per)))].sum(1)
        bp, br, bf = _prf(s[:, 0], s[:, 1], s[:, 2], s[:, 3])
        out["ci"] = {"precision": _percentile_ci(bp, level), "recall": _percentile_ci(br, level), "f1": _percentile_ci(bf, level)}
    else:
        out["ci"] = {"precision": [float("nan")] * 2, "recall": [float("nan")] * 2, "f1": [float("nan")] * 2}
    out["n_blocks"] = int(len(per))
    return out


def recall_by_bins(values, hit, edges, keep=None) -> list[dict]:
    """Recall of reference objects per bin of `values` (size, relief), with Wilson intervals."""
    v = np.asarray(values, float)
    h = np.asarray(hit, bool)
    k = np.ones(v.size, bool) if keep is None else np.asarray(keep, bool)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = k & (v >= lo) & (v < hi)
        n, t = int(m.sum()), int((m & h).sum())
        out.append({"lo": float(lo), "hi": (None if not np.isfinite(hi) else float(hi)), "n": n, "tp": t,
                    "recall": (t / n if n else None), "ci": wilson(t, n)})
    return out


def collapse_size(bins: list[dict], threshold: float = RECALL_COLLAPSE, min_n: int = 5):
    """Lower edge of the smallest bin from which every (populated) bin upward has recall >=
    threshold: below that size, recall has collapsed. None if no such bin exists."""
    ok = [(b["recall"] is not None and b["n"] >= min_n and b["recall"] >= threshold) for b in bins]
    pop = [b["n"] >= min_n for b in bins]
    best = None
    for i in range(len(bins) - 1, -1, -1):
        if not pop[i]:
            continue
        if ok[i]:
            best = bins[i]["lo"]
        else:
            break
    return best


def boundary_agreement(pairs: list) -> dict:
    """Raw (undilated) Dice and IoU of the matched pairs: median, quartiles."""
    if not pairs:
        return {"n": 0}
    iou = np.array([p[3] for p in pairs])
    dice = np.array([p[4] for p in pairs])
    q = lambda a: [float(x) for x in np.quantile(a, [0.25, 0.5, 0.75])]
    return {"n": len(pairs), "dice_q25_med_q75": q(dice), "iou_q25_med_q75": q(iou)}


# ----------------------------------------------------------------------------- grids and tuning

def aggregate_on_index(a: np.ndarray, index: np.ndarray, n_cells: int, clip: float | None = None):
    """Mean of a fine-grid map over each coarse cell (index = coarse-cell id per fine pixel, NaN
    outside). With `clip`, fine pixels further than clip robust SDs from the field median are left
    out first (pits, scratches and particles are a few percent of the pixels but dominate a cell
    mean). Returns (mean per cell, fine pixels used per cell)."""
    v = np.isfinite(index) & np.isfinite(a)
    if clip is not None:
        med, sd = np.median(a[v]), robust_sd(a[v])
        v &= np.abs(a - med) < clip * sd
    ii = index[v].astype(np.int64)
    s = np.bincount(ii, a[v], n_cells)
    n = np.bincount(ii, None, n_cells)
    out = np.full(n_cells, np.nan)
    out[n > 0] = s[n > 0] / n[n > 0]
    return out, n


def halves(mask: np.ndarray, axis: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Split the True pixels of `mask` into two spatial halves of equal area along `axis`
    (1 = left/right, 0 = top/bottom)."""
    idx = np.nonzero(mask)[axis]
    cut = np.median(idx)
    coord = np.indices(mask.shape)[axis]
    return mask & (coord <= cut), mask & (coord > cut)


def tune_two_fold(candidates: dict, ref: np.ndarray, mask: np.ndarray, axis: int = 1,
                  criterion: str = "balanced_accuracy") -> dict:
    """Two-fold spatial cross-fitting of a discrete choice.

    candidates: {name: boolean prediction map}, each produced without looking at `ref`.
    For each half, the candidate with the best `criterion` on the *other* half is chosen and its
    prediction is kept for this half. Returns {"pred": out-of-fold prediction map, "chosen":
    [name for half A, name for half B], "halves": (A, B)}. The reported score must be computed on
    "pred", which never used its own half's reference."""
    A, B = halves(mask, axis)
    names = list(candidates)
    pred = np.zeros(ref.shape, bool)
    chosen = []
    for test, tune in ((A, B), (B, A)):
        best, bs = None, -np.inf
        for n in names:
            s = binary_scores(candidates[n], ref, tune)[criterion]
            if np.isfinite(s) and s > bs:
                best, bs = n, s
        chosen.append(best)
        pred[test] = candidates[best][test]
    return {"pred": pred, "chosen": chosen, "halves": (A, B)}


# ----------------------------------------------------------------------------- film-on-substrate backscatter

def reuter_eta(z: float) -> float:
    """Backscatter coefficient of a pure element: Reuter's (1972) polynomial fit to Heinrich's 20 keV
    data on flat pure-element targets (Goldstein et al., Scanning Electron Microscopy and X-Ray
    Microanalysis, 4th ed. 2018, Eq. 2.2). At 7.5 keV measured values are higher for light elements
    (C 0.071, Si 0.182: Hunger and Kuechler 1979, in Joy's database), see ETA_MEASURED_7P5_KEV."""
    return -0.0254 + 0.016 * z - 1.86e-4 * z ** 2 + 8.3e-7 * z ** 3


def compound_eta(mass_fractions: dict) -> float:
    """Mass-fraction-weighted backscatter coefficient of a compound: {Z: mass fraction}
    (Goldstein et al. 2018, Eq. 2.3)."""
    return float(sum(c * reuter_eta(z) for z, c in mass_fractions.items()))


def kanaya_okayama_um(a_g_mol: float, z: float, rho_g_cm3: float, e_kev: float) -> float:
    """Kanaya-Okayama electron range in um (Goldstein et al. 2018, Eq. 1.5: 27.6 nm x A E^1.67 /
    (Z^0.89 rho), A in g/mol, rho in g/cm3, E in keV)."""
    return 0.0276 * a_g_mol * e_kev ** 1.67 / (z ** 0.89 * rho_g_cm3)


POLYMERS = {
    # mass fractions, mass-weighted mean Z and A, density (g/cm3)
    # densities: NIST ESTAR material tables (polystyrene 1.060; polyethylene 0.940, not LDPE-specific)
    "PS": {"w": {6: 0.9226, 1: 0.0774}, "rho": 1.06},        # (C8H8)n
    "LDPE": {"w": {6: 0.8563, 1: 0.1437}, "rho": 0.94},      # (C2H4)n
}
# measured backscatter coefficients near 7.5 keV (D. C. Joy, A Database of Electron-Solid Interactions,
# 2004 revision: Hunger and Kuechler 1979 for C and Si at 7 keV; Joy and Joy 1996 for PMMA resist at 7 keV)
ETA_MEASURED_7P5_KEV = {"C": 0.071, "Si": 0.182, "PMMA": 0.060}
BSE_DEPTH90_OVER_RANGE_C = 0.285     # Goldstein et al. 2018, Table 2.2: carbon, 0 deg tilt, 90 % of the BSE
ATOMIC_MASS = {1: 1.008, 6: 12.011, 14: 28.086}


def polymer_range_um(name: str, e_kev: float) -> float:
    p = POLYMERS[name]
    zbar = sum(z * c for z, c in p["w"].items())
    abar = sum(ATOMIC_MASS[z] * c for z, c in p["w"].items())
    return kanaya_okayama_um(abar, zbar, p["rho"], e_kev)


def film_on_si_slope(name: str, e_kev: float, depth_frac=(0.285, 0.285 / 2.303), eta_si: float | None = None,
                     eta_film: float | None = None) -> dict:
    """Order-of-magnitude prediction of the BSD-sum darkening per nm of polymer film on bulk Si.

    Model: the backscatter coefficient goes from eta_Si (no film) to eta_film (film thicker than the
    depth D from which backscattered electrons can return), and the film acts through its mass
    thickness. Two shapes bracket the initial slope:
      linear        eta(t) = eta_Si - (eta_Si - eta_f) t / D           for t < D
      exponential   eta(t) = eta_f + (eta_Si - eta_f) exp(-t / t0),    t0 = D / ln 10
    with D = depth_frac[0] x R_KO(film), the depth that holds 90 % of the backscattered electrons
    in carbon (Goldstein et al. 2018, Table 2.2). The two shapes are assumptions: no measured
    eta(thickness) curve for a polymer on silicon was found. Returns the relative slope d ln(eta) / dt per nm at t = 0 for both shapes and
    the equivalent "nm of film per 1 % darkening"."""
    es = reuter_eta(14) if eta_si is None else eta_si
    ef = compound_eta(POLYMERS[name]["w"]) if eta_film is None else eta_film
    r_um = polymer_range_um(name, e_kev)
    d_nm = depth_frac[0] * r_um * 1000.0
    t0_nm = d_nm / math.log(10.0)
    lin = (1 - ef / es) / d_nm
    exp = (1 - ef / es) / t0_nm
    return {"polymer": name, "e_kev": e_kev, "eta_si": es, "eta_film": ef, "eta_ratio_si_over_film": es / ef,
            "range_um": r_um, "bse_depth90_nm": d_nm,
            "rel_slope_per_nm_linear": lin, "rel_slope_per_nm_exponential": exp,
            "nm_per_percent_linear": 0.01 / lin, "nm_per_percent_exponential": 0.01 / exp}
