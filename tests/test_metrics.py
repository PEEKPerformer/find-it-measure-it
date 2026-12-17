"""Tests of fimi.metrics on synthetic data (no sponsor data needed)."""
import math

import numpy as np
import pytest
from scipy import ndimage as ndi

from fimi import metrics as M


def disc(shape, r0, c0, rad):
    rr, cc = np.indices(shape)
    return (rr - r0) ** 2 + (cc - c0) ** 2 <= rad ** 2


def pix(mask):
    return np.flatnonzero(mask)


# ----------------------------------------------------------------------------- pixel scores

def test_binary_scores_known_counts():
    pred = np.zeros((10, 10), bool); ref = np.zeros((10, 10), bool)
    pred[:, :5] = True          # 50 predicted
    ref[:, 2:6] = True          # 40 reference, 30 of them predicted
    r = M.binary_scores(pred, ref)
    assert r["confusion"] == [[40, 10], [20, 30]]            # [[tn, fn], [fp, tp]]
    assert r["dice"] == pytest.approx(2 * 30 / (50 + 40))
    assert r["iou"] == pytest.approx(30 / 60)
    assert r["precision"] == pytest.approx(0.6) and r["recall"] == pytest.approx(0.75)
    assert r["accuracy"] == pytest.approx(0.7)
    assert r["balanced_accuracy"] == pytest.approx(0.5 * (0.75 + 40 / 60))
    assert r["n"] == 100


def test_constant_prediction_is_exposed_by_balanced_accuracy_and_mcc():
    rng = np.random.default_rng(0)
    ref = rng.random((60, 60)) < 0.5
    r = M.binary_scores(np.ones_like(ref), ref)
    assert r["dice"] > 0.6                      # Dice alone flatters a constant map
    assert r["balanced_accuracy"] == pytest.approx(0.5)
    assert r["mcc"] == pytest.approx(0.0)
    assert r["dice_other"] == pytest.approx(0.0)


def test_mask_restricts_the_score():
    pred = np.zeros((8, 8), bool); ref = np.zeros((8, 8), bool)
    pred[:4] = True; ref[:4] = True
    ref[6:] = True                               # errors only in the bottom rows
    m = np.zeros((8, 8), bool); m[:6] = True
    assert M.binary_scores(pred, ref, m)["dice"] == pytest.approx(1.0)
    assert M.binary_scores(pred, ref)["dice"] < 1.0


def test_block_bootstrap_interval_brackets_and_widens_with_block_size():
    rng = np.random.default_rng(1)
    ref = np.zeros((120, 120), bool); ref[:, :60] = True
    # spatially correlated errors: whole 20 x 20 patches are wrong
    wrong = np.kron(rng.random((6, 6)) < 0.25, np.ones((20, 20), bool))
    pred = ref ^ wrong
    small = M.binary_scores(pred, ref, block_px=2, n_boot=500, seed=0)
    big = M.binary_scores(pred, ref, block_px=20, n_boot=500, seed=0)
    for r in (small, big):
        lo, hi = r["ci"]["accuracy"]
        assert lo <= r["accuracy"] <= hi
    w = lambda r: r["ci"]["accuracy"][1] - r["ci"]["accuracy"][0]
    assert w(big) > 3 * w(small)                # pixel-scale blocks understate the uncertainty
    assert big["n_blocks"] == 36


def test_multiclass_scores_perfect_and_chance():
    rng = np.random.default_rng(2)
    ref = rng.integers(0, 3, (90, 90))
    r = M.multiclass_scores(ref, ref, 3, block_px=30, n_boot=200)
    assert r["accuracy"] == 1.0 and r["kappa"] == pytest.approx(1.0)
    assert r["dice_per_class"] == pytest.approx([1.0, 1.0, 1.0])
    rnd = M.multiclass_scores(rng.integers(0, 3, (90, 90)), ref, 3)
    assert abs(rnd["kappa"]) < 0.05
    const = M.multiclass_scores(np.ones((90, 90), int), ref, 3)
    assert const["kappa"] == pytest.approx(0.0, abs=1e-9)
    assert np.array(r["confusion"]).sum() == 8100


def test_confusion_rows_are_prediction():
    pred = np.array([[0, 0, 1, 1]]); ref = np.array([[0, 1, 1, 1]])
    assert M.confusion(pred, ref, 2).tolist() == [[1, 1], [0, 2]]


# ----------------------------------------------------------------------------- objects

def test_match_identical_and_shifted_objects():
    shape = (80, 80)
    ref = [pix(disc(shape, 20, 20, 4)), pix(disc(shape, 55, 50, 6))]
    m = M.match_objects(ref, ref, shape, tol_px=1)
    assert m["pred_matched"].all() and m["ref_matched"].all()
    assert all(p[3] == pytest.approx(1.0) and p[4] == pytest.approx(1.0) for p in m["pairs"])
    # a 3 px object displaced by 4 px: no raw overlap, matched only with a tolerance that covers it
    a, b = [pix(disc(shape, 30, 30, 1.5))], [pix(disc(shape, 30, 34, 1.5))]
    assert not M.match_objects(a, b, shape, tol_px=0)["ref_matched"].any()
    assert M.match_objects(a, b, shape, tol_px=3)["ref_matched"].all()
    # far apart: never
    c = [pix(disc(shape, 30, 60, 1.5))]
    assert not M.match_objects(a, c, shape, tol_px=3)["ref_matched"].any()


def test_matching_is_one_to_one_and_penalizes_merging_and_splitting():
    shape = (100, 100)
    refs = [pix(disc(shape, 50, c, 5)) for c in (30, 50, 70)]
    blob = np.zeros(shape, bool); blob[44:57, 24:77] = True          # one prediction over all three
    m = M.match_objects([pix(blob)], refs, shape, tol_px=1)
    assert m["ref_matched"].sum() <= 1                               # here 0: its IoU with each disc is 0.11
    two = np.zeros(shape, bool); two[45:56, 25:56] = True            # one prediction over two of them
    m2 = M.match_objects([pix(two)], refs, shape, tol_px=1)
    assert m2["ref_matched"].sum() == 1 and m2["pred_matched"].sum() == 1
    # the lenient rule does not penalize the merge
    assert M.coverage_hits(refs, [pix(blob)], shape, 1).all()
    # three fragments on one reference object: at most one true positive
    big = disc(shape, 50, 50, 12)
    parts = [pix(big & (np.indices(shape)[1] < 46)), pix(big & (np.indices(shape)[1] >= 46) & (np.indices(shape)[1] < 54)),
             pix(big & (np.indices(shape)[1] >= 54))]
    m = M.match_objects(parts, [pix(big)], shape, tol_px=1)
    assert m["pred_matched"].sum() <= 1


def test_matching_maximizes_the_number_of_valid_pairs():
    shape = (40, 120)
    # P0 overlaps R0 strongly and R1 a little; P1 overlaps only R0 moderately. The assignment
    # P0-R1, P1-R0 gives two valid matches; a greedy best-IoU-first rule would give one.
    r0 = np.zeros(shape, bool); r0[10:30, 10:50] = True
    r1 = np.zeros(shape, bool); r1[10:30, 52:70] = True
    p0 = np.zeros(shape, bool); p0[10:30, 22:62] = True
    p1 = np.zeros(shape, bool); p1[10:30, 6:20] = True
    m = M.match_objects([pix(p0), pix(p1)], [pix(r0), pix(r1)], shape, tol_px=0, min_score=0.2)
    assert m["ref_matched"].sum() == 2 and m["pred_matched"].sum() == 2


def test_match_handles_empty_lists():
    m = M.match_objects([], [np.array([1, 2, 3, 4])], (5, 5))
    assert m["pairs"] == [] and not m["ref_matched"].any()
    assert M.coverage_hits([], [], (5, 5)).size == 0


def test_detection_scores_arithmetic_and_keep():
    shape = (100, 100)
    P = [{"row": 10, "col": 10}, {"row": 10, "col": 60}, {"row": 60, "col": 10}, {"row": 90, "col": 90}]
    R = [{"row": 12, "col": 12}, {"row": 62, "col": 12}, {"row": 60, "col": 60}]
    r = M.detection_scores(P, [True, False, True, False], R, [True, True, False], shape, block_px=25, n_boot=200)
    assert (r["n_pred"], r["tp_pred"], r["n_ref"], r["tp_ref"]) == (4, 2, 3, 2)
    assert r["precision"] == pytest.approx(0.5) and r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    lo, hi = r["ci"]["recall"]
    assert 0.0 <= lo <= r["recall"] <= hi <= 1.0
    keep = np.array([True, True, True, False])
    assert M.detection_scores(P, [True, False, True, False], R, [True, True, False], shape, 25, pred_keep=keep,
                              n_boot=50)["precision"] == pytest.approx(2 / 3)


def test_recall_by_bins_and_collapse_size():
    size = np.array([0.1] * 10 + [0.3] * 10 + [0.7] * 10 + [1.5] * 10)
    hit = np.array([False] * 10 + [True] * 2 + [False] * 8 + [True] * 7 + [False] * 3 + [True] * 10)
    bins = M.recall_by_bins(size, hit, M.SIZE_EDGES_UM)
    rec = {b["lo"]: b["recall"] for b in bins if b["n"]}
    assert rec == {0.0: 0.0, 0.2: 0.2, 0.5: 0.7, 1.0: 1.0}
    assert M.collapse_size(bins) == 0.5         # recall is >= 0.5 from 0.5 um upward, collapsed below
    assert M.collapse_size(bins, threshold=0.9) == 1.0
    assert M.collapse_size(bins, threshold=1.1) is None
    lo, hi = bins[1]["ci"]
    assert lo < 0.2 < hi


def test_wilson_interval_edges():
    assert M.wilson(0, 0) != M.wilson(0, 0)  or all(math.isnan(x) for x in M.wilson(0, 0))
    lo, hi = M.wilson(0, 20)
    assert lo == 0.0 and 0.1 < hi < 0.2
    lo, hi = M.wilson(20, 20)
    assert hi == 1.0 and 0.8 < lo < 0.9


def test_otsu_objects_finds_dark_discs():
    rng = np.random.default_rng(3)
    shape = (120, 120)
    img = 1.0 + 0.02 * rng.standard_normal(shape)
    centers = [(20, 20), (60, 80), (100, 40)]
    for r, c in centers:
        img[disc(shape, r, c, 5)] -= 0.5
    objs, info = M.otsu_objects(img, np.ones(shape, bool), min_px=10)
    assert info["minority_side"] == "dark" and len(objs) == 3
    props = sorted((round(M.object_props(o, shape, 1.0)["row"]), round(M.object_props(o, shape, 1.0)["col"])) for o in objs)
    assert props == sorted(centers)
    assert M.object_props(objs[0], shape, 0.1)["d_eq_um"] == pytest.approx(1.0, rel=0.1)


def test_objects_from_labels_and_size_limits():
    lab = np.zeros((20, 20)); lab[2:6, 2:6] = 1; lab[10:12, 10:11] = 2; lab[14:19, 3:18] = 3
    assert len(M.objects_from_labels(lab, min_px=4)) == 2
    assert len(M.objects_from_labels(lab, min_px=1, max_px=20)) == 2
    assert len(M.objects_from_mask(lab > 0, min_px=1)) == 3


def test_boundary_agreement_quartiles():
    b = M.boundary_agreement([(0, 0, 0.9, 0.5, 0.6), (1, 1, 0.9, 0.7, 0.8), (2, 2, 0.9, 0.9, 1.0)])
    assert b["n"] == 3 and b["dice_q25_med_q75"][1] == pytest.approx(0.8) and b["iou_q25_med_q75"][1] == pytest.approx(0.7)
    assert M.boundary_agreement([]) == {"n": 0}


# ----------------------------------------------------------------------------- grids and tuning

def test_aggregate_on_index_and_clip():
    rng = np.random.default_rng(4)
    fine = 1.0 + 0.01 * rng.standard_normal((40, 40))
    fine[:20, 20:] += 0.1                                           # one coarse cell is brighter
    index = (np.indices((40, 40))[0] // 20 * 2 + np.indices((40, 40))[1] // 20).astype(float)
    fine[5, 5] = -50.0                                             # a pit pixel in cell 0
    mean, n = M.aggregate_on_index(fine, index, 4)
    assert n.tolist() == [400, 400, 400, 400]
    assert mean[0] < 0.9                                           # the outlier drags the plain mean
    meanc, nc = M.aggregate_on_index(fine, index, 4, clip=3.0)
    assert meanc[0] == pytest.approx(1.0, abs=0.005) and nc[0] == 399
    index[0, 0] = np.nan
    assert M.aggregate_on_index(fine, index, 4)[1][0] == 399


def test_halves_have_equal_area_and_are_disjoint():
    m = np.zeros((30, 40), bool); m[5:25, 4:36] = True
    a, b = M.halves(m, 1)
    assert not (a & b).any() and (a | b).sum() == m.sum()
    assert abs(int(a.sum()) - int(b.sum())) <= m.shape[0]
    a, b = M.halves(m, 0)
    assert a[:15].sum() == a.sum() and b[15:].sum() == b.sum()


def test_tune_two_fold_never_scores_a_choice_on_the_half_that_made_it():
    shape = (20, 40)
    ref = np.indices(shape)[0] < 10
    left = np.indices(shape)[1] < 20
    # candidate A is right on the left half and wrong on the right half; B the opposite
    A = np.where(left, ref, ~ref)
    B = np.where(left, ~ref, ref)
    tf = M.tune_two_fold({"A": A, "B": B}, ref, np.ones(shape, bool), axis=1)
    # the left half is predicted with the candidate that looked best on the right half, and vice versa
    assert tf["chosen"] == ["B", "A"]
    assert M.binary_scores(tf["pred"], ref)["accuracy"] == 0.0     # in-sample selection would have reported 1.0
    good = M.tune_two_fold({"bad": ~ref, "ref": ref.copy()}, ref, np.ones(shape, bool))
    assert good["chosen"] == ["ref", "ref"] and M.binary_scores(good["pred"], ref)["accuracy"] == 1.0


def test_smooth_nan_ignores_invalid_pixels_and_bandpass_removes_the_mean():
    a = np.ones((50, 50)); a[:, 25:] = 1000.0
    valid = np.zeros((50, 50), bool); valid[:, :25] = True
    s = M.smooth_nan(a, valid, 4.0)
    assert np.allclose(s[valid], 1.0)
    rr, cc = np.indices((200, 200))
    wave = np.sin(2 * np.pi * cc / 40.0)                         # 2 um wavelength at 0.05 um px: inside 0.5-8 um
    slow = np.sin(2 * np.pi * rr / 2000.0) * 5 + 7.0             # 100 um wavelength: outside
    bp = M.bandpass(wave + slow, np.ones((200, 200), bool), 0.05)
    inner = (slice(60, 140), slice(60, 140))
    assert np.corrcoef(bp[inner].ravel(), wave[inner].ravel())[0, 1] > 0.99
    assert abs(bp[inner].mean()) < 0.05 and bp[inner].std() > 0.5 * wave[inner].std()


def test_block_ids_partition():
    b = M.block_ids((10, 12), 5)
    assert len(np.unique(b)) == 2 * 3 and b[0, 0] != b[0, 5] and b[0, 0] != b[5, 0] and b[0, 0] == b[4, 4]


# ----------------------------------------------------------------------------- film on substrate

def test_reuter_polynomial_and_mixing_rule():
    assert M.reuter_eta(29) == pytest.approx(0.302, abs=0.005)          # Cu
    assert M.reuter_eta(14) == pytest.approx(0.164, abs=0.005)          # Si
    assert M.reuter_eta(6) == pytest.approx(0.064, abs=0.005)           # C
    ps = M.compound_eta(M.POLYMERS["PS"]["w"])
    pe = M.compound_eta(M.POLYMERS["LDPE"]["w"])
    assert pe < ps < M.reuter_eta(6)                                   # hydrogen lowers the coefficient
    assert sum(M.POLYMERS["PS"]["w"].values()) == pytest.approx(1.0)
    assert sum(M.POLYMERS["LDPE"]["w"].values()) == pytest.approx(1.0)


def test_kanaya_okayama_range():
    # Cu at 15 keV: about 0.9-1.0 um; Si at 15 keV: about 2.9 um
    assert M.kanaya_okayama_um(63.55, 29, 8.96, 15.0) == pytest.approx(0.9, abs=0.1)
    assert M.kanaya_okayama_um(28.09, 14, 2.33, 15.0) == pytest.approx(2.9, abs=0.2)
    assert 1.5 < M.polymer_range_um("PS", 7.5) < M.polymer_range_um("LDPE", 7.5) < 2.5


def test_film_on_si_slope_sign_size_and_density_dependence():
    ps, pe = M.film_on_si_slope("PS", 7.5), M.film_on_si_slope("LDPE", 7.5)
    for d in (ps, pe):
        assert d["eta_si"] > d["eta_film"]                              # a film darkens the signal
        assert d["rel_slope_per_nm_exponential"] == pytest.approx(math.log(10) * d["rel_slope_per_nm_linear"])
        assert 2.0 < d["nm_per_percent_exponential"] < d["nm_per_percent_linear"] < 15.0
    # the lighter, less dense polymer attenuates the substrate signal less per nm of film
    assert pe["rel_slope_per_nm_linear"] < ps["rel_slope_per_nm_linear"]
    assert 0.8 < pe["rel_slope_per_nm_linear"] / ps["rel_slope_per_nm_linear"] < 1.0
    # higher beam energy: longer range, weaker gauge
    assert M.film_on_si_slope("PS", 15.0)["rel_slope_per_nm_linear"] < ps["rel_slope_per_nm_linear"]


def test_robust_sd_and_otsu():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(20000)
    assert M.robust_sd(x) == pytest.approx(1.0, abs=0.05)
    x[:200] = 1e6
    assert M.robust_sd(x) == pytest.approx(1.0, abs=0.07)
    two = np.concatenate([rng.normal(0, 0.1, 5000), rng.normal(1, 0.1, 5000), [np.nan]])
    assert 0.3 < M.otsu(two) < 0.7
