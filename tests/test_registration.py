"""Synthetic tests for fimi.registration: known shifts / rotations must be recovered.

No sponsor data is used. A smooth random texture defines a 'world'; channels are windows of it
sampled at different pixel sizes and given deliberately wrong nominal extents.
"""
import numpy as np
import pytest
from scipy import ndimage as ndi

from fimi import registration as R


def world_texture(seed=0, n=1200, p=0.05, sigma=3.0):
    rng = np.random.default_rng(seed)
    t = ndi.gaussian_filter(rng.standard_normal((n, n)), sigma)
    t += 0.5 * ndi.gaussian_filter(rng.standard_normal((n, n)), 1.2 * sigma)
    return t, R.Geom((0.0, (n - 1) * p, 0.0, (n - 1) * p), (n, n))


def sample_window(tex, tex_geom, x0, y0, p, n, affine=None):
    """Sample the world texture on an n x n window with first-pixel center (x0, y0) and pixel p.
    `affine` maps the window's own coordinates to world (true placement)."""
    g = R.Grid(x0, y0, p, n, n)
    wx, wy = g.world()
    if affine is not None:
        wx, wy = R.apply_affine(affine, wx, wy)
    c, r = tex_geom.world_to_pixel(wx, wy)
    return ndi.map_coordinates(tex, [r, c], order=3, mode="nearest")


def ident(img, mask, p):
    return R.feature(img, mask, "raw", p, sigma_um=p)


def test_masked_ncc_integer_shift_convention():
    rng = np.random.default_rng(1)
    f = ndi.gaussian_filter(rng.standard_normal((120, 140)), 2)
    m = f[30:80, 50:100]  # moving = fixed window starting at (30, 50)
    ncc, off = R.masked_ncc(f, m)
    pk = R.peak_stats(ncc, 5)
    s = (pk["rc"][0] - off[0], pk["rc"][1] - off[1])
    assert abs(s[0] - 30) < 0.05 and abs(s[1] - 50) < 0.05
    assert pk["value"] > 0.999 and pk["ratio"] > 1.5


def test_masked_ncc_respects_mask():
    rng = np.random.default_rng(2)
    f = ndi.gaussian_filter(rng.standard_normal((100, 100)), 2)
    m = f[20:60, 25:65].copy()
    mm = np.ones(m.shape, bool)
    m[:, :10] = 100.0  # garbage that must be ignored
    mm[:, :10] = False
    ncc, off = R.masked_ncc(f, m, None, mm)
    pk = R.peak_stats(ncc, 5)
    assert abs(pk["rc"][0] - off[0] - 20) < 0.05 and abs(pk["rc"][1] - off[1] - 25) < 0.05


@pytest.mark.parametrize("true_shift", [(2.13, -1.71), (-4.6, 3.05), (0.37, 0.0)])
def test_recovers_stage_offset_across_pixel_sizes(true_shift):
    tex, tg = world_texture()
    # dst: 400 px at 0.06 um ; src: 220 px at 0.09 um placed inside dst
    dx0, dy0, pd, nd = 8.0, 9.0, 0.06, 400
    dst = sample_window(tex, tg, dx0, dy0, pd, nd)
    dst_geom = R.Geom((dx0, dx0 + (nd - 1) * pd, dy0, dy0 + (nd - 1) * pd), (nd, nd))
    sx_true, sy_true, ps, ns = 13.3, 12.1, 0.09, 220
    src = sample_window(tex, tg, sx_true, sy_true, ps, ns)
    # nominal extent is wrong by -true_shift: true = nominal + shift
    nx0, ny0 = sx_true - true_shift[0], sy_true - true_shift[1]
    src_geom = R.Geom((nx0, nx0 + (ns - 1) * ps, ny0, ny0 + (ns - 1) * ps), (ns, ns))
    coarse = R.estimate_translation(src, src_geom, dst, dst_geom, 0.18, ident, ident, min_overlap=0.5)
    fine = R.estimate_translation(src, src_geom, dst, dst_geom, 0.09, ident, ident, init=coarse["affine"],
                                  search_um=0.6)
    assert np.allclose(fine["shift_um"], true_shift, atol=0.03), fine["shift_um"]
    assert fine["ratio"] > 1.2


def test_tiles_recover_rotation_and_model_selection():
    tex, tg = world_texture(seed=3)
    pd, nd = 0.06, 450
    dst = sample_window(tex, tg, 10.0, 10.0, pd, nd)
    dst_geom = R.Geom((10.0, 10.0 + (nd - 1) * pd, 10.0, 10.0 + (nd - 1) * pd), (nd, nd))
    ps, ns = 0.08, 260
    x0, y0 = 14.0, 13.0
    c = (x0 + (ns - 1) * ps / 2, y0 + (ns - 1) * ps / 2)
    th = np.radians(1.5); scale = 1.02
    M = scale * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = np.array([0.8, -0.5])
    A_true = np.hstack([M, (np.array(c) + t - M @ np.array(c))[:, None]])  # src nominal -> world
    src = sample_window(tex, tg, x0, y0, ps, ns, affine=A_true)
    src_geom = R.Geom((x0, x0 + (ns - 1) * ps, y0, y0 + (ns - 1) * ps), (ns, ns))
    g = R.estimate_translation(src, src_geom, dst, dst_geom, 0.08, ident, ident, min_overlap=0.5)
    tiles, P, Q, ok = R.tile_analysis(src, src_geom, dst, dst_geom, 0.08, ident, ident, g["affine"],
                                      tile_um=3.0, step_um=2.0, search_um=0.8)
    assert ok.sum() >= 20
    sel = R.select_model(P[ok], Q[ok])
    assert sel["model"] in ("similarity", "affine")
    d = R.decompose_affine(sel["affine"], c)
    assert abs(d["rotation_deg"] - 1.5) < 0.15
    assert abs(d["scale_x"] - 1.02) < 0.006 and abs(d["scale_y"] - 1.02) < 0.006
    assert np.allclose(d["shift_at_center_um"], t, atol=0.05)


def test_translation_only_data_keeps_translation_model():
    tex, tg = world_texture(seed=4)
    pd, nd = 0.06, 450
    dst = sample_window(tex, tg, 10.0, 10.0, pd, nd)
    dst_geom = R.Geom((10.0, 10.0 + (nd - 1) * pd, 10.0, 10.0 + (nd - 1) * pd), (nd, nd))
    ps, ns = 0.08, 260
    src = sample_window(tex, tg, 14.0 + 0.7, 13.0 - 0.4, ps, ns)
    src_geom = R.Geom((14.0, 14.0 + (ns - 1) * ps, 13.0, 13.0 + (ns - 1) * ps), (ns, ns))
    g = R.estimate_translation(src, src_geom, dst, dst_geom, 0.08, ident, ident, min_overlap=0.5)
    tiles, P, Q, ok = R.tile_analysis(src, src_geom, dst, dst_geom, 0.08, ident, ident, g["affine"],
                                      tile_um=3.0, step_um=2.0, search_um=0.8)
    sel = R.select_model(P[ok], Q[ok])
    assert sel["model"] == "translation"
    assert np.allclose(sel["affine"][:, 2], [0.7, -0.4], atol=0.03)
    assert sel["residual"]["rms_um"] < 0.03


def test_affine_helpers_roundtrip():
    A = np.array([[1.01, 0.02, 3.0], [-0.015, 0.99, -2.0]])
    B = R.invert_affine(A)
    C = R.compose_affine(A, B)
    assert np.allclose(C, R.identity_affine(), atol=1e-12)
    x, y = R.apply_affine(A, 5.0, 7.0)
    assert np.allclose(R.apply_affine(B, x, y), (5.0, 7.0))


class _Ch:
    """Minimal Channel-like object for registered()."""
    def __init__(self, key, data, extent):
        self.key, self.data, self.extent = key, data, extent
        self.shape = data.shape
        self._g = R.Geom(extent, data.shape)

    def world_to_pixel(self, x, y):
        return self._g.world_to_pixel(x, y)

    def pixel_to_world(self, c, r):
        return self._g.pixel_to_world(c, r)


def test_registered_matches_io_resample_shift_convention():
    from fimi.io import resample
    rng = np.random.default_rng(5)
    a = ndi.gaussian_filter(rng.standard_normal((80, 80)), 2)
    src = _Ch("f/src", a, (0.0, 7.9, 0.0, 7.9))
    dst = _Ch("f/dst", np.zeros((100, 100)), (-1.0, 8.9, -1.0, 8.9))
    T = {"samples": {"syn": {"frames": {
        "ref": {"channels": ["f/dst"], "affine_um": R.identity_affine().tolist(), "grade": "good"},
        "mov": {"channels": ["f/src"], "affine_um": R.shift_affine(0.73, -0.41).tolist(), "grade": "good"}}}}}
    out = R.registered(src, dst, "syn", transforms=T)
    ref = resample(src, dst, shift_um=(0.73, -0.41))
    assert np.allclose(np.nan_to_num(out, nan=-9), np.nan_to_num(ref, nan=-9), atol=1e-9)
    assert R.shift_for("syn", "f/src", "f/dst", T) == pytest.approx((0.73, -0.41))


def test_registered_refuses_low_grade():
    a = np.zeros((10, 10))
    src = _Ch("f/src", a, (0.0, 9.0, 0.0, 9.0)); dst = _Ch("f/dst", a, (0.0, 9.0, 0.0, 9.0))
    T = {"samples": {"syn": {"frames": {
        "ref": {"channels": ["f/dst"], "affine_um": R.identity_affine().tolist(), "grade": "good"},
        "mov": {"channels": ["f/src"], "affine_um": R.identity_affine().tolist(), "grade": "unreliable",
                "justification": "test"}}}}}
    with pytest.raises(KeyError):
        R.registered(src, dst, "syn", transforms=T, min_grade="usable")


def test_landmark_matching_recovers_shift():
    rng = np.random.default_rng(6)
    ref = rng.uniform(0, 20, (300, 2))
    mov = ref - np.array([0.27, -0.13]) + rng.normal(0, 0.02, ref.shape)   # nominal = true - shift
    mov = mov[rng.permutation(300)[:250]]                                     # not all found in both
    m = R.match_landmarks(ref, mov, R.identity_affine(), rmax_um=0.5)
    assert np.allclose(m["extra_shift_um"], [0.27, -0.13], atol=0.01)
    assert m["n_matched"] >= 200


def test_blob_centroids_find_synthetic_domains():
    n, p = 300, 0.05
    yy, xx = np.mgrid[0:n, 0:n]
    img = np.ones((n, n))
    centers = [(50, 60), (150, 200), (240, 90)]
    for r, c in centers:
        img -= 0.8 * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * 6.0 ** 2))
    g = R.Geom((0.0, (n - 1) * p, 0.0, (n - 1) * p), (n, n))
    pts = R.blob_centroids(img, g, dark=True, radius_um=(0.2, 0.6))
    for r, c in centers:
        d = np.hypot(pts[:, 0] - c * p, pts[:, 1] - r * p)
        assert d.min() < 0.05


def test_local_field_loo_beats_zero_for_smooth_field():
    rng = np.random.default_rng(7)
    C = np.stack(np.meshgrid(np.arange(0, 20, 2.0), np.arange(0, 20, 2.0)), -1).reshape(-1, 2)
    V = np.stack([0.2 * np.sin(C[:, 1] / 6), 0.1 * np.cos(C[:, 0] / 5)], 1) + rng.normal(0, 0.01, C.shape)
    loo, _ = R.local_field_loo(C, V, 2.0)
    assert loo < 0.5 * np.sqrt(np.mean((V ** 2).sum(1)))
    # prediction tapers to zero far outside the tile cloud
    far = R.local_field_predict(C, V, np.array([[200.0, 200.0]]), 2.0)
    assert np.abs(far).max() < 1e-6
