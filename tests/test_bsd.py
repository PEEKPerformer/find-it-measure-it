"""Synthetic tests for fimi.bsd: render known surfaces with the forward model, recover them.

No sponsor data is used. Conventions under test: x = column (right), y = row (down), slopes are
dh/dx and dh/dy, azimuths are CCW from image +x with image-up positive, and a facet tilted
toward a quadrant's azimuth is brighter in that quadrant.
"""
import numpy as np
import pytest

from fimi import bsd

N = 160
DX = 0.03  # um per pixel


def _grid(n=N):
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    return xx, yy


def _bump(x0, y0, sigma, amp, n=N):
    xx, yy = _grid(n)
    return amp * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))


def _surface(seed=0, n=N, tilt=True):
    """Bumps and pits of several sizes plus a ridge and an optional tilt (um)."""
    rng = np.random.default_rng(seed)
    h = np.zeros((n, n))
    for _ in range(25):
        h += _bump(rng.uniform(10, n - 10), rng.uniform(10, n - 10), rng.uniform(2.5, 12),
                   rng.choice([-1, 1]) * rng.uniform(0.01, 0.06), n)
    xx, yy = _grid(n)
    h += 0.03 * np.exp(-((xx - 0.6 * yy - 40) ** 2) / (2 * 4.0 ** 2))  # oblique ridge
    if tilt:
        h += 0.002 * xx - 0.001 * yy
    return h


def _corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float(a.ravel() @ b.ravel() / np.sqrt((a.ravel() @ a.ravel()) * (b.ravel() @ b.ravel())))


# ----------------------------------------------------------------------------- conventions

def test_azimuth_vector_convention():
    # 0 deg = image right, 90 deg = image up (row index decreasing)
    assert np.allclose(bsd._azimuth_vec(0), [1, 0])
    assert np.allclose(bsd._azimuth_vec(90), [0, -1], atol=1e-12)
    assert bsd._vec_azimuth([0, -1]) == pytest.approx(90)
    assert bsd._vec_azimuth([-1, 1]) == pytest.approx(225)   # down-left


def test_facet_toward_quadrant_is_brighter():
    """A bump's right flank faces image-right: brighter in the quadrant at azimuth 0."""
    az = {"nw": 0.0, "ne": 180.0, "sw": 90.0, "se": 270.0}
    h = _bump(80, 80, 10, 0.1)
    q = bsd.render_quadrants(h, DX, azimuth_deg=az, K=0.5, offset=0.0, scale=1.0)
    i = {n: k for k, n in enumerate(bsd.QUADRANTS)}
    right, left, top, bottom = (80, 92), (80, 68), (68, 80), (92, 80)   # (row, col)
    assert q[i["nw"]][right] > q[i["ne"]][right]       # nw sits at 0 deg (right)
    assert q[i["ne"]][left] > q[i["nw"]][left]
    assert q[i["sw"]][top] > q[i["se"]][top]           # sw sits at 90 deg (up)
    assert q[i["se"]][bottom] > q[i["sw"]][bottom]


def test_slope_sign_and_axes():
    """slope_x = dh/dx (+ on the left flank of a bump), slope_y = dh/dy with y down (+ above it)."""
    h = _bump(80, 80, 10, 0.1)
    q = bsd.render_quadrants(h, DX, K=0.5)
    geo = bsd.geometry_from_azimuths(bsd.VENDOR_AZIMUTH_DEG, "vendor", K=0.5)
    sx, sy = bsd.slopes_from_quadrants(q, geo)
    hy, hx = np.gradient(h, DX, DX)
    assert sx[80, 70] > 0 and sx[80, 90] < 0
    assert sy[70, 80] > 0 and sy[90, 80] < 0
    # recovered slopes match the analytic gradient (small-slope, exact model)
    assert np.allclose(sx, hx, atol=0.05 * np.abs(hx).max())
    assert np.allclose(sy, hy, atol=0.05 * np.abs(hy).max())


# ----------------------------------------------------------------------------- integrators

@pytest.mark.parametrize("integrator", ["fc", "poisson"])
def test_integrators_recover_surface(integrator):
    h = _surface(1)
    hy, hx = np.gradient(h, DX, DX)
    if integrator == "fc":
        r = bsd.integrate_frankot_chellappa(hx, hy, DX, DX)
    else:
        r = bsd.integrate_poisson(hx, hy, None, DX, DX)
    e = bsd.remove_plane(r) - bsd.remove_plane(h)
    assert _corr(r, h) > 0.995
    assert np.std(e) < 0.03 * np.std(bsd.remove_plane(h))


def test_poisson_downweights_corrupted_region():
    """Garbage slopes inside a disk: weighted Poisson ignores them, FC propagates the damage."""
    h = _surface(2, tilt=False)
    hy, hx = np.gradient(h, DX, DX)
    xx, yy = _grid()
    disk = (xx - 100) ** 2 + (yy - 60) ** 2 < 12 ** 2
    rng = np.random.default_rng(3)
    p = np.where(disk, rng.normal(0, 3, h.shape) + 2.0, hx)
    q = np.where(disk, rng.normal(0, 3, h.shape) - 2.0, hy)
    w = np.where(disk, 0.0, 1.0)
    h_fc = bsd.integrate_frankot_chellappa(p, q, DX, DX)
    h_ls = bsd.integrate_poisson(p, q, w, DX, DX)
    out = ~np.pad(disk, 0) & ~(((xx - 100) ** 2 + (yy - 60) ** 2) < 16 ** 2)
    err = lambda a: np.std((a - h)[out] - (a - h)[out].mean())
    assert err(h_ls) < 0.2 * err(h_fc)
    assert err(h_ls) < 0.05 * np.std(h)


def test_curl_zero_for_gradient_and_not_for_rotated():
    h = _surface(4)
    hy, hx = np.gradient(h, DX, DX)
    c0 = bsd.curl_map(hx, hy, DX, DX, 1.5)
    c90 = bsd.curl_map(-hy, hx, DX, DX, 1.5)                # 90-degree rotated gradient field
    inner = (slice(10, -10), slice(10, -10))
    assert np.std(c0[inner]) < 0.05 * np.std(c90[inner])
    bands = bsd.curl_fraction_bands(hx, hy, DX, [1e9, 1.0, 0.25, 0.0])
    assert all(b["curl_fraction"] < 0.05 for b in bands[:2])


# ----------------------------------------------------------------------------- geometry

@pytest.mark.parametrize("rotation", [0.0, 15.0, -30.0])
def test_estimate_geometry_recovers_azimuths(rotation):
    """Render with the vendor table rotated by `rotation`; the curl fit recovers each azimuth."""
    h = _surface(5)
    az = {n: (a + rotation) % 360 for n, a in bsd.VENDOR_AZIMUTH_DEG.items()}
    q = bsd.render_quadrants(h, DX, azimuth_deg=az, K=0.45, noise=0.002, rng=np.random.default_rng(6))
    qm = bsd.quadrant_model(q)
    mask = np.zeros(h.shape, bool); mask[15:-15, 15:-15] = True
    geo = bsd.estimate_geometry(qm.frac, mask, sigma=2.0)
    for n in bsd.QUADRANTS:
        d = (geo.azimuth_deg[n] - az[n] + 180) % 360 - 180
        assert abs(d) < 3.0, (n, geo.azimuth_deg[n], az[n])
    assert geo.rotation_deg == pytest.approx(rotation, abs=2.0)
    assert geo.pairs == (("nw", "ne"), ("sw", "se"))
    assert geo.curl_fraction < 0.1 < geo.second_eigenvalue
    # the literal compass-label hypothesis is far less integrable
    gram = bsd.curl_gram(qm.frac, mask, 2.0)
    labels = bsd.geometry_from_azimuths(bsd.LABEL_AZIMUTH_DEG, "labels")
    assert bsd.curl_fraction(labels.M, gram=gram) > 3 * geo.curl_fraction


def test_rotation_scan_minimum_and_mirror():
    h = _surface(7)
    q = bsd.render_quadrants(h, DX, K=0.45, noise=0.001, rng=np.random.default_rng(8))
    qm = bsd.quadrant_model(q)
    mask = np.zeros(h.shape, bool); mask[15:-15, 15:-15] = True
    gram = bsd.curl_gram(qm.frac, mask, 2.0)
    geo = bsd.geometry_from_azimuths(bsd.VENDOR_AZIMUTH_DEG, "vendor")
    sc = bsd.rotation_scan(geo, gram, angles=np.arange(0, 360, 5.0))
    i0 = int(np.argmin(sc["proper"]))
    assert sc["angles"][i0] in (0.0, 180.0)
    assert sc["proper"][0] < 0.05 and sc["proper"][18] > 0.4     # 90 deg off: divergence-free-like
    assert sc["mirrored"].min() > 5 * sc["proper"][0]


def test_bump_vs_pit_polarity_is_a_global_sign():
    """Flipping the surface and rotating all azimuths by 180 deg give identical quadrant images."""
    h = _surface(9)
    az180 = {n: (a + 180) % 360 for n, a in bsd.VENDOR_AZIMUTH_DEG.items()}
    q1 = bsd.render_quadrants(h, DX)
    q2 = bsd.render_quadrants(-h, DX, azimuth_deg=az180)
    assert np.allclose(q1, q2)


# ----------------------------------------------------------------------------- composition / gains

def test_composition_only_gives_no_slope_and_gains_cancel():
    """Flat surface, composition steps, unequal quadrant gains: flat-field + offset correction
    leaves no false slope; contrast attribution calls it composition."""
    xx, yy = _grid()
    comp = 1.0 + 0.3 * (xx > 80) - 0.2 * (((xx - 40) ** 2 + (yy - 110) ** 2) < 15 ** 2)
    gains = {"nw": 1.05, "ne": 0.95, "sw": 1.02, "se": 0.98}
    q = bsd.render_quadrants(np.zeros((N, N)), DX, composition=comp, gains=gains, offset=0.048, scale=0.1)
    qm = bsd.quadrant_model(q, offset=0.048)
    geo = bsd.geometry_from_azimuths(bsd.VENDOR_AZIMUTH_DEG, "vendor")
    sx, sy = bsd.slopes_from_quadrants(qm, geo)
    assert np.abs(sx).max() < 1e-9 and np.abs(sy).max() < 1e-9
    # with the wrong offset the composition edge leaks into the differences
    qm0 = bsd.quadrant_model(q, offset=0.0)
    sx0, _ = bsd.slopes_from_quadrants(qm0, geo)
    assert np.abs(sx0).max() > 1e-3
    att = bsd.contrast_attribution(qm, sigma=2.0)
    f = att["fractions"]["composition"]
    edge = (slice(60, 100), slice(78, 83))
    assert np.nanmin(f[edge]) > 0.99


def test_attribution_topography_is_slope_like():
    h = _bump(80, 80, 6, 0.05)
    q = bsd.render_quadrants(h, DX, K=0.45, noise=0.0005, rng=np.random.default_rng(10))
    qm = bsd.quadrant_model(q)
    att = bsd.contrast_attribution(qm, sigma=2.0)
    fs = att["fractions"]["slope"][70:90, 70:90]
    assert np.nanmedian(fs) > 0.95


# ----------------------------------------------------------------------------- end to end

def test_end_to_end_recovers_height_and_gain():
    """Quadrants -> slopes (uncalibrated) -> heights; fit_gain recovers 1/K and the polarity."""
    h = _surface(11)
    K = 0.45
    q = bsd.render_quadrants(h, DX, K=K, noise=0.0005, rng=np.random.default_rng(12))
    qm = bsd.quadrant_model(q)
    mask = np.zeros(h.shape, bool); mask[15:-15, 15:-15] = True
    geo = bsd.estimate_geometry(qm.frac, mask, sigma=2.0)
    sx, sy = bsd.slopes_from_quadrants(qm, geo)
    hfc = bsd.integrate_frankot_chellappa(sx, sy, DX, DX)
    hls = bsd.integrate_poisson(sx, sy, None, DX, DX)
    for hh in (hfc, hls):
        assert _corr(bsd.remove_plane(hh), bsd.remove_plane(h)) > 0.98

    class R:  # minimal stand-in for BSDResult
        height = hls
        flags = np.zeros(h.shape, np.uint16)
    fit = bsd.fit_gain(R, h)["global"]
    # the flat-field step removes the mean slope, so compare after plane removal (fit_gain detrends)
    assert fit["gain"] == pytest.approx(1 / K, rel=0.05)
    assert fit["corr"] > 0.98
    fit_neg = bsd.fit_gain(R, -h)["global"]
    assert fit_neg["gain"] < 0


def test_detector_sensitivity_matches_quadrature():
    """K from the closed form equals a direct quadrature of cos(beta) over one quadrant."""
    r_in, r_out, H = 3.0, 9.35, 13.1
    K = bsd.detector_slope_sensitivity(r_in, r_out, H)
    a = np.linspace(np.arctan(r_in / H), np.arctan(r_out / H), 801)
    phi = np.linspace(-np.pi / 4, np.pi / 4, 801)
    A, P = np.meshgrid(a, phi, indexing="ij")

    def signal(p):   # quadrant centered on +x, surface gradient (p, 0); Lambertian about the normal
        n = np.array([-p, 0.0, 1.0]) / np.sqrt(1 + p * p)
        e = np.stack([np.sin(A) * np.cos(P), np.sin(A) * np.sin(P), np.cos(A)])
        f = np.clip(np.tensordot(n, e, 1), 0, None) * np.sin(A)
        return np.trapezoid(np.trapezoid(f, phi, axis=1), a)
    p = 1e-3
    s_plus, s_minus = signal(p), signal(-p)        # facing away / toward the +x quadrant
    D = (s_plus - s_minus) / (s_plus + s_minus)    # = -K * p for the +x quadrant
    assert -D / p == pytest.approx(K, rel=1e-3)
    assert 1 / K == pytest.approx(2.30, abs=0.02)  # value the vendor's saved geometry implies


def test_estimate_leak_recovers_contrast_proportional_slope():
    # true gradient field + w * c (a composition map with no relief): the curl-minimizing fit
    # recovers w, and removing it restores an integrable field
    h = _surface(seed=4, tilt=False)
    gy, gx = np.gradient(h, DX)
    xx, yy = _grid()
    c = -0.4 * (np.exp(-((xx - 50) ** 2 + (yy - 110) ** 2) / (2 * 20.0 ** 2))
                + 0.6 * np.exp(-((xx - 120) ** 2 + (yy - 40) ** 2) / (2 * 12.0 ** 2)))
    w = np.array([0.08, -0.04])
    rng = np.random.default_rng(5)
    sx = gx + w[0] * c + rng.normal(0, 0.01, c.shape)
    sy = gy + w[1] * c + rng.normal(0, 0.01, c.shape)
    mask = np.zeros(c.shape, bool); mask[25:-25, 25:-25] = True
    out = bsd.estimate_leak(sx, sy, c, mask, sigma=4)
    assert np.allclose(out["w"], w, atol=0.006)
    assert out["curl_fraction_after"] < 0.3 * out["curl_fraction_before"]
    # no leak injected -> |w| near zero
    out0 = bsd.estimate_leak(gx + rng.normal(0, 0.01, c.shape), gy + rng.normal(0, 0.01, c.shape), c, mask, sigma=4)
    assert np.hypot(*out0["w"]) < 0.006
