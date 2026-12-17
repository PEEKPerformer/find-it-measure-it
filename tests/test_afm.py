"""Synthetic tests for fimi.afm (no sponsor data needed)."""
import numpy as np
import pytest

from fimi import afm

PX = 0.05  # um per pixel


def gaussian_surface(n=256, sigma_um=0.010, corr_um=0.25, seed=0):
    """Isotropic Gaussian random surface with known RMS (exactly rescaled) and correlation length."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, PX)
    KX, KY = np.meshgrid(k, k)
    spec = np.exp(-(np.pi * corr_um) ** 2 * (KX ** 2 + KY ** 2) / 2)  # Gaussian ACF of length corr_um
    z = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * spec))
    z -= z.mean()
    return z * sigma_um / z.std()


def test_plane_removed():
    n = 200
    y, x = np.mgrid[:n, :n]
    tilt = 0.003 * x - 0.0017 * y + 4.0
    z = gaussian_surface(n, 0.005)
    out, _ = afm.level(z + tilt, "plane")
    # leveling is linear: the known tilt is removed exactly, whatever the surface
    assert np.allclose(out, afm.level_plane(z), atol=1e-9)
    fitted = afm.poly_surface(z + tilt, 1) - afm.poly_surface(z, 1)
    assert np.allclose(fitted, tilt, atol=1e-9)


def test_masked_plane_ignores_feature():
    n = 200
    y, x = np.mgrid[:n, :n]
    tilt = 0.002 * x + 0.001 * y
    z = gaussian_surface(n, 0.002).copy()
    z[60:120, 140:190] += 0.300  # tall feature on one side biases an unmasked plane
    plain, _ = afm.level(z + tilt, "plane")
    masked, bg = afm.level(z + tilt, "plane_masked")
    resid_plain = np.std((plain - z)[bg])
    resid_masked = np.std((masked - z)[bg])
    assert resid_masked < 0.5e-3 < resid_plain
    assert not bg[90, 160]  # feature pixel excluded from the fit


def test_line_offsets_recovered_and_vendor_detrend_biases_feature():
    n = 200
    z = gaussian_surface(n, 0.002)
    z[80:120, 20:180] -= 0.200  # wide pit spanning most of each row
    offs = np.random.default_rng(1).normal(0, 0.010, n)
    zl = z + offs[:, None]
    lv = afm.level_lines(zl, mask=np.abs(z) < 0.05)
    est = (zl - lv).mean(axis=1)
    est -= est.mean()
    true = offs - offs.mean()
    assert np.sqrt(np.mean((est - true) ** 2)) < 1e-3
    # median-of-differences keeps the pit depth; the vendor per-line fit removes most of it
    depth_md = np.median(lv[100, 40:160]) - np.median(lv[50, 40:160])
    vd = afm.vendor_line_detrend(zl)
    depth_vendor = np.median(vd[100, 40:160]) - np.median(vd[50, 40:160])
    assert abs(depth_md + 0.200) < 0.005
    assert abs(depth_vendor) < 0.1


def test_roughness_recovered():
    z = gaussian_surface(512, 0.008, corr_um=0.3)
    r = afm.roughness(z, PX)
    assert r["Sq_nm"] == pytest.approx(8.0, rel=1e-6)
    assert r["Sa_nm"] == pytest.approx(8.0 * np.sqrt(2 / np.pi), rel=0.05)
    assert r["Ssk"] == pytest.approx(0.0, abs=0.15)
    assert r["Sku"] == pytest.approx(3.0, abs=0.3)
    # PSD integrates to Sq^2
    k, c = afm.radial_psd(z, PX, window=False)
    dk = k[1] - k[0]
    sq2 = np.sum(c * 2 * np.pi * k * dk)
    assert np.sqrt(sq2) * 1000 == pytest.approx(8.0, rel=0.1)
    # HHCF saturates at 2 sigma^2 and gives a correlation length of the right order
    r_um, H = afm.hhcf_fast(z, PX)
    fit = afm.fit_hhcf(r_um, H)
    assert fit["sigma_nm"] == pytest.approx(8.0, rel=0.15)
    assert 0.1 < fit["xi_um"] < 0.6


def test_sdq_sdr_of_tilted_plane():
    n = 100
    y, x = np.mgrid[:n, :n]
    slope = 0.2
    z = slope * x * PX
    r = afm.roughness(z, PX)
    assert r["Sdq"] == pytest.approx(slope, rel=1e-6)
    assert r["Sdr_pct"] == pytest.approx((np.sqrt(1 + slope ** 2) - 1) * 100, rel=1e-6)


def test_local_roughness_matches_direct():
    z = gaussian_surface(128, 0.005, corr_um=0.15) + 0.01 * np.arange(128)[None, :] * PX
    w_um = 21 * PX
    m = afm.local_roughness(z, PX, w_um)
    tile = z[40:61, 60:81]
    direct = np.sqrt(np.mean(afm.level_plane(tile) ** 2))
    assert m[50, 70] == pytest.approx(direct, rel=1e-6)
    assert np.isnan(m[0, 0])


def test_trace_retrace_offset_recovered():
    n = 256
    true = gaussian_surface(n, 0.010, corr_um=0.2, seed=3)
    shift_px = 1.7
    rng = np.random.default_rng(4)
    trace = afm.shift_image(true, 0, +shift_px / 2) + rng.normal(0, 0.0005, true.shape)
    retrace = afm.shift_image(true, 0, -shift_px / 2) + rng.normal(0, 0.0005, true.shape)
    trace = np.nan_to_num(trace, nan=0.0)
    retrace = np.nan_to_num(retrace, nan=0.0)
    res = afm.trace_retrace_agreement(trace + 1.0, retrace + 1.0, PX, level_scheme="plane", max_shift_px=4)
    # trace features sit +shift_px relative to retrace -> retrace(x + dx) = trace(x) with dx = -shift_px
    assert res["dx_px"] == pytest.approx(-shift_px, abs=0.05)
    # after alignment the disagreement is the noise: sqrt(2) * 0.5 nm
    assert res["rms_flat_nm"] == pytest.approx(np.sqrt(2) * 0.5, rel=0.25)


def test_line_leveling_does_not_enter_trace_retrace_difference():
    # shared row offsets (as from z creep) + independent pixel noise: with line leveling the
    # offsets are removed from the height but d = trace - retrace must stay pure noise
    n = 200
    true = gaussian_surface(n, 0.005, corr_um=0.3, seed=7)
    rng = np.random.default_rng(8)
    rows = np.cumsum(rng.normal(0, 0.004, n))[:, None]
    trace = true + rows + rng.normal(0, 0.0005, true.shape)
    retrace = true + rows + rng.normal(0, 0.0005, true.shape)
    res = afm.trace_retrace_agreement(trace, retrace, PX, level_scheme="lines_median_diff_masked", max_shift_px=2)
    assert res["rms_nm"] == pytest.approx(np.sqrt(2) * 0.5, rel=0.15)
    # and the row offsets are gone from the mean: row medians scatter far less than the 4 nm steps
    m = res["maps"]["mean"]
    assert np.nanstd(np.nanmedian(m - true, axis=1)) * 1000 < 2.0


def test_estimate_shift_2d():
    a = gaussian_surface(256, 0.01, corr_um=0.2, seed=5)
    b = afm.shift_image(a, 3.3, -2.2)   # b(y, x) = a(y - 3.3, x + 2.2)
    dy, dx = afm.estimate_shift_2d(np.nan_to_num(a), np.nan_to_num(b))
    assert dy == pytest.approx(3.3, abs=0.1)
    assert dx == pytest.approx(-2.2, abs=0.1)


def test_dilation_erosion_and_blind_tip():
    # sparse sharp spikes imaged by a cone: blind estimation should recover a tip no sharper
    # than the cone (outer bound) and close to it
    n = 120
    s = np.zeros((n, n))
    rng = np.random.default_rng(6)
    for _ in range(25):
        y, x = rng.integers(10, n - 10, 2)
        s[y, x] = 0.3
    tip = afm.nominal_tip(PX, half_angle_deg=35, radius_um=0.005, half_size_px=4)
    img = afm.dilate(s, tip)
    rec = afm.erode(img, tip)
    assert np.all(rec >= s - 1e-9)            # reconstruction is an upper bound of the surface
    assert np.all(rec <= img + 1e-9)
    est, info = afm.blind_tip(img, half_size_px=4, thresh=0.0, n_iter=10)
    assert np.all(est >= tip - 1e-6)          # outer bound
    # tight wherever the spikes (0.3 um tall) can constrain it
    known = tip > -0.28
    assert np.max(np.abs(est - tip)[known]) < 0.01


def test_ground_truth_bits_documented():
    assert len(set(afm.REASON_BITS.values())) == len(afm.REASON_BITS)
    for b in afm.REASON_BITS.values():
        assert b & (b - 1) == 0
