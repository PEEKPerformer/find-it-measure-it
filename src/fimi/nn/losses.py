"""Losses: heteroscedastic (beta-)Gaussian NLL on slopes, a height-domain term through a
differentiable Frankot-Chellappa integrator, and cause-of-contrast cross-entropy.

Optional terms (weight 0 by default, so existing configs are unchanged):
    spectral  band-weighted relative height error in physical wavelength bands (um), emphasizing
              the long wavelengths (`loss.spectral_weight`, `spectral_bands_um`,
              `spectral_band_weights`, `spectral_floor_nm`)
    aux       masked squared error of an auxiliary composition map (`loss.aux_weight`, needs
              `model.n_aux` > 0 and batch["aux"])"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def beta_nll(mu, logvar, y, mask, beta: float = 0.5):
    """Gaussian NLL per pixel, weighted by stop-grad(var^beta) (Seitzer et al. 2022; beta = 0 is the
    plain NLL). mu, logvar, y: (B, 2, H, W); mask: (B, H, W). Returns the masked mean."""
    var = logvar.exp()
    nll = 0.5 * (logvar + (y - mu) ** 2 / var + math.log(2 * math.pi))
    if beta > 0:
        nll = nll * var.detach() ** beta
    m = mask[:, None].expand_as(nll)
    return (nll * m).sum() / m.sum().clamp_min(1)


def fc_height(p, q):
    """Frankot-Chellappa integration in pixel units (mirror extension), (B, H, W) -> (B, H, W),
    mean zero. Runs in float32."""
    p = p.float(); q = q.float()
    B, H, W = p.shape
    P = torch.cat([torch.cat([p, -p.flip(-1)], -1), torch.cat([p.flip(-2), -p.flip(-1).flip(-2)], -1)], -2)
    Q = torch.cat([torch.cat([q, q.flip(-1)], -1), torch.cat([-q.flip(-2), -q.flip(-1).flip(-2)], -1)], -2)
    wx = 2 * math.pi * torch.fft.fftfreq(2 * W, device=p.device)[None, :]
    wy = 2 * math.pi * torch.fft.fftfreq(2 * H, device=p.device)[:, None]
    den = wx ** 2 + wy ** 2
    den[0, 0] = 1.0
    Fh = (-1j * wx * torch.fft.fft2(P) - 1j * wy * torch.fft.fft2(Q)) / den
    Fh[..., 0, 0] = 0
    h = torch.fft.ifft2(Fh).real[..., :H, :W]
    return h - h.mean((-2, -1), keepdim=True)


def _plane_free(h, mask):
    """Remove the least-squares plane over `mask` from each map (B, H, W)."""
    B, H, W = h.shape
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=h.device), torch.linspace(-1, 1, W, device=h.device), indexing="ij")
    A = torch.stack([torch.ones_like(xx), xx, yy], -1).reshape(-1, 3)          # (N, 3)
    m = mask.reshape(B, -1).float(); hv = h.reshape(B, -1)
    AtA = torch.einsum("bn,ni,nj->bij", m, A, A)
    Atb = torch.einsum("bn,ni,bn->bi", m, A, hv)
    coef = torch.linalg.solve(AtA.cpu().double() + 1e-9 * torch.eye(3, dtype=torch.float64),
                              Atb.cpu().double()).to(h.dtype).to(h.device)        # tiny 3x3 solves on CPU
    return h - (coef @ A.T).reshape(B, H, W)


def height_loss(mu, y, mask, floor_px: float = 0.5):
    """Relative squared error of the FC-integrated predicted slopes vs the FC-integrated true slopes
    (pixel units, plane removed), per sample: emphasizes the long wavelengths that per-pixel slope
    losses under-weight. `floor_px` (rms height in pixel units) keeps near-flat samples finite."""
    hp = fc_height(mu[:, 0] * mask, mu[:, 1] * mask)
    ht = fc_height(y[:, 0] * mask, y[:, 1] * mask)
    e = _plane_free(hp - ht, mask)
    ht0 = _plane_free(ht, mask)
    n = mask.sum((-2, -1)).clamp_min(1)
    num = (e ** 2 * mask).sum((-2, -1)); den = (ht0 ** 2 * mask).sum((-2, -1))
    return (num / (den + n * floor_px ** 2)).mean()


SPECTRAL_BANDS_UM = ((8.0, 1e9), (2.0, 8.0), (0.5, 2.0))
SPECTRAL_BAND_WEIGHTS = (2.0, 1.0, 0.5)
AUX_SCALE = 10.0


def spectral_height_loss(mu, y, mask, pixel_um, bands_um=SPECTRAL_BANDS_UM, band_weights=SPECTRAL_BAND_WEIGHTS,
                         floor_nm: float = 1.0):
    """Band-weighted relative height error in physical wavelength bands.

    Heights (um) = Frankot-Chellappa integral of the masked slopes x pixel_um; the error and the true
    height are made plane-free over `mask` and zeroed outside it. With E, T the rfft2 power of error
    and truth, per sample and band b (wavelength lo <= lambda < hi um, radial frequency in
    cycles/um = sqrt(fx^2 + fy^2) / pixel_um):

        ratio_b = sum_b |E|^2 / (sum_b |T|^2 + floor_b),  floor_b = n_bins_b * N_pix * (floor_nm / 1000)^2

    floor_b is the power of white height noise of rms floor_nm restricted to the band's bins (Parseval:
    sum over all bins of |F|^2 = N_pix * sum a^2), so near-flat bands stay finite. Bands with no bin in
    a sample contribute 0. Returns sum_b w_b mean_batch(ratio_b) / sum_b w_b (float32)."""
    mu = mu.float(); y = y.float(); mask = mask.float()
    B, _, H, W = mu.shape
    px = pixel_um.float().reshape(B, 1, 1).to(mu.device)
    hp = fc_height(mu[:, 0] * mask, mu[:, 1] * mask) * px
    ht = fc_height(y[:, 0] * mask, y[:, 1] * mask) * px
    e = _plane_free(hp - ht, mask) * mask
    t = _plane_free(ht, mask) * mask
    Ep = torch.fft.rfft2(e).abs() ** 2
    Tp = torch.fft.rfft2(t).abs() ** 2
    fy = torch.fft.fftfreq(H, device=mu.device)[:, None]
    fx = torch.fft.rfftfreq(W, device=mu.device)[None, :]
    fpx = torch.sqrt(fx ** 2 + fy ** 2)                                  # cycles / pixel, (H, W//2+1)
    k = fpx[None] / px                                                    # cycles / um, (B, H, W//2+1)
    lam = 1.0 / k.clamp_min(1e-12)
    # rfft2 stores half the spectrum: double the bins that have a conjugate partner in the full spectrum
    dup = torch.ones_like(fpx); dup[:, 1:(W + 1) // 2] = 2.0
    n_pix = float(H * W)
    total = mu.new_zeros(()); wsum = 0.0
    for (lo, hi), wb in zip(bands_um, band_weights):
        inb = ((lam >= lo) & (lam < hi) & (fpx[None] > 0)).float() * dup[None]
        nb = inb.sum((-2, -1))
        floor = nb * n_pix * (floor_nm / 1000.0) ** 2
        ratio = (Ep * inb).sum((-2, -1)) / ((Tp * inb).sum((-2, -1)) + floor + 1e-30)
        ratio = torch.where(nb > 0, ratio, torch.zeros_like(ratio))
        total = total + wb * ratio.mean()
        wsum += wb
    return total / max(wsum, 1e-12)


def aux_loss(aux, target, mask):
    """Masked mean squared error of the auxiliary composition map, x AUX_SCALE (targets are
    fractional contrasts of a few percent, so the raw MSE would be ~1e-3)."""
    d = (aux.float() - target.float()) ** 2
    m = mask[:, None].expand_as(d)
    return AUX_SCALE * (d * m).sum() / m.sum().clamp_min(1)


def total_loss(out, batch, cfg: dict, aux=None) -> tuple[torch.Tensor, dict]:
    lc = cfg.get("loss", {})
    mu, lv = out[:, :2].float(), out[:, 2:4].float()
    y, mask = batch["slope"], batch["valid"]
    terms = {"nll": beta_nll(mu, lv, y, mask, lc.get("beta", 0.5))}
    if lc.get("mse_weight", 0.0) > 0:
        terms["mse"] = (((mu - y) ** 2).sum(1) * mask).sum() / mask.sum().clamp_min(1)
    if lc.get("height_weight", 0.0) > 0:
        terms["height"] = height_loss(mu, y, mask)
    if lc.get("cause_weight", 0.0) > 0 and out.shape[1] > 4:
        ce = F.cross_entropy(out[:, 4:].float(), batch["cause"], reduction="none")
        terms["cause"] = (ce * mask).sum() / mask.sum().clamp_min(1)
    if lc.get("spectral_weight", 0.0) > 0 and "pixel_um" in batch:
        terms["spectral"] = spectral_height_loss(mu, y, mask, batch["pixel_um"],
                                                 tuple(tuple(b) for b in lc.get("spectral_bands_um", SPECTRAL_BANDS_UM)),
                                                 tuple(lc.get("spectral_band_weights", SPECTRAL_BAND_WEIGHTS)),
                                                 lc.get("spectral_floor_nm", 1.0))
    if lc.get("aux_weight", 0.0) > 0 and aux is not None and "aux" in batch:
        terms["aux"] = aux_loss(aux, batch["aux"], mask)
    w = {"nll": 1.0, "mse": lc.get("mse_weight", 0.0), "height": lc.get("height_weight", 0.0), "cause": lc.get("cause_weight", 0.0),
         "spectral": lc.get("spectral_weight", 0.0), "aux": lc.get("aux_weight", 0.0)}
    total = sum(w[k] * v for k, v in terms.items())
    return total, {k: float(v.detach()) for k, v in terms.items()}
