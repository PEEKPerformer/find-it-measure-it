"""Network inputs for the real BSD fields (reads sponsor data: run scripts that use this with
`python -I`). Never used by training."""
from __future__ import annotations

import numpy as np

from fimi import bsd
from fimi.nn.features import prepare_inputs

FIELDS = (("brass", "main"), ("polymer", "fine"), ("polymer", "broad"))
PRESET = {("brass", "main"): "brass_main", ("polymer", "fine"): "polymer_fine", ("polymer", "broad"): "polymer_broad"}


def real_field_inputs(sample: str, field: str, classical: "bsd.BSDResult | None" = None, **reconstruct_kw) -> dict:
    """Quadrants -> (6, H, W) network input with the data-fitted detector geometry of
    `fimi.bsd.reconstruct` (curl-minimizing, sign from the vendor table), the vendor's nominal
    offset 0.048 and K_nom from the saved detector geometry (bsd.vendor_prior_gain).
    Returns {"x", "fd", "classical" (BSDResult), "K_nom", "pixel_um"}."""
    fd = bsd.load_field(sample, field)
    r = classical or bsd.reconstruct(sample, field, fd=fd, **reconstruct_kw)
    K_nom = bsd.vendor_prior_gain(fd)["K"]
    x = prepare_inputs(fd.quadrants, r.geometry.M, K_nom, bsd.VENDOR_SIGNAL_OFFSET, pairs=r.geometry.pairs)
    return {"x": x, "fd": fd, "classical": r, "K_nom": K_nom, "pixel_um": float(fd.pixel_size_um[0])}
