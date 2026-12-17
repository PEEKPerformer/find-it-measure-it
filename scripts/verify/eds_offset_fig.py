"""Figure: SE around the brass inclusion with the SE inclusion mask, the vendor anchor, and the EDS inclusion
outline placed with (a) the centroid offset measured here, (b) registration.md, (c) eds.md's (+2.9,+3.1).
Run after eds_offset.py: .venv/bin/python -I scripts/verify/eds_offset_fig.py -> outputs/verify/eds/offset_overlay.png"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fimi.io import load_sample
OUT = Path(__file__).resolve().parents[2] / "outputs" / "verify" / "eds"
R = json.load(open(OUT / "offset.json"))
s = load_sample("brass"); se = s["main/se"]; S = se.data.astype(float)
cube, e, ext = s.eds_cube(); tot = np.asarray(cube).sum(2)
x0, x1, y0, y1 = ext; nx = ny = 90; pxe = (x1 - x0) / 89
tsm = ndi.gaussian_filter(tot, 0.7)
ci, ri = np.argmin(abs(x0 + np.arange(90) * pxe - 524.0)), np.argmin(abs(y0 + np.arange(90) * pxe + 262.0))
best = None
for thr in np.arange(0.80, 0.96, 0.005):
    lab, _ = ndi.label(tsm < thr * np.median(tsm)); lid = lab[ri, ci]
    if lid and (best is None or abs((lab == lid).sum() - 89) < abs(best[1] - 89)):
        best = (thr, (lab == lid).sum(), lab == lid)
inc = best[2]
sx0, sx1, sy0, sy1 = se.extent
Ss = ndi.gaussian_filter(S, 6); med = np.median(Ss); mad = np.median(abs(Ss - med))
fig, ax = plt.subplots(figsize=(8, 7))
ax.imshow(S, cmap="gray", extent=(sx0, sx1, sy1, sy0))
ax.contour(np.linspace(sx0, sx1, S.shape[1]), np.linspace(sy0, sy1, S.shape[0]), Ss < med - 4 * 1.4826 * mad, [0.5], colors="y")
XE = x0 + np.arange(90) * pxe; YE = y0 + np.arange(90) * pxe
for (dx, dy), col, lab_ in [(R["offset_centroids_by_threshold"]["k4"], "lime", "EDS + centroid offset (this check)"),
                            ((3.984, 2.225), "cyan", "EDS + registration.md"), ((2.9, 3.1), "red", "EDS + eds.md (+2.9,+3.1)")]:
    cs = ax.contour(XE + dx, YE + dy, inc.astype(float), [0.5], colors=col)
ax.plot(526.908, -258.902, "m+", ms=16, mew=2, label="vendor anchor SE px (360,270)")
c = R["se_inclusion"]["k4"]["centroid_se_stage"]; ax.plot(*c, "yx", ms=12, mew=2, label="SE inclusion centroid")
ax.set_xlim(521, 534); ax.set_ylim(-265, -254)
ax.legend(handles=[plt.Line2D([], [], color=c_, label=l_) for c_, l_ in [("y", "SE dark mask"), ("lime", "EDS + centroid offset"),
          ("cyan", "EDS + registration.md"), ("red", "EDS + eds.md")]] + ax.get_legend_handles_labels()[0], fontsize=7, loc="lower left")
ax.set_title("brass inclusion: SE (yellow) vs EDS low-yield mask placed three ways")
fig.tight_layout(); fig.savefig(OUT / "offset_overlay.png", dpi=100)
