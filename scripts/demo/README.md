# Live demo: request to measurement plan, on one screen

A local web page that runs the real parser and planner on a typed request and shows the result on
the field image: ranked features, recommended measurement boxes, the existing AFM footprint, and a
per-feature evidence card. It is made for the two-minute video (walk-through in
`docs/video_outline.md`, section "Demo walk-through").

## Start and stop

```bash
.venv/bin/python -I scripts/demo/serve.py --port 8765
```

Then open <http://127.0.0.1:8765/> in a browser (1920 x 1080 is the size it is laid out for). Stop
with Ctrl-C; the server prints the parse and plan latencies it saw.

- The server binds to 127.0.0.1 only. The page loads nothing from outside this server: no CDN, no
  fonts, no analytics (Content-Security-Policy `default-src 'self'`). Sponsor images never leave the
  machine.
- On first start it renders the channel images and feature crops into `outputs/demo/` (ignored by
  git), one field at a time in a subprocess: about 15-50 s per field, about 2 min in all, peak
  memory about 1.2 GB (brass). To rebuild by hand: `.venv/bin/python -I scripts/demo/build_assets.py
  [--field brass_main] [--force]`.
- Needs the pipeline outputs: `outputs/features/<sample>_<field>.csv` and `_labels.npy`,
  `outputs/planner/retrospective.json`, `outputs/task2/parts/q3.json`, and `data/` for the asset
  build. Standard library plus what `.venv` already has (numpy, pandas, scipy, matplotlib colormaps,
  Pillow); nothing was added.
- Memory: the running server holds the four feature tables and nothing else (about 220 MB). Images
  are served from disk as PNGs.
- `--quiet` stops per-request logging; `--skip-build` serves even if assets are missing.

## What is on screen

| Panel | What it shows | Where every number comes from |
|---|---|---|
| Field buttons (top right) | Brass, polymer fine, polymer broad, superconducting wire | `fimi.features.REFERENCE` fields |
| Request box, budget, Plan | Free text; the budget box either takes the request's own budget ("as requested", planner default 30 min if none) or overrides it | live `fimi.query.parse` |
| Example chips | Sponsor request (pre-filled, 20 min as in the README Quick start), one request per sample, one the parser refuses | texts listed in `demo_core.EXAMPLES` |
| Parsed line | The QuerySpec as readable pills; "JSON" shows `QuerySpec.to_dict()`. If the parser asks for clarification, its question replaces the pills | live `fimi.query.parse`; criteria text from `Criterion.describe()` |
| Timing (right of the parsed line) | parse, rank (`find`) and plan (`recommend`) time of this request, or "(cached)" | measured in `demo_core.plan_request` |
| Channel tabs | SE, BSD sum, BSD height (ours), vendor height, AFM height, FIRE stiffness, EDS phases, all on the field's work grid. Channels a field does not have stay visible but grayed; clicking one shows why | `fimi.features.build_stack` maps, rendered by `build_assets.py`; reasons in `build_assets.unavailable_reason` (registration grades from `transforms.json`) |
| Image | The channel, with the SE image faintly underneath where a channel covers only part of the field. Color bar: 1st-99th percentile; heights are about the field median | `outputs/demo/<field>/ch_*.png`, ranges in `meta.json` |
| Scale bar | A round length (5 µm on brass and the polymer fields, 10 µm on the wire), at most about a fifth of the field | pixel size of the work grid that `fimi.features.build_stack` puts every map on (`meta.json` `grid.px_um`) |
| Dashed outline | The existing AFM scan | `fimi.planner._afm_outline` (the measured registration) |
| Numbered markers | Top 10 matches by P(match), at a point inside each feature's mask (`site_x_um`, `site_y_um`; the centroid of a ring or a branched feature lies beside it). Blue: inside a recommended box. White: not boxed (often already inside the AFM). Small blue dots: lower-ranked features also inside a box | `fimi.planner.find(...).table`; centroids `cx_um, cy_um` of the feature table |
| Blue boxes | Recommended actions: AFM scans (solid), AFM line sets fused with BSD (dashed with the lines drawn), line profiles (thin strips), EDS maps, EDS point spectra (dashed circle and cross), SE frames | `fimi.planner.recommend(...).actions`: `center_um`, `size_um`, `time_s`, `why` |
| Readout | Minutes used of the budget, expected information (bits) and number of actions, how many of the top 10 lie inside the existing AFM | `MeasurementPlan.total_time_s`, `budget_s`, `objective_bits`; the table's `in_afm` |
| Top 10 matches | P(match), the planner's best estimate of the requested quantity with 1σ and the instrument it came from, whether it is in the AFM, which box serves it | `find(...).table`; `fimi.planner._best_estimate` |
| BSD sum against AFM height (polymer fields) | 2D histogram of band-passed AFM height against BSD sum contrast inside the AFM, with the fitted slope, its 95 % CI, r, effective n, and the slope without the dominant feature | fit: `outputs/task2/parts/q3.json` (`thickness_gauge`); histogram: same band-passed maps (`fimi.calibrate`), r checked against q3 at build time |
| Evidence card (right) | Verdict and its four probabilities (dashed tick at the 0.8 threshold), caution flags, the recommended next measurement for this feature from the current plan, crops in every channel, measured values with 1σ (BSD and AFM side by side), other channel values, and the per-channel evidence lines | the feature-table row (`fimi.features.load_features`): `p_*`, `contrast_cause`, `confidence`, `verdict_basis`, `evidence`, `*_nm`, `*_sigma*`, coverage and resolution columns; crops from `outputs/demo/<field>/crops/` |

### The retrospective test, made visible

The "Planner" control has three states on the fields with BSD:

1. **uses existing AFM**: the normal plan.
2. **AFM hidden (retrospective test)**: every AFM-derived column is removed before ranking and
   planning (`fimi.planner.find(..., hide=True)`, i.e. `hide_afm`). The list shows what the planner
   predicted without the AFM.
3. **Reveal AFM**: the same plan, with an "AFM measured" column beside the predictions, the number of
   ranked features the AFM actually measured, and a rank correlation where there are at least five.
   Below it, the sealed retrospective numbers for this field from `outputs/planner/retrospective.json`
   (fixed 3 µm tiles, AFM hidden, pooled over 4 tile-grid offsets): ρ of BSD and of SE texture against
   the AFM, and AFM minutes to find 3 qualifying sites, planner against random.

The on-screen version is an illustration, and the page says so: the feature detection itself used
the AFM on these fields, so only the tile-based sealed test is a clean test.

The wire has a 20 µm AFM scan but no BSD quadrant images. With the AFM hidden nothing on that field
predicts height, so the hidden and reveal modes are disabled there, with that reason shown.

## Requests worth typing

- `Where are the Zn-rich (beta) areas in brass? Confirm their composition with EDS, 10 minutes max`
  (EDS maps and a point spectrum; switch to the "EDS phases" tab).
- `Find the softest domains and map their stiffness` (moves to the polymer field by itself).
- Refusals: `Find me some steel grains` (unknown sample), `Find Cu-rich and Zn-rich regions`
  (contradictory), `Find Ta-rich regions in brass` (ambiguous).

## How the field is chosen

If the request names a sample and field, that field. If it names only a sample, the field on screen
when it is that sample, else the sample's default field (`fimi.planner.DEFAULT_FIELD`). If it names
no sample, the field on screen when the request's material or kind can occur there
(`fimi.query.implied_samples`), else the first sample where it can. The plan panel says which rule
applied.

## Latency

Measured in-process on this Mac (warm, cache cleared, 4 BLAS threads): parse 0.3-0.8 ms; rank
(`find`) 1-6 ms; plan (`recommend`) 0.1-1.0 s, slowest for the sponsor request on brass. Plans are
cached in memory by (request, field, budget, AFM mode), so repeating a request or opening an
evidence card answers in a few ms. A spinner covers the image while a plan runs.

## Known limits

These come from the pipeline outputs, not from the page; the demo shows them as they are.

- **AFM-hidden mode, "outside the existing AFM":** with the AFM hidden, the coverage constraint can no
  longer exclude the AFM area, so 4 of the top 10 on polymer fine lie inside it.
- **Polymer broad, step height of the raised region:** the request now keeps "the raised region" (kind
  step) and ranks it first, but the plan is empty: the region lies inside the existing AFM scan and its
  step is already measured (AFM relief 216 ± 5 nm), so the planner reports "already measured by AFM"
  instead of line profiles. Switch to "AFM hidden" to see the profiles it would plan without it.
- **Features on the edge of the BSD data:** the BSD values of a discrete feature that the edge cuts
  (less than 90 % of its mask inside the data) or that lies on the edge and is too small for the BSD to
  resolve are not used for ranking; such a row gets the prior probability and a flag. Its card still
  shows the table's BSD numbers.
- On the polymer fields the planner names the AFM mode "fire" (the FIRE mechanics mode) in action
  labels.
- The LLM parser back-ends (not used by the demo) are still prompted with the instrument's product
  name; any clarification question is made vendor-neutral before it is returned
  (`fimi.query.vendor_neutral`).

### Fixed since the first recording

These were listed here as known limits and are now fixed in `src/fimi/` (tests in `tests/`):

- **Polymer fine, "roughest outside the AFM":** rank 1 was `polymer_fine_0009`, a 0.39 µm "line" on
  the field's left border with P(match) 1.00. Slivers left by the edge of the BSD data no longer use
  their BSD values (`fimi.planner.bsd_edge_truncated`), and roughness windows that reach past the edge
  of the BSD data are no longer computed (`fimi.features.sq_map`).
- **Roughness window label:** the planner's explanation now names the window its values were computed
  with ("Sq (1 um windows)", `fimi.features.SQ_WINDOW_UM`), and a plan note says so when the request
  asks for another window.
- **Wire, "the 4 most certain filaments":** with a site limit (`max_sites`) the sites are given out in
  rank order, so the four SE frames go to ranks 1 to 4.
- **Line profiles outside the field:** every action footprint is kept inside the field of view
  (`fimi.planner.fit_to_field`).
- **Centroids outside the feature:** for 15 brass, 11 polymer-fine, 7 polymer-broad and 50 wire
  features the centroid lies outside the feature's own mask (rings, branched scratches, multi-part
  masks). The table now carries a point inside the mask (`site_x_um`, `site_y_um`,
  `centroid_in_mask`); markers (payload `mu`, `mv`) and planned point or line measurements use it. The
  centroid stays in `cx_um`, `cy_um` (payload `u`, `v`).
- **Refusal text:** vendor-neutral ("This instrument (SEM with BSD, EDS and an in-situ AFM) cannot
  measure ...").

## Files

| File | Role |
|---|---|
| `serve.py` | HTTP server (standard library), static files, JSON endpoints, asset check on start |
| `demo_core.py` | Logic without HTTP: parse, field choice, plan, evidence card, cache (imported by the tests) |
| `build_assets.py` | Renders channel PNGs, crops, `meta.json`, `crops.json`, `checks.json`, `gauge.json` into `outputs/demo/<field>/` |
| `static/index.html`, `app.css`, `app.js` | The page; plain HTML, CSS and JavaScript, no build step |
| `../../tests/test_demo.py` | Endpoint tests (skipped when the data or assets are missing) |

Two helpers live here rather than in `src/fimi/` because the package was not edited for the demo;
both could move into `fimi.planner` later: `demo_core.resolve_demo_field` (which field a request
runs on) and `demo_core.split_estimates` (BSD-only and AFM-only values of a quantity side by side,
using `fimi.planner.QUANTITY_SOURCES`).

`checks.json` holds, per feature, the table centroid against the centroid of its own label mask
(they agree to 0.0 px on all four fields) and whether the centroid falls inside the mask. For
ring-shaped, branched or multi-part features it does not, and the evidence card says so.
