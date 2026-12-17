# Closed loop: plan, measure, update, re-plan on a replay twin

Tuesday, December 15, 2026. Protocol fixed before any comparison: `outputs/loop/protocol.md`. Every number
below is in `outputs/loop/results.md` (tables) and `outputs/loop/results.json`.

## 1. The answer first

**The loop does not beat the simple alternatives where a good fast-channel proxy already exists.**

- On the three fields with BSD, the sequential planner is not faster than the existing one-shot planner.
  Mean AFM minutes to 3 targets, sequential against one-shot: brass 9.1 against 6.8, polymer fine 13.5
  against 13.5, polymer broad 11.0 against 11.4. Over those 40 field-request-offset cells it wins 9, ties
  12 and loses 19. No difference on these fields is larger than its block-jackknife standard error.
- It beats the one-shot planner only on the Nb3Sn wire (23.5 against 32.7 min; 9 wins, 1 tie, 2
  losses), where the one-shot planner has no BSD and therefore no estimate at all: its order there is
  the raster order.
- Against the operator heuristic (rank by SE texture alone) it wins on the polymer (fine 13.5 against
  21.0 min, broad 11.0 against 33.4) and loses on brass (9.1 against 7.2) and on the wire (23.5
  against 20.4). The one-shot planner has the same pattern against SE texture, so this is what BSD
  buys on the polymer, not what the loop buys.
- The lookahead bought nothing: against the same planner without it, 4 wins, 33 ties, 15 losses, and
  0.8 min slower on average.
- A whole-field AFM scan is faster than every tile-by-tile policy on the wire for two of three
  requests (15.2 min against 21.1 and 36.4 for the sequential planner), and on brass it beats the
  sequential planner at one of four offsets for "roughest" and two of four for "smoothest".
- Without BSD (the shipping base workflow) the planner is slower than ranking by SE texture on every
  field (pooled 11 wins, 7 ties, 34 losses; +3.7 min).
- With an unregistered stage, an offset of 2 um is enough to lose most of any planner's advantage, and
  the registration scan as designed (matching the AFM box to the BSD height) fails on brass and
  polymer broad.

What the loop does do: it learns the field's calibration from the first one to three boxes (brass gain
1.00 +- 64 % to 0.74 +- 20 % after one box), it is faster than the median random order in 51 of 52
cells and it
turns a field with no height proxy (the wire) from raster speed into SE-heuristic speed. Those are
real but modest, and the first is a statement about calibration, not about finding targets faster.

## 2. What was built

| file | what it is |
|---|---|
| `src/fimi/twin.py` | `ReplayTwin`: one field, AFM hidden. `measure(action)` answers an AFM box, an AFM line or an EDS tile map from the recording inside the footprint and charges the time of `planner.InstrumentModel`. It replays recorded data; it does not simulate. Optional hidden stage offset (`positioning="unregistered"`), optional exclusion of the dominant feature, a clock, a log, and the acquisition times of the fast channels. |
| `src/fimi/loop.py` | `SequentialPlanner`: `plan()`, `update(action, observation)`, `state()`. Closed-form updates only (below). `estimate_offset` (registration from one box), `decide_acquisitions` (which whole-field channels are worth their time). |
| `src/fimi/loop_eval.py` | Evaluator (the only code that sees AFM truth), baselines, leave-one-field-out priors, jackknife, full clock, positioning. |
| `src/fimi/loop_report.py`, `scripts/run_loop.py` | Driver and tables. |
| `src/fimi/loop_tools.py` | Tool interface: `list_fields`, `describe_field`, `parse_request`, `plan`, `measure`, `state`, as a Python API and as an MCP server on stdio (no socket). `scripts/loop_session.py` drives one loop through it; transcript in `outputs/loop/session_transcript.md`. |
| `tests/test_twin.py`, `tests/test_loop.py` | 30 tests: 29 on synthetic fields, one on the recorded brass field. |
| `scripts/figures/fig6_loop.py` | `docs/figures/fig6_loop.png`, `.pdf`. |

`src/fimi/planner.py` was not edited. `stage_verify` recomputed the one-shot planner's minutes for all
80 field-request-offset cells of `outputs/planner/retrospective.json` and
`retrospective_without_dominant_feature.json` and they agree to 0.0000 min; those files were read and
not written, and their checksums are unchanged.

### The update, in full

After each AFM box the planner updates three things, all conjugate:

1. **Gain and thickness coefficient.** Normal regression of the AFM pixels of the box on the BSD height
   at the prior gain (and, on the polymer, on the BSD sum contrast), plane-leveled inside the tile,
   pooled over boxes. Prior: gain 1 +- the no-AFM uncertainty of task 2 (39 to 62 %); thickness
   coefficient from the other polymer field. Pixels closer than 0.5 um are not counted as independent.
2. **Proxy calibration.** Bayesian linear regression (normal-inverse-gamma) of log AFM tile statistic
   on the log statistic of the fused map (gain x BSD + coefficient x contrast), SE texture, and two EDS
   tile features where there is no BSD. Priors from the other three fields.
3. **Match probabilities of every unmeasured tile**, from 512 posterior samples; a quantile threshold
   ("roughest": top 10 %) is recomputed in each sample.

Lookahead: the value of measuring a tile is its own match probability plus the expected sum of the
best probabilities among the remaining tiles after the update, averaged over five outcomes of the
measurement. No weight was tuned. Every prior comes from the other fields or was fixed in the
protocol with its reason.

No leak: the twin keeps the AFM in name-mangled attributes and strips it from the maps it exposes.
`test_no_afm_leaks_outside_measured_footprints` scrambles every AFM sample outside the requested
footprints and gets bit-identical observations, description and fast channels.
`test_decisions_depend_only_on_what_was_measured` runs the loop, replaces all unmeasured AFM by noise,
reruns, and gets the same actions, beliefs and probabilities. Over the 92 evaluation cells the twin
and the truth table never disagreed about which tiles have data (0 mismatches).

Figure: `docs/figures/fig6_loop.png` (a: the measurement sequence on brass for the sponsor request;
b: minutes to 3 for every policy and request; c: learning curves). A full loop driven through the MCP
server is in `outputs/loop/session_transcript.md`: on the sponsor request at tile offset 0 the planner
measures 4 boxes in 6.9 min, 3 of which qualify, and the gain goes from 1.00 +- 62 % to 0.60 +- 6 %
(statistical) after the first box. That single run is an example, not a result; the one-shot order
reaches 3 targets in 3 boxes on the same cell.

## 3. Minutes to 3 targets

Mean over each field's requests (4 on brass, 3 elsewhere) of the mean over four tile-grid offsets. Fast
channels treated as already acquired. The per-request tables with the range over offsets are in
`results.md` sections 1 and 2.

| field | oracle | sequential (lookahead) | sequential (greedy) | shipping (no BSD) | sequential model, never updated | one-shot planner | SE texture | vendor BSD height | raster | serpentine | random | whole-field scan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| brass | 5.2 | 9.1 | 9.2 | 10.2 | 8.0 | **6.8** | 7.2 | 7.9 | 29.6 | 30.6 | 31.6 | 14.4 |
| polymer fine | 5.9 | 13.5 | **11.3** | 25.8 | 13.3 | 13.5 | 21.0 | 13.8 | 36.0 | 34.4 | 36.5 | 30.8 |
| polymer broad | 6.7 | **11.0** | 11.2 | 37.7 | 12.3 | 11.4 | 33.4 | **11.0** | 57.9 | 60.5 | 40.6 | 28.7 |
| wire | 5.8 | 23.5 | 21.9 | 23.5 | 33.2 | 32.7 | 20.4 | none | 32.7 | 35.5 | 34.7 | **15.2** |
| brass, without the pit | 5.2 | 10.5 | 10.3 | 13.8 | 12.8 | **9.5** | 10.1 | 9.8 | 29.0 | 31.2 | 30.7 | 14.4 |
| polymer fine, without its dominant feature | 5.9 | 11.8 | 11.7 | 28.4 | 13.5 | **10.9** | 21.4 | 11.7 | 34.0 | 34.4 | 33.2 | 30.8 |
| polymer broad, without the raised region | 6.7 | 13.6 | **12.5** | 26.3 | 15.5 | 14.2 | 23.0 | 14.9 | 53.1 | 52.7 | 41.3 | 28.7 |

Bold: fastest policy other than the oracle. On polymer fine without its dominant feature, "roughest"
and "smoothest" are defined at one offset only (fewer than 3 qualifying tiles at the other three).

Headline comparisons, per request (A minus B in minutes, negative means A is faster; in parentheses the
block-jackknife standard error; then wins / ties / losses over the four offsets):

| field | request | H1: sequential minus one-shot | H2: sequential minus SE texture | lookahead minus greedy | sequential minus whole-field scan |
|---|---|---|---|---|---|
| brass | highest relief | +0.4 (2.2); 0/3/1 | +0.4 (2.6); 0/3/1 | 0.0 (1.7); 0/4/0 | -8.8; 4/0/0 |
| brass | roughest | +4.8 (16.6); 0/1/3 | +2.2 (17.7); 2/0/2 | -0.9 (3.4); 1/3/0 | -4.0; 3/0/1 |
| brass | smoothest | +2.6 (10.6); 0/0/4 | +6.1 (16.4); 0/1/3 | 0.0 (1.4); 0/4/0 | -2.3; 2/0/2 |
| brass | sponsor request | +1.3 (8.0); 0/1/3 | -0.9 (9.4); 2/1/1 | +0.4 (4.1); 0/3/1 | -6.2; 4/0/0 |
| polymer fine | highest relief | 0.0 (4.7); 2/0/2 | -2.0 (6.7); 4/0/0 | +2.5 (5.6); 0/1/3 | -19.9; 4/0/0 |
| polymer fine | roughest | +0.5 (13.0); 2/0/2 | -7.9 (21.8); 3/0/1 | +2.0 (16.0); 0/2/2 | -15.5; 4/0/0 |
| polymer fine | smoothest | -0.5 (7.5); 2/0/2 | -12.8 (13.1); 4/0/0 | +2.0 (7.4); 0/2/2 | -16.5; 4/0/0 |
| polymer broad | highest relief | 0.0 (1.5); 0/4/0 | -1.7 (39.0); 1/3/0 | -0.6 (1.1); 1/3/0 | -21.9; 4/0/0 |
| polymer broad | roughest | +0.6 (7.8); 0/3/1 | -43.2 (55.4); 3/0/1 | -0.6 (4.1); 1/3/0 | -18.0; 4/0/0 |
| polymer broad | smoothest | -1.7 (12.2); 3/0/1 | -22.4 (18.7); 4/0/0 | +0.6 (7.8); 0/3/1 | -13.0; 4/0/0 |
| wire | highest relief | -4.3 (12.8); 3/1/0 | +4.3 (14.1); 1/0/3 | +2.4 (11.7); 0/1/3 | -2.2; 3/0/1 |
| wire | roughest | -4.3 (32.6); 2/0/2 | +6.2 (15.5); 1/0/3 | +1.4 (9.3); 1/2/1 | +21.2; 0/0/4 |
| wire | smoothest | -19.2 (17.3); 4/0/0 | -1.4 (15.5); 3/0/1 | +1.0 (9.4); 0/2/2 | +5.9; 0/0/4 |

Pooled over the 52 cells: sequential against one-shot 18 wins / 13 ties / 21 losses, mean -1.5 min, of
which the wire contributes -9.3 and brass +2.3. Sequential against SE texture 28 / 8 / 16, mean
-5.6 min (polymer broad -22.4, polymer fine -7.6, brass +2.0, wire +3.0). Sequential against random
51 / 0 / 1, mean -21.7 min. Without the dominant features (34 cells, no wire): against one-shot
3 / 17 / 14, +0.5 min; against SE texture 20 / 6 / 8, -5.5 min.

The jackknife standard errors are larger than almost every difference. Time to the third target is a
step function of a handful of tiles (4 or 5 qualify for "roughest" and "smoothest"), and moving one
tile in a ranking moves it by a whole box. In the H1 and H2 columns only two entries exceed one
standard error: the wire "smoothest" against one-shot, and polymer broad "smoothest" against SE
texture.

### Where the loop loses, and why

- **Brass, against the one-shot planner (+2.3 min).** The one-shot ranking by BSD roughness is already
  within one box of the oracle (5.6 against 5.2 min for "roughest"). The sequential model's own
  never-updated ranking is close to it (6.9); updating makes it worse (10.4). The first measurements
  are the most extreme tiles, and refitting a slope and an SE-texture weight from one to three points
  at one end of the range disturbs a ranking that needed no correction.
- **Brass "smoothest", against SE texture (+6.1 min).** SE texture alone finds the smooth tiles in 6.1
  min; every BSD-based policy needs 9.5 to 12.1. This was already visible in the retrospective
  (Spearman +0.69 for SE texture against +0.65 for the planner) and the loop does not repair it,
  because the prior from the polymer fields gives SE texture a weight near zero and three boxes do
  not move it enough.
- **Wire, against SE texture (+3.0 min) and against the whole-field scan (+8.3 min).** The 20 um AFM
  frame costs 15.2 min; three 3 um boxes cost 5.8 min and the planner needs 12 to 24 boxes for
  "roughest". With no height proxy, scanning everything is the right answer.
- **Lookahead (+0.8 min).** It took 3 to 14 information steps per request over the four offsets. Each
  costs a box now; the calibration it buys does not pay back within three targets.
- **Shipping configuration**, section 6.

## 4. Learning curve

Error of the field-wide prediction on tiles the policy has not measured (median absolute relative
error; mean over offsets; in parentheses the mean of the per-offset 95 % block-bootstrap bounds, or for
the random order the 95 % range over 20 orders). Request "roughest" (Sq).

| field | one-shot static (BSD at prior gain) | sequential, n = 0 | n = 3 | n = 6 | n = 12 | same learner, random order, n = 3 | n = 6 | n = 12 | no model: mean of 6 random tiles |
|---|---|---|---|---|---|---|---|---|---|
| brass | 27 % [21-33] | 30 % [25-35] | 37 % [32-43] | 28 % [23-35] | 17 % [12-23] | 20 % [12-30] | 16 % [11-22] | 14 % [10-18] | 17 % |
| polymer fine | 33 % [21-40] | 197 % [152-288] | 101 % [63-152] | 66 % [48-89] | 28 % [18-50] | 40 % [25-66] | 34 % [23-54] | 29 % [22-38] | 51 % |
| polymer broad | 51 % [43-58] | 21 % [15-33] | 23 % [17-32] | 26 % [16-36] | 27 % [15-43] | 23 % [16-39] | 21 % [15-32] | 19 % [14-25] | 34 % |
| wire | none | 88 % [84-91] | 65 % [53-73] | 43 % [32-54] | 38 % [22-51] | 42 % [27-62] | 36 % [25-55] | 31 % [22-45] | 41 % |

Three things this table says, none of them flattering:

1. **A target-seeking order is the worst order to learn from.** The same learner fed random tiles has a
   lower error at every n on every field. After three boxes on brass the sequential planner's error on
   the rest of the field is higher than before it started (37 % against 30 %), because it has measured
   only the roughest tiles. The never-measured sets differ between the two orders, so the comparison is
   not exact, but the direction is the same on all four fields.
2. **On brass and the wire the model adds nothing to the mean of the tiles measured.** Predicting every
   unmeasured tile as the mean of six random tiles gives 17 % on brass (model: 16 %) and 41 % on the
   wire (model: 36 %). The model earns its keep on the polymer only (fine 34 % against 51 %, broad
   21 % against 34 %).
3. **The leave-one-field-out prior is wrong for polymer fine.** Before any measurement the model is off
   by a factor of three (197 %), worse than the one-shot planner's static BSD number (33 %), because
   the thickness coefficient and intercept come from polymer broad. It takes 12 boxes to get below
   the static number. On polymer broad the same prior helps (21 % against 51 %).

Calibration itself is learned quickly ("roughest" loop; relative sd includes the AFM z-scale floor,
the statistical part is in parentheses):

| field | gain, n = 0 | n = 1 | n = 3 | n = 12 | thickness coefficient (nm per 1 %), n = 0 | n = 3 | n = 12 |
|---|---|---|---|---|---|---|---|
| brass | 1.00 +- 64 % (62 %) | 0.74 +- 20 % (7 %) | 0.72 +- 19 % (4 %) | 0.69 +- 19 % (3 %) | | | |
| polymer fine | 1.00 +- 40 % (39 %) | 0.75 +- 38 % (37 %) | 0.87 +- 27 % (26 %) | 0.84 +- 16 % (15 %) | -4.9 +- 1.5 | -3.0 +- 0.7 | -3.1 +- 0.4 |
| polymer broad | 1.00 +- 58 % (57 %) | 0.49 +- 24 % (20 %) | 0.39 +- 20 % (15 %) | 0.25 +- 17 % (11 %) | -3.5 +- 1.5 | -4.1 +- 0.4 | -4.9 +- 0.2 |

Caveats on this table. The gain here is the coefficient of BSD height in a pixel regression that is
plane-leveled inside 3 um tiles and, on the polymer, shares the signal with the contrast term. It is
not the band-limited single-term gain of task 2 (0.76, 1.71 and 0.76 times the prior), and on the
polymer the two coefficients trade off against each other: the polymer broad gain is still drifting
at n = 12. The thickness coefficients (-3.1 and -4.9 nm per 1 %) are smaller than the -5.8 and
-6.1 of the single-term gauge for the same reason. The quoted uncertainty contains the statistical
part and the AFM z-scale only, not the model-form spread that gives task 2 its 39 % on polymer
broad, so 17 % there is too small.

## 5. Full clock

Acquisition times (sources in the protocol, section 8.1): the SE frame with the BSD quadrants takes 18
to 42 s on the BSD fields and 266 s on the wire at an assumed 1 us dwell (the dwell is not in the
metadata); the EDS map takes 67.5 min (recorded: 90 x 90 pixels at 0.5 s on brass and polymer fine;
assumed equal on the wire, whose sidecars carry no dwell). The juror's point stands: the EDS map costs
4.7 times the whole-field AFM scan on brass (67.5 against 14.4 min).

The planner's acquisition rule (acquire a whole-field channel only if it takes less than the
whole-field AFM scan minus three boxes) therefore takes the SE/BSD frame on every field and never the
whole EDS map. For the sponsor request it screens tiles with a tile-sized EDS map (34.5 s) before the
AFM box (104 s).

Mean over each field's requests, acquisition charged:

| field | sequential | shipping | one-shot planner | SE texture | vendor BSD height | random | whole-field scan |
|---|---|---|---|---|---|---|---|
| brass | 11.5 | 12.2 | 24.4 | **7.9** | 8.6 | 31.6 | 14.4 |
| polymer fine | 13.9 | 26.2 | 13.9 | 21.5 | 14.2 | 36.5 | 30.8 |
| polymer broad | **11.3** | 38.0 | 11.7 | 33.7 | **11.3** | 40.6 | 28.7 |
| wire | 27.0 | 27.0 | 37.2 | 24.9 | none | 34.7 | **15.2** |

The sponsor request on brass ("Cu-rich regions with notable relief"), acquisition charged:

| policy | minutes to 3 | what it paid for |
|---|---|---|
| SE texture | 9.8 [7.6-12.8] | SE frame |
| vendor BSD height | 12.0 [9.4-14.6] | SE/BSD frame |
| whole-field AFM scan | 14.4 | nothing |
| raster | 14.7 [8.7-27.7] | nothing |
| sequential | 15.6 [11.1-19.7] | SE/BSD frame, 6 to 15 tile EDS maps (3.5 to 8.6 min), 4 to 6 AFM boxes |
| sequential, shipping | 16.8 [13.4-20.3] | SE frame, 10 to 16 tile EDS maps, 4 to 7 AFM boxes |
| random | 29.9 | nothing |
| one-shot planner | 75.1 [73.4-76.9] | SE/BSD frame and the 67.5 min EDS map it ranks with |

On the full clock the sponsor plan built on the existing EDS map is the slowest policy by a factor of
five. Screening tiles with EDS on demand brings it to 15.6 min, which is still slower than ranking by
SE texture and slower than scanning the whole AFM frame. One caveat cuts the other way: the metric
stops the clock at the third tile that truly qualifies, and a policy that never acquires EDS has found
Cu-rich tiles without knowing they are Cu-rich. If composition must be confirmed, three tile EDS maps
(1.7 min) are owed by SE texture, vendor BSD, raster and the whole-field scan.

## 6. Shipping configuration: SE + EDS + AFM, no BSD

| field | shipping | full (with BSD) | SE texture | random | shipping minus SE texture (wins / ties / losses) | share of the full planner's saving over random that survives |
|---|---|---|---|---|---|---|
| brass | 10.2 | 9.1 | 7.2 | 31.6 | +3.0 (0/4/12) | 90 to 98 % by request |
| polymer fine | 25.8 | 13.5 | 21.0 | 36.5 | +4.8 (3/1/8) | 39 %, 73 %, 23 % |
| polymer broad | 37.7 | 11.0 | 33.4 | 40.6 | +4.3 (3/2/7) | 93 %, 6 %, -26 % |
| wire | 23.5 | 23.5 | 20.4 | 34.7 | +3.0 (5/0/7) | same policy (no BSD exists) |

Without BSD the planner keeps most of its advantage over random on brass and on relief requests, and
loses nearly all of it for roughness on the polymer (polymer broad "roughest": 47.1 min against 49.3
for random; "smoothest": 58.3 against 49.6, worse than random). In every field it is slower than
simply following SE texture, by 3 to 5 min: the regression on SE texture and EDS features, started
from priors taken from other materials, does worse in its first boxes than the raw ranking it is
built on. The honest reading for the shipping workflow is that on this dataset the useful instruction
is "rank by SE texture", that this works on brass and the wire and fails for roughness on the polymer,
and that our planner adds nothing to it there.

The wire is in the test at one scale. A two-scale path from the 700 um overview to the 60 um field to
an AFM box cannot be scored: the nominal stage extents of the two fields do not overlap (y 442 to
1116 um against -67 to -7 um), the template match of the 60 um Nb map inside the 700 um Nb map failed
(NCC 0.17, peak ratio 1.001, `docs/findings/registration.md`), and there is no AFM anywhere else
under the overview.

## 7. Cost model: where each constant comes from, and the approach time

Recorded in the metadata: AFM line rate, tip speed, lines and pixel size per mode; EDS dwell and map
size on brass and polymer fine; pixel averages of the SE/BSD frame. Assumed: 60 s stage move and
approach per AFM site; 2 Hz line-rate ceiling for small scans; 1 um of discarded slow-axis travel at
the start of a frame; at least 64 lines; box padding of 2 sigma of the registration fit; 10 s EDS
overhead; 1 us SE dwell; EDS dwell on the wire. Of the 104 s of a brass tile box, 60 s is the assumed
approach.

Mean over each field's requests, minutes to 3:

| field | approach | sequential | one-shot | SE texture | random | whole-field scan | sequential beats the whole-field scan in |
|---|---|---|---|---|---|---|---|
| brass | 30 s | 6.5 | 4.9 | 5.1 | 22.5 | 13.9 | 4 of 4 requests |
| brass | 60 s | 9.1 | 6.8 | 7.2 | 31.6 | 14.4 | 4 of 4 |
| brass | 120 s | 14.3 | 10.8 | 11.3 | 49.9 | 15.4 | 2 of 4 |
| polymer fine | 30 s | 10.1 | 10.1 | 15.7 | 27.3 | 30.3 | 3 of 3 |
| polymer fine | 60 s | 13.5 | 13.5 | 21.0 | 36.5 | 30.8 | 3 of 3 |
| polymer fine | 120 s | 20.3 | 20.3 | 31.7 | 55.0 | 31.8 | 3 of 3 |
| polymer broad | 30 s | 8.6 | 8.9 | 26.0 | 31.6 | 28.2 | 3 of 3 |
| polymer broad | 60 s | 11.0 | 11.4 | 33.4 | 40.6 | 28.7 | 3 of 3 |
| polymer broad | 120 s | 15.9 | 16.5 | 48.4 | 58.8 | 29.7 | 3 of 3 |
| wire | 30 s | 17.4 | 24.2 | 15.1 | 25.6 | 14.7 | 1 of 3 |
| wire | 60 s | 23.5 | 32.7 | 20.4 | 34.7 | 15.2 | 1 of 3 |
| wire | 120 s | 35.7 | 49.8 | 31.1 | 52.7 | 16.2 | 0 of 3 |

The order of the tile-by-tile policies does not depend on the approach time (they visit the same
number of tiles). What moves is the comparison with the whole-field scan. On the polymer, where the
FIRE frame takes half an hour, selecting tiles wins at any approach time tried. On brass the margin
is 14.4 against 9.1 min at 60 s and is gone for two of four requests at 120 s. On the wire the
whole-field scan wins already at 30 s.

## 8. Positioning

The existing plan pads boxes by 2 sigma of the image-registration fit (0.11 um on brass). That is the
precision of an image fit, not of stage positioning: the offsets observed between instruments in this
dataset are 0.05 to 19.5 um, and every sidecar says `regionIsCorrelated: false`. The twin can land
every box at a hidden constant offset. Each of the 13 observed magnitudes was tried in 4 random
directions on every request (tile grid offset 0; draws the recording cannot answer are left out, which
removes all 19.5 um draws and most 12 um draws).

Unaware of the offset (minutes to 3, mean over requests and draws):

| field | policy | registered | offset <= 0.5 um | 1.6 to 2.4 um | 4.6 to 5.3 um | random order at 4.6 to 5.3 um |
|---|---|---|---|---|---|---|
| brass | one-shot | 5.6 | 6.2 | 16.5 | 25.6 | 31.8 |
| brass | sequential | 6.5 | 6.7 | 17.7 | 29.0 | 31.8 |
| brass | SE texture | 6.1 | 6.8 | 15.9 | 24.9 | 31.8 |
| polymer fine | one-shot | 14.5 | 14.1 | 17.8 | 31.5 | 32.7 |
| polymer fine | sequential | 15.1 | 13.7 | 20.6 | 34.8 | 32.7 |
| polymer broad | one-shot | 8.2 | 10.6 | 15.2 | 30.8 | 37.8 |
| polymer broad | sequential | 10.5 | 12.5 | 16.1 | 31.2 | 37.8 |
| wire | sequential | 18.5 | 16.4 | 22.3 | 21.5 | 23.7 |

Below half a micrometer nothing changes. At 2 um, less than one tile, the brass plan takes three times
as long. At 5 um, the size of the AFM-to-SEM offsets actually observed on the polymer (5.1, 5.3 um;
brass was 12 um), every policy is at or near random. The sequential planner is no more robust than the
one-shot planner when it does not know about the offset: it regresses the AFM of one place on the BSD
of another, and its gain estimate is meaningless.

Registration scan first. The planner's first action is one larger AFM box, matched by normalized
cross-correlation to a fast channel to find the offset; later commands are corrected and the tiles
under the box count as measurements. The box size rule (smallest size that locks 90 % of the time on
every other field) returned the largest size, 12 um, everywhere, because no size passes on all fields.

Lock rate of one box (offset recovered to 0.3 um, 40 draws):

| field | reference | 4 um | 6 um | 8 um | 10 um | 12 um | time of a 12 um box |
|---|---|---|---|---|---|---|---|
| brass | BSD height | 22 % | 18 % | 18 % | 12 % | 18 % | 5.5 min |
| brass | SE | 30 % | 55 % | 88 % | 98 % | 100 % | 5.5 min |
| polymer fine | BSD height | 35 % | 92 % | 98 % | 100 % | 100 % | 11.8 min |
| polymer fine | SE | 2 % | 30 % | 95 % | 98 % | 100 % | 11.8 min |
| polymer broad | BSD height | 0 % | 2 % | 0 % | 0 % | 0 % | 11.8 min |
| polymer broad | SE | 0 % | 20 % | 68 % | 80 % | 88 % | 11.8 min |
| wire | SE | 0 % | 0 % | 8 % | 38 % | 75 % | 7.5 min |

The protocol specified the BSD height as the reference for the full configuration. That choice was
wrong: it locks on polymer fine only. The SE image, which the shipping configuration uses, locks on
all four fields at 12 um. Results with the registration scan (minutes to 3 including the scan):

| field | configuration (reference) | registered, no scan needed | <= 0.5 um | 1.6 to 2.4 um | 4.6 to 5.3 um | 8.8 um | good locks |
|---|---|---|---|---|---|---|---|
| brass | shipping (SE) | 9.1 | 11.9 | 10.1 | 9.8 | 9.8 | 176 of 176 |
| brass | full (BSD height) | 6.5 | none of 64 draws reaches 3 | 13.8, 19 of 48 never reach 3 | 17.4, 24 of 48 never | 16.3, 2 of 16 never | 36 of 176 |
| polymer fine | full (BSD height) | 15.1 | 21.3 | 20.2 | 19.7 | 20.0 | 132 of 132 |
| polymer fine | one-shot order after the same scan | 14.5 | 25.8 | 26.4 | 26.1 | 26.4 | 132 of 132 |
| polymer broad | shipping (SE) | 42.6 | 38.2 | 41.7 | 45.2, 15 of 36 never | 33.7, 7 of 12 never | 108 of 132 |
| wire | SE | 18.5 | 15.4, 18 of 48 never | 17.5, 9 of 36 never | 16.6, 15 of 36 never | no lock in 9 draws | 78 of 129 |

Where the lock works, the time to 3 becomes independent of the offset: brass with the SE reference
needs 10 to 12 min at any offset up to 8.8 um, against 25 min unaware at 5 um; polymer fine needs
20 min at any offset against 35 min unaware at 5 um. This is the one place where updating from a
measurement clearly beats not updating, and where the sequential planner beats the one-shot order
given the same scan (20 against 26 min on polymer fine), because it uses the tiles under the
registration box. The price is 1 to 3 min on brass and 5 min on polymer fine over a perfectly
registered stage.

Where the lock fails the planner does not notice. It corrects its commands by a wrong offset and in
a third to a half of the draws never finds three targets. The worst case is brass with the BSD
reference and a stage that was in fact within 0.5 um: the scan "finds" an offset of 16 um (median
error) and none of 64 draws reaches three targets. A registration scan with a reference that does not
lock is worse than no registration. The planner records the correlation peak and the ratio to the
second peak and does not act on them.

## 9. What should not be claimed

- Not "the closed loop finds targets faster than the one-shot planner". It does not, on any field
  that has BSD.
- Not "lookahead" as a benefit. It is implemented, it is inspectable, and it cost 0.8 min on average.
- Not "the planner beats an operator". Ranking by SE texture is faster on brass and the wire, and on
  the full clock it is the fastest policy for the sponsor's own example request.
- Not the 1.9 to 7.1 times "fewer sites than random" as the headline without the SE-texture and
  whole-field columns next to it. Random and raster are the only baselines every planner beats
  everywhere.
- Not "3.7 min sponsor plan" without the 67.5 min of EDS it stands on and the 60 s approach it assumes.
- Not sub-micrometer targeting. The padding covers the image fit; the stage offsets are 2 to 20 um,
  and without a registration scan the plan is at random-order speed by 5 um.
- Not "works without BSD". For roughness on the polymer the shipping configuration is at random.
- Not a digital twin in the simulation sense. It replays one recorded frame per field; it cannot
  answer outside that frame, has no drift, no tip wear, no failed approaches, and its positioning
  model is one constant offset.
- Not statistical significance for any planner-against-planner difference. Four fields, 13 requests,
  4 or 5 qualifying tiles in most of them.

What can be said: the replay twin and the leak tests are sound; calibration is learned from the first
box and the belief is inspectable at every step; a registration scan against the SE image makes the
plan independent of stage offsets up to about 9 um at a cost of 1 to 6 min where it locks; on a field without any
height proxy the loop brings the planner from raster speed to SE-heuristic speed; and the planner
decides by a one-line rule not to acquire a 67.5 min EDS map for a 14 min problem.

## 10. Deviations from the protocol

Listed in `outputs/loop/protocol.md` section 11. In short: nothing in the method, constants, requests,
metrics or baselines changed after the first comparison and nothing was rerun. The clock times first
written in the protocol were estimates and were corrected from the file system. Positioning was run
with the dominant features in place only. The jackknife used 200 random orders, not 2000. Bootstrap
intervals for the fixed-order learners were not computed. The registration reference fixed for the
full configuration failed on two fields and was not replaced. No post hoc analysis was added.

Things a reader might assume and should not: the "qualifying" tiles are defined on the AFM of the
scored tiles only, as in the retrospective; a policy is never told it has found a target (the
evaluator stops the clock); tiles without recorded AFM cost nothing for any policy; the priors of
each field come from the other three fields' complete AFM, which a new sample would not have unless
it resembles one of these.

## 11. Reproduce

```
.venv/bin/python -I scripts/run_loop.py --workers 7        # about 30 min; writes outputs/loop/stage_*.json, results.*
.venv/bin/python -I scripts/run_loop.py --stage report     # tables from the saved stage files, seconds
.venv/bin/python -I scripts/loop_session.py                # one loop through the MCP server; transcript
.venv/bin/python -I scripts/figures/fig6_loop.py           # docs/figures/fig6_loop.png, .pdf
.venv/bin/python -I -m pytest -q tests/test_twin.py tests/test_loop.py
```

Test suite after this work: `.venv/bin/python -I -m pytest -q` gives 281 passed, 1 skipped (226 passed, 1
skipped before; 30 of the new tests are in `tests/test_twin.py` and `tests/test_loop.py`, the rest belong
to the metrics work done in parallel).
