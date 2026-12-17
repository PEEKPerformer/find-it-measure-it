# Overnight 14-15 Dec 2026: simulator v2 and a pre-registered sweep of reconstruction networks

Problem 1.22, "Find It, Measure It". The networks reconstruct surface height from the four BSD
quadrants and are scored against AFM. This note covers the cluster half of the overnight push:
- what changed in the simulator, and the evidence for each change;
- how realistic v2 is against v1 (discriminator test);
- the pre-registered sweep of six network variants, and how the variants scored;
- the compute used;
- what did not work.

Real images never left the Mac. The cluster trained on synthetic data only. Every number below
that involves a real image was computed on the Mac:
- the scalar targets, by `scripts/overnight/v2_calibrate.py targets`;
- the discriminator, by `scripts/make_synth.py realism`;
- the selection-region scores, by the Mac agent's `scripts/overnight/eval_ckpt.py`.

The report region was not scored.

## Summary

**What v2 adds.** Six config-gated terms, calibrated from scalar statistics of the real images:
- relief darkening;
- film darkening of tall polymer particles;
- a composition quadrupole;
- solenoidal charging;
- a smooth gain field;
- long-wave relief.

With the old configs the simulator output is bit-identical to before (SHA-256 fingerprints in
`tests/test_sim_v2.py`).

On brass, v2 closes the gaps in the sum-slope correlation and the low-k quadrupole. On the broad
field it closes the curl gap and narrows the sum-slope gap by about 40 %. It does not close:
- the broad field's dark sum tail;
- the excess curl on brass and fine.

**Realism.** By the discriminator, v2 is no more realistic than the v1 training simulator
(`sim_full`). Calibrated CNN accuracy is 0.59 ± 0.10 against 0.64 ± 0.03, over 3 seeds. The
hand-feature logistic regression separates v2 more easily: 0.785 against 0.742.

**Networks.** Networks trained on v2 are nonetheless better on real data at default inference
(512 px tiles):
- the three v2 control seeds score 0.934-0.979 on the SELECT ratio to classical (mean 0.951);
- the three annealed v1 seeds score 1.023-1.055 (mean 1.041);
- the ranges do not overlap, and the gain is almost all in the 2-8 um band.

At whole-field inference the two ranges overlap (0.800-0.866 against 0.839-0.858).

**Variants.** Of the five single-seed variants:
- the spectral loss (0.898) and the wide network (0.921) pass the pre-registered rule;
- crop384, the auxiliary composition head and the doubled nuisance ranges do not.

**Recommendation.** By the rule I recommend `v2_spec_s0` for 512-tile inference, and as the
first variant to repeat with more seeds. For FINAL, which uses whole-field inference, I
recommend the Mac agent's 9-member ensemble (six v1 members plus the three v2 control seeds,
0.790).

**Compute.** 35.2 A30 GPU-hours. The VPN did not drop.

## 1. What changed in the simulator

Simulator v2 is `configs/sim_v2.json`: `configs/sim_full.json` plus a `v2` block read by new,
config-gated code in `src/fimi/sim.py` (section "v2 additions"). With `sim_default.json` or
`sim_full.json` the output is bit-identical to the pre-overnight simulator. `tests/sim_reference.py`
holds SHA-256 fingerprints of the quadrants, truth, SE, EDS and AFM outputs for:
- 5 scene kinds × 2 seeds;
- 3 measured presets;
- the VLM data path.

The fingerprints were written from the pre-overnight snapshot. `tests/test_sim_v2.py` checks them
against the current code. v2 draws its random numbers from child generators (`Generator.spawn`),
which leave the parent stream untouched. The test confirms that a metal scene with every v2 term
switched off equals the v1 scene of the same seed.

Each term answers one of the four gaps diagnosed before the night. The evidence comes from two
places. The first is scalar statistics of the three real fields (brass, polymer fine, polymer
broad), computed on the Mac (`outputs/overnight/v2_real_targets.json`). The second is the
same statistics on the matching simulator presets, 8 scenes each at 1000 px
(`outputs/overnight/v2_check.json`).

| statistic | field | real | v1 preset | v2 preset |
|---|---|---|---|---|
| corr(sum, slope magnitude) | brass | -0.74 | -0.53 | -0.80 |
| | polymer fine | -0.66 | -0.34 | -0.79 |
| | polymer broad | -0.85 | -0.50 | -0.64 |
| sum, 2nd percentile (log) | polymer broad | -1.09 | -0.53 | -0.55 |
| quadrupole power, 0.05-0.5 cycles/um (log10) | brass | -5.67 | -6.91 | -5.62 |
| | polymer broad | -5.31 | -5.65 | -5.43 |
| quadrupole power, 0.5-2 cycles/um (log10) | brass | -6.15 | -6.84 | -6.52 |
| curl share of slope power, > 8 um | polymer fine | 0.09 | 0.39 | 0.23 |
| | polymer broad | 0.44 | 0.17 | 0.45 |
| curl share of slope power, 4-8 um | polymer fine | 0.089 | 0.20 | 0.085 |
| row-to-row jitter (noise units) | brass | 1.05 | 1.40 | 1.16 |
| | polymer fine | 0.95 | 1.27 | 1.04 |

Seed-to-seed spreads (sd over 8 scenes) are in `v2_check.json`. Two are large:
- the brass sum-slope correlation (0.12 to 0.20);
- the brass low-frequency quadrupole power under v2 (0.67).

### Gap 1: the sum darkens too little at relief and at thick film

Two terms address it.

**Relief darkening.** All four quadrants are multiplied by exp(-a G_r(|grad h|)), where G_r is a
Gaussian average over the interaction range r. The term describes a loss of backscatter yield at
steep relief that the v1 angular response did not produce. Chen 2025 (docs/literature.md) reports
that the secant law does not capture real BSE responses. In v1, the sum correlated with slope
magnitude at -0.34 to -0.53 on the presets, against -0.66 to -0.85 on the real fields. A one-term
grid (`v2_grid.json`, 2 scenes per setting) fitted brass at a = 0.5 and r = 0.1 um (-0.73 against
-0.74). The training range is a = 0-1.2 and r = 0.05-0.6 um, with probability 0.85.

**Tall particles count as film.** The film-thickness gauge measured in
task1_task4_contrast.md §3 is -5.8 nm per 1 % on the fine field and -6.1 nm per 1 % on the broad
field. In coefficient terms that is 1.6-1.8 per um, or 1.2-1.8 per um with the task-1 values.
Tall particles follow the same gauge: -5.1 % observed against -4.5 % predicted from their relief.
In v1 they carried their own random composition contrast (-10 to +10 % on the fine preset, -10 to +30 % on the broad one). In v2 they are film, so the
gauge darkens them. The polymer presets now use:
- a film coefficient of 1.2-1.8 per um (v1: 0-0.5 on the fine field);
- a domain composition remainder of -1 to -2.5 % (v1: -8 to -20 %). The same section measured
  -1.3 to -2.3 % after removing thickness.

The training range of the film coefficient narrowed from 0-2.5 to 0.6-2.2 per um. The coefficient
is stored in `Scene.film_k`. `vlm_data.film_coefficient` recovers it within 5 % (tested).

**Result.** On brass and the broad field, v2 moves the sum-slope correlation toward the real value:
- brass -0.80 against -0.74 real, overshooting by less than one sd;
- broad -0.64 against -0.85 real (v1 -0.50).

The fine field overshoots: -0.79 against -0.66 real (v1 -0.34). Relief darkening is off in the
fine preset, so the tall-particle film term causes this. Its strength is fixed by the measured gauge.

**Not closed.** The darkest tail of the broad field's sum stays far off: 2nd percentile -0.55
against -1.09 real. None of the grid settings reached it (relief strength up to 4 gave -0.72). The
cause was not identified.

### Gap 2: a CNN tells simulated patches from real ones

See section 2. No v2 term was tuned on the discriminator itself; the terms were fitted to the
scalar statistics above.

### Gap 3: few features wider than 8 um

The 0.9 % in vlm_contrast_explainer.md is a label statistic: the share of VLM training features
whose minor width exceeds the 8 um band. For the network, what matters is how much height
variance the training scenes have at long wavelengths.

**Long waves.** v2 adds, in half of the training scenes, 1-3 plane waves with wavelengths of
8-40 um and 5-120 nm rms. Within a 256 px crop these appear as tilt and curvature.

**Broad steps.** In a quarter of scenes v2 adds a step 20-300 nm high whose edge crosses the frame,
with a 0.3-3 um edge width and a gently curved edge. The step band is labeled topography, feature
type `broad_step`. On polymer the added relief is film, so the gauge darkens it.

**Effect.** On 300 synthetic training draws per config at 512 px (median frame 19.9 um;
`outputs/overnight/v2_longwave_stats.json`, synthetic only):

| synthetic training draws | v1 (sim_full) | v2 |
|---|---|---|
| mean share of plane-free height variance at wavelengths > 8 um | 0.26 | 0.45 |
| median share | 0.17 | 0.41 |
| scenes with more than half of the variance above 8 um | 18 % | 44 % |
| scenes with a broad step | 0 % | 25 % |
| labeled features with a bounding box > 8 um on the short side | 1.8 % | 2.1 % |

v2 therefore puts more long-wavelength height in front of the network, but barely changes the
count of labeled features wider than 8 um. The VLM label gap is not closed. Long waves carry no
feature label, and a step's labeled band is its edge, 0.9-9 um wide.

The presets switch long waves and steps off. The real fields' long-wavelength height is unknown on
the Mac side without AFM scoring, so there was no target to fit.

### Gap 4: sim-to-real shifts the network never saw

Four terms change only the measured quadrants, not the truth.

**Composition crosstalk into the quadrupole mode.** The quadrants are multiplied by
1 - K w s_q c, where s_q = +1 for nw and ne and -1 for sw and se, c is the composition contrast,
and w is the leak magnitude. In v1 the brass preset had far too little quadrupole power: -6.91
against -5.67 real at 0.05-0.5 cycles/um, and -6.84 against -6.15 at 0.5-2 cycles/um. With
w = 0.13, brass reaches -5.62 and -6.52. A larger w fits the mid band but overshoots the low band.
The fine field needs almost none (w = 0.03). Training range: |w| = 0-0.25, random sign.

**Charging.** This is a solenoidal (curl-only) slope bias b = (∂ψ/∂y, -∂ψ/∂x) from a smooth random
ψ with a 2-20 um scale. A curl field cannot come from any height map, so integration should reject
it. The broad polymer field has 0.44 of its > 8 um slope power in curl, against 0.17 in v1. The
broad preset uses amplitude 0.016 at 5 um and gives 0.45. Brass (0.02 real) and fine (0.09 real)
already have more curl in v1 than in the real images, so their presets have no charging.
Training: amplitude 0-0.025, probability 0.7 on polymer and 0.25 otherwise.

**Gain fields.** Each quadrant gets a smooth gain field: a ramp plus a 3-30 um random field, 0-1.2 %.
On brass it raises the low-frequency quadrupole power, but it also adds curl that brass does not
show (0.39 at 2.4 %). The brass preset therefore uses the quadrupole crosstalk instead. The broad
preset uses 1 % at 20 um. Training probability: 0.5.

**Scan-line artifacts.** These are per-quadrant row offsets and glitch rows, in units of the pixel
noise. The real fields show no row jitter beyond the v1 noise model: 1.05, 0.95 and 0.67, against
1.40, 1.27 and 0.72 in v1. A row offset of 0.1 noise units already raises the statistic to 3.4.
The presets therefore have none. Training keeps a small augmentation: offsets 0-0.03, glitch rows
up to 0.2 %, probability 0.3. This term has no support in the real data.

Shadowing was already in v1 and is unchanged.

### Calibration procedure and its limits

- `v2_calibrate.py targets` (Mac, `-I`) wrote nine scalar statistics per real field. They are
  scalars only, and those scalars were the only real-data product that went to the cluster.
- `v2_calibrate.py grid` (cluster CPU, 288 simulations in 104 s) varied one term at a time on each
  preset, with the other v2 terms off.
- `v2_calibrate.py pick` ranked the settings by distance in seed-spread units.
- I then chose the preset values by hand from those tables and checked all terms together
  (`v2_calibrate.py check`, 8 scenes per preset, v1 alongside). One round of adjustment
  followed: brass relief 0.6 → 0.5 and quadrupole 0.18 → 0.13, after the combined check
  overshot the brass quadrupole power.

The training ranges are wider than the preset values. Each covers the three fitted values with
margin, because the network must work on fields that are not these three.

Limits:
- Two scenes per grid setting and eight per check is small. The brass statistics vary with the
  scene by up to 0.2.
- The statistics are field-level averages. They do not test whether the darkening sits on the
  right features.
- The fit uses three fields only.

## 2. Discriminator: v1 against v2

### Setup

The test is `scripts/make_synth.py realism`, run on the Mac with `-I` under the Mac lock. It used
the same split as rounds r0-r3:
- real patches: image columns 0-56 % for training, 62-100 % for testing;
- simulated patches: 3 of each preset's 5 fields (1000 px) for training, 2 for testing.

I added `--sim-config` and `--seeds`; the defaults keep the old behavior. The seed sets the patch
balancing and the order and initialization of the CNN. The real split and the simulated fields
stay fixed. Seed 0 reproduces r3 exactly: v1 seed 0 gave 0.849, 0.695, 0.554, 0.779 and 0.895,
the r3 values. `--no-full-channels` retrains only the noise-channel single-channel CNN, not all five.

Two discriminators are reported:
- the **calibrated** one compares real patches with the presets fitted to each field;
- the **training-distribution** one compares real patches with patches from the domain-randomized
  distribution the networks train on.

I ran three configs:
- `sim_default.json`, the config of rounds r0-r3;
- `sim_full.json`, the config the v1 networks trained on, and the base of v2;
- `sim_v2.json`.

The only difference between the first two is the training PSF range: 0.3-1.6 px against
0.3-4 px. The presets draw their PSF from that range too, so the calibrated test is affected.

### Results

Accuracy is balanced accuracy on the held-out test patches. Values are mean ± sd over 3 seeds;
0.5 means the simulated patches cannot be told from real ones. Outputs:
`outputs/sim/realism_d_v1.json`, `realism_d_v1full.json` and `realism_d_v2.json`.

| discriminator | sim_default (r3) | sim_full (v1 training) | sim_v2 |
|---|---|---|---|
| calibrated CNN, accuracy | 0.738 ± 0.098 | 0.643 ± 0.025 | 0.593 ± 0.095 |
| calibrated CNN, AUC | 0.826 ± 0.084 | 0.745 ± 0.058 | 0.707 ± 0.116 |
| calibrated CNN without the noise channel | 0.685 ± 0.010 | 0.635 ± 0.014 | 0.645 ± 0.031 |
| calibrated CNN, noise channel alone | 0.565 ± 0.017 | 0.476 ± 0.006 | 0.478 ± 0.013 |
| calibrated logistic regression on hand features | 0.787 ± 0.008 | 0.742 ± 0.004 | 0.785 ± 0.009 |
| training-distribution CNN, accuracy | 0.932 ± 0.032 | 0.908 ± 0.032 | 0.915 ± 0.031 |
| training-distribution CNN, AUC | 0.978 ± 0.013 | 0.965 ± 0.038 | 0.960 ± 0.029 |

**What changed.** Against `sim_full`, the v2 terms did not make the simulated patches measurably
harder to tell from real ones.
- The calibrated CNN fell from 0.643 to 0.593, which is inside the seed spread. One v2 seed
  collapsed: it called 95 % of all test patches simulated, so its accuracy of 0.489 reflects a
  degenerate threshold rather than indistinguishable data.
- Without the noise channel the CNN is unchanged (0.635 against 0.645).
- The training-distribution CNN is unchanged (0.908 against 0.915).
- The hand-feature logistic regression got easier, from 0.742 to 0.785. Its sd is about 0.01, so
  this is a real change. The leading single features are the same under both configs: high-pass
  slope spread, lag-1 row correlation of the high-pass slopes and log sum, and slope kurtosis. One
  feature enters the top list only in v2: kurtosis of the log sum (median 0.31 real, 0.14
  simulated).

**The drop from the earlier number.** Most of the drop from the r3 figure (0.85, a single seed)
comes from two things that predate tonight:
- the wider PSF range of `sim_full.json`, which took the CNN from 0.738 to 0.643;
- seed variation: r3's seed is the highest of the three `sim_default` seeds.

The v2 changes were fitted to field-level statistics, and the table in section 1 shows they moved
those statistics toward the real fields. The patch-level discriminators do not see the
improvement. The scalar statistics and the discriminator measure different things. Getting the
field averages right does not remove the local texture differences the discriminators use.

## 3. The sweep as pre-registered

`outputs/overnight/sweep_plan.md` was written before any full job was submitted and before any v2
network was scored. It is not edited after the fact, apart from two factual corrections: the
deadline line and the submission record. In brief:
- every run trains on v2 synthetic data with the v1 network and loss, unless its variant says
  otherwise;
- the step cap is 120 000, with a cosine learning rate annealed to a time budget;
- the run is scored on its final weights, with a height-sd inflation calibrated on its own
  synthetic validation set;
- two runs share one A30 GPU.

| run(s) | one change against v2_ctrl | hypothesis |
|---|---|---|
| v2_ctrl s0, s1, s2 | none | v2 data alone lowers the selection-region RMSE ratio to classical below the v1 seeds |
| v2_spec_s0 | band-weighted spectral height loss (0.5-2, 2-8, > 8 um), weight 0.2 | improves the 0.5-8 um band and steadies the long-wave gain |
| v2_crop384_s0 | 384² crops, batch 7 | more context per crop improves 2-8 and > 8 um |
| v2_aux_s0 | auxiliary head regressing the composition contrast, weight 0.1 | separating composition from relief darkening stops slope suppression at dark features |
| v2_nuis_s0 | every v2 nuisance range doubled (`sim_v2_strong.json`) | wider nuisance coverage helps on real data at some synthetic cost |
| v2_wide_s0 | widths 48-96-192-288-288, dilations 1-2-4-8 (13.6 M parameters) | capacity is not the limit |

**Decision rule.** A variant beats the control only if its primary ratio is below the best of
the three v2_ctrl seeds. v2 beats v1 only if the mean of the three v2_ctrl seeds is below the mean
of the three v1 seeds (annealed weights) and the two ranges do not overlap.

**Baselines.** The v1 baselines are the annealed weights (step 120 000). The `best.pt` of each v1
seed, selected by validation NLL, is an early model: step 4 000, 26 000 and 2 000 for s0, s1 and
s2. The Mac agent found the same thing independently.

## 4. Results

All eight runs finished. Seven reached the 120 000-step cap; `v2_wide_s0` stopped on the time
budget at 109 863 steps. Every run was pulled to the Mac and scored by 06:07.

The selection-region (SELECT) numbers come from `outputs/overnight/ledger.jsonl` and were written
by the Mac agent's `eval_ckpt.py` at default inference (512 px tiles, 64 px overlap, no
test-time augmentation). The whole-field column was scored by the Mac agent with one 1024 px
tile; it is in the same ledger under `<run>_tile1024`. The table is generated by
`scripts/overnight/sweep_table.py` (`outputs/overnight/sweep_table.md`).

Columns:
- **sim val**: FC relative height RMSE on the 64-scene synthetic validation sets of v1 and v2.
- **SELECT**: geometric mean over the three fields of the 0.5-8 um RMSE ratio to classical
  integration. Lower is better; 1.0 is classical. This is the pre-registered primary metric.
- **2-8 um, > 8 um**: the band RMSE ratio to classical, and the mean correlation with AFM above
  8 um.
- **cov95**: share of AFM pixels inside the network's 95 % height interval.

| trial | sim val v1 / v2 | SELECT | 0.5-2 um | 2-8 um | > 8 um corr | brass / fine / broad (nm) | cov95 | whole field |
|---|---|---|---|---|---|---|---|---|
| classical | | 1.000 | 1.000 | 1.000 | 0.22 | 2.97 / 5.64 / 9.39 | | |
| v1_full_s0_last | 0.191 / 0.304 | 1.055 | 1.041 | 1.023 | 0.33 | 3.17 / 6.51 / 8.95 | 0.59 | 0.839 |
| v1_full_s1_last | 0.181 / 0.305 | 1.023 | 1.029 | 1.012 | 0.23 | 3.70 / 6.56 / 6.94 | 0.61 | 0.845 |
| v1_full_s2_last | 0.175 / 0.293 | 1.045 | 1.040 | 1.033 | 0.13 | 3.51 / 6.89 / 7.44 | 0.59 | 0.858 |
| v2_ctrl_s0 | 0.187 / 0.206 | 0.941 | 1.017 | 0.889 | 0.37 | 3.21 / 6.46 / 6.33 | 0.66 | 0.831 |
| v2_ctrl_s1 | 0.210 / 0.216 | 0.934 | 1.011 | 0.884 | 0.29 | 2.92 / 6.32 / 6.95 | 0.66 | 0.800 |
| v2_ctrl_s2 | 0.206 / 0.205 | 0.979 | 1.029 | 0.934 | 0.35 | 3.28 / 6.53 / 6.90 | 0.64 | 0.866 |
| v2_spec_s0 | 0.221 / 0.243 | **0.898** | 0.996 | 0.841 | 0.43 | 3.28 / 6.11 / 5.69 | 0.74 | 0.880 |
| v2_crop384_s0 | 0.220 / 0.246 | 0.977 | 1.019 | 0.942 | 0.23 | 3.77 / 6.29 / 6.19 | 0.66 | 0.820 |
| v2_aux_s0 | 0.193 / 0.203 | 1.041 | 1.034 | 1.009 | 0.22 | 3.28 / 6.37 / 8.50 | 0.62 | 0.872 |
| v2_nuis_s0 | 0.241 / 0.227 | 1.049 | 1.025 | 1.032 | 0.12 | 4.00 / 6.14 / 7.38 | 0.63 | 0.902 |
| v2_wide_s0 | 0.202 / 0.204 | **0.921** | 1.012 | 0.860 | 0.47 | 3.01 / 6.40 / 6.38 | 0.67 | 0.820 |

For reference, the early v1 checkpoints the ledger first held (`full_s*`, best validation NLL)
scored 1.025, 0.951 and 1.055. Their three-member ensemble scored 0.923.

### v2 against v1

**Default inference: v2 is better.** The three v2_ctrl seeds score 0.934-0.979 (mean 0.951).
The annealed v1 seeds score 1.023-1.055 (mean 1.041). The ranges do not overlap, so by the
pre-registered rule v2 is better than v1. Almost all of the gain is in the 2-8 um band:
0.88-0.93 against 1.01-1.03. The 0.5-2 um band moves little: 1.01-1.03 against 1.03-1.04. The
> 8 um correlation rises from 0.13-0.33 to 0.29-0.37.

**Uncertainty.** The 95 % intervals cover 0.64-0.66 of AFM pixels against 0.59-0.61 for v1. That
is better but still far from 0.95.

**Synthetic validation.** v2 costs a little on v1's validation set (0.19-0.21 against 0.18-0.19)
and gains a lot on its own (0.21 against 0.29-0.31). That is the expected direction of a
distribution shift.

**Whole-field inference: no difference.** With one 1024 px tile, the Mac agent's setting, the
two ranges overlap: v2_ctrl 0.800-0.866 (mean 0.832) against v1 0.839-0.858 (mean 0.847). The
v2 advantage at default tiles is mostly an advantage at 512 px tiles. Whole-field inference
recovers most of it for the v1 networks too.

### The variants (one seed each; the control's seed range is 0.934-0.979)

- **v2_spec_s0 (spectral loss)**: 0.898, below the best control seed, so it passes the rule.
  - The gain is on the polymer broad field: 5.69 nm against 6.33-6.95.
  - Band by band it is the best run at 0.5-2 um (0.996) and 2-8 um (0.841), with the second-best
    > 8 um correlation (0.43).
  - The fold-to-fold gain spread is 0.14, against 0.16-0.19 for the control. The hypothesis
    predicted that.
  - Its 95 % coverage is the highest (0.74).
  - It is worse on both synthetic validation sets. At whole-field inference it scores 0.880,
    worse than all three control seeds.
- **v2_wide_s0 (13.6 M parameters)**: 0.921, just below the best control seed (0.934), so it
  passes the rule by 0.013. The hypothesis was that capacity is not the limit. The margin is
  half the control's seed sd (0.024), so this single seed does not settle it either way. It is
  the best run above 8 um (correlation 0.47). At whole field it scores 0.820, inside the
  control range.
- **v2_crop384_s0 (more context per crop)**: 0.977, inside the control range. The hypothesis
  named the 2-8 and > 8 um bands, and both are worse than the control: 0.942 against
  0.884-0.934, and correlation 0.23 against 0.29-0.37. Rejected at default inference. At whole
  field it scores 0.820, inside the control range (0.800-0.866).
- **v2_aux_s0 (composition head)**: 1.041, worse than every control seed. The polymer broad
  field degrades to 8.50 nm. The 0.5-2 um band, where slope suppression at small dark features
  would show, does not improve either (1.034). Rejected.
- **v2_nuis_s0 (nuisance ranges doubled)**: 1.049, the worst v2 run. It is worse on brass (4.00
  nm) and broad (7.38 nm). The hypothesis predicted a gain on real data at some synthetic cost.
  The synthetic cost appeared (0.241 on the v1 validation set against 0.19-0.21); the real gain
  did not. Rejected.

### Recommendation

The pre-registered rule picks `v2_spec_s0`: the lowest SELECT ratio (0.898) among the variants
below the best control seed. This rests on one seed. Its advantage also reverses at whole-field
inference (0.880 against 0.800-0.866 for the control). I therefore recommend it only for
512-tile inference, and as the first variant to repeat with two more seeds.

At whole-field inference, which the FINAL selection uses, the evidence favors no single
variant. The best single network there is `v2_ctrl_s1` (0.800). The three v2_ctrl seeds are the
best-supported v2 models, but at whole field they do not beat the annealed v1 seeds. The Mac
agent's whole-field ensembles (its 04:55 update) are where v2 helps:
- the three v2_ctrl seeds: 0.818;
- the six v1 members: 0.817;
- the six v1 members plus the three v2_ctrl seeds: 0.790, the best network-only map on SELECT.

So for FINAL I recommend the 9-member whole-field ensemble, not any single v2 variant.

**Why the tile size matters.** The Mac agent found (`scripts/overnight/e6_gnstats.py`) that
`full_s1` at 512 px tiles, with every GroupNorm layer frozen to whole-field statistics, scores
0.840: the same as whole-field inference (0.841) and far from plain 512 px tiles (0.951). The
tile effect therefore comes from per-tile normalization statistics, not from missing context.
The v2 advantage at default tiles may mean that v2 training makes the networks less sensitive
to those statistics. That would explain why the advantage disappears at whole field. I have not
tested this. The synthetic validation metrics are computed on 256 px crops and cannot see the
effect.

There was no time for the permitted two-seed repeat of the best variant. When spec scored
(05:02), about 1.5 h of the night remained, against the 8 h a 120k-step run needs.

## 5. Compute

All figures are from `sacct`. Every GPU job had one A30, 32 CPUs and 80 GB, and ran two trainings
side by side.

| jobs | what | wall time each | GPU-hours | queue wait |
|---|---|---|---|---|
| 35318401-03 | smoke tests, 300 steps, 2 variants per job | 2.0-2.4 min | 0.11 | 18 s |
| 35318739 | v2_ctrl s0 + s1 | 7 h 57 min | 7.95 | 85 s |
| 35318740 | v2_ctrl s2 + spec | 8 h 23 min | 8.38 | 85 s |
| 35318741 | crop384 + aux | 9 h 20 min | 9.34 | 85 s |
| 35318742 | nuis + wide | 9 h 27 min | 9.45 | 85 s |
| **total** | | | **35.2** | |

**Queue waits.** The four full jobs were submitted at 20:32:30 and started at 20:33:55. Most of
the 85 s was their dependency on job 35318738, which built the v2 validation sets.

**Training times.** Training took between 465 min (ctrl_s2) and 566 min (wide). The 566-min
budget ran out only for wide, which stopped at 109 863 of 120 000 steps. Each job then spent
about 8-10 min on the synthetic validation and fp16 export.

**Throughput.** Throughput with two runs on one GPU:
- ctrl, nuis: 4.2 it/s;
- aux: 3.3-3.7 it/s;
- crop384: 2.8-3.0 it/s.

A run left alone on a GPU sped up: spec 6.4 it/s, wide 5.9 it/s.

**CPU jobs.** About 4 CPU-hours, all on `general` or `debug`, each waiting 26 s or less:
- calibration grid 35318342: 32 CPUs, 1 min 44 s;
- preset checks 35318487 and 35318702: 32 CPUs, about 20 s each;
- v1 export 35318420: 8 CPUs, 12 min 18 s;
- sim_val debug 35318443: 8 CPUs, 4 min 20 s;
- validation sets 35318738: 4 CPUs, 40 s;
- long-wave statistics 35318771: 32 CPUs, 17 s;
- v1 sim_val 35318856: 8 CPUs, 2 min 16 s.

**Scratch.** `overnight/` holds 1.6 GB: eight runs plus the three v1 exports, with full
checkpoints, and two 80 MB validation sets. I deleted the smoke checkpoints and run
directories. The project's scratch total is 24 GB.

**Mac link.** Each fp16 checkpoint (10.8 MB; wide 27 MB) took 1.5-7 min to pull:
- one pull alone: 26 kB/s (04:23) and 116 kB/s (06:01);
- two pulls in parallel: about 140 kB/s combined (04:35).

From a run finishing to its ledger row took 3-13 min.

**VPN.** The VPN did not drop during the night. No restart was needed.

## 6. What failed or is unresolved

**Simulator gaps v2 did not close.**
- The broad field's dark sum tail (common_p02: real −1.09, v2 −0.55) is not reproduced.
- The fine field's sum-slope correlation overshoots (real −0.66, v2 −0.79).
- Brass and fine have more curl in the simulator than in the real images (fine > 8 um: real
  0.09, v2 0.23). No additive term can remove it.

**Realism.** By the discriminator, v2 is not measurably more realistic than `sim_full`
(section 2). The logistic regression on hand features finds v2 easier to separate (0.785
against 0.742). So whatever v2 did for the networks, it did not do it by making patches look
more real to a classifier.

**Variants.** Three of the five variants failed their hypotheses:
- crop384 (0.977);
- aux (1.041);
- nuis (1.049).

The two that passed, spec and wide, each rest on one seed. Wide passed by 0.013, about half the
control's seed sd. There was no time for the allowed two-seed repeat: a full run needs about
8 h, and the first variant score arrived at 05:02.

**Tile dependence.** The v2 advantage over v1 holds only at 512 px tiles. At whole-field
inference the v2_ctrl and v1 ranges overlap (section 4). Spec, the variant the rule
recommends, is worse at whole field (0.880) than every control seed.

**Wide training.** Wide stopped at 109 863 steps on the time budget, so it saw 8 % fewer steps
than the other runs. Its learning rate still reached the 1e-5 floor of the schedule.

**Pipeline problems, all fixed during the night.**
- The first fetch loop pulled and scored in one queue, so pulls waited behind evals. It was
  split into a pull loop and a score loop at 01:14.
- The pull loop pulled one run at a time; at 04:34 it was changed to pull all finished runs at
  once.
- My locked jobs could not get the Mac lock while the Mac agent's queue started each item
  immediately. The Mac agent added a 45 s gap between items.

**Bookkeeping.**
- The frozen `sim_v2.json` comment says "FROZEN ~20:40"; the actual freeze was 20:32. I left the
  comment unchanged so the md5 in SIM_V2_READY stays valid.
- The smoke tests ran on the provisional v2 config. That config differed only in preset values
  and in the training ranges of the nuisance terms.

**GPU limit.** From about 21:00, a job from another agent (`vlm2_lora`, on gpu47) ran alongside
my four. That made five GPU jobs under our user at once, against the four-job limit in the
brief. I did not touch it, because it is not mine.
