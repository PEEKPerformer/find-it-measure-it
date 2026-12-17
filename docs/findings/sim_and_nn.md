# Calibrated BSD simulator and a neural slope/height reconstructor trained only on synthetic data

Scope: Part 1 (instrument simulator, `src/fimi/sim.py`), Part 2 (network, `src/fimi/nn/`) and
Part 3 (real-data test against AFM, `scripts/eval_recon_real.py`). The network never sees sponsor
data in training; the simulator defaults are plain numbers in `configs/sim_default.json`.

**Status: the only trained model is a 15-minute laptop smoke run. Every network number below is
PRELIMINARY.** The full run is specified in section 6 and has not been run.

Every number below is written by a script in the repo:

| numbers | command | output |
|---|---|---|
| realism statistics and discriminators | `.venv/bin/python -I scripts/make_synth.py realism --tag r3` (5-11 min) | `outputs/sim/realism_r{0,1,2,3}.json`, `_spectra.png`, `_images.png`, `.log` |
| scene previews | `.venv/bin/python scripts/make_synth.py preview` | `outputs/sim/preview_<kind>.png` |
| smoke training | `.venv/bin/python scripts/train_recon.py --config configs/recon_smoke.json` (15 min, Apple M2, MPS) | `outputs/nn/runs/smoke/{log.csv,result.json,best.pt}`, `outputs/nn/smoke_train.log` |
| synthetic benchmark | `.venv/bin/python scripts/train_recon.py --eval-sim outputs/nn/runs/smoke/best.pt` (about 10 min) | `outputs/nn/runs/smoke/sim_eval.json`, `sim_eval_summary.png`, `sim_eval_examples.png` |
| real-data scores | `.venv/bin/python -I scripts/eval_recon_real.py --ckpt outputs/nn/runs/smoke/best.pt` (about 5 min) | `outputs/nn/real/eval_real.json`, maps `*.npy`, `*_maps.png`, `outputs/nn/eval_real_smoke.log` |

Rounds r0-r2 of the realism check were run with earlier versions of the preset block of
`configs/sim_default.json` (the change log is in its `measured._note`); r3 and everything after it
use the committed file. Tests: `.venv/bin/python -m pytest tests/test_sim.py tests/test_nn.py -q`
(24 tests, synthetic only, about 5-15 s on CPU).

## 1. Simulator (`fimi.sim`)

Forward model per quadrant i (docstring of `fimi/sim.py`):

    S_i = o_i + G_i A C T(theta) R_i(n) V_i E D (1 - K u_i . w c) + noise

- **R_i(n), the detector response.** The fraction of a cos^m emission lobe about the local normal
  that reaches each annular quadrant sector. Geometry: r_in 3 mm, r_out 9.35 mm, height = WD - 2.8 mm,
  measured azimuths. It is integrated numerically (look-up table in arctan(slope)), so it is
  nonlinear and saturates at steep slopes. Its small-slope limit equals
  `fimi.bsd.detector_slope_sensitivity` within 2 % (`test_small_slope_sensitivity_matches_lambertian_prior`).
  The true K differs from the nominal Lambertian K by the drawn emission exponent and geometry errors.
- **V_i, cast shadows.** Horizon-based shadowing toward each quadrant's elevation range.
- **Composition and tilt.** C is the blurred eta(Z) yield. T is the tilt yield. E is edge
  brightening. D is common-mode directional shading.
- **Composition leak.** w c is the composition-to-slope leak.
- **Per-quadrant gains and offsets.**
- **Noise.** Shot plus read noise, partly common to the four quadrants, MA(1)-correlated along the
  fast axis, with per-quadrant level and row jitter.
- **Acquisition artifacts.** The frame-start transient (NaN rows, spikes, decaying offset),
  saturation and quantization.
- **Other channels.** An SE image, coarse two-element EDS maps (Poisson counts), and an AFM
  "measurement". The AFM includes tip dilation (35 deg, 5-15 nm), resampling to the AFM pixel,
  trace/retrace feedback lag with a downhill "parachute" limit, line offsets, a frame-start
  transient, bow, and noise at 1.5-5 nm. It is leveled with `fimi.afm.level`.
- **Scene generators** (each returns height, eta, a cause map (0 none, 1 topography,
  2 composition, 3 both), a feature-id map and a feature table with type, bbox, height, composition
  contrast and cause):
  - metal: phases with a small Z contrast and an optional step; scratches 0.08-0.5 um wide and
    3-50 nm deep; irregular steep-walled pits up to 0.5 um deep with dark floors; particles;
  - polymer: domains 0.3-3 um across, protruding or recessed by up to 60 nm; dimples; tall
    particles; 100-300 nm mounds; film-thickness-linked composition;
  - composite: Voronoi plateaus 100-300 nm high with strong Z contrast;
  - self-affine rough surfaces;
  - mixtures of the above.
- **Training distribution.** Every range in `configs/sim_default.json` is wider than measured:
  - rotation ±60 deg;
  - pixel 20-60 nm;
  - SNR 8-150;
  - leak up to 0.3;
  - fast-axis MA from -0.15 to 0.6;
  - per-quadrant noise ±15 %;
  - PSF 0.3-1.6 px;
  - background correlation length 0.2-15 um.
- **Presets.** `measured.brass_main`, `polymer_fine` and `polymer_broad` hold the measured values of
  each field, used only for the realism check: azimuths, WD, medians, per-quadrant noise, leak,
  fast-axis correlation, and scene statistics from `docs/findings/afm.md` sections 5 and 7.

**Not modeled.** Charging and beam deflection (they enter only through the generic leak term).
Contamination build-up. Detector cross-talk between quadrants beyond a shared noise fraction. The
true energy- and tilt-dependent BSE angular distribution (a cos^m lobe about the normal stands in
for it, so composition cannot change the angular distribution). Energy filtering. Re-emission from
pit walls. Lateral spread of the interaction volume beyond a Gaussian PSF. Scan distortion and drift.

Speed: about 50-85 ms per 256² scene on one core (73 ms metal, 56 polymer, 83 composite, 52 rough,
58 mixture). It is fast enough to generate training data on the fly, so no shards are stored.

## 2. Realism: how far is the simulation from the real fields?

`make_synth.py realism` compares each real field with 5 simulated 1000² fields drawn from its preset
("calibrated"), and with 240 scenes from the training distribution. It computes:

- binned power spectra of the pair differences, the sum and the quadrupole mode;
- histograms;
- curl fraction by band;
- corr(sum, |slope|);
- mode noise and lag-1 noise correlations;
- the inter-quadrant noise correlation.

It then trains a small CNN discriminator on 64² patches of the network's input channels. Real
patches are split by column (train on x < 0.56 W, test on x > 0.62 W); simulated patches are split
by field. A logistic regression on hand features gives a second, interpretable discriminator.
Accuracy 0.5 means indistinguishable.

| round | change | calibrated CNN acc (AUC) | without the noise channel | hand-feature logreg | training-distribution CNN acc (AUC) |
|---|---|---|---|---|---|
| r0 | first version | 0.940 (0.988) | 0.730 | 0.944 | 0.919 (0.964) |
| r1 | AFM-measured scene statistics per preset; fast-axis noise correlation matched to the real quadrupole lag-1; wider training background ranges | 0.689 (0.773) | 0.703 | 0.748 | 0.889 (0.942) |
| r2 | lower composition contrast of polymer domains and particles, dome-like domains, wide mound edges, smoother brass background | 0.826 (0.959) | 0.720 | 0.790 | 0.889 (0.942) |
| r3 | measured per-quadrant noise for the presets; per-quadrant noise jitter in training | 0.849 (0.922) | 0.695 | 0.779 | 0.895 (0.963) |

How to read this:

- **The noise level was the strongest single tell, and it is reduced, not removed.** In r0 the CNN on the noise
  channel alone reached 0.80. In r3 it reaches 0.55. A 3-20 % mismatch in the noise level (for
  example the real polymer-broad SW quadrant is 25 % noisier than the other three) was enough to
  identify a field. In r3 the fast-axis lag-1 of the quadrupole matches within 0.005 (real -0.129,
  -0.155, -0.328), and the field noise constant matches within 0.01-0.05 in log10.
- **The full calibrated CNN is unstable between rounds (0.69-0.85).** It has only three real fields
  to learn from, and its per-field real recall flips (brass 0.0 in r1, 1.0 in r2). The stable
  number is the CNN without the noise channel: **0.70 in r3 (0.73 in r0)**. We record the remaining
  gap as 0.70-0.85 accuracy, calibrated.
- **The training-distribution discriminator stays at 0.89-0.92.** That is expected, because the
  training distribution is deliberately much wider than the three fields.
- **The remaining differences** (`realism_r3_spectra.png`, top single features in `realism_r3.json`):
  - Brass: the real pair-difference spectrum falls faster above 1 cycle/um. This suggests a wider
    signal PSF (15 kV interaction volume) than the 0.3-1.6 px simulated. The real quadrupole has
    15x more power than noise at wavelengths above 1 um near the large pit, which the model does
    not produce. The high-pass inter-quadrant correlation is 0.08 real vs 0.12-0.26 simulated.
  - Polymer fine: the real quadrupole has a bump at the domain scale (about 1 cycle/um), so
    composition changes the BSE angular distribution (not modeled). The simulated sum still has
    about 10x the real power at 0.1-0.3 cycles/um, and the simulated slope kurtosis is higher
    (0.09 vs 0.02).
  - Polymer broad: the real curl fraction above 8 um is 0.44 (leak in the dark film region),
    against 0.18 simulated.
  - All fields: corr(sum, |slope|) is weaker in simulation (real -0.74 / -0.66 / -0.85; simulated
    -0.23 to -0.83).

Recommended simulator changes for the next iteration (not made here, so that the smoke results
stay reproducible from the committed config):
- widen the PSF to 0.3-4 px;
- add a composition-to-quadrupole term next to the dipole leak.

## 3. Network (`fimi.nn`)

- **Inputs** (`features.prepare_inputs`, shared by simulated and real data), 6 channels, invariant
  to gain and offset:
  - the linear slope estimate M r / K_nom, which absorbs the detector rotation (r is each
    quadrant's offset-corrected, median-flat-fielded fraction of the four-quadrant mean);
  - the quadrupole / K_nom;
  - the log common mode;
  - log10 of the expected slope noise, from row-to-row differences;
  - a validity mask.

  Real fields use the data-fitted detector geometry of `fimi.bsd.reconstruct` and K_nom from the
  saved detector geometry (`bsd.vendor_prior_gain`). Nothing is fitted to AFM.
- **Outputs.** slope_x and slope_y in true units, per-pixel log-variance, and a 4-class
  cause-of-contrast map. Targets have their crop mean removed, because a field-mean tilt is not
  observable once quadrant gains are unknown.
- **Model.** Residual U-Net with GroupNorm and SiLU, a dilated bottleneck, fully convolutional,
  reflect-padded. Full: widths 32-64-128-192-192, 5.4 M parameters. Smoke: 16-32-64-128,
  1.1 M parameters.
- **Loss.** beta-NLL (beta 0.5), plus 0.1 x height loss (differentiable Frankot-Chellappa,
  plane-free), plus 0.1 x cause cross-entropy.
- **Height.** Weighted screened-Poisson integration (`fimi.bsd.integrate_poisson`, weights = inverse
  predicted variance clipped to [0, 1]).
- **Height uncertainty.** Slope fields are drawn from the predicted Gaussians, integrated with the
  same operator, and the spread is smoothed by 2 px. Independent per-pixel draws ignore the spatial
  correlation of real errors, so the spread is multiplied by an inflation factor calibrated on the
  synthetic validation set (ratio of mean squares), which is stored in the checkpoint.
- **Training** (`scripts/train_recon.py`, `fimi.nn.train`):
  - JSON config with `--set key=value` overrides;
  - data generated on the fly by DataLoader workers (seeded per step and worker, so resumption
    is deterministic);
  - AMP (bf16 on CUDA if supported);
  - warmup plus cosine learning rate;
  - atomic checkpoints `last.pt` / `best.pt`, and `--resume`;
  - SIGUSR1/SIGTERM trigger a checkpoint and a clean exit;
  - wall-clock limit;
  - a deterministic validation set saved as `outputs/sim/val_256.npz` and keyed by a hash of the
    simulator config;
  - CSV log.

## 4. Smoke run and synthetic benchmark (PRELIMINARY)

**Smoke training** (`configs/recon_smoke.json`, `outputs/nn/runs/smoke/log.csv`):

- 1.1 M parameters, 128² crops, batch 8, on MPS;
- stopped by the 15-minute wall-clock limit at step 3373, at 2.4-8 it/s (slowed by concurrent jobs);
- `best.pt` is step 2000 (best validation NLL).

On the 64-scene synthetic validation set (256²), from step 500 to step 3000:

| metric | step 500 | step 3000 |
|---|---|---|
| pooled slope RMSE | 0.121 | 0.102 |
| Frankot-Chellappa relative height RMSE | 0.61 | 0.30 |
| cause accuracy | 0.78 | 0.90 |
| slope coverage, 68 % / 95 % | 0.76 / 0.92 | 0.77 / 0.95 |

Height-uncertainty calibration (16 validation scenes): the sampled height sd had to be inflated
5.2x. Coverage went from 0.25 / 0.43 raw to 0.74 / 0.87 inflated.

**Synthetic benchmark** (`sim_eval.json`):

- 30 held-out 512² scenes, 6 of each kind, seed 54321, drawn from the committed config. The smoke
  model was trained before the ±15 % per-quadrant noise jitter was added, so this is a slight
  distribution shift for it.
- Heights are compared after plane removal. The baselines get the same inputs a user has: estimated
  azimuths, nominal offset, gain 1/K_nom.
- The oracle knows the true offsets, gains, azimuths and K_true; its common mode is clamped as in
  the network input.

Median over scenes:

| method | slope RMSE | height RMSE (nm) | 0.1-0.5 um | 0.5-2 um | 2-8 um | > 8 um | vs simulated AFM, hold-out (nm) |
|---|---|---|---|---|---|---|---|
| network (smoke) | **0.032** | 9.4 | 1.40 | 2.66 | 4.29 | 2.75 | 12.3 |
| classical, data-fitted geometry | 0.105 | 12.3 | 1.87 | 2.89 | 5.37 | 4.90 | 15.4 |
| classical + leak correction | 0.103 | **7.2** | 1.86 | 2.41 | 3.31 | **2.28** | **11.4** |
| classical, known azimuths | 0.105 | 12.6 | 1.87 | 2.88 | 5.52 | 5.02 | 15.6 |
| oracle-gain linear | 0.101 | 9.7 | **1.38** | **1.41** | **3.02** | 2.49 | 13.4 |

The band columns are the median band rms height error in nm. The median true height rms is 21 nm,
and the median true slope rms is 0.062.

- **Head-to-head.** The network beats classical with data-fitted geometry on 22 of 30 scenes in
  height RMSE. It beats classical with leak correction on 13 of 30, and the oracle on 13 of 30.
  Mean height RMSE: network 12.5 nm, classical 22.9, leak-corrected 17.0, oracle 12.4.
- **By scene kind** (median height RMSE, nm):

  | kind | network | classical | leak-corrected | oracle |
  |---|---|---|---|---|
  | composite | 15.7 | 47.6 | 35.9 | 17.2 |
  | metal | 5.0 | 6.5 | 4.8 | 5.1 |
  | polymer | 10.9 | 10.4 | 6.6 | 11.7 |

  The network copes with strong composition contrast. On polymer, classical with leak correction
  is better.
- **Near features** (median slope RMSE):

  | region | network | classical | oracle |
  |---|---|---|---|
  | composition-only edges | 0.036 | 0.104 | 0.108 |
  | all composition edges | 0.070 | 0.129 | 0.108 |
  | pits | 0.085 | 0.095 | 0.081 |
  | cast shadows | 0.247 | 0.232 | 0.210 |

  The network has learned to reject composition contrast at edges. In cast shadows it is the worst
  of the three, and no method is good there.
- **Calibration** (`sim_eval_summary.png`). Slope sigma is well calibrated: pooled coverage
  0.80 / 0.96 against nominal 0.68 / 0.95, and the reliability curve follows the diagonal. Height
  sd matches only on average, through the inflation factor: pooled coverage 0.60 / 0.79, with a
  nearly flat reliability curve. The per-pixel height sd carries little information about where the
  height error is.
- **Failure mode** (`sim_eval_examples.png`). The smoke network under-predicts large-amplitude
  features: pit depth, mound height. It denoises slopes well (3x lower slope RMSE), but part of
  that comes from shrinking large slopes.
- **Nominal sensitivity.** In the benchmark, the median K_nom / K_true is 0.92.

## 5. Real data against AFM (PRELIMINARY, smoke model)

Scoring uses the shared harness `fimi.calibrate.score_heights`, identically for every method:

- the nuisance model is one global gain plus an offset plane;
- the fit is on one spatial half of the AFM overlap and the score on the other half, with 4 folds
  (left/right, right/left, top/bottom, bottom/top), averaged;
- bands are Gaussian band-passes;
- the AFM floor comes from trace minus retrace (d/2) on the same pixels;
- 12 registration-uncertainty draws are made.

Methods:

| method | definition |
|---|---|
| neural | smoke model, weighted Poisson integration |
| classical | `fimi.bsd.reconstruct` defaults |
| classical_leak | the same with leak correction |
| vendor | the instrument's saved height map |

Nothing was tuned on the real data. Hold-out r / RMSE (nm):

| field | method | all | 0.1-0.5 um | 0.5-2 um | 2-8 um | > 8 um | fitted gain (fold mean) |
|---|---|---|---|---|---|---|---|
| brass main | neural | 0.836 / 16.6 | 0.327 / 1.6 | 0.691 / 2.0 | 0.912 / 3.5 | 0.816 / 14.4 | 0.75 |
| | classical | 0.577 / 15.9 | 0.320 / 1.6 | 0.688 / 2.0 | 0.913 / 3.3 | 0.322 / 13.9 | 1.34 |
| | classical_leak | 0.582 / 16.2 | 0.321 / 1.6 | 0.690 / 2.0 | 0.913 / 3.3 | 0.339 / 14.2 | 1.33 |
| | vendor | 0.657 / **10.8** | 0.320 / 1.6 | 0.688 / 1.9 | 0.916 / 2.6 | 0.451 / 9.0 | 0.65 |
| | AFM floor | 0.967 / 2.5 | 0.975 / 0.4 | 0.988 / 0.4 | 0.993 / 0.6 | 0.925 / 2.0 | |
| polymer fine | neural | 0.952 / 14.3 | 0.135 / 1.0 | 0.811 / 3.4 | 0.876 / 2.8 | 0.985 / 12.3 | 1.46 |
| | classical | 0.626 / 12.4 | 0.086 / 1.2 | 0.814 / 3.4 | 0.870 / 2.7 | 0.555 / 10.3 | 2.50 |
| | classical_leak | 0.635 / **12.2** | 0.089 / 1.2 | 0.810 / 3.3 | 0.882 / 2.6 | 0.485 / 10.1 | 2.63 |
| | vendor | 0.528 / 12.7 | 0.083 / 1.4 | 0.815 / 3.2 | 0.870 / 2.6 | -0.236 / 10.7 | 1.38 |
| | AFM floor | 0.991 / 1.3 | 0.803 / 0.5 | 0.997 / 0.4 | 0.998 / 0.3 | 0.948 / 0.7 | |
| polymer broad | neural | 0.825 / 62.2 | 0.140 / 2.0 | 0.655 / 3.9 | 0.784 / 9.1 | 0.826 / 57.0 | 1.18 |
| | classical | 0.919 / 43.5 | 0.087 / 2.1 | 0.673 / 3.7 | 0.790 / 9.3 | 0.947 / 37.6 | 1.78 |
| | classical_leak | 0.618 / **36.1** | 0.085 / 2.2 | 0.678 / 3.6 | 0.854 / 8.3 | 0.531 / 30.5 | 2.59 |
| | vendor | 0.744 / 75.5 | 0.075 / 2.0 | 0.621 / 4.2 | 0.643 / 11.2 | 0.761 / 69.1 | 0.45 |
| | AFM floor | 0.997 / 2.4 | 0.984 / 0.3 | 0.998 / 0.3 | 0.999 / 0.7 | 0.995 / 1.8 | |

**The smoke network does not beat classical integration on real AFM.** Held-out total RMSE is
16.6 / 14.3 / 62.2 nm for the network against 15.9 / 12.4 / 43.5 for classical (36.1 with leak
correction on polymer broad). The vendor map is best on brass (10.8 nm). In detail:

- **0.1-8 um bands.** The network equals classical to within 0.01 in r and 0.2 nm in RMSE.
  At 0.1-0.5 um on both polymer fields it is slightly better: r 0.135 vs 0.086 and 1.0 vs 1.2 nm
  (fine); r 0.140 vs 0.087 (broad). All methods are far from the AFM floor in that band. On real
  data the short-wavelength limit is BSD noise and resolution, which no method removes.
- **Above 8 um.** These wavelengths dominate the totals. The network has the higher r (brass 0.816
  vs 0.322, fine 0.985 vs 0.555) but the larger RMSE. Its fitted gain varies more between folds
  (brass 0.41-0.94, against 1.04-1.67 for classical), so applying the half-field gain and plane to
  the other half costs it more. On the whole overlap (in-sample, reference only) the network has
  r 0.939 / 0.964 / 0.956 against 0.848 / 0.756 / 0.934 for classical. RMSE is not similar
  everywhere: on polymer broad the two differ by 24 % (29.3 and 23.6 nm; see row 60 of
  docs/findings/verification.md).
- **Absolute scale.** Without AFM, the network's heights need gains of 0.75 / 1.46 / 1.18 to match
  AFM. Classical at the Lambertian 1/K needs 1.34 / 2.50 / 1.78. The network removes part of the
  scale deficit of the linear model, but not reliably enough to drop the gain fit.
- **Uncertainty on real data is not calibrated.** The fraction of held-out AFM residuals within the
  predicted 1 sigma is 0.13 / 0.32 / 0.08 (2 sigma: 0.28 / 0.60 / 0.15). The predicted height sd
  has a median of 1.4-3.4 nm. The residual is 10-54 nm rms, dominated by long-wavelength error that
  the per-pixel model and the synthetic inflation factor do not capture. Use the network's sd only
  as a relative map (it is high on pit walls and in the dark leak region of polymer broad,
  `outputs/nn/real/*_maps.png`).
- **Registration uncertainty** moves the RMSE by 0.1-2.2 nm (12 draws), which does not change the
  ranking.

## 6. Full run on the cluster

`hpc/train_recon.sbatch`, submitted from the repo root as
`mkdir -p hpc/logs && sbatch hpc/train_recon.sbatch`:

- general-gpu partition, account YOUR_ACCOUNT, 1 GPU (A100, L40 or A30), 16 CPUs, 48 GB, 12 h;
- array 0-4 trains a 5-seed deep ensemble;
- `--signal=B:USR1@300` triggers a checkpoint, and resubmitting the same command resumes.

Config `configs/recon_full.json`:

- 5.4 M parameters, 256² crops, batch 16;
- 120 000 steps, lr 1e-3 with cosine decay;
- 15 data workers, AMP bf16;
- validation every 2000 steps.

Estimate: data generation is the bottleneck at about 70-100 ms per 256² scene per core, so 15
workers deliver about 9-14 batches/s. One seed therefore takes about 3-4 GPU-hours, and the
ensemble about 15-20 GPU-hours (5 jobs, each well inside the 12 h limit).

Disk: about 130 MB per seed (last.pt and best.pt, each about 65 MB with optimizer state, at 12 bytes
per parameter; the smoke model's are 13.4 MB). The validation set takes about 85 MB, compressed,
and is written once. The synthetic evaluation set takes about 200 MB. No training shards are
written. Total for the 5-seed ensemble: under 1 GB.

The job ends with the synthetic benchmark of `best.pt`. The real-data evaluation must run locally
(sponsor data stays off the cluster):
`.venv/bin/python -I scripts/eval_recon_real.py --ckpt <best.pt> --label "full run, seed k"`.

## 7. Caveats

- Everything about the network is from a 15-minute, 1.1 M-parameter smoke model. Its synthetic
  scores show the loop learns; they do not show what the full model can do.
- The simulator presets were calibrated on whole real fields, using BSD statistics and published
  AFM roughness and segmentation numbers. The network was never trained or tuned on them, and no
  AFM-height score was used to change anything.
- The real-data split is spatial within each field, but there are only three fields. Field-level
  conclusions rest on n = 3.
