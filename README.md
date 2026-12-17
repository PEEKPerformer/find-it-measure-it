# Find It, Measure It

**Type a request, get a targeted AFM plan.** This is my entry for problem 1.22 of the Machine
Learning for Microscopy Hackathon 3, sponsored by Quantum Design. It works on correlative SEM,
four-quadrant backscatter (BSD), EDS and AFM data from the FusionScope. You type a request such as
the sponsor's "Find Cu-rich regions with notable surface relief and recommend where to measure
roughness." The package, `fimi`, registers the channels, detects features, explains each one's
contrast with evidence from all channels, predicts height from the four BSD quadrants, and returns
a short list of small AFM scans in stage coordinates, each with a time.

**Result: with the AFM data hidden, the plans reach three real targets in 7 to 14 AFM minutes on
three of the four fields. One scan of the whole area takes 14 to 31 minutes.** On the fourth field
(the wire, recorded without BSD) one scan of the whole area is faster. **An agent can run it too:
Claude, given only the software's six tools, reached three targets in all ten of its sessions on
those three fields.**

![The live demo planning the sponsor's example request on the brass field](docs/figures/demo.gif)

- Two-page summary: [docs/summary.pdf](docs/summary.pdf) ([Markdown](docs/summary.md))
- Video (2:49): https://youtu.be/5xKIUwUPmYg
- Live demo: `.venv/bin/python -I scripts/demo/serve.py --port 8765` ([notes](scripts/demo/README.md))

## Results at a glance

Detection, segmentation, classification and height are scored against a slower measurement of the
same area, with no hand labels.

| Sponsor task | What I found | Details |
|---|---|---|
| 1. Explain the contrast | 924 features, each with a verdict, a probability and the channels behind it. The dark brass inclusion is a pit 0.4 to 0.5 µm deep with no sign of a third phase (Cu and Zn yields drop together; no Pb, Mn, Fe or S line rises). The polymer BSD "composition" image largely tracks film height. When the BSD slopes alone call relief, the AFM agrees in 29 of 30 decided cases; they make that call for 29 of the 118 features the AFM shows as relief. 347 features are left undetermined rather than guessed. | [contrast](docs/findings/task1_task4_contrast.md) |
| 2. Geometry from the BSD quadrants | RMS height error against AFM of 4.3, 5.2 and 11.4 nm in the 0.5 to 8 µm band, with the scale fitted on half the AFM; the instrument's own reconstruction gets 3.7, 4.9 and 13.5. Little skill below 0.5 µm. | [geometry](docs/findings/task2_geometry.md) |
| 3. Find features, recommend measurements | Segmentation Dice 0.78 to 0.83 against EDS and stiffness maps (a plain threshold on the SE image: 0.23 to 0.70). Three in four AFM features larger than 0.5 µm are found. Plans reach three targets in 7 to 14 AFM minutes on three of four fields. | [planner](docs/findings/task3_planner.md), [replay test](docs/findings/closed_loop.md), [metrics](docs/findings/metrics.md) |
| 4. Transfer across samples | Brass: the SE image alone is enough. Polymer: the plan needs BSD. Wire (no BSD): one full scan wins. Without AFM, mean confidence on brass falls from 0.62 to 0.35; without EDS, the wire's falls from 0.87 to 0.30. | [contrast](docs/findings/task1_task4_contrast.md) |
| Registration and data audit | The brass AFM scan sat 12.0 µm from its stage coordinates; registered to 0.08 µm. Seven points about the data package, each with evidence and a suggested fix. | [registration](docs/findings/registration.md), [errata](docs/sponsor_errata.md) |

## An agent at the controls

- **Every step is a tool an agent can call.** Six tools (list and describe the fields, parse a request,
  plan, measure, read the state) are a Python API and an MCP server (`src/fimi/loop_tools.py`).
- **Claude ran the loop with those tools and nothing else.** A fresh Claude session per benchmark
  request, with no file or code access, chose its scans and decided when to stop. On the three BSD
  fields it reached three targets in all 10 sessions, in 5 to 20 AFM minutes to the third target (a
  whole-area scan on the same tile grid: 14 to 33), about a minute slower on average than the fixed
  ranking. It cannot see the truth, so it often kept scanning to be sure: 5 to 40 minutes in all. On
  the wire it stopped early in two of three sessions ([agent_loop.md](docs/findings/agent_loop.md)).
- **Any planner or model can be scored before it touches a sample.** The replay test hides the AFM,
  lets a policy choose scans, and charges it AFM minutes ([closed_loop.md](docs/findings/closed_loop.md)).
  On the instrument, the same tools would drive the stage and AFM in place of the replay; drift, tip
  approach and live registration are not exercised here.

## What limits it: data

The slow channels grade the fast ones: AFM, EDS and stiffness maps score every fast-image result, so
each correlative session supplies its own reference data with no hand labels. With four fields,
hand-written rules still match or beat the learned models I tried: they tied a fine-tuned language
model at parsing requests ([parser_llm.md](docs/findings/parser_llm.md)) and beat a fine-tuned
vision-language model at naming the cause of contrast
([vlm_contrast_explainer.md](docs/findings/vlm_contrast_explainer.md)). The replay test will show
when that changes.

**Limits.** This is a replay of one AFM scan per field, on the fields I developed on. Image times
and the 60 s tip approach are estimates, and image time is not counted in the headline. With it
counted, the polymer plans still take under half the time (13.9 and 11.7 against 30.8 and 28.7 minutes),
but on brass a request about composition needs EDS, and the 67.5-minute EDS map costs more than one
whole-area AFM scan ([closed_loop.md](docs/findings/closed_loop.md), section 5).

## How it was made

Entry by Brenden Ferland, University of Connecticut (solo, PhD student). Claude (Anthropic) wrote the
code and ran the analyses as coding agents under my direction. The notes in `docs/findings/` are the
agents' working record, which is why they refer to one another ("the Mac agent," "the cluster
agent"). Work began on December 14, 2026, when the problems and data were posted, one day before
the official start. A separate verification pass re-derived 62 claims with its own code
([verification.md](docs/findings/verification.md)); where it weakened a result, I report the
weaker number.

## Full results table

Every number below is regenerated by `scripts/run_all.py`. A separate verification pass re-derived
62 claims with its own code ([verification.md](docs/findings/verification.md),
[response](docs/findings/verification_response.md)); where it weakened a result, the table gives
the weaker number.

| Result | Value | Uncertainty or condition |
|---|---|---|
| Brass AFM position error from stage coordinates | 12.0 µm | registered to 0.08 µm (1σ budget) |
| Registration error budget, 12 instrument pairs | 0.02-0.58 µm | offsets from stage coordinates 0.05-19.5 µm |
| Vendor brass AFM-on-SE overlay | 2.3 µm off | single landmark |
| Brass inclusion depth (AFM topography channel) | 0.41 µm (0.36-0.46 across passes and leveling) | the z-sensor channel reads 0.51 µm and the package does not say which is calibrated; vendor "processed" AFM loses 45-50 nm |
| Features explained, 4 fields | 924 | 347 left undetermined; verdict needs P ≥ 0.8; 441 rows were found only on AFM, FIRE or the EDS class map, not on a fast channel |
| Polymer BSD sum against AFM height | about −6 nm per 1 % | 4.5 to 11 across defensible analysis choices; relative only; at equal height the soft domains are 2.1 % darker, so it is not purely a thickness reading (docs/findings/metrics.md, section 4.1) |
| BSD height vs AFM, 0.5-8 µm (held-out r) | 0.67-0.91 | 0.62-0.87 without each field's dominant feature; 0.09-0.32 below 0.5 µm |
| BSD vs vendor height, plane-free RMSE | brass 7.0 vs 6.0 nm; fine 6.6 vs 6.7; broad 23.8 vs 32.7 | ours vs vendor, held-out |
| BSD gain (AFM / BSD height) | 1.75, 3.82, 1.69 | σ 21, 21, 39 %; Lambertian prior 2.30, 2.23 |
| AFM minutes to find 3 qualifying tiles, AFM hidden (brass, polymer fine, polymer broad, wire) | planner 6.8, 13.5, 11.4, 32.7 | SE texture alone 7.2, 21.0, 33.4, 20.4; one scan over all tiles 14.4, 30.8, 28.7, 15.2; random 31.6, 36.5, 40.6, 34.7; best possible 5.2-6.7. Image acquisition not charged. See docs/findings/closed_loop.md |
| Planner vs random order, sites to find 3 | 1.9-7.1× fewer | 2.2-3.9× without the dominant feature; ρ +0.65 to +0.90. On brass SE texture alone does as well, and on the wire one large scan is faster |
| Re-planning after each scan vs one ranking | 18 wins, 13 ties, 21 losses (52 cases) | helps only on the wire (23.5 vs 32.7 min); differences are within one jackknife standard error |
| Detection against AFM features, precision / recall (brass, fine, broad) | 0.17 / 0.43; 1.00 / 0.75; 0.77 / 0.33 | no hand labels; recall 0.76 at 0.5-1 µm, 0.14 below 0.35 µm; see docs/findings/metrics.md |
| Segmentation against the slow channel, Dice | brass β vs EDS 0.81; wire Nb core vs EDS 0.78; polymer soft phase vs FIRE 0.83 | Otsu on SE: 0.66, 0.70, 0.23 |
| Brass composition from EDS | α 38.6, β 46.0 wt % Zn | phase-diagram limits 39.0 and 45.0-45.5; 6 of 136 features get a phase call (125 are too small for EDS, 5 are mixed) |
| Request parser, exact match (100 held-out requests) | rules 0.67 | best of four fine-tuned 4B models 0.62 (paired 95 % CI −0.15 to +0.06) |
| Contrast explainer on real features (n = 431) | 0.30 | fast-channel rule 0.47; 0.80 on simulated validation; unchanged after retraining on an extended simulator |
| Neural height, 0.5-8 µm error relative to classical, sealed report half | network alone 1.01; with BSD-sum thickness term 0.75 | 95 % intervals 0.94-1.08 and 0.71-0.79; gain on polymer only (broad 15.0 to 7.9 nm, fine 5.0 to 4.1 nm), none on brass; see docs/findings/overnight_real.md |

Fields: brass main, polymer fine, polymer broad (AFM-covered), and the superconducting wire. Gains
and r are listed in that order.

## Dataset issues we found

Registering the channels turned up seven points about the sponsor package. Two are undisclosed
errors (the wire "60 µm" AFM file and the polymer element-map names). One is a recorded processing
step whose effect on feature depths is not explained (the AFM detrend). The other four are caveats
the package already states, to which we add a measured size. The evidence, likely cause and a
suggested fix for each are in [docs/sponsor_errata.md](docs/sponsor_errata.md).

- Stage coordinates disagree between instruments by up to 12 µm (brass AFM) and 19.5 µm (wire).
- The vendor's brass AFM-on-SE overlay, anchored on one landmark, is about 2.3 µm off.
- The vendor "processed" AFM subtracts a per-line linear fit. This removes 45-50 nm of the roughly 410 nm
  brass pit and 70-75 % of the 260 nm polymer step.
- The two wire AFM files show the same area of about 20 µm. The "60 µm" file is the 20 µm scan with a
  3× extent.
- The vendor brass EDS maps are L-line maps (Cu L r 0.99, Cu K r 0.74 against the vendor map).
- None of the polymer element maps shows the element it is named for. The "Al" map tracks the Si
  K peak, and C and O, which are present, have no map.
- The vendor BSD height in "µm" is a geometric-model unit. It differs from AFM by a
  field-dependent factor of 0.5 to 2.2.

## Figures

The scripts in `scripts/figures/` write each figure as a 300 dpi PNG and a vector PDF in
[docs/figures/](docs/figures/). Every plotted number comes from a pipeline output file.

1. [Registration](docs/figures/fig1_registration.png): the brass AFM pit outline placed by stage
   coordinates, by the vendor landmark and by our transform; offsets and error budgets for all pairs.
2. [Geometry](docs/figures/fig2_geometry.png): polymer fine AFM and BSD height; held-out r by spatial
   band against the vendor height and the AFM repeatability ceiling.
3. [Contrast](docs/figures/fig3_contrast.png): one feature per sample in every channel; the polymer
   thickness gauge.
4. [Planning](docs/figures/fig4_planning.png): the sponsor's request as a plan on the brass field; the
   retrospective test against random order, a whole-field scan and an oracle.
5. [Replay test](docs/figures/fig6_loop.png): the planner's scan sequence on brass with the AFM
   hidden; AFM minutes to three targets for every policy, field and request; how fast the model's
   field-wide prediction improves.
6. [Scores](docs/figures/fig7_metrics.png): recall against feature size; segmentation Dice against
   the slow channel with a threshold baseline; confusion matrices for brass and the wire.
7. [Summary figure](docs/figures/fig_summary.png): the figure in the written summary. The plan's first
   scans on the brass SE image, and AFM minutes to three targets for each field.

The images in these figures are derived from Quantum Design's data package and remain theirs. They
will be removed on request.

## Quick start

### Requirements

- Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/)
- About 16 GB of RAM. The pipeline runs one step per process to stay within it.
- The sponsor data package (not included, see below)

### Install

```bash
uv sync
```

This creates `.venv/` and installs `fimi` in editable mode.

### Add the sponsor data

The data are not in this repository. Quantum Design distributed them as an internal review
package, not a public release, so do not commit them or anything copied from them. `data/` is in
`.gitignore`.

Unpack the three sponsor archives so that these folders exist:

```text
data/qd/brass/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass/
data/qd/polymer/FusionScope_Hackathon_Polymer_Dataset_20261202/data/Polymer/
data/qd/superconducting_wire/Wire_Dataset/data/Superconducting_Wire/
```

`fimi.io` reads these paths. To check them, load one sample:

```bash
.venv/bin/python -I -c "from fimi.io import load_sample; print(len(load_sample('brass')))"
```

### Run the whole pipeline

```bash
.venv/bin/python -I scripts/run_all.py
```

Our last full run took 32.5 min. The steps run in dependency order, each in its own process:
manifest, registration, bsd, eds, afm, task2, features, planner, verify and tests. Each step's
time and exit code go to `outputs/run_all_log.json`. To rerun part of the chain, pass
`--from task2`, `--only features planner` or `--skip verify tests`.

Features and planner read the BSD calibration that task2 writes. If it is missing, they stop with
`CalibrationMissing` instead of falling back to a default gain.

### Plan a measurement

After the pipeline has run, plan the sponsor's example request on brass with a 20 min budget:

```bash
.venv/bin/python -I scripts/run_planner.py "Find Cu-rich regions with notable surface relief and recommend where to measure roughness" --sample brass --budget-min 20 --name sponsor_20min
```

The plan goes to `outputs/planner/sponsor_20min/`: `plan.md` (readable), `plan.json` (stage
commands), `ranked.csv` (every candidate feature) and `plan.png`.

### Run the live demo

```bash
.venv/bin/python -I scripts/demo/serve.py --port 8765
```

Open <http://127.0.0.1:8765/>. Type a request or pick an example, switch between the four fields, and
click a feature to see the evidence behind its verdict. "AFM hidden (retrospective test)" plans
without the AFM data and then reveals what the AFM measured. Details are in
[scripts/demo/README.md](scripts/demo/README.md).

### Let an agent drive the loop

```bash
.venv/bin/python -I scripts/loop_session.py
```

This starts the planner's tool server (MCP over stdio) and runs one scripted plan, measure, update
loop against the recorded brass field with the AFM hidden. The transcript goes to
`outputs/loop/session_transcript.md`.

To hand the same tools to Claude (needs the Claude Code CLI; one headless session per request, with
no other tools), then score the sessions:

```bash
.venv/bin/python -I scripts/agent_loop.py run --only brass/main/sponsor
.venv/bin/python -I scripts/agent_loop.py score
```

### Regenerate the figures

```bash
for f in scripts/figures/fig*.py; do .venv/bin/python -I "$f"; done
```

Figure 3 rebuilds the feature stacks and takes about 2 min.

## Repository map

| Path | Contents |
|---|---|
| `src/fimi/io.py` | Loader for all three samples; channels with stage extents |
| `src/fimi/registration.py` | Masked-NCC tile registration, model selection, `registered()` resampling |
| `src/fimi/bsd.py` | Quadrant model: composition vs slope, detector geometry, height integration |
| `src/fimi/eds.py` | Spectrum fitting, K- and L-line maps with Poisson errors, phase classes |
| `src/fimi/afm.py` | AFM ground truth from raw trace and retrace, noise, segmentation, tip checks |
| `src/fimi/calibrate.py` | BSD-to-AFM gain, band-wise scoring, error model, sparse-AFM fusion |
| `src/fimi/features.py` | Feature detection, cross-modal measurement, contrast verdicts |
| `src/fimi/query.py`, `planner.py` | Request parser to a JSON `QuerySpec`; information-per-time planner |
| `src/fimi/spatial_stats.py` | Intervals for slopes and correlations between smooth maps (effective n) |
| `src/fimi/sim.py`, `nn/`, `vlm_data.py` | Instrument simulator, neural reconstruction, contrast-explainer data |
| `scripts/run_*.py` | One script per analysis step; `run_all.py` runs them in order |
| `scripts/verify/` | Independent re-derivations used by the verification pass |
| `scripts/figures/` | The four write-up figures |
| `scripts/parser_llm/`, `scripts/vlm/`, `hpc/` | Language-model parser and contrast explainer; cluster job files |
| `schemas/query_spec.schema.json` | JSON schema of a parsed request |
| `benchmarks/queries/` | Hand-written requests for the parser benchmark |
| `configs/` | Simulator and network training settings |
| `docs/findings/` | Full findings per task, the verification and its response |
| `docs/dataset_notes.md`, `docs/literature.md` | Channel inventory; literature with full-text status |
| `tests/` | Unit and regression tests |
| `outputs/` | Pipeline outputs (written by the scripts) |

## How each number is reproduced

| Section | Script | Main output | Independent check (`scripts/verify/`) |
|---|---|---|---|
| Registration and offsets | `run_registration.py` | `outputs/registration/transforms.json` | `v_registration.py`, `eds_offset.py` |
| BSD pairing, vendor products | `run_bsd.py` | `outputs/bsd/` | `v_bsd_vendor.py` |
| EDS lines, phases, inclusion | `run_eds.py` | `outputs/eds/` | `eds_brass.py`, `eds_polymer.py`, `eds_polymer_cwindow.py` |
| AFM depth, step, z-scale | `run_afm.py` | `outputs/afm/` | `v_afm.py` |
| Geometry, gain, gauge | `run_task2.py` | `outputs/task2/summary.json` | `v_bsd_task2.py`, `v_task2_masks.py`, `v_fusion.py` |
| Features and verdicts | `run_features.py` | `outputs/features/` | `feat_audit.py`, `feat_alphabeta.py`, `feat_polymer_gauge.py` |
| Plans and retrospective | `run_planner.py --batch --retrospective` | `outputs/planner/retrospective.json` | `v_planner.py` |
| Parser comparison | `scripts/parser_llm/` | `docs/findings/parser_llm.md` | held-out set in `benchmarks/queries/` |
| Simulator and networks | `train_recon.py`, `eval_recon_real.py`, `scripts/vlm/` | `outputs/nn/`, `outputs/vlm/` | `simnn_rerun_eval.py` |

The replay test and the scores are separate from `run_all.py`:
`.venv/bin/python -I scripts/run_loop.py --workers 7` (about 30 min) and
`.venv/bin/python -I scripts/metrics/run_metrics.py` (about 10 min).
The language-model and network runs need a GPU and are not part of `run_all.py`; their findings files
give the exact commands.

Run the tests with:

```bash
.venv/bin/python -m pytest tests -q
```

On December 15, 2026, this gave 281 passed and 1 skipped.

## Limitations

- Three fields have AFM. Every gain and correlation rests on those three fields, each split into
  spatial halves for hold-out.
- BSD heights need AFM on each field for scale. The gain uncertainty is 21-39 % with AFM on the
  field and 39-62 % without it.
- BSD height has little skill below 0.5 µm. Polishing scratches are invisible to it.
- AFM topography reads 20-27 % below the z-sensor on brass and polymer broad. Absolute heights carry
  that bracket.
- Which polymer phase is PS and which is LDPE is undetermined. Stiffness and adhesion point in
  opposite directions, and EDS cannot separate the two.
- The polymer fine EDS cube could not be registered to the SEM.
- The polymer BSD sum darkens as AFM height rises, by about 6 nm per 1 %. The coefficient is known
  only to a factor of two (4.5 to 11 depending on pixel set, regression direction and whether it is
  fitted per pixel, per feature or on the raised-region step). That it reads film thickness is not
  established: no nominal thickness is given, and the soft phase is darker than its height explains.
- On brass, sparse AFM lines fused with BSD are no better than the lines alone once the pit is
  excluded, so the planner does not offer fusion there.
- The planner's retrospective test uses the same fields that shaped the planner. Precision at 3 is
  unstable between tile offsets, so the results quote rank correlation and time to find 3.
- The language and vision-language models did not beat the rule-based methods, and the simulator
  still differs measurably from real data (a CNN separates them with 0.70-0.85 accuracy).

## Data and license

The sponsor data are an internal review package from Quantum Design and are not redistributed here.
Figures in `docs/figures/` contain images derived from those data. `outputs/` holds more images and
arrays derived from them and is not tracked, apart from a few small numeric summaries.

License: MIT for the code and text (see [LICENSE](LICENSE)). The sponsor's data is not in this repository. Figures that show microscope images are derived from Quantum Design's review data package, and those images remain theirs.

## Acknowledgments

Thanks to Quantum Design for the problem and the FusionScope data package, and to the organizers of the
Machine Learning for Microscopy Hackathon 3 and the University of Connecticut local site. The images in
the figures, the demo and the video come from Quantum Design's package and remain theirs.
