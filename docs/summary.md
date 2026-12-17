# Find It, Measure It: which fast image should direct the AFM?

**Brenden Ferland, University of Connecticut** (solo entry). Problem 1.22, Quantum Design. Code and live demo: https://github.com/PEEKPerformer/find-it-measure-it

## The question

The FusionScope puts an SEM and an AFM over the same spot on a sample. A secondary-electron (SE) or backscatter (BSD) image from the SEM takes under a minute. The AFM measures real height, and it is slow: on the sponsor's samples, the same area takes 14 to 31 minutes. Problem 1.22 asks for software that reads the fast images, works out where the interesting features are, and sends the AFM only there.

I built this as a package called `fimi`. You type a request such as "find copper-rich regions with notable surface relief." The package detects features in the SEM images, ranks them by how likely each is to match, and proposes a short list of small AFM scans (Figure 1a). When the images do not settle what a feature is, it says so: 347 of 924 features are left undetermined rather than guessed.

![Figure 1](figures/fig_summary.png){width=92%}\
**Figure 1.** (a) The brass field in the SE image, with the first four scans the plan chose for the request above while the AFM data was hidden, numbered in the order scanned. Three of the four met the request. (b) AFM minutes to reach three real targets, averaged over each field's requests and four positions of the scan grid.

## The test

The sponsor's data already has an AFM scan of each field, so I could test the plans without the instrument. I hide the AFM data, let the software choose where to scan, and look up what the AFM recorded there. The score is the AFM time needed to reach three places that really satisfy the request. I fixed the requests, the baselines and the scoring before the first comparison. Two tests confirm that scrambling the hidden data does not change the plan.

## What I found

On three of the four fields the plan reaches three targets in 7 to 14 minutes. One scan of the whole area takes 14 to 31 minutes, and visiting places in random order takes 32 to 41 (Figure 1b).

The catch is that the useful image changes with the sample. On brass, ranking by the texture of the plain SE image does as well as my full ranking (7.2 against 6.8 minutes). On the polymer film the ranking needs the backscatter detector: it takes 14 and 11 minutes with BSD, against 21 and 33 from the SE image alone. On the superconducting wire, which was recorded without BSD, nothing I tried beat a single 15-minute scan of the whole area.

## How good are the pieces?

I scored each criterion against a slower measurement of the same area, with no hand labels.

- **Segmentation.** Phases outlined from the fast images overlap the slow EDS and stiffness maps with Dice scores of 0.78 to 0.83, where 1 is a perfect match. A plain brightness threshold on the SE image scores 0.23 to 0.70.
- **Detection.** The fast images find about three in four AFM features larger than 0.5 µm and miss most of the smaller ones. Brass is the weak field: only 0.17 of the detections there match an AFM feature, against 1.00 and 0.77 on the polymer fields.
- **Material classification.** EDS puts the two brass phases at 38.6 and 46.0 wt % zinc, close to the phase-diagram limits [3], but only 6 of 136 brass features are large enough for it to classify.
- **Geometry.** Height reconstructed from the four backscatter quadrants [1, 2] differs from the AFM by 4.3, 5.2 and 11.4 nm on the three fields with BSD. The instrument's own reconstruction gets 3.7, 4.9 and 13.5. Mine needs some AFM data on each field to set the scale.
- **Registration.** The brass AFM scan sat 12 µm from its stage coordinates, far enough to make any ranking as slow as random order. Starting with one 12 µm alignment scan fixes that, and the brass plan then takes 10 to 12 minutes.

## What did not work

- **Re-planning after every scan.** Updating the ranking as AFM results came in sounded smarter, but it did no better than ranking once: 18 wins, 13 ties and 21 losses.
- **Language models.** A fine-tuned language model parsed requests less accurately than a small set of hand-written rules (0.62 against 0.67 exact match). A vision-language model was worse than a one-line rule at naming the cause of contrast (0.30 against 0.47).
- **Planning without the backscatter detector.** With SE images only, my planner was 3 to 5 minutes slower than ranking by SE texture.

## Limits

This is a replay of one recorded AFM scan per field, on the same fields where I developed the method. The next step is to run the brass plan on the instrument. Image times and the 60 seconds charged per tip approach are my estimates. Time to record the images is not counted, which matters for requests about composition: the EDS map took 67.5 minutes, longer than an AFM scan of the whole brass area. The slow measurements are references, not ground truth. Two errors I found in the data package are in `docs/sponsor_errata.md`.

**Disclosure.** Work began on December 14, when the problems and data were posted, a day before the official start, and most of the code dates from that day. Claude (Anthropic) wrote the code and ran the analyses as a coding agent under my direction, so "I" here includes that work.

**References.** [1] Słówko, Krysztof, Acta Phys. Pol. A 123:877 (2013). [2] Harker, O'Leary, J. Math. Imaging Vis. (2014). [3] Campbell, ed., Phase Diagrams, ASM (2012).
