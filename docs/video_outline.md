# Video outline

The video is built by code: `scripts/video/` draws it and `scripts/video/README.md` says how to
record the narration and build the final file. The words to say are in
[video_script.md](video_script.md). This page lists the shots and the facts behind each line.

## Shots

| # | Shot | On screen | Style |
|---|---|---|---|
| 1 | intro | SEM column and AFM tip over the same spot; "~ 1 min" against "14-31 min"; what the software does; the headline result | hand-drawn |
| 2 | demo | The demo on brass: the sponsor's request is typed, the registered AFM outline is circled (12 µm from its stage coordinates), the plan appears, the AFM is hidden, then revealed. Zoomed in on the typing and on the result table | real footage, annotated |
| 3 | minutes | AFM minutes to three targets for each field: the plan, SE image only, one big scan, random. Each sample is picked out as it is discussed | hand-drawn chart |
| 4 | contrast | The brass inclusion and a polymer domain in every channel, with the verdict for each; how often the AFM confirms a relief call; what happens when the channels disagree | figure crops, annotated |
| 5 | scores | Overlap with the slow maps against a plain threshold; fraction of AFM features found, by size; one line on height from the BSD quadrants | hand-drawn charts |
| 6 | close | The takeaway; the loop (request, plan, AFM scan, AFM result, back to plan); what Claude did with only the tools; today's limit; the next step; repository address, name and university | hand-drawn |

The narrator's webcam sits in a circle at the bottom right of every shot. A separate `height` scene
(demo footage of the three height maps) is still in `video.js` but is not in the script: the result
is a tie, so it is one line in shot 5.

## Facts behind the narration

- Shot 1: the frame time is our estimate (18 to 42 s). The package does not record it.
- Shot 2: the table that appears on "reveal" comes from `outputs/planner/retrospective.json` (one
  ranking, AFM hidden). The full comparison with every baseline is `docs/findings/closed_loop.md`.
- Shot 3: means over each field's requests and four tile-grid positions, with image acquisition not
  charged and a 60 s tip approach assumed. The sponsor's own request needs composition, and the
  67.5 minute EDS map costs more than scanning the whole area with the AFM (14.4 min).
- Shot 3: at the stage errors seen in this dataset (5 to 12 µm) every ranking falls to random speed,
  so the plan starts with one registration scan against the SE image.
- Shot 5: detection on brass is poor (precision 0.17, recall 0.43 against 28 AFM features). It is
  in the summary table; say so if asked.
- Shot 5, height line: slightly worse than the vendor on brass and the fine polymer field (4.3 against 3.7 nm,
  5.2 against 4.9), better on the broad one (11.4 against 13.5), with overlapping ranges.
- Shot 2: the brass AFM scan sat 12.0 µm from its stage coordinates and is registered to 0.08 µm
  (`docs/findings/registration.md`).
- Shot 4: the pit is 0.41 µm deep on the AFM topography channel (0.36 to 0.46 across passes and leveling), so the
  narration says "four to five hundred nanometers" (the z-sensor channel reads 0.51 µm). No Pb, Mn, Fe or S line rises in it; a pulled-out particle
  cannot be excluded.
  "29 times in 30" counts the decided cases where the BSD slopes alone call relief; they make that call for
  29 of the 118 features the AFM shows as relief (`docs/findings/task1_task4_contrast.md`, Validation). 347 of 924 features are undetermined at P ≥ 0.8.
- Shot 4: do not call the polymer BSD signal a thickness measurement. It tracks AFM height at about 6 nm
  per 1 % (4.5 to 11 across analysis choices), and the soft phase is darker than its height explains.
- Shot 6: the tool interface is `src/fimi/loop_tools.py` (Python API and MCP server). The loop runs against
  recorded data; nothing here has driven the instrument. "It reached its three targets every time" is 10 of
  10 Claude sessions on the three BSD fields, one per request; on the wire it stopped early in 2 of 3
  (`docs/findings/agent_loop.md`). The language-model comparisons are in the README results table (0.62
  against 0.67, a tie; 0.30 against 0.47).

## Sponsor images

The demo footage and the demo itself show images from Quantum Design's data package. They remain
the sponsor's and will be removed on request; a version of the video without shot 2 can be built.
