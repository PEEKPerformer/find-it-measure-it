# Video outline

The video is built by code: `scripts/video/` draws it and `scripts/video/README.md` says how to
record the narration and build the final file. The words to say are in
[video_script.md](video_script.md). This page lists the shots and the facts behind each line.

## Shots

| # | Shot | On screen | Style |
|---|---|---|---|
| 1 | intro | SEM column and AFM tip over the same spot; "< 1 min" against "15-30 min"; the question | hand-drawn |
| 2 | demo | The demo on brass: the request is typed, the plan appears, the AFM is hidden, then revealed. Zoomed in on the typing and on the result table | real footage, annotated |
| 3 | minutes | AFM minutes to three targets for each field: the plan, SE image only, one big scan, random. Each sample is picked out as it is discussed | hand-drawn chart |
| 4 | scores | Overlap with the slow maps against a plain threshold; fraction of AFM features found, by size; one line on height from the BSD quadrants | hand-drawn charts |
| 5 | failures | Three things that did not work, each with its number | hand-drawn list |
| 6 | close | The takeaway, the repository address, name and university | hand-drawn |

The narrator's webcam sits in a circle at the bottom right of every shot. A separate `height` scene
(demo footage of the three height maps) is still in `video.js` but is not in the script: the result
is a tie, so it is one line in shot 4.

## Facts behind the narration

- Shot 1: the frame time is our estimate (18 to 42 s). The package does not record it.
- Shot 2: the table that appears on "reveal" comes from `outputs/planner/retrospective.json` (one
  ranking, AFM hidden). The full comparison with every baseline is `docs/findings/closed_loop.md`.
- Shot 3: means over each field's requests and four tile-grid positions, with image acquisition not
  charged and a 60 s tip approach assumed. The sponsor's own request needs composition, and the
  67.5 minute EDS map costs more than scanning the whole area with the AFM (14.4 min).
- Shot 3: at the stage errors seen in this dataset (5 to 12 µm) every ranking falls to random speed,
  so the plan starts with one registration scan against the SE image.
- Shot 4: detection on brass is poor (precision 0.17, recall 0.43 against 28 AFM features). It is
  in the summary table; say so if asked.
- Shot 4, height line: slightly worse than the vendor on brass and the fine polymer field (4.3 against 3.7 nm,
  5.2 against 4.9), better on the broad one (11.4 against 13.5), with overlapping ranges.
- Do not call the polymer BSD signal a thickness measurement. It tracks AFM height at about 6 nm
  per 1 % (4.5 to 11 across analysis choices), and the soft phase is darker than its height explains.

## Sponsor images

The demo footage and the demo itself show images from Quantum Design's data package. They remain
the sponsor's and will be removed on request; a version of the video without shot 2 can be built.
