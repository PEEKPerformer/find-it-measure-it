# Video script

What to say, shot by shot. Generated from `scripts/video/script.json` by `scripts/video/build.py`;
edit the JSON, not this file.

Total 285 words. The draft with the placeholder voice runs 1:51; at an easy speaking pace expect about 1:56.

## How to read it

- Say it to one person, not to a camera. Read a shot once to get it in your head, then say it the way you would
  tell a friend. The exact words do not matter: the build times the pictures from your pauses, not from the text.
- Keep the order of ideas inside each shot, because the drawings appear in that order (listed under each shot).
- Leave about one second of silence between shots, and no long pause inside one.
- "AFM" is said as three letters. "Zero point eight" is a score out of one.
- If a sentence does not sound like you, change it. If you change what a sentence claims, check it against
  `docs/video_outline.md` (facts behind the narration).

## Shot 1: intro (hand-drawn, about 18 s in the draft)

The FusionScope has an SEM and an AFM aimed at the same spot. An SEM image takes under a minute. Measuring real height with the AFM takes fifteen to thirty. So I asked which fast image should decide where the AFM goes.

*On screen, in order: the two instruments over one spot; a stopwatch, under 1 min; a second stopwatch, 15 to 30 min; the question.*

## Shot 2: demo (real demo footage, about 21 s in the draft)

This is what I built, running on the sponsor's brass sample. You type a request. The software ranks every feature it detects in the SEM images and proposes a few small AFM scans. To test it, I hide the AFM data, run the planner without it, and compare with what the AFM measured.

*On screen, in order: the request being typed (zoomed in); the ranked plan; the AFM data hidden; the table of what the AFM measured (zoomed in).*

## Shot 3: minutes (hand-drawn, about 28 s in the draft)

The metric is AFM minutes to reach three real targets. On three of the four fields the plan takes seven to fourteen, against fifteen to thirty for one scan of the whole area. The catch is that the useful image changes with the sample. On brass, the plain secondary-electron image does just as well. The polymer film needs the backscatter detector. And on the wire, nothing I tried beat scanning the whole area.

*On screen, in order: bars for the plan; one big scan; random order; then brass, the polymer film and the wire are picked out one at a time.*

## Shot 4: scores (hand-drawn, about 23 s in the draft)

I also checked the detection against the slow measurements. The segmented phases overlap the EDS and stiffness maps at about zero point eight, where one is perfect. It finds about three in four features larger than half a micron, and misses most of the smaller ones. And the height I reconstruct from the backscatter quadrants is about as accurate as the instrument's own.

*On screen, in order: overlap bars against a plain threshold; the fraction found, big features first, small ones last; one line on height.*

## Shot 5: failures (hand-drawn, about 9 s in the draft)

Some things didn't work: re-planning after every scan, fine-tuned language models, and planning without the backscatter detector.

*On screen, in order: the three things, one at a time, each with its number.*

## Shot 6: close (hand-drawn, about 13 s in the draft)

So a fast image can usually direct the AFM, but which one depends on the sample. I built this with Claude as a coding agent. The code, the demo and everything that failed are in the repo.

*On screen, in order: the takeaway in large handwriting; the repository address; your name and UConn.*
