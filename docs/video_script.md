# Video script

What to say, shot by shot. Generated from `scripts/video/script.json` by `scripts/video/build.py`;
edit the JSON, not this file.

Total 402 words. The draft with the placeholder voice runs 2:49; at an easy speaking pace expect about 2:41.

## How to read it

- Say it to one person, not to a camera. Read a shot once to get it in your head, then say it the way you would
  tell a friend. The exact words do not matter: the build times the pictures from your pauses, not from the text.
- Keep the order of ideas inside each shot, because the drawings appear in that order (listed under each shot).
- Leave about one second of silence between shots, and no long pause inside one.
- "AFM" is said as three letters. "Zero point eight" is a score out of one.
- If a sentence does not sound like you, change it. If you change what a sentence claims, check it against
  `docs/video_outline.md` (facts behind the narration).

## Shot 1: intro (hand-drawn, about 27 s in the draft)

Quantum Design's FusionScope has an SEM and an AFM aimed at the same spot. An SEM image takes about a minute. An AFM scan of the same area takes fourteen to thirty-one. So I built software that reads the fast images and sends the AFM only where it's needed. On three of four fields, that takes under half the AFM time of one full scan.

*On screen, in order: the two instruments over one spot; a stopwatch, about 1 min; a second stopwatch, 14 to 31 min; what the software does; the headline result.*

## Shot 2: demo (real demo footage, about 25 s in the draft)

Here it is on the sponsor's brass sample, with the challenge's own request. It registers the channels first: this AFM scan sat twelve microns from its stage coordinates. Then it ranks every feature it detects in the SEM images and proposes a few small AFM scans. To test it, I hide the AFM data, let it plan, and compare with what the AFM measured.

*On screen, in order: the request being typed (zoomed in); the registered AFM outline; the ranked plan; the AFM data hidden; the table of what the AFM measured (zoomed in).*

## Shot 3: minutes (hand-drawn, about 28 s in the draft)

The score is AFM minutes to reach three real targets. On three of the four fields, the plan takes seven to fourteen. One scan of the whole area takes fourteen to thirty-one. Which image to trust depends on the sample. On brass, the plain secondary-electron image is enough. The polymer needs the backscatter detector. And on the wire, one full scan still wins.

*On screen, in order: bars for the plan; one big scan; random order; then brass, the polymer film and the wire are picked out one at a time.*

## Shot 4: contrast (hand-drawn, about 31 s in the draft)

It also explains what it finds. The dark inclusion in the brass is a pit four to five hundred nanometers deep, with no sign of a third phase: copper and zinc drop together. On the polymer, the backscatter composition image mostly tracks height. When the backscatter slopes say a feature is relief, the AFM agrees twenty-nine times in thirty. When the channels can't settle it, it says undetermined.

*On screen, in order: the brass inclusion in every channel, with the verdict; the polymer domain in every channel; 29 of 30; undetermined.*

## Shot 5: scores (hand-drawn, about 22 s in the draft)

These are scored against a slower measurement, with no hand labels. Segmented phases overlap the EDS and stiffness maps at about zero point eight. It finds three in four features larger than half a micron, and misses most smaller ones. Height from the backscatter quadrants is about as accurate as the instrument's own.

*On screen, in order: overlap bars against a plain threshold; the fraction found, big features first, small ones last; one line on height.*

## Shot 6: close (hand-drawn, about 36 s in the draft)

So this is a first version, on recorded data, of a microscope that knows where to look and what to measure. Every step is a tool an agent can call. I handed those tools to Claude with nothing else, and on the three fields with backscatter it reached its three targets every time. The slow channel grades the fast one, so the limit is data: with four fields, hand-written rules still match the language models I tried. I built it by directing Claude coding agents. Next: the real instrument.

*On screen, in order: the takeaway; the loop (request, plan, AFM scan, ground truth); what limits it today; the next step; the repository address; your name and UConn.*
