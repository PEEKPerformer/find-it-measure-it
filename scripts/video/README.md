# Submission video

A two-minute video drawn in JavaScript on one canvas: hand-drawn explanations plus real footage
recorded from the running demo. The narrator's webcam goes in the circle at the bottom right.

| File | What it is |
|---|---|
| `script.json` | The narration, one entry per shot. Edit the words here. |
| `video.js`, `video.html` | The drawing code. Every frame is a function of time, so it plays live and exports exactly. |
| `build.py` | Works out the timing, exports the frames with a headless browser and encodes with ffmpeg. |
| `record_demo.sh` | Re-records the two demo clips used as footage. |

Everything it writes goes to `outputs/video/`, which is not tracked. The footage shows the
sponsor's images.

## Make the final video with your own narration

1. Start the teleprompter and open http://127.0.0.1:8766/video.html.

   ```bash
   .venv/bin/python -I scripts/video/build.py --serve
   ```

   The space bar plays the draft, with each shot's words under the picture.

2. Press **Mic check** first (nothing is recorded): it shows which microphone is in use, a live level and a
   verdict. A plugged-in USB microphone is preferred over the laptop's; `?mic=<part of its name>` picks another.
   `A-` and `A+` change the size of the words. Then press **Record** and allow the camera and microphone. You appear in the circle the final video
   uses. Read the shot on screen, then press the space bar for the next one. `R` restarts the
   current shot, the left arrow goes back one shot and `Esc` cancels.

3. After the last shot the page saves the take to `outputs/video/takes/` and builds
   `outputs/video/find_it_measure_it_<time>.mp4`. Each shot lasts as long as you took to say it.

4. The drawings inside a shot follow the placeholder voice's pacing. To pin them to your own, list
   when you said each word, then add a `warp` table for the shot to the take's `_timing.json`
   (pairs of: fraction of the shot as spoken, fraction of the shot as drawn) and rebuild.

   ```bash
   .venv/bin/python -I scripts/video/build.py --words outputs/video/takes/<time>_cut.mp4
   .venv/bin/python -I scripts/video/build.py --keep-timing --webcam outputs/video/takes/<time>_cut.mp4
   ```

   Copy the take's `_timing.json` over `outputs/video/build/timing.json` before the second command.

The webcam picture in the submitted video was processed after recording, outside this script: cropped to the
face, color-corrected, brightened against the background with a person mask (Apple Vision), and gaze-corrected
with NVIDIA's Maxine Eye Contact model. The voice is the original recording, leveled.

A recording made elsewhere (QuickTime, a phone) also works: `build.py --webcam file.mov` finds the
pauses between shots, or takes the shot start times from `--cuts`.

## Draft with a placeholder voice

```bash
.venv/bin/python -I scripts/video/build.py
```

Uses the macOS `say` command for the sound and writes `outputs/video/draft_placeholder_voice.mp4`
and `docs/video_script.md`. Rendering takes a few minutes.

For a draft that sounds better, `--tts elevenlabs` uses an ElevenLabs voice instead of the macOS one. It reads the
key from `ELEVENLABS_API_KEY` or `~/.config/elevenlabs/api_key`, sends each shot's narration to ElevenLabs, and
caches the clips, so a rebuild with the same script costs nothing. `--tts-voice` and `--tts-model` choose the voice
(by the start of its name) and the model. It also writes `outputs/video/build/el_<shot>.json` with the time each
character is spoken, which is what a `warp` table for the drawings is made from.

```bash
.venv/bin/python -I scripts/video/build.py --tts elevenlabs -o outputs/video/draft_elevenlabs_voice.mp4
```

## Where the numbers come from

`build.py` reads `outputs/loop/results.json` and `outputs/metrics/metrics.json` and writes
`outputs/video/build/data.json`; the drawings plot those values. It also crops two rows of
`docs/figures/fig3_contrast.png` for the contrast shot. Five numbers in the drawings are typed by hand,
from the README and `docs/findings/`: the pit depth (about 0.4 µm), the registration offset (12 µm), the BSD
relief calls the AFM confirms (29 of 30), the undetermined features (347 of 924) and the agent sessions that
reached three targets (10 of 10 on the BSD fields).

## Re-record the demo footage

Start the demo (`.venv/bin/python -I scripts/demo/serve.py --port 8765`), then
`bash scripts/video/record_demo.sh`.

## Requirements

ffmpeg, the `agent-browser` command-line tool (headless Chromium), numpy and Pillow from the
project environment, and macOS for the placeholder voice and the handwriting font (Bradley Hand).
