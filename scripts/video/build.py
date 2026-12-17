"""Build the submission video: narration timing, frame export, encode.

    .venv/bin/python -I scripts/video/build.py                 # draft with a placeholder computer voice
    .venv/bin/python -I scripts/video/build.py --webcam me.mov # final: your recording sets the timing,
                                                               # your voice is the sound, your face goes in the circle
    .venv/bin/python -I scripts/video/build.py --serve         # teleprompter and recorder at http://127.0.0.1:8766/video.html:
                                                               # press Record, read each shot, and it builds the final video

Steps: (1) numbers for the drawings are read from outputs/loop/results.json and
outputs/metrics/metrics.json into outputs/video/build/data.json; (2) each shot's length comes from
its narration audio (placeholder voice, or the pauses found in the webcam recording); (3) a headless
browser draws every frame of scripts/video/video.js and posts it to this script's local server;
(4) ffmpeg joins frames, sound and the webcam circle.

Everything is written under outputs/video/ (not tracked: the demo footage shows sponsor images).
Needs ffmpeg, the `agent-browser` CLI, and for the placeholder voice the macOS `say` command.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "video"
BUILD = OUT / "build"
PORT = 8766
FPS = 30
SR = 48000
LEAD, TAIL, LAST_TAIL = 0.35, 0.55, 1.4       # silence before and after each shot's narration [s]
CAM = dict(x=1712, y=866, r=158)              # must match CAM in video.js
SPOT = Path.home() / "Library" / "Application Support" / "Spot"      # local Cohere Transcribe model, for word times


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def probe_duration(path) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]).stdout.strip())


# ------------------------------------------------------------------ data for the drawings
def write_data():
    R = json.loads((ROOT / "outputs/loop/results.json").read_text())
    M = json.loads((ROOT / "outputs/metrics/metrics.json").read_text())
    fields = [("brass/main", "brass", ""), ("polymer/fine", "polymer, fine", ""), ("polymer/broad", "polymer, broad", ""),
              ("wire/60um", "wire", "(no BSD)")]
    minutes = []
    for key, name, note in fields:
        f = R["by_field"][f"{key}|with_dominant"]["free"]
        minutes.append(dict(name=name, note=note, ours=f["oneshot"], se=f["se_texture"], scan=f["whole_field"], random=f["random"]))
    brass, wire, poly = M["brass"], M["wire"], M["polymer"]
    dice = [
        dict(label="brass β phase", versus="against EDS", ours=brass["fimi_fast_left_right"]["dice"],
             base=brass["baselines"]["otsu_se_at_eds_resolution"]["dice"]),
        dict(label="wire Nb core", versus="against EDS", ours=wire["nb_core_vs_rest"]["fimi_se"]["dice"],
             base=wire["nb_core_vs_rest"]["otsu_se_raw"]["dice"]),
        dict(label="polymer soft phase", versus="against AFM stiffness", ours=poly["polymer/fine"]["vs_fire_soft"]["fimi_fast"]["dice"],
             base=poly["polymer/fine"]["vs_fire_soft"]["otsu_se_dark"]["dice"]),
    ]
    det = M["detect"]
    n = np.zeros(6)
    tp = np.zeros(6)
    for k in ("brass/main", "polymer/fine", "polymer/broad"):
        for i, b in enumerate(det[k]["fimi_fast"]["recall_by_size"]):
            n[i] += b["n"]
            tp[i] += b["tp"]
    groups = [((0, 1), "< 0.35"), ((2,), "0.35–0.5"), ((3,), "0.5–1"), ((4, 5), "> 1")]
    recall = [dict(label=lab, frac=float(tp[list(g)].sum() / n[list(g)].sum()), n=int(n[list(g)].sum())) for g, lab in groups]
    geo = M["geometry"]
    keys = ["brass/main", "polymer/fine", "polymer/broad"]
    height = dict(ours=[geo[k]["ours"]["band_0.5_8"]["rmse_nm"] for k in keys],
                  vendor=[geo[k]["vendor"]["band_0.5_8"]["rmse_nm"] for k in keys])
    h1 = R["pooled"]["with_dominant"]["seq_lookahead-oneshot"]
    ship = R["pooled"]["with_dominant"]["seq_shipping-se_texture"]["by_field_mean_diff_min"].values()
    failures = [
        dict(what="re-planning after every scan",
             detail=f"{h1['win']} wins, {h1['tie']} ties, {h1['loss']} losses against one ranking"),
        # parser comparison: README results table, docs/findings/parser_llm.md
        dict(what="fine-tuned language models", detail="0.62 exact match, against 0.67 for a small set of rules"),
        dict(what="planning without the backscatter detector",
             detail=f"{min(ship):.0f} to {max(ship):.0f} min slower than SE texture alone"),
    ]
    clips = {}
    for name, d in (("a", "fa"), ("b", "fb")):
        clips[name] = dict(dir=d, frames=len(list((OUT / "clips" / d).glob("*.jpg"))))
        if not clips[name]["frames"]:
            sys.exit(f"missing demo footage: {OUT / 'clips' / d} (see scripts/video/README.md, 'Re-record the demo footage')")
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "data.json").write_text(json.dumps(dict(minutes=minutes, dice=dice, recall=recall, height=height,
                                                     failures=failures, clips=clips), indent=1))


# ------------------------------------------------------------------ sound and timing
def read_wav(path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def write_wav(path, x: np.ndarray):
    with wave.open(str(path), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.astype(np.int16).tobytes())


def tts_say(script, i) -> np.ndarray:
    """One shot's narration with the macOS `say` voice named in script.json."""
    sh = script["shots"][i]
    aiff, wav = BUILD / f"say_{sh['id']}.aiff", BUILD / f"say_{sh['id']}.wav"
    run(["say", "-v", script["voice"], "-r", str(script["rate_wpm"]), "-o", str(aiff), sh["narration"]])
    run(["ffmpeg", "-v", "error", "-y", "-i", str(aiff), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
    aiff.unlink()
    return read_wav(wav)


def _eleven(path, body=None):
    """Call the ElevenLabs API. The key comes from ELEVENLABS_API_KEY or ~/.config/elevenlabs/api_key."""
    kf = Path.home() / ".config" / "elevenlabs" / "api_key"
    key = os.environ.get("ELEVENLABS_API_KEY") or (kf.read_text().strip() if kf.exists() else "")
    if not key:
        sys.exit("no ElevenLabs key: set ELEVENLABS_API_KEY or put it in ~/.config/elevenlabs/api_key")
    req = urllib.request.Request("https://api.elevenlabs.io/v1/" + path, data=json.dumps(body).encode() if body else None,
                                 headers={"xi-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"ElevenLabs refused the request ({e.code}): {e.read()[:300].decode(errors='replace')}")


def tts_elevenlabs(script, i, voice, model) -> np.ndarray:
    """One shot's narration from ElevenLabs, trimmed to the speech. Clips are cached by text, voice and model, so
    a rebuild with the same script spends no credits. Also writes build/el_<shot>.json: when each character is
    said, measured from the start of the trimmed clip, for retiming the drawings by hand."""
    shots = script["shots"]
    sh, text = shots[i], shots[i]["narration"]
    tag = hashlib.sha1(f"{voice}|{model}|{text}".encode()).hexdigest()[:12]
    mp3, meta, wav = BUILD / f"el_{tag}.mp3", BUILD / f"el_{tag}.json", BUILD / f"el_{sh['id']}.wav"
    if not (mp3.exists() and meta.exists()):
        vid = next((v["voice_id"] for v in _eleven("voices")["voices"] if v["name"].lower().startswith(voice.lower())), None)
        if vid is None:
            sys.exit(f"no ElevenLabs voice whose name starts with {voice!r}")
        body = {"text": text, "model_id": model}
        if i > 0:
            body["previous_text"] = shots[i - 1]["narration"]
        if i < len(shots) - 1:
            body["next_text"] = shots[i + 1]["narration"]
        r = _eleven(f"text-to-speech/{vid}/with-timestamps?output_format=mp3_44100_128", body)
        mp3.write_bytes(base64.b64decode(r["audio_base64"]))
        meta.write_text(json.dumps(r["alignment"]))
    al = json.loads(meta.read_text())
    run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
    x = read_wav(wav)
    t0 = max(0.0, al["character_start_times_seconds"][0] - 0.03)
    t1 = min(len(x) / SR, al["character_end_times_seconds"][-1] + 0.15)
    (BUILD / f"el_{sh['id']}.json").write_text(json.dumps(dict(
        text=text, start=[round(t - t0, 3) for t in al["character_start_times_seconds"]], speech=round(t1 - t0, 3))))
    return x[int(t0 * SR):int(t1 * SR)]


def placeholder_voice(script, tts="say", voice=None, model=None) -> dict:
    """One synthetic clip per shot; each shot lasts as long as its clip plus a short pause."""
    parts, shots, t = [], [], 0.0
    for i, sh in enumerate(script["shots"]):
        x = tts_elevenlabs(script, i, voice, model) if tts == "elevenlabs" else tts_say(script, i)
        tail = LAST_TAIL if i == len(script["shots"]) - 1 else TAIL
        seg = np.concatenate([np.zeros(int(LEAD * SR), np.int16), x, np.zeros(int(tail * SR), np.int16)])
        dur = round(len(seg) / SR * FPS) / FPS
        seg = np.concatenate([seg, np.zeros(max(0, int(dur * SR) - len(seg)), np.int16)])[: int(dur * SR)]
        parts.append(seg)
        shots.append(dict(id=sh["id"], start=round(t, 4), dur=dur))
        t += dur
    write_wav(BUILD / "narration.wav", np.concatenate(parts))
    return dict(shots=shots, total=round(t, 4), audio="narration.wav", webcam=False)


def transcribe_words(audio):
    """[(start, end, word)] from the local Cohere Transcribe model, or None if it is not installed."""
    tool, model = SPOT / "Tools" / "transcribe-cli", SPOT / "Models" / "cohere-transcribe-2.0-nano-BF16.gguf"
    if not (tool.exists() and model.exists()):
        return None
    BUILD.mkdir(parents=True, exist_ok=True)
    wav = BUILD / "asr16k.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(audio), "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
    out = subprocess.run([str(tool), "-m", str(model), "-l", "en", "-q", "--timestamps", "word", "--style", "verbatim",
                          "--vocabulary", "FusionScope,SEM,AFM,EDS,backscatter", str(wav)], capture_output=True, text=True).stdout
    wav.unlink()
    words = [(float(a), float(b), w.strip()) for a, b, w in re.findall(r"\[\s*([\d.]+)\s*->\s*([\d.]+)\]\s*(.+)", out)]
    return words or None


def silences(path, noise_db=None, min_len=0.35):
    """Quiet stretches as (start, end). The threshold is 30 dB below the loudest moment, so a quiet microphone still works."""
    if noise_db is None:
        err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
        m = re.search(r"max_volume: (-?[\d.]+) dB", err)
        noise_db = min(-25.0, max(-55.0, float(m.group(1)) - 30.0)) if m else -32.0
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", f"silencedetect=noise={noise_db}dB:d={min_len}", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    if len(starts) > len(ends):
        ends.append(probe_duration(path))
    return list(zip(starts, ends))


def auto_cuts(path, script, total):
    """Guess where each shot starts in a recording: the pauses nearest to where the word counts say they should be."""
    sil = silences(path)
    words = [len(s["narration"].split()) for s in script["shots"]]
    speech_start = sil[0][1] if sil and sil[0][0] < 0.3 else 0.0
    speech_end = sil[-1][0] if sil and sil[-1][1] > total - 0.3 else total
    inner = [(a, b) for a, b in sil if a > speech_start + 1 and b < speech_end - 1]
    cuts, used = [speech_start], set()
    for i in range(1, len(words)):
        want = speech_start + (speech_end - speech_start) * sum(words[:i]) / sum(words)
        best = min((k for k in range(len(inner)) if k not in used),
                   key=lambda k: abs((inner[k][0] + inner[k][1]) / 2 - want) - 0.8 * (inner[k][1] - inner[k][0]), default=None)
        if best is None:
            sys.exit("could not find enough pauses in the recording; pass --cuts t1,t2,... (seconds where each shot's narration starts)")
        used.add(best)
        cuts.append(inner[best][1])
    if cuts != sorted(cuts):
        sys.exit(f"pause detection gave out-of-order cuts {cuts}; pass --cuts by hand")
    return cuts, speech_end


def webcam_timing(path, script, cuts_arg, end_arg) -> dict:
    total = probe_duration(path)
    if cuts_arg == "auto":
        cuts, speech_end = auto_cuts(path, script, total)
    else:
        cuts = [float(x) for x in cuts_arg.split(",")]
        speech_end = total
    if len(cuts) != len(script["shots"]):
        sys.exit(f"need {len(script['shots'])} cut times, got {len(cuts)}")
    end = min(total, (end_arg if end_arg else speech_end + LAST_TAIL))
    t0 = max(0.0, cuts[0] - LEAD)
    bounds = [t0] + [c - 0.15 for c in cuts[1:]] + [end]      # switch pictures just before the next sentence starts
    shots, t = [], 0.0
    for sh, a, b in zip(script["shots"], bounds[:-1], bounds[1:]):
        dur = round((b - a) * FPS) / FPS
        shots.append(dict(id=sh["id"], start=round(t, 4), dur=dur))
        t += dur
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{t:.3f}", "-i", str(path), "-vn", "-ar", str(SR), "-ac", "1",
         "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "pcm_s16le", str(BUILD / "narration.wav")])
    return dict(shots=shots, total=round(t, 4), audio="narration.wav", webcam=True, webcam_offset=round(t0, 3),
                cuts=[round(c, 2) for c in cuts])


# ------------------------------------------------------------------ a take recorded on the teleprompter page
TAKES = OUT / "takes"
STATUS = dict(state="idle", msg="")


def take_segments(marks, sil, total):
    """One (start, length) per shot: the speech between the two key presses that framed it, with a short pause each side.

    marks: [{start, end}] in seconds of the recording, one per shot (the last attempt at that shot).
    The 0.12 s inside each press keeps the key click out of the sound.
    """
    speech, t = [], 0.0
    for a, b in sil:
        if a > t + 1e-3:
            speech.append((t, a))
        t = max(t, b)
    if t < total - 1e-3:
        speech.append((t, total))
    segs = []
    for i, m in enumerate(marks):
        a, b = m["start"] + 0.12, min(total, m["end"]) - 0.12
        sp = [(max(x, a), min(y, b)) for x, y in speech if y > a and x < b]
        sp = [(x, y) for x, y in sp if y - x >= 0.2 or (x - a > 0.5 and b - y > 0.5)]      # drop blips next to a key press
        if sp:
            s, e = max(a, sp[0][0] - LEAD), min(b, sp[-1][1] + (LAST_TAIL if i == len(marks) - 1 else TAIL))
        else:
            s, e = a, b
        segs.append((round(s, 3), max(1, round((e - s) * FPS)) / FPS, bool(sp)))
    return segs


def build_from_take(take_id, workers=3):
    """Raw recording plus key-press times -> the finished video. Progress goes to STATUS for the page to show."""
    def say(msg):
        STATUS.update(state="building", msg=msg)
    try:
        marks = json.loads((TAKES / f"{take_id}.json").read_text())
        raw = TAKES / f"{take_id}.{marks['ext']}"
        script = json.loads((HERE / "script.json").read_text())
        if [m["id"] for m in marks["shots"]] != [sh["id"] for sh in script["shots"]]:
            raise RuntimeError("the take does not have one part per shot")
        say("reading the recording")
        cfr = TAKES / f"{take_id}_cfr.mp4"                 # browsers record with an uneven frame rate; make it a steady 30
        run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-vf", f"fps={FPS},scale=-2:720", "-af", "aresample=async=1:first_pts=0",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
             "-ar", str(SR), "-ac", "1", str(cfr)])
        total = probe_duration(cfr)
        segs = take_segments(marks["shots"], silences(cfr, min_len=0.25), total)
        quiet = [script["shots"][i]["id"] for i, g in enumerate(segs) if not g[2]]
        say("cutting your takes together")
        fc, lab = [], ""
        for k, (st, d, _) in enumerate(segs):
            fc.append(f"[0:v]trim=start={st}:duration={d},setpts=PTS-STARTPTS[v{k}];"
                      f"[0:a]atrim=start={st}:duration={d},asetpts=PTS-STARTPTS,afade=t=in:d=0.03,afade=t=out:st={max(0, d - 0.04):.3f}:d=0.04[a{k}]")
            lab += f"[v{k}][a{k}]"
        cut = TAKES / f"{take_id}_cut.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-i", str(cfr), "-filter_complex", ";".join(fc) + f";{lab}concat=n={len(segs)}:v=1:a=1[v][a]",
             "-map", "[v]", "-map", "[a]", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", str(cut)])
        cfr.unlink()
        shots, t = [], 0.0
        for sh, (st, d, _) in zip(script["shots"], segs):
            shots.append(dict(id=sh["id"], start=round(t, 4), dur=d))
            t += d
        hold = 0.8                                           # keep the last picture up a moment after the last word
        shots[-1]["dur"] = round((shots[-1]["dur"] + hold) * FPS) / FPS
        t = round(sum(x["dur"] for x in shots), 4)
        run(["ffmpeg", "-v", "error", "-y", "-i", str(cut), "-vn", "-ar", str(SR), "-ac", "1",
             "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11,apad", "-t", f"{t:.3f}", "-c:a", "pcm_s16le", str(BUILD / "narration.wav")])
        timing = dict(shots=shots, total=t, audio="narration.wav", webcam=True, webcam_offset=0.0, take=take_id,
                      segments=[[st, d] for st, d, _ in segs])
        (BUILD / "timing.json").write_text(json.dumps(timing, indent=1))
        (TAKES / f"{take_id}_timing.json").write_text(json.dumps(timing, indent=1))
        n = int(np.ceil(t * FPS))
        export_frames(n, workers, progress=lambda have, want: say(f"drawing the pictures to your timing: frame {have} of {want}"))
        say("encoding")
        out = OUT / f"find_it_measure_it_{take_id}.mp4"
        encode(timing, out, cut)
        note = f" I could not hear speech in: {', '.join(quiet)}; those shots use the whole time between key presses." if quiet else ""
        STATUS.update(state="done", msg=f"{int(t // 60)}:{int(t % 60):02d} long.{note}", out=out.name, path=str(out))
    except BaseException as e:                               # includes the timeout exit in export_frames
        detail = (getattr(e, "stderr", "") or str(e)).strip().splitlines()[-1:] or [type(e).__name__]
        STATUS.update(state="error", msg=f"{detail[0]} The raw recording is kept in {TAKES}.")


# ------------------------------------------------------------------ local server (pages, footage, frame upload)
class Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        path = path.split("?", 1)[0].split("#", 1)[0]
        for prefix, base in (("/build/", BUILD), ("/clips/", OUT / "clips"), ("/out/", OUT)):
            if prefix == "/out/" and not re.fullmatch(r"/out/[\w.-]+\.mp4", path):
                continue
            if path.startswith(prefix):
                p = (base / path[len(prefix):]).resolve()
                return str(p) if str(p).startswith(str(base.resolve())) else str(HERE / "missing")
        p = (HERE / path.lstrip("/")).resolve()
        return str(p) if str(p).startswith(str(HERE)) else str(HERE / "missing")

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/take-status":
            body = json.dumps(STATUS).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        t = re.fullmatch(r"/take/(\d{8}_\d{6})\.(webm|mp4|json)", self.path)
        if t:
            TAKES.mkdir(parents=True, exist_ok=True)
            (TAKES / f"{t.group(1)}.{t.group(2)}").write_bytes(body)
            if t.group(2) == "json" and STATUS["state"] != "building":
                STATUS.update(state="building", msg="starting", out="", path="")
                threading.Thread(target=build_from_take, args=(t.group(1),), daemon=True).start()
            self.send_response(204)
            self.end_headers()
            return
        if self.path == "/reveal" and STATUS.get("path"):
            subprocess.run(["open", "-R", STATUS["path"]])
            self.send_response(204)
            self.end_headers()
            return
        m = re.fullmatch(r"/([a-z]{1,12})/(\d{5})\.jpg", self.path)
        if not m:
            self.send_error(404)
            return
        d = OUT / m.group(1)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{m.group(2)}.jpg").write_bytes(body)
        self.send_response(204)
        self.end_headers()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


def serve():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ------------------------------------------------------------------ frame export and encode
def ab(session, *args, timeout=60):
    return subprocess.run(["agent-browser", "--session", session, *args], capture_output=True, text=True, timeout=timeout).stdout.strip()


def export_frames(n_frames, workers, tag="frame", step=1, only=None, progress=None):
    d = OUT / tag
    if d.exists():
        for f in d.glob("*.jpg"):
            f.unlink()
    lo, hi = only if only else (0, n_frames)
    edges = np.linspace(lo, hi, workers + 1).astype(int)
    if step > 1:
        edges = (edges // step) * step
        edges[-1] = hi
    sessions = []
    for w in range(workers):
        s = f"fimivideo{w}"
        ab(s, "set", "viewport", "1920", "1080")
        ab(s, "open", f"http://127.0.0.1:{PORT}/video.html?export=1&from={edges[w]}&to={edges[w + 1]}&step={step}&tag={tag}")
        sessions.append(s)
    want = len(range(lo, hi, step)) if workers == 1 else sum(len(range(edges[w], edges[w + 1], step)) for w in range(workers))
    t0 = time.time()
    while True:
        time.sleep(3)
        have = len(list(d.glob("*.jpg"))) if d.exists() else 0
        print(f"\r  frames {have}/{want}  {time.time() - t0:.0f} s", end="", flush=True)
        if progress:
            progress(have, want)
        if have >= want and all(ab(s, "eval", "String(!!window.__done)").strip('"') == "true" for s in sessions):
            break
        if time.time() - t0 > 3600:
            sys.exit("\nframe export timed out")
    print()
    for s in sessions:
        ab(s, "close")


def circle_mask(path, size):
    from PIL import Image, ImageDraw
    k = 4
    im = Image.new("L", (size * k, size * k), 0)
    ImageDraw.Draw(im).ellipse((0, 0, size * k - 1, size * k - 1), fill=255)
    im.resize((size, size), Image.LANCZOS).save(path)


def encode(timing, out_path, webcam=None):
    frames = str(OUT / "frame" / "%05d.jpg")
    audio = str(BUILD / "narration.wav")
    x264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart"]
    if webcam is None:
        run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", frames, "-i", audio, *x264,
             "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path)])
        return
    size = 2 * CAM["r"]
    mask = BUILD / "cam_mask.png"
    circle_mask(mask, size)
    x, y = CAM["x"] - CAM["r"], CAM["y"] - CAM["r"]
    fc = (f"[1:v]crop='min(iw,ih)':'min(iw,ih)',scale={size}:{size},fps={FPS},format=rgb24[cam];"
          f"[2:v]format=gray[m];[cam][m]alphamerge[camc];[0:v][camc]overlay={x}:{y}:shortest=0[v]")
    run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", frames,
         "-ss", f"{timing['webcam_offset']:.3f}", "-t", f"{timing['total']:.3f}", "-i", str(webcam),
         "-loop", "1", "-i", str(mask), "-i", audio, "-filter_complex", fc, "-map", "[v]", "-map", "3:a",
         "-t", f"{timing['total']:.3f}", *x264, "-c:a", "aac", "-b:a", "192k", str(out_path)])


def write_script_doc(script, timing):
    words = sum(len(s['narration'].split()) for s in script['shots'])
    lines = ["# Video script", "",
             "What to say, shot by shot. Generated from `scripts/video/script.json` by `scripts/video/build.py`;",
             "edit the JSON, not this file.", "",
             f"Total {words} words. The draft with the placeholder voice runs "
             f"{int(timing['total'] // 60)}:{int(timing['total'] % 60):02d}; at an easy speaking pace expect about "
             f"{int((words / 155 * 60 + 6) // 60)}:{int((words / 155 * 60 + 6) % 60):02d}.", "",
             "## How to read it", "",
             "- Say it to one person, not to a camera. Read a shot once to get it in your head, then say it the way you would",
             "  tell a friend. The exact words do not matter: the build times the pictures from your pauses, not from the text.",
             "- Keep the order of ideas inside each shot, because the drawings appear in that order (listed under each shot).",
             "- Leave about one second of silence between shots, and no long pause inside one.",
             "- \"AFM\" is said as three letters. \"Zero point eight\" is a score out of one.",
             "- If a sentence does not sound like you, change it. If you change what a sentence claims, check it against",
             "  `docs/video_outline.md` (facts behind the narration).", ""]
    for i, (sh, t) in enumerate(zip(script["shots"], timing["shots"]), 1):
        kind = "real demo footage" if sh["kind"] == "footage" else "hand-drawn"
        lines += [f"## Shot {i}: {sh['id']} ({kind}, about {t['dur']:.0f} s in the draft)", "", sh["narration"], ""]
        if sh.get("screen"):
            lines += [f"*On screen, in order: {sh['screen']}*", ""]
    (ROOT / "docs" / "video_script.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--webcam", type=Path, help="your recording (video with sound); sets the timing and goes in the circle")
    ap.add_argument("--cuts", default="auto", help="seconds in the recording where each shot's narration starts, comma-separated (default: find the pauses)")
    ap.add_argument("--end", type=float, help="second in the recording where the last sentence ends (default: last sound plus a pause)")
    ap.add_argument("--words", type=Path, help="print when each word is said in a recording (local Cohere Transcribe), for retiming by hand")
    ap.add_argument("--tts", choices=["say", "elevenlabs"], default="say", help="voice for the draft: the macOS voice (default) or ElevenLabs")
    ap.add_argument("--tts-voice", default="Will", help="ElevenLabs voice, by the start of its name")
    ap.add_argument("--tts-model", default="eleven_multilingual_v2", help="ElevenLabs model id")
    ap.add_argument("--timing-only", action="store_true", help="make the narration and timing, then stop")
    ap.add_argument("--serve", action="store_true", help="only serve the preview and teleprompter page")
    ap.add_argument("--stills", help="render only these times in seconds (comma-separated) to outputs/video/still/")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--keep-timing", action="store_true", help="reuse outputs/video/build/timing.json")
    ap.add_argument("-o", "--out", type=Path)
    a = ap.parse_args()

    if a.words:
        for t0, t1, w in transcribe_words(a.words) or sys.exit("no local transcription model found"):
            print(f"{t0:7.2f} {t1:7.2f}  {w}")
        return
    script = json.loads((HERE / "script.json").read_text())
    write_data()
    if a.keep_timing and (BUILD / "timing.json").exists():
        timing = json.loads((BUILD / "timing.json").read_text())
    elif a.webcam:
        timing = webcam_timing(a.webcam, script, a.cuts, a.end)
    else:
        timing = placeholder_voice(script, a.tts, a.tts_voice, a.tts_model)
    (BUILD / "timing.json").write_text(json.dumps(timing, indent=1))
    for s in timing["shots"]:
        print(f"  {s['id']:9s} start {s['start']:6.2f}  length {s['dur']:5.2f} s")
    print(f"  total {timing['total']:.1f} s")
    if not a.webcam:
        write_script_doc(script, timing)
    if a.timing_only:
        return

    srv = serve()
    if a.serve:
        print(f"teleprompter and recorder: http://127.0.0.1:{PORT}/video.html   (space bar plays the draft; Record makes a take; Ctrl-C here to stop)")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return
    n = int(np.ceil(timing["total"] * FPS))
    if a.stills:
        idx = sorted(int(round(float(t) * FPS)) for t in a.stills.split(","))
        d = OUT / "still"
        d.mkdir(exist_ok=True)
        for f in d.glob("*.jpg"):
            f.unlink()
        s = "fimivideostill"
        ab(s, "set", "viewport", "1920", "1080")
        for i in idx:
            ab(s, "open", f"http://127.0.0.1:{PORT}/video.html?export=1&from={i}&to={i + 1}&tag=still")
            for _ in range(60):
                time.sleep(0.5)
                if (d / f"{i:05d}.jpg").exists():
                    break
        ab(s, "close")
        print("stills in", d)
        return
    export_frames(n, a.workers)
    out = a.out or OUT / ("find_it_measure_it.mp4" if a.webcam else "draft_placeholder_voice.mp4")
    encode(timing, out, a.webcam)
    print(f"wrote {out}  ({probe_duration(out):.1f} s)")
    srv.shutdown()


if __name__ == "__main__":
    main()
