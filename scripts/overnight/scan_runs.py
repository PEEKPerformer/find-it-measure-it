"""Score every new checkpoint the cluster agent has dropped under outputs/nn/runs/ (names starting
v1_, v2_ or ov_) that the ledger does not hold yet (matched by sha256 with default settings).

    .venv/bin/python -I scripts/overnight/scan_runs.py [--dry]

Per run directory the file scored is the first present of final_fp16.pt, best.pt, snap_fp16.pt.
A file is only scored once it is stable (size unchanged for 60 s and no rsync temp file beside it).
The trial name is the directory name (suffix "_snap" for a snapshot); the note is config.json's
variant_note if present.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402

PREFIXES = ("v1_", "v2_", "ov_")
FILES = ("final_fp16.pt", "best.pt", "snap_fp16.pt")


def candidates():
    out = []
    # control seeds first (they make the v2 ensemble), then the other variants
    for d in sorted((ROOT / "outputs" / "nn" / "runs").glob("*"), key=lambda d: (not d.name.startswith("v2_ctrl"), d.name)):
        if not d.is_dir() or not d.name.startswith(PREFIXES):
            continue
        # the cluster agent marks a fully copied run with outputs/overnight/.pulled_<run> (NOTES §6)
        if d.name.startswith(("v2_", "ov_")) and not (ROOT / "outputs" / "overnight" / f".pulled_{d.name}").exists():
            print(f"[scan] {d.name}: no .pulled_ marker yet, skipped", flush=True)
            continue
        for fn in FILES:
            p = d / fn
            if p.exists():
                out.append((d, p))
                break
    return out


def stable(p: Path, wait=60) -> bool:
    if any(x.name.startswith(".") and p.name in x.name for x in p.parent.iterdir()):
        return False
    s1 = p.stat().st_size
    if time.time() - p.stat().st_mtime > wait:
        return True
    time.sleep(wait)
    return p.stat().st_size == s1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    default = {"tta": "none", "tile": 512, "overlap": 64, "inputs": "default", "n_samples": 16}
    whole = {"tta": "none", "tile": 1024, "overlap": 128, "inputs": "default", "n_samples": 16}
    done = {(r.get("ckpt_sha256"), json.dumps(r.get("settings"), sort_keys=True)) for r in ledger.read() if r.get("status") == "ok"}
    names = ledger.names()
    todo = []
    for d, p in candidates():
        if not stable(p, 30):
            print(f"[scan] {p} not stable yet; skipped")
            continue
        sha = ledger.sha256_file(p)
        base = d.name + ("_snap" if p.name.startswith("snap") else "")
        note = ""
        cj = d / "config.json"
        if cj.exists():
            try:
                note = json.loads(cj.read_text()).get("variant_note", "")
            except ValueError:
                pass
        note = note or f"cluster checkpoint {d.name}/{p.name}"
        for settings, suffix, extra, nsuf in ((default, "", [], ""), (whole, "_tile1024", ["--tile", "1024", "--overlap", "128"],
                                                                          " [E1 setting: whole-field tile]")):
            if (sha, json.dumps(settings, sort_keys=True)) in done:
                continue
            if suffix == "" and d.name.startswith(("v1_", "v2_")):
                continue                              # the cluster agent scores its own runs at default settings (NOTES §4)
            name = base + suffix
            if name in names:
                name = f"{base}__{sha[:8]}{suffix}"
            todo.append((name, p, note + nsuf, extra))
    for i, (name, p, note, extra) in enumerate(todo):
        print(f"[scan] scoring {name}: {p.relative_to(ROOT)}", flush=True)
        if a.dry:
            continue
        if i:
            time.sleep(45)                            # leave a gap for other jobs waiting on the Mac lock (NOTES §5)
        subprocess.run([sys.executable, "-I", str(HERE / "eval_ckpt.py"), "--ckpt", str(p.relative_to(ROOT)), "--name", name,
                        "--family", "network", "--note", note] + extra, cwd=ROOT)
    if not todo:
        print("[scan] nothing new")


if __name__ == "__main__":
    main()
