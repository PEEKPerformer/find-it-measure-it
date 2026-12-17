"""Append-only trial ledger for the overnight run: outputs/overnight/ledger.jsonl.

One JSON row per trial: name, family, what changed, code hash, config hash, checkpoint sha256 (if
any), all SELECT-region metrics (per field, with and without the dominant feature, plus the
geometric-mean ratio to classical), wall time, timestamp, status. Every trial goes in, including
failures and losers. Rows are never edited or deleted (the file is only ever opened in append mode).

    python scripts/overnight/ledger.py --table          # print the ledger as a table
    python scripts/overnight/ledger.py --names          # trial names already scored

Also holds the Mac lock helper used by every heavy overnight script (`mac_lock()`), compatible with
scripts/overnight/run_locked.sh and the cluster agent: `mkdir outputs/overnight/.mac_lock`, retry
every 30 s, rmdir on exit; a lock older than 90 min with no repo python process is stale.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "overnight"
LEDGER = OUT / "ledger.jsonl"
LOCK = OUT / ".mac_lock"
REQUIRED = ("name", "family", "what_changed", "status")


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def code_hash(extra=()) -> str:
    """sha256 over the overnight scripts and the fimi.nn / fimi.bsd / fimi.calibrate sources."""
    files = sorted((ROOT / "scripts" / "overnight").glob("*.py")) + sorted((ROOT / "src" / "fimi" / "nn").glob("*.py"))
    files += [ROOT / "src" / "fimi" / "bsd.py", ROOT / "src" / "fimi" / "calibrate.py"] + [Path(p) for p in extra]
    h = hashlib.sha256()
    for p in files:
        if p.exists():
            h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]


def config_hash(cfg) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def append(row: dict) -> dict:
    miss = [k for k in REQUIRED if k not in row]
    if miss:
        raise ValueError(f"ledger row lacks {miss}")
    row = dict(row)
    row.setdefault("timestamp", _dt.datetime.now().isoformat(timespec="seconds"))
    row.setdefault("code_hash", code_hash())
    OUT.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, default=float, allow_nan=True)
    with open(LEDGER, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line + "\n")
        f.flush(); os.fsync(f.fileno())
        fcntl.flock(f, fcntl.LOCK_UN)
    return row


def read() -> list[dict]:
    if not LEDGER.exists():
        return []
    rows = []
    for ln in LEDGER.read_text().splitlines():
        ln = ln.strip()
        if ln:
            try:
                rows.append(json.loads(ln))
            except ValueError:
                rows.append({"name": "<unparseable>", "status": "corrupt", "raw": ln[:200]})
    return rows


def names() -> set:
    return {r.get("name") for r in read()}


def scored_ckpts() -> set:
    return {r.get("ckpt_sha256") for r in read() if r.get("ckpt_sha256") and r.get("status") == "ok"}


def fmt(v, p=2):
    try:
        return f"{float(v):.{p}f}"
    except (TypeError, ValueError):
        return "-"


def table(rows=None) -> str:
    rows = read() if rows is None else rows
    hdr = ("#", "time", "name", "family", "status", "geo all", "geo nodom", "brass", "fine", "broad", "what changed")
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for i, r in enumerate(rows):
        s = r.get("select", {})
        summ = s.get("summary", {})
        fl = s.get("fields", {})
        per = []
        for k in ("brass/main", "polymer/fine", "polymer/broad"):
            v = fl.get(k, {}).get("rmse_0.5-8")
            per.append(fmt(v))
        lines.append("| " + " | ".join([str(i + 1), r.get("timestamp", "")[11:16], r.get("name", ""), r.get("family", ""),
                                         r.get("status", ""), fmt(summ.get("geo_ratio_all"), 3), fmt(summ.get("geo_ratio_nodom"), 3),
                                         *per, (r.get("what_changed", "") or "")[:90].replace("|", "/")]) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- Mac lock

def _repo_python_busy() -> bool:
    try:
        out = subprocess.run(["pgrep", "-fl", "python"], capture_output=True, text=True).stdout
    except OSError:
        return True
    me = str(os.getpid())
    for ln in out.splitlines():
        if ln.split()[0] == me:
            continue
        if str(ROOT) in ln or "scripts/overnight" in ln or "train_recon" in ln or "eval_recon" in ln:
            return True
    return False


@contextlib.contextmanager
def mac_lock(log=print, poll_s: float = 30.0):
    """Hold outputs/overnight/.mac_lock for the duration (no-op if FIMI_MAC_LOCK_HELD=1, i.e. the
    caller already holds it through run_locked.sh)."""
    if os.environ.get("FIMI_MAC_LOCK_HELD") == "1":
        yield
        return
    OUT.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            os.mkdir(LOCK)
            break
        except FileExistsError:
            try:
                age = time.time() - LOCK.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > 5400 and not _repo_python_busy():
                log(f"[lock] removing stale lock (age {age / 60:.0f} min)")
                with contextlib.suppress(OSError):
                    os.rmdir(LOCK)
                continue
            log(f"[lock] busy, retrying in {poll_s:.0f} s ({_dt.datetime.now():%H:%M:%S})")
            time.sleep(poll_s)
    (OUT / ".mac_lock.owner").write_text(f"pid={os.getpid()} argv={' '.join(sys.argv)} start={_dt.datetime.now().isoformat()}\n")
    old = {}

    def _release(*_):
        with contextlib.suppress(OSError):
            (OUT / ".mac_lock.owner").unlink()
        with contextlib.suppress(OSError):
            os.rmdir(LOCK)

    def _sig(signum, frame):
        _release()
        signal.signal(signum, old.get(signum, signal.SIG_DFL))
        os.kill(os.getpid(), signum)
    for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        old[sg] = signal.getsignal(sg)
        signal.signal(sg, _sig)
    os.environ["FIMI_MAC_LOCK_HELD"] = "1"
    try:
        yield
    finally:
        os.environ.pop("FIMI_MAC_LOCK_HELD", None)
        for sg, h in old.items():
            with contextlib.suppress(Exception):
                signal.signal(sg, h)
        _release()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--names", action="store_true")
    a = ap.parse_args()
    if a.names:
        print("\n".join(sorted(n for n in names() if n)))
    else:
        print(table())
