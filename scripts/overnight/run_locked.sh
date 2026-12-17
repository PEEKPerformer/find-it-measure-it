#!/usr/bin/env bash
# Run one heavy command under the shared Mac lock (outputs/overnight/.mac_lock).
#   scripts/overnight/run_locked.sh .venv/bin/python -I scripts/overnight/<script>.py [args]
# Waits (retry every 30 s) until `mkdir` of the lock succeeds; removes it on exit (trap).
# A lock older than 90 minutes with no python process running from this repo is stale and removed.
set -u
cd "$(dirname "$0")/../.." || exit 1
LOCK=outputs/overnight/.mac_lock
mkdir -p outputs/overnight
while ! mkdir "$LOCK" 2>/dev/null; do
  if [ -d "$LOCK" ]; then
    age=$(( $(date +%s) - $(stat -f %m "$LOCK" 2>/dev/null || echo 0) ))
    busy=$(pgrep -fl "python" | grep -c "$(pwd)\|scripts/overnight\|scripts/train_recon\|scripts/eval_recon" || true)
    if [ "$age" -gt 5400 ] && [ "$busy" -eq 0 ]; then
      echo "[run_locked] removing stale lock (age ${age}s, no repo python)" >&2
      rmdir "$LOCK" 2>/dev/null
      continue
    fi
  fi
  echo "[run_locked] lock busy, retry in 30 s ($(date +%H:%M:%S))" >&2
  sleep 30
done
echo "holder=mac-agent pid=$$ cmd=$* start=$(date +%Y-%m-%dT%H:%M:%S)" > "$LOCK.owner"
trap 'rm -f "$LOCK.owner"; rmdir "$LOCK" 2>/dev/null' EXIT INT TERM
export FIMI_MAC_LOCK_HELD=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 MPLBACKEND=Agg
"$@"
