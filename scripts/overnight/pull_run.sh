#!/usr/bin/env bash
# Pull the small hand-off files of cluster runs to outputs/nn/runs/<name>/ on the Mac (never the
# 64 MB last.pt/best.pt): final_fp16.pt (snap_fp16.pt only if there is no final), config.json, log.csv, train.log,
# result.json, sim_val.json.   Usage: scripts/overnight/pull_run.sh <name> [<name> ...]
set -u
cd "$(dirname "$0")/../.." || exit 1
RU=$(timeout 30 ssh -o BatchMode=yes hpc 'echo $USER') || { echo "ssh failed"; exit 2; }
SRC=/scratch/YOUR_ACCOUNT/$RU/mic_hackathon/overnight/outputs/nn/runs
for name in "$@"; do
  mkdir -p "outputs/nn/runs/$name"
  W=final_fp16.pt
  timeout 30 ssh -o BatchMode=yes hpc "test -f $SRC/$name/final_fp16.pt" || W=snap_fp16.pt   # partial run
  timeout 900 rsync -a --partial --include="$W" --include='config.json' \
      --include='log.csv' --include='train.log' --include='result.json' --include='sim_val.json' --exclude='*' \
      "hpc:$SRC/$name/" "outputs/nn/runs/$name/" 2>&1 | sed "s/$RU/USER/g"
  echo "$name: $(ls outputs/nn/runs/$name | tr '\n' ' ')"
done
