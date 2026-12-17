#!/usr/bin/env bash
# Unattended morning hand-off (Mac side), in two independent loops so a slow eval never delays a pull:
#   scripts/overnight/fetch_and_score.sh pull    # fetch finished runs as soon as they appear
#   scripts/overnight/fetch_and_score.sh score   # score pulled runs with the Mac agent's eval_ckpt.py
# A run is finished when result.json exists on the cluster (train.py writes it after final_fp16.pt).
# pull: scripts/overnight/pull_run.sh, size check against the cluster copy, marker .pulled_<run>;
#       sim_val.json is fetched whenever it appears.
# score: eval_ckpt.py (selection region only, default inference; takes the Mac lock itself),
#        marker .scored_<run>; gives up on a run after two failed evals.
# Polls every 5 min, every 60 s between 05:50 and 08:00. Stops at 08:00 or when everything is done.
# Log: outputs/overnight/fetch_and_score.log
set -u
cd "$(dirname "$0")/../.." || exit 1
MODE=${1:?usage: fetch_and_score.sh pull|score}
RUNS=${RUNS:-"v2_ctrl_s0 v2_ctrl_s1 v2_nuis_s0 v2_ctrl_s2 v2_spec_s0 v2_aux_s0 v2_crop384_s0 v2_wide_s0"}
STOP=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-15 08:00" +%s)
FAST=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-15 05:50" +%s)
LOG=outputs/overnight/fetch_and_score.log
M=outputs/overnight
say() { echo "[$(date +%H:%M:%S)] $MODE: $*" >> "$LOG"; }
nap() { if [ "$(date +%s)" -ge "$FAST" ]; then sleep 60; else sleep 300; fi; }
say "start; runs: $RUNS"

pull_round() {
  RU=$(timeout 30 ssh -o BatchMode=yes hpc 'echo $USER' 2>/dev/null)
  if [ -z "$RU" ]; then say "ssh failed (VPN?)"; return 1; fi
  SRC=/scratch/YOUR_ACCOUNT/$RU/mic_hackathon/overnight/outputs/nn/runs
  ST=$(timeout 60 ssh -o BatchMode=yes hpc "cd $SRC && for r in $RUNS; do [ -f \$r/result.json ] && echo R:\$r:\$(stat -c %s \$r/final_fp16.pt 2>/dev/null); [ -f \$r/sim_val.json ] && echo S:\$r; done; true" 2>/dev/null)
  left=0; todo=""
  for r in $RUNS; do
    if [ ! -f "outputs/nn/runs/$r/sim_val.json" ] && echo "$ST" | grep -qx "S:$r"; then
      mkdir -p "outputs/nn/runs/$r"; timeout 120 rsync -a "hpc:$SRC/$r/sim_val.json" "outputs/nn/runs/$r/" >/dev/null 2>&1 && say "$r: sim_val.json"
    fi
    [ -f "outputs/nn/runs/$r/sim_val.json" ] || left=$((left + 1))
    [ -f "$M/.pulled_$r" ] && continue
    left=$((left + 1))
    echo "$ST" | grep -q "^R:$r:" && todo="$todo $r"
  done
  # pull every finished run at once (the VPN link appears to cap each connection)
  for r in $todo; do
    line=$(echo "$ST" | grep "^R:$r:"); say "$r: finished on the cluster (final_fp16 ${line##*:} bytes); pulling"
    scripts/overnight/pull_run.sh "$r" >> "$LOG" 2>&1 &
  done
  wait
  for r in $todo; do
    line=$(echo "$ST" | grep "^R:$r:"); rs=${line##*:}
    ls_=$(stat -f %z "outputs/nn/runs/$r/final_fp16.pt" 2>/dev/null)
    if [ -n "$rs" ] && [ "$rs" = "$ls_" ] && [ -f "outputs/nn/runs/$r/result.json" ]; then
      touch "$M/.pulled_$r"; say "$r: pulled"
    else
      say "$r: size mismatch (remote '$rs', local '$ls_'); retry next round"
    fi
  done
  return $left
}

score_round() {
  left=0
  for r in $RUNS; do
    [ -f "$M/.scored_$r" ] && continue
    left=$((left + 1))
    [ -f "$M/.pulled_$r" ] || continue
    note=$(.venv/bin/python -c "import json,sys; c=json.load(open(sys.argv[1])); print(c.get('variant_note','')[:400])" "outputs/nn/runs/$r/config.json" 2>/dev/null)
    step=$(.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('step'), d.get('stop_reason'))" "outputs/nn/runs/$r/result.json" 2>/dev/null)
    say "$r: scoring (step/stop: $step)"
    .venv/bin/python -I scripts/overnight/eval_ckpt.py --ckpt "outputs/nn/runs/$r/final_fp16.pt" --name "$r" --family network \
        --note "overnight sweep (sim v2), final annealed weights, step/stop $step; $note; default inference (tile 512/64, no TTA)" \
        > "$M/eval_$r.log" 2>&1
    if grep -q "SELECT geo-mean" "$M/eval_$r.log"; then
      touch "$M/.scored_$r"; say "$r: $(grep 'SELECT geo-mean' "$M/eval_$r.log" | cut -c1-220)"
    elif [ -f "$M/.evalfail_$r" ]; then
      touch "$M/.scored_$r"; say "$r: eval failed twice, giving up; see $M/eval_$r.log"
    else
      touch "$M/.evalfail_$r"; say "$r: eval failed, will retry; see $M/eval_$r.log"
    fi
    return 1                        # one eval per round, then re-check what else has been pulled
  done
  return $left
}

while [ "$(date +%s)" -lt "$STOP" ]; do
  if [ "$MODE" = pull ]; then pull_round; rc=$?; else score_round; rc=$?; fi
  if [ "$rc" -eq 0 ]; then say "done"; break; fi
  if [ "$MODE" = score ]; then
    # a fresh eval just ran: loop again at once if another pulled run is waiting
    waiting=0; for r in $RUNS; do [ -f "$M/.pulled_$r" ] && [ ! -f "$M/.scored_$r" ] && waiting=1; done
    [ "$waiting" -eq 1 ] && continue
  fi
  nap
done
say "stop"
