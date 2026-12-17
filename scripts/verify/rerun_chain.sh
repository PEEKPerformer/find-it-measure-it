#!/bin/bash
# Re-run the production chain in a shadow root (outputs/verify/rerun_root) so the committed outputs/ are not touched.
# The shadow root holds a copy of src/ and scripts/ taken at verification time and a symlink to data/.
# PYTHONPATH puts the shadow fimi ahead of the editable install, so every ROOT/"outputs" resolves inside the shadow.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
R=$REPO/outputs/verify/rerun_root
PY=$REPO/.venv/bin/python
export MPLBACKEND=Agg PYTHONPATH=$R/src PYTHONHASHSEED=0
cd $R
for step in "$@"; do
  case $step in
    registration) cmd="scripts/run_registration.py";;
    afm) cmd="scripts/run_afm.py";;
    bsd) cmd="scripts/run_bsd.py";;
    eds) cmd="scripts/run_eds.py";;
    features) cmd="scripts/run_features.py";;
    task2) cmd="scripts/run_task2.py";;
    planner) cmd="scripts/run_planner.py --retrospective";;
  esac
  echo "=== $step start $(date +%T)"
  /usr/bin/time -l $PY ${cmd} > $R/log_$step.txt 2>&1
  echo "=== $step exit $? end $(date +%T)"
done
