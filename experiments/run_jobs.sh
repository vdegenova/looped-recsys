#!/usr/bin/env bash
# Run every job in a jobs file ("run_name|train.py args" per line), P at a time, skipping finished runs.
#
#   experiments/run_jobs.sh experiments/jobs/main.txt 4          # 4 concurrent jobs on one GPU
#   FILTER='^sp_toys_' experiments/run_jobs.sh experiments/jobs/main.txt 4   # only matching run names
#
# Results go to runs/<name>/result.json (or $LREC_RUNS/<name>) (+ model.pt), logs to logs/<name>.log. Re-running resumes: finished runs
# (result.json present) are skipped. Small models (d <= 256, 1-8 layers) share a 48 GB GPU comfortably at P=4-8.
set -u
cd "$(dirname "$0")/.."
JOBS=${1:?usage: run_jobs.sh JOBS_FILE [P]}
P=${2:-4}
RUNS=${LREC_RUNS:-runs}
mkdir -p logs "$RUNS"
export RUNS
PY=${PY:-"uv run --no-sync python"}
export PY
one() {
  n=${1%%|*}; a=${1#*|}
  [ -f "$RUNS/$n/result.json" ] && return 0
  $PY -m lrec.train --name "$n" $a > "logs/$n.log" 2>&1 && echo "done $n $(date +%T)" || echo "FAIL $n $(date +%T) (see logs/$n.log)"
}
export -f one
grep -v '^\s*#' "$JOBS" | grep -v '^\s*$' | grep -E "${FILTER:-.}" | xargs -P "$P" -I{} bash -c 'one "$@"' _ {}
echo "all done $(date +%T)"
