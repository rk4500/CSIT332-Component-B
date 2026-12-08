#!/usr/bin/env bash
# Week 4 batch on the college server: the six remaining datasets.
# Stage 1 prepares and verifies all six in parallel (mostly downloads);
# stage 2 runs the pipeline, three datasets at a time with 10 workers each.
# Everything goes to one log stream, each line prefixed with its dataset_id.
#
#   nohup scripts/run_week4_batch.sh > ~/group5/week4_run.log 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATASETS=(${DATASETS:-higgs porto_seguro aps_failure miniboone nomao online_shoppers})
MAX_CONCURRENT="${MAX_CONCURRENT:-3}"
export N_JOBS="${N_JOBS:-10}"

prefixed() { local id=$1; shift; "$@" 2>&1 | sed -u "s/^/[$id] /"; return "${PIPESTATUS[0]}"; }

echo "=== Week 4 batch start $(date) on $(hostname), $(nproc) cores ==="
echo "=== Stage 1: prep + verify (${DATASETS[*]}) ==="
declare -A PID
for id in "${DATASETS[@]}"; do
  prefixed "$id" env STAGES="prep verify" ./run_dataset.sh "$id" &
  PID[$id]=$!
done
READY=()
for id in "${DATASETS[@]}"; do
  if wait "${PID[$id]}"; then READY+=("$id"); else echo "[$id] PREP/VERIFY FAILED - not running pipeline"; fi
done
echo "=== Stage 1 done $(date). Ready: ${READY[*]:-none} ==="

echo "=== Stage 2: pipeline, $MAX_CONCURRENT at a time, n_jobs=$N_JOBS each ==="
running=0
for id in "${READY[@]}"; do
  if (( running >= MAX_CONCURRENT )); then wait -n; running=$((running - 1)); fi
  prefixed "$id" env STAGES="run" ./run_dataset.sh "$id" &
  running=$((running + 1))
done
wait
echo "=== WEEK4_BATCH_DONE $(date) ==="
