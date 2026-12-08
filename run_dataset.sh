#!/usr/bin/env bash
# One command per dataset: prepare it with Component A's script, check it,
# run the Step 3 pipeline on it, validate the output.
#
#   ./run_dataset.sh <dataset_id>            # all stages: prep verify run
#   STAGES="run" ./run_dataset.sh adult      # only some stages
#
# Settings (environment variables):
#   PYTHON        python interpreter with requirements.txt installed (default: python)
#   N_JOBS        parallel replicate workers (default: 10)
#   EXTERNAL_DIR  where Component A repositories are cloned (default: ./external)
#   FORCE_PREP=1  rerun the preparation script even if the clean CSV exists
#
# Dataset definitions (source repo, prep command, split file, manifest MD5)
# live in datasets.csv.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ID="${1:?usage: ./run_dataset.sh <dataset_id>}"
PYTHON="${PYTHON:-python}"
N_JOBS="${N_JOBS:-10}"
EXTERNAL_DIR="${EXTERNAL_DIR:-$ROOT/external}"
STAGES="${STAGES:-prep verify run}"
FORCE_PREP="${FORCE_PREP:-0}"

# Component A repositories, pinned to the commits whose manifests we checked against.
G1_URL="https://github.com/LIMOUS007/CSIT332_project_group1.git"
G1_COMMIT="290cf2aef52069f40d2c807c0343bbe6da405554"
G7_URL="https://github.com/ibrahgraphix/csit332_project_group1.git"
G7_COMMIT="e08f218635e72559c236fc9f4ed6ce632388978a"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONUNBUFFERED=1

log() { echo "[$(date +%H:%M:%S)] $ID: $*"; }

LINE="$(grep "^${ID}," datasets.csv || true)"
[[ -n "$LINE" ]] || { echo "unknown dataset_id '$ID' (see datasets.csv)" >&2; exit 2; }
IFS=, read -r _ SOURCE PREP_CMD CLEAN_CSV SPLIT_FILE MANIFEST_MD5 MD5_RULE PREV SKIPPED <<<"$LINE"

if [[ "$SOURCE" == "local" ]]; then
  REPO="$ROOT"
  DATA_CSV="$ROOT/$CLEAN_CSV"
  RUN_SPLIT="$ROOT/$SPLIT_FILE"
  REGEN_SPLIT=""
else
  case "$SOURCE" in
    group1) URL="$G1_URL"; COMMIT="$G1_COMMIT"; REGEN_SPLIT_REL="$SPLIT_FILE" ;;
    group7) URL="$G7_URL"; COMMIT="$G7_COMMIT"; REGEN_SPLIT_REL="out/$SPLIT_FILE" ;;
    *) echo "unknown source $SOURCE" >&2; exit 2 ;;
  esac
  REPO="$EXTERNAL_DIR/$SOURCE"
  DATA_CSV="$REPO/$CLEAN_CSV"
  REGEN_SPLIT="$REPO/$REGEN_SPLIT_REL"
  # The split the pipeline uses is the one committed in Component A's repo,
  # copied out of git so that a prep rerun cannot touch it.
  RUN_SPLIT="$EXTERNAL_DIR/committed_splits/$SOURCE/$(basename "$SPLIT_FILE")"
fi

OUT_DIR="$ROOT/results/$ID"

if [[ " $STAGES " == *" prep "* && "$SOURCE" != "local" ]]; then
  if [[ ! -d "$REPO/.git" ]]; then
    log "cloning $URL"
    mkdir -p "$EXTERNAL_DIR"
    git clone -q "$URL" "$REPO"
  fi
  git -C "$REPO" cat-file -e "$COMMIT" 2>/dev/null || git -C "$REPO" fetch -q origin
  if [[ "$(git -C "$REPO" rev-parse HEAD)" != "$COMMIT" ]]; then
    log "checking out pinned commit $COMMIT"
    git -C "$REPO" checkout -q "$COMMIT"
  fi
  mkdir -p "$(dirname "$RUN_SPLIT")"
  git -C "$REPO" show "$COMMIT:$SPLIT_FILE" > "$RUN_SPLIT"
  if [[ -f "$DATA_CSV" && "$FORCE_PREP" != "1" ]]; then
    log "clean CSV already present, skipping prep (FORCE_PREP=1 to rerun)"
  else
    log "prep: ($PREP_CMD) in $REPO"
    t0=$SECONDS
    (cd "$REPO" && eval "${PREP_CMD//python/$PYTHON}")
    log "prep finished in $((SECONDS - t0))s"
  fi
fi

if [[ " $STAGES " == *" verify "* ]]; then
  log "verify: MD5 against manifest, regenerated split against committed split"
  "$PYTHON" scripts/verify_input.py --dataset-id "$ID" --clean-csv "$DATA_CSV" \
    --committed-split "$RUN_SPLIT" ${REGEN_SPLIT:+--regenerated-split "$REGEN_SPLIT"}
fi

if [[ " $STAGES " == *" run "* ]]; then
  ACTUAL_MD5="$(md5sum "$DATA_CSV" | cut -d' ' -f1)"
  log "run: build_results.py (n_jobs=$N_JOBS) -> results/$ID/"
  "$PYTHON" build_results.py --dataset-id "$ID" --data-csv "$DATA_CSV" \
    --split-file "$RUN_SPLIT" --out-dir "$OUT_DIR" \
    --expected-md5 "$ACTUAL_MD5" --n-jobs "$N_JOBS"

  RUN_SKIPPED="$("$PYTHON" -c "import json,sys; m=json.load(open(sys.argv[1])); print(' '.join(str(n) for n in [50,100,200,500,1000,2000] if n not in m['surviving_n_sub']))" "$OUT_DIR/run_meta_$ID.json")"
  if [[ "$RUN_SKIPPED" != "$SKIPPED" ]]; then
    log "WARNING: skipped sizes '$RUN_SKIPPED' differ from datasets.csv '$SKIPPED'"
  fi
  REF_ARGS=()
  [[ "$ID" == "synthetic_pilot" ]] && REF_ARGS=(--reference-truth data/reference_truth_v2.csv)
  log "validate (skipped n_sub: ${RUN_SKIPPED:-none})"
  "$PYTHON" test_results_format.py --dataset-id "$ID" \
    --results "$OUT_DIR/results_$ID.csv" --truth "$OUT_DIR/truth_$ID.csv" \
    --stability "$OUT_DIR/stability_$ID.csv" \
    --skipped-n-sub $RUN_SKIPPED "${REF_ARGS[@]}"
fi

log "done"
