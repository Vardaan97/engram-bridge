#!/usr/bin/env bash
# Entry point INSIDE an already allocated, dedicated sandbox, never the production VM.
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$ENGRAM_BRIDGE_ROOT"/hf-cache PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$ENGRAM_BRIDGE_ROOT"/results
exec >> "$ENGRAM_BRIDGE_ROOT"/results/launch.log 2>&1
trap 'rc=$?; echo "$rc" > "$ENGRAM_BRIDGE_ROOT"/results/exit-code; date -u; exit "$rc"' EXIT
date -u
if [[ ${1:-} == phase2a ]]; then
    shift
    : "${STARTED:?provide allocation start time as Unix seconds}"
    bash setup.sh phase2 both
    export HF_HUB_OFFLINE=1
    CUDA_VISIBLE_DEVICES='' python -u phases.py --phase A "$@"
    python -u phases.py --phase A --execute "$@"
    exit
fi
if [[ ${1:-} == stage2 ]]; then
    echo "The superseded eight-arm run is disabled. Use the Phase 2A launcher." >&2
    exit 2
fi
echo "Staging pinned public inputs"
bash setup.sh
export HF_HUB_OFFLINE=1
experts="${EXPERTS:-grouped_mm}"
python -u run.py --execute --mode pipeline --out "$ENGRAM_BRIDGE_ROOT"/results/pilot --train-records 32 \
  --eval-records 12 --qa-count 1 --batch 2 --accum 4 --experts "$experts"
echo "Pilot complete"
python -u run.py --execute --mode cache --out "$ENGRAM_BRIDGE_ROOT"/results/main --batch 4 \
  --accum 4 --qa-count "${QA_COUNT:-32}" --experts "$experts" "$@"
echo "Main experiment complete"
