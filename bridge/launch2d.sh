#!/usr/bin/env bash
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
cd "$(dirname "$0")"
unset PHASE2C_SITES PHASE2C_SEED
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$ENGRAM_BRIDGE_ROOT"/hf-cache PYTORCH_ALLOC_CONF=expandable_segments:True
exec python -u guard2d.py "$@"
