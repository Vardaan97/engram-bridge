#!/usr/bin/env bash
# For an already allocated CUDA PyTorch sandbox. Never allocates infrastructure.
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$ENGRAM_BRIDGE_ROOT"/hf-cache HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DOWNLOAD_TIMEOUT=180
export PIP_BREAK_SYSTEM_PACKAGES=1  # Ubuntu 24.04 system python in the HF sandbox image (PEP 668)
mkdir -p "$ENGRAM_BRIDGE_ROOT"/results
python -m pip install --disable-pip-version-check --no-cache-dir \
    transformers==5.24.1 tokenizers==0.23.3 safetensors==0.8.0 \
    'numpy>=2.2,<2.6' pyarrow==26.0.1 sympy==1.14.0
python -m pip freeze > "$ENGRAM_BRIDGE_ROOT"/results/environment.txt
if [[ ${1:-} == phase2 ]]; then
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -u smoke_phases.py > "$ENGRAM_BRIDGE_ROOT"/results/cpu-smoke.log 2>&1
    CUDA_VISIBLE_DEVICES='' python -u stage2_setup.py "${2:-1}"
    exit
fi
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -u smoke.py > "$ENGRAM_BRIDGE_ROOT"/results/cpu-smoke.log 2>&1
CUDA_VISIBLE_DEVICES='' python -u cloud_setup.py
CUDA_VISIBLE_DEVICES='' python -u run.py
