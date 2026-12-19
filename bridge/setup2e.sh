#!/usr/bin/env bash
# CPU-only inside the operator's dedicated box. No source builds or torch replacement.
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_DOWNLOAD_TIMEOUT=180 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export PIP_BREAK_SYSTEM_PACKAGES=1
if [[ ! -e "$ENGRAM_BRIDGE_ROOT"/results/phaseE/setup.complete ]]; then
    python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: \
        transformers==5.24.1 tokenizers==0.23.3 safetensors==0.8.0 numpy==2.5.2 \
        pyarrow==26.0.1 sympy==1.14.0 huggingface-hub==2.8.0 hf-xet==1.8.2 \
        flash-linear-attention==0.6.2 fla-core==0.6.2 einops==0.8.1
    python - <<'PY' > "$ENGRAM_BRIDGE_ROOT"/results/environment.txt
from importlib.metadata import distributions
for package in sorted(distributions(), key=lambda d: d.name.lower()):
    print(package.name+'=='+package.version)
PY
    # The installed FLA package can be imported on CPU on some images. Force
    # the undecorated reference implementations for the CPU test suites.
    HF_HUB_OFFLINE=1 python -u - <<'PY' > "$ENGRAM_BRIDGE_ROOT"/results/cpu-smoke.log 2>&1
import runpy
from kernels2c import model, NAMES, reference_functions
for name, fn in zip(NAMES, reference_functions()):
    setattr(model, name, fn)
for script in ('smoke_phases.py', 'smoke2c.py', 'smoke2d.py', 'test_reader2e.py', 'smoke2e.py'):
    runpy.run_path(script, run_name='__main__')
PY
    # Publish the unpacked data only after tar completes. A STOP during tar
    # cannot leave a manifest pointing to half-written files on resume.
    data="$ENGRAM_BRIDGE_ROOT"/engram/data
    if [[ ! -e "$data/phase2" ]]; then
        receipt="$PWD/checks/phase2.sha256"
        (cd /tmp && sha256sum -c "$receipt")
        mkdir -p "$data/phaseE-unpacking"
        tar -xzf /tmp/phase2.tar.gz --no-same-owner -C "$data/phaseE-unpacking"
        mv "$data/phaseE-unpacking/phase2" "$data/phase2"
    fi
    HF_HUB_OFFLINE=1 python -u prior2e.py "$data/phase2" "$ENGRAM_BRIDGE_ROOT"/phase2d
    python -u stage2_setup.py 1
    touch "$ENGRAM_BRIDGE_ROOT"/results/phaseE/setup.complete
fi
HF_HUB_OFFLINE=1 python -u phase2e.py
