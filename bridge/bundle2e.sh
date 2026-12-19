#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
COPYFILE_DISABLE=1 tar -czf "$1" address.py memory.py qwen.py experiment.py run.py \
  cloud_setup.py smoke.py stage2.py stage2_setup.py donors.py fetch_layer.py recipient.py \
  checks/phase2-manifest.json checks/phase2.sha256 phases.py phase_cache.py phase_eval.py \
  probe.py smoke_phases.py dense2c.py early2c.py kernels2c.py phase2c.py smoke2c.py \
  PREREG-2D.md audit2d.py phase2d.py smoke2d.py guard2d.py PREREG-2E.md checks/phase2e-inputs.sha256 \
  reader2e.py prior2e.py phase2e.py test_reader2e.py smoke2e.py guard2e.py setup2e.sh launch2e.sh
