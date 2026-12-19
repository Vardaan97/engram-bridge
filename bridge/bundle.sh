#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Explicit allowlist. No local env, checkpoints, operational logs or credentials.
COPYFILE_DISABLE=1 tar -czf "$1" address.py memory.py qwen.py experiment.py run.py \
   prepare.py cloud_setup.py smoke.py setup.sh launch.sh checks/data-manifest.json \
   stage2.py stage2_setup.py smoke_stage2.py donors.py fetch_layer.py recipient.py \
   checks/phase2-manifest.json checks/phase2.sha256 phases.py phase_cache.py phase_eval.py probe.py smoke_phases.py
