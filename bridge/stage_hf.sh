#!/usr/bin/env bash
# No create call. Operator supplies the ID of a dedicated sandbox.
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
box="${1:?usage: bash stage_hf.sh EXISTING_SANDBOX_ID}"
cd "$(dirname "$0")"
archive="$(mktemp -t qwen-bridge.XXXXXXXX)"
trap 'rm -f "$archive"' EXIT
bash bundle.sh "$archive"
hf sandbox cp "$archive" "$box:/tmp/bridge.tgz"
hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash -lc 'set -eu; test ! -e "$ENGRAM_BRIDGE_ROOT"/results/launch.log; mkdir -p "$ENGRAM_BRIDGE_ROOT"/bridge "$ENGRAM_BRIDGE_ROOT"/results; tar -xzf /tmp/bridge.tgz -C "$ENGRAM_BRIDGE_ROOT"/bridge; command -v python; command -v timeout'
hf sandbox spawn -w "$ENGRAM_BRIDGE_ROOT"/bridge "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" timeout --kill-after=90s 17h bash launch.sh
printf 'Check status with hf sandbox exec %s -- tail -30 %s/results/launch.log\n' "$box" "$ENGRAM_BRIDGE_ROOT"
