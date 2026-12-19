#!/usr/bin/env bash
# Run only inside an operator-created, empty, dedicated H200 sandbox.
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
box="${1:?usage: STARTED=unix_seconds bash phase2a_hf.sh EXISTING_SANDBOX_ID}"
: "${STARTED:?set to time immediately before sandbox allocation}"
[[ "$STARTED" =~ ^[0-9]+$ ]] && (( STARTED <= $(date +%s) )) || exit 2
cd "$(dirname "$0")"
(cd artifacts && shasum -a 256 -c ../checks/phase2.sha256)
archive="$(mktemp -t bridge2a.XXXXXXXX)"
trap 'rm -f "$archive"' EXIT
bash bundle.sh "$archive"
hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash -lc 'set -eu; test ! -e "$ENGRAM_BRIDGE_ROOT"/results/launch.log; mkdir -p "$ENGRAM_BRIDGE_ROOT"/bridge "$ENGRAM_BRIDGE_ROOT"/results; command -v python; command -v timeout'
hf sandbox cp "$archive" "$box:/tmp/bridge.tgz"
hf sandbox cp artifacts/phase2.tar.gz "$box:/tmp/phase2.tar.gz"
hf sandbox exec "$box" -- tar -xzf /tmp/bridge.tgz -C "$ENGRAM_BRIDGE_ROOT"/bridge
remaining=$(( STARTED + 5040 - $(date +%s) ))
(( remaining > 0 )) || { echo 'Phase 2A budget elapsed' >&2; exit 1; }
hf sandbox spawn -w "$ENGRAM_BRIDGE_ROOT"/bridge "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" timeout --kill-after=45s "${remaining}s" env STARTED="$STARTED" bash launch.sh phase2a
printf 'Check hf sandbox exec %s -- tail -30 %s/results/launch.log\n' "$box" "$ENGRAM_BRIDGE_ROOT"
