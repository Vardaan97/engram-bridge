#!/usr/bin/env bash
# Small, frequent snapshots while fits are running.
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
box="${1:?expected sandbox ID}"
dest="${2:?expected local archive path}"
hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash -lc 'cd "$ENGRAM_BRIDGE_ROOT"/results; rc=0; tar --exclude="*.pt" --exclude="*/cache" --exclude="*.tmp" --exclude="*.hidden.npy" --ignore-failed-read --warning=no-file-changed -czf /tmp/bridge-metrics.tar.gz . || rc=$?; test "$rc" -le 1'  # tolerate live-file changes
hf sandbox cp "$box:/tmp/bridge-metrics.tar.gz" "$dest"
tar -tzf "$dest"
