#!/usr/bin/env bash
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
box="${1:?expected sandbox ID}"
dest="${2:-bridge-results.tar.gz}"
hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash -lc 'cd "$ENGRAM_BRIDGE_ROOT"/results && tar --exclude="*/cache" --exclude="*.tmp" --exclude="*.hidden.npy" --ignore-failed-read -czf /tmp/results.tar.gz .'
hf sandbox cp "$box:/tmp/results.tar.gz" "$dest"
tar -tzf "$dest"
