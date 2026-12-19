#!/usr/bin/env bash
# Operator-only local transport. Never creates a box. Resume uses the original code on disk.
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
cd "$(dirname "$0")"
box="${1:?usage: STARTED=unix_seconds bash phase2d_hf.sh BOX [--resume] [--limit-usd 22]}"
shift
: "${STARTED:?set immediately before allocation, keep unchanged on resume}"
limit=22
resume=0
while (( $# )); do
    case "$1" in
        --resume) resume=1; shift ;;
        --limit-usd) limit="${2:?missing limit}"; shift 2 ;;
        *) echo "Unexpected argument $1" >&2; exit 2 ;;
    esac
done
[[ "$STARTED" =~ ^[1-9][0-9]*$ && "$limit" =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 2
budget_check() {
    awk -v start="$STARTED" -v cap="$limit" -v now="$(date +%s)" 'BEGIN {
        if (cap<=0 || cap>22 || start>now) exit 2
        if (now>=start+int(cap*720)-22) { print "Phase 2D budget elapsed"; exit 75 }
    }'
}
budget_check
args=(--started "$STARTED" --limit-usd "$limit")
if (( resume )); then
    args+=(--resume)
    hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash -ec 'test -s "$ENGRAM_BRIDGE_ROOT"/results/launch.log; test -s "$ENGRAM_BRIDGE_ROOT"/results/phaseD/allocation.json; test -f "$ENGRAM_BRIDGE_ROOT"/bridge/launch2d.sh; test ! -e "$ENGRAM_BRIDGE_ROOT"/results/STOP; test ! -e "$ENGRAM_BRIDGE_ROOT"/results/phaseD/STOP'
    hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" python -c 'import json,sys,os; sys.exit(int(json.load(open(os.environ["ENGRAM_BRIDGE_ROOT"]+"/results/phaseD/allocation.json"))["started"] != int(sys.argv[1])))' "$STARTED"
else
    (cd artifacts && shasum -a 256 -c ../checks/phase2.sha256)
    archive="$(mktemp -t bridge2d.XXXXXXXX)"
    trap 'rm -f "$archive"' EXIT
    bash bundle2d.sh "$archive"
    hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash -ec 'test ! -e "$ENGRAM_BRIDGE_ROOT"/results/launch.log; test ! -e "$ENGRAM_BRIDGE_ROOT"/results/phaseD/allocation.json; mkdir -p "$ENGRAM_BRIDGE_ROOT"/bridge "$ENGRAM_BRIDGE_ROOT"/results; command -v python; command -v timeout'
    hf sandbox cp "$archive" "$box:/tmp/bridge2d.tgz"
    budget_check
    hf sandbox cp artifacts/phase2.tar.gz "$box:/tmp/phase2.tar.gz"
    hf sandbox exec "$box" -- tar -xzf /tmp/bridge2d.tgz -C "$ENGRAM_BRIDGE_ROOT"/bridge
fi
budget_check
hf sandbox spawn -w "$ENGRAM_BRIDGE_ROOT"/bridge "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash launch2d.sh "${args[@]}"
printf 'Check hf sandbox exec %s -- tail -30 %s/results/launch.log\n' "$box" "$ENGRAM_BRIDGE_ROOT"
