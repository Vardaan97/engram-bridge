#!/usr/bin/env bash
# Operator-only local transport. Never creates a box. Resume uses the original code on disk.
set -euo pipefail
export ENGRAM_BRIDGE_ROOT="${ENGRAM_BRIDGE_ROOT:-/data}"
cd "$(dirname "$0")"
box="${1:?usage: STARTED=unix_seconds bash phase2e_hf.sh BOX [--resume] [--limit-usd 12]}"
shift
: "${STARTED:?set immediately before allocation, keep unchanged on resume}"
limit=12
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
        if (cap<=0 || cap>12 || start>now) exit 2
        if (now>=start+int(cap*720)-22) { print "Phase 2E budget elapsed"; exit 75 }
    }'
}
budget_check
args=(--started "$STARTED" --limit-usd "$limit")
if (( resume )); then
    args+=(--resume)
    hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash -ec 'test -s "$ENGRAM_BRIDGE_ROOT"/results/launch.log; test -s "$ENGRAM_BRIDGE_ROOT"/results/phaseE/allocation.json; test -f "$ENGRAM_BRIDGE_ROOT"/bridge/launch2e.sh; test ! -e "$ENGRAM_BRIDGE_ROOT"/results/STOP; test ! -e "$ENGRAM_BRIDGE_ROOT"/results/phaseE/STOP'
    hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" python -c 'import json,sys,os; sys.exit(int(json.load(open(os.environ["ENGRAM_BRIDGE_ROOT"]+"/results/phaseE/allocation.json"))["started"] != int(sys.argv[1])))' "$STARTED"
else
    (cd artifacts && shasum -a 256 -c ../checks/phase2.sha256)
    prior=../results/phase2d-h200
    receipt="$PWD/checks/phase2e-inputs.sha256"
    [[ "$(shasum -a 256 "$receipt" | awk '{print $1}')" == e64ddafc47ad254f84085a1713b89005cd32c727b30371294a62b569ea7184aa ]] || exit 2
    (cd "$prior" && shasum -a 256 -c "$receipt")
    work="$(mktemp -d "${TMPDIR:-/tmp}/bridge2e.XXXXXXXX")"
    archive="$work/code.tgz"
    trap 'rm -f "$archive" "$work/inputs.tgz" "$work/list"; rmdir "$work"' EXIT
    awk '{ print $2 }' "$receipt" > "$work/list"
    COPYFILE_DISABLE=1 tar -czf "$work/inputs.tgz" -C "$prior" -T "$work/list"
    bash bundle2e.sh "$archive"
    hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash -ec 'test ! -e "$ENGRAM_BRIDGE_ROOT"/results/launch.log; test ! -e "$ENGRAM_BRIDGE_ROOT"/results/phaseE/allocation.json; mkdir -p "$ENGRAM_BRIDGE_ROOT"/bridge "$ENGRAM_BRIDGE_ROOT"/results "$ENGRAM_BRIDGE_ROOT"/phase2d; command -v python; command -v timeout'
    hf sandbox cp "$work/inputs.tgz" "$box:/tmp/phase2e-inputs.tgz"
    hf sandbox exec "$box" -- tar -xzf /tmp/phase2e-inputs.tgz -C "$ENGRAM_BRIDGE_ROOT"/phase2d
    budget_check
    hf sandbox cp "$archive" "$box:/tmp/bridge2e.tgz"
    budget_check
    hf sandbox cp artifacts/phase2.tar.gz "$box:/tmp/phase2.tar.gz"
    hf sandbox exec "$box" -- tar -xzf /tmp/bridge2e.tgz -C "$ENGRAM_BRIDGE_ROOT"/bridge
    hf sandbox exec "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash -ec 'cd "$ENGRAM_BRIDGE_ROOT"/phase2d; sha256sum -c "$ENGRAM_BRIDGE_ROOT"/bridge/checks/phase2e-inputs.sha256'
fi
budget_check
hf sandbox spawn -w "$ENGRAM_BRIDGE_ROOT"/bridge "$box" -- env ENGRAM_BRIDGE_ROOT="$ENGRAM_BRIDGE_ROOT" bash launch2e.sh "${args[@]}"
printf "Check hf sandbox exec %s -- bash -lc 'tail -30 %s/results/launch.log; true'\n" "$box" "$ENGRAM_BRIDGE_ROOT"
