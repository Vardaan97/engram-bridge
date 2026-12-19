# Phase 2D operator runbook

> Historical runbook. See the [results index](../results/INDEX.md) for completed runs. Examples use the default storage root. Paid launch commands require separate setup.

One dedicated H200. The [preregistration](PREREG-2D.md) fixes the five fits, scoring and decision rule. This is a fresh allocation with its own Phase D results, cache and signature. The only earlier inputs are the verified v3 corpus, pinned model revisions and shared source. Neither screen selection nor earlier checkpoints are loaded. All verification here was local and CPU-only.

## Allocate and launch

Use the logged-in Mac shell with the same sandbox-capable HF CLI as 2C. Keep the shell and the printed allocation clock. Run once. Only the operator performs the paid commands below.

```bash
cd bridge  # from the repository root
(cd artifacts && shasum -a 256 -c ../checks/phase2.sha256) || exit 1
export STARTED=$(date +%s)
BOX=$(hf sandbox create --quiet --flavor h200 --idle-timeout 15m pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime) || exit 1
printf 'BOX=%s STARTED=%s\n' "$BOX" "$STARTED"
bash phase2d_hf.sh "$BOX" --limit-usd 22
```

The [transport](phase2d_hf.sh) sends an [allowlist](bundle2d.sh) and the verified corpus directly. It forwards no credentials. [Setup](setup2d.sh) uses the pinned 2C packages and CPU checks, 33 Qwen text shards and only DeepSeek shard 47. The [supervisor](guard2d.py) records the original epoch, holds a process lock and wraps setup and fitting separately in GNU timeout using one absolute deadline. If a copy fails before either receipt or log exists, check for an active process, then repeat the launch command with the same clock. Once a log and receipt exist, use resume.

## Monitor

```bash
hf sandbox process ls "$BOX"
hf sandbox exec "$BOX" -- tail -25 /data/results/launch.log
hf sandbox exec "$BOX" -- tail -8 /data/results/cpu-smoke.log
hf sandbox exec "$BOX" -- cat /data/results/phaseD/allocation.json
hf sandbox exec "$BOX" -- cat /data/results/phaseD/budget.json
hf sandbox exec "$BOX" -- cat /data/results/phaseD/parity.json
hf sandbox exec "$BOX" -- cat /data/results/phaseD/dense.json
hf sandbox exec "$BOX" -- find /data/results/phaseD -name '*.done.json'
awk -v t="$STARTED" -v n="$(date +%s)" 'BEGIN {m=(n-t)/60; printf "%.1f min, $%.2f elapsed, %.1f min to $18, %.1f min to $22\n",m,m/12,216-m,264-m}'
bash pull_metrics.sh "$BOX" "phase2d-$(date +%s)-metrics.tar.gz"
```

The budget heartbeat starts in the runner. Allocation accounting includes setup and any pause. Files appear as their stages start. Check progress, throughput, memory and completion markers. Keep the plan fixed regardless of any interim scores. Retry a live snapshot if tar catches a changing log. Snapshot after the first pair and after the Qwen-only control.

Expect 114,624,193 rows and 30,260,786,952 packed bytes. The site-1 parity canary is deliberately deeper than the block-3 fits. Require the final `passed: true` in parity.json. All arms use the same 2C kernels. A failure is a hard abort. Collect the evidence without changing tolerances. Check steps 31 and 51 and the running rate later. At 5,372 labels/s each fit takes about 18.6 minutes. Estimate remaining training minutes as outstanding labels divided by the sustained rate and by 60. Add outstanding evaluation, QA, replay and collection. Keep the 311 pair first, then 311 Qwen-only, then the 457 pair. A single pair allows descriptive reporting only.

## Time and cost

| Work | Minutes | USD at $5/h |
|---|---:|---:|
| Allocation, staging, parity, packing and original cache allowance | 30 | 2.50 |
| Extra cache and larger dictionary allowance | 12 | 1.00 |
| Five 6M fits, rounded up from 93.1 minutes | 94 | 7.83 |
| Both NLL splits including bypass and two swaps | 8 | 0.67 |
| Seven QA passes including both bypass runs | 8 | 0.67 |
| Reference forward replay | 3 | 0.25 |
| Bootstrap and output checks | 1 | 0.08 |
| **Process estimate** | **156** | **13.00** |
| Pull, verify and release | 13 | 1.08 |
| **Total estimate** | **169** | **14.08** |

The [original log](../results/phase2c/launch.log) and [replication](../results/phase2c/launch-s193.log) give final site-3 rates of 5,336–5,449 labels/s. Use 5,372 for planning. The fresh run took 28.3 minutes to its first bypass completion, including earlier gate retries. In the replication, parity to bypass NLL took about 4.8 minutes for 2.10M cached positions. Scaling to 6.93M adds about 11 minutes. The old two-suffix diagnostic pass took about 10–11 seconds per 101,376 labels. Here the head scores only target NLL, using cached bypass and a single suffix per reader. Seven reader/swap passes each cover 925,696 labels. The estimate allows about 68 seconds each including both splits and amortized bypass. QA previously took about 35–43 seconds per arm. The 512-item EM expansion, live QA reads, reference speed, staging and transfer times are estimates. The old full archive took much longer to retrieve than metrics alone. Prioritize the small snapshot.

**Process exit does not stop billing.** Target release before minute 170. At minute 200 stop outstanding work to protect the $18 target at minute 216. The $22 maximum process setting corresponds to 264 minutes and includes a 22-second reserve for TERM and the 20-second kill grace. It cannot enforce the total bill, terminate a stalled local transfer or kill the box. The 15-minute idle expiry can discard all results and API calls may extend it. Monitor actively and release promptly.

## Stop and resume on the same box

```bash
hf sandbox exec "$BOX" -- touch /data/results/STOP
hf sandbox process ls "$BOX"
hf sandbox exec "$BOX" -- cat /data/results/exit-code
bash pull_metrics.sh "$BOX" "phase2d-$(date +%s)-stopped.tar.gz"
```

Wait for exit. A handled stop or timeout returns 75. Other nonzero codes indicate errors. A forced kill can leave no exit-code file. Resume only within the original time allowance after an operational interruption. Recover STARTED from the receipt if needed. Never reset it to the current time.

```bash
export STARTED=$(hf sandbox exec "$BOX" -- python -c 'import json; print(json.load(open("/data/results/phaseD/allocation.json"))["started"])')
hf sandbox exec "$BOX" -- rm -f /data/results/STOP /data/results/phaseD/STOP
bash phase2d_hf.sh "$BOX" --resume --limit-usd 22
```

Resume uses the original code on disk. Allow time for reloading, parity and repacking. Completed caches reopen by manifest in separate train, screen and confirm directories. A partial split rebuilds. Atomic optimizer checkpoints allow at most 24 updates to repeat. Both NLL splits, the real-reader swap where applicable, and QA precede each arm marker. Completed arms are checked and skipped. An interrupted evaluation repeats from its completed checkpoint. Reference replay runs after the primary file is saved. If interrupted there, report the missing replay explicitly.

## Pull, verify and kill

Collect promptly after any exit. The full archive adds five optimizer files, roughly 850 MB before compression. If time is short, secure metrics and logs first and skip the full transfer if needed.

```bash
hf sandbox exec "$BOX" -- cat /data/results/exit-code
bash pull_metrics.sh "$BOX" phase2d-metrics.tar.gz
tar -tzf phase2d-metrics.tar.gz | grep -E 'exit-code|launch.log|parity.json|done.json|primary.json|reference.json|two-seed|complete.json'
shasum -a 256 phase2d-metrics.tar.gz
bash pull.sh "$BOX" phase2d-results.tar.gz
tar -tzf phase2d-results.tar.gz | grep -E '\.pt$|address-swap-nll.npy|qa-records.json|losses.json'
shasum -a 256 phase2d-results.tar.gz
```

For a complete run expect exit 0, seven arm markers, five checkpoints in the full archive and phaseD/complete.json. Verify the retrieved files, including logs for an incomplete run, then release immediately.

```bash
hf sandbox kill -y "$BOX"
```

Inspect locally after release.

```bash
mkdir -p ../results/phase2d-h200
tar -xzf phase2d-metrics.tar.gz -C ../results/phase2d-h200
cat ../results/phase2d-h200/phaseD/{primary,reference}.json
```

## Interpretation and checks

- Only `phaseD/primary.json` decides success. Check 824,320 labels, 696 documents, seeds 311 and 457 and upper 95% bound below zero. A failure to meet the criterion does not prove equivalence.
- `two-seed-nll.json` contains the paired confirmation comparisons, including swap, by domain and pooled source. `seed-311/nll.json` contains the matched Qwen-only comparison. `screen/` mirrors NLL outputs for continuity. Each seed has raw token arrays and per-window means. There is no rescreening, probe or PLE ablation.
- `two-seed-qa.json` covers reused QA, including gold log probability and greedy EM on all 512. `two-seed-em128.json` retains the original EM subset. `reference.json` reports the fast and reference deltas on exactly the same 256 windows, their signed difference, sign agreement, indices and actual dispatch counts. Disagreement is a sensitivity warning. The full fast result stays primary.
- The [2C gate](kernels2c.py) keeps the operator limits. Full-logit RMS ≤0.40, relative RMS ≤0.20, worst token RMS ≤1.5, mean KL ≤0.03 and top-1 disagreement ≤0.10 on three training windows. Block-1 output and gradient require relative L2 ≤0.02 and cosine ≥0.999 at lengths 256 and 37. Site-1 suffix gradient cosine must reach 0.75 with norm ratio in [0.7, 1.5]. A disposable batch-16 anchored backward and AdamW update runs with all rows resident. These checks catch gross errors. They cannot establish sub-percent precision.
- The [audit](../manifests/phase2d-corpus.log) measured 28.18 GiB packed on device. Adding the increase over 2C's 11.58 GiB to the measured 84.4 GiB peak gives about 101 GiB before extra workspace variation. Host maps use 1.24 GiB plus 0.43 GiB sorted IDs, 1.43 GiB transient inverse and construction buffers. Allow roughly 4 GiB for planning in addition to 38.15 GiB native PLE, model staging, main process and OS page cache. The BF16 activation cache needs 132.10 GiB on disk plus model and output storage.

### Reproduce local checks

From this directory, with the existing CPU environment and archive, run the following offline. The launch tests intercept the CLI with a local shell function and use a timeout stub.

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
unset PHASE2C_SITES PHASE2C_SEED
mkdir -p .inspect/cpu2d
export TMPDIR="$PWD/.inspect/cpu2d" HF_HOME="$PWD/.inspect/cpu2d/hf"
tar -xzf artifacts/phase2.tar.gz -C "$TMPDIR"
.cpuenv/bin/python -u audit2d.py "$TMPDIR/phase2"
for f in smoke.py smoke_stage2.py smoke_phases.py smoke2c.py smoke_launch2c.py smoke2d.py smoke_launch2d.py; do
  .cpuenv/bin/python -u "$f" || break
done
```
