# Phase 2E operator runbook

> Historical runbook. See the [results index](../results/INDEX.md) for completed runs. Examples use the default storage root. Paid launch commands require separate setup. The original checkpoint, code hashes and byte-for-byte inputs are required by the 2E verifier. This public snapshot alone cannot launch 2E.

Use one new, private H200 after independent review. Only the operator runs the paid commands. The [preregistration](PREREG-2E.md) is fixed. The first two completed arms answer the primary question. Keep the order fixed irrespective of scores. No previous sandbox, public uploads, Hub repository writes, tokens in scripts or forwarded login environment are needed.

## Check the local inputs before allocation

Use the logged-in Mac shell with the same sandbox CLI as 2D. Keep the shell, box ID and original allocation epoch through collection. All paths below start in the bridge directory.

```bash
cd bridge  # from the repository root
(cd artifacts && shasum -a 256 -c ../checks/phase2.sha256) || exit 1
(cd ../results/phase2d-h200 && shasum -a 256 -c ../../bridge/checks/phase2e-inputs.sha256) || exit 1
printf '%s  %s\n' 9291ee7f00d6301c5e6d13384191dcaab6c117aff6a7c1ee9da97ada7be69fe8 PREREG-2E.md | shasum -a 256 -c - || exit 1
mkdir -p ../results/phase2e-h200
DEST="$PWD/../results/phase2e-h200"
```

## Create, privately upload and launch

```bash
export STARTED=$(date +%s)
BOX=$(hf sandbox create --quiet --flavor h200 --idle-timeout 15m pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime) || exit 1
printf 'BOX=%s STARTED=%s\n' "$BOX" "$STARTED"
bash phase2e_hf.sh "$BOX" --limit-usd 12
```

The last command does the upload and launch together. [Transport](phase2e_hf.sh) checks the [input allowlist](../manifests/phase2e-inputs.sha256), packs only the final 311 Qwen-only checkpoint (162 MiB), 2D spec and both seeds' confirmation losses and QA records, and copies them directly to the private box. It unpacks under `/data/phase2d`, outside results. It copies the [code bundle](bundle2e.sh) and v3 archive, checks remote input hashes and spawns [launch2e.sh](launch2e.sh). Do not separately copy the five-checkpoint archive. No model training starts on the Mac.

[Setup](setup2e.sh) uses the pinned 2D binary packages, CPU smoke tests, atomic unpack and private input validation before staging the Qwen text model and DeepSeek L1 shard. [Import checks](prior2e.py) verify all 2D Python source hashes, preregistration, checkpoint step and signature, corpus, window order and QA identity. The runner checks the new [Phase E spec](phase2e.py), including archived 2D kernel metadata. Stop on mismatches. An interrupted copy before any remote log or receipt may be retried with the original clock after checking no launch is active. Once started, follow the resume procedure below.

## Monitor

```bash
hf sandbox process ls "$BOX"
hf sandbox exec "$BOX" -- bash -lc 'tail -25 /data/results/launch.log; tail -8 /data/results/cpu-smoke.log; true'
hf sandbox exec "$BOX" -- bash -lc 'cd /data/results/phaseE && cat allocation.json budget.json parity.json dense.json; df -h /data; true'
hf sandbox exec "$BOX" -- bash -lc 'find /data/results/phaseE -name "*.done.json"; ls -l /data/results/phaseE/{primary,complete,reference}.json; cat /data/results/exit-code; true'
awk -v start="$STARTED" -v now="$(date +%s)" 'BEGIN {m=(now-start)/60; printf "%.1f min, $%.2f elapsed, %.1f min to target, %.1f min to process cap, %.1f min to hard cap\n",m,m/12,132-m,144-m,156-m}'
```

Missing early files are routine. Look for `passed: true` in the final parity file, 114,624,193 distinct dense rows, 30,260,786,952 packed bytes and 14,155,784 reader parameters. Expect roughly 101 GiB device peak from 2D, 132.1 GiB disk cache in addition to both models and outputs, and about 5,260 labels/s after warmup. The site-1 canary deliberately runs a deeper suffix than block 3. Leave [the relaxed gates](kernels2c.py) unchanged on failure. A zero process exit still needs collection and release.

Take a live metrics snapshot after the second and third arm markers. Check for the primary file after the second marker. [pull_metrics.sh](pull_metrics.sh) already uses the GNU tar live-file fix. It accepts exit 1 during concurrent writes. Recheck integrity locally and repeat a racing snapshot. Use a distinct filename each time.

```bash
SNAP="$DEST/snapshot-$(date +%s).tar.gz"
bash pull_metrics.sh "$BOX" "$SNAP" && nice -n 12 .cpuenv/bin/python verify_pull2e.py "$SNAP"
```

## Budget and stop rule

| Work | Minutes | USD at $5/h |
|---|---:|---:|
| Allocation, original staging, parity, dense pack and caches | 30 | 2.50 |
| Extra private transfer, checks and smoke allowance | 3 | 0.25 |
| Two combined fits and one new Qwen-only fit | 60 | 5.00 |
| Four NLL and QA passes including the imported control | 10 | 0.83 |
| Bootstrap, receipts and output checks | 1 | 0.08 |
| Reference forward replay | 1 | 0.08 |
| **Process estimate** | **105** | **8.75** |
| Metrics, three checkpoints, verification and release | 8 | 0.67 |
| **Expected total** | **113** | **9.42** |

Totals use unrounded minutes. [Measured 2D rates](../manifests/phase2e-rates.log) come from [launch.log](../results/phase2d/final/launch.log), [budget.json](../results/phase2d/final/phaseD/budget.json) and arm receipt times. The final heartbeat was at 136.24 min ($11.35), completion at 136.31. Allocation to first bypass completion was 28.17 min including its evaluation. Five final rates spanned 5,262–5,356 labels/s or 18.67–19.01 min per fit. Allow 20 min each. Non-swap arm overhead was 110–126 seconds including QA. Use 150 seconds each. The four-arm replay and final aggregation together took 22.34 seconds. Allow a minute for two reference passes with a three-minute limit checked between batches. The 2D full pull was about 769 MiB. Three fresh optimizer files should compress to about 460 MiB. Transfer speed and H200 availability can vary.

**Only releasing the box ends billing.** Count from STARTED including setup, transfers, pauses and retries. Target kill before minute 132 ($11). At minute 120 take another snapshot and estimate remaining training from remaining labels divided by sustained labels/s. If finishing by minute 124 looks unlikely, prioritize metrics and skip the full pull unless it clearly fits. Continue outstanding preregistered work within the process allowance. At minute 143 request STOP if still active. The [supervisor](guard2e.py) starts terminating at minute 144 minus 22 seconds with a 20-second kill grace. A cap or handled STOP returns 75. Retrieve metrics immediately on any exit. After minute 144 skip checkpoints, and initiate kill by minute 153 even if transfer stalls. Confirm release **before minute 156 ($13)**. The guard cannot stop billing or bound local CLI hangs. Use a second shell with the printed box ID if needed. Do not rely on idle expiry.

## Operational interruption and resume

```bash
hf sandbox exec "$BOX" -- touch /data/results/STOP
hf sandbox process ls "$BOX"
hf sandbox exec "$BOX" -- bash -lc 'cat /data/results/exit-code; true'
bash pull_metrics.sh "$BOX" "$DEST/stopped-$(date +%s).tar.gz"
```

Wait for exit before resuming. Other nonzero exits indicate errors. A forced kill may leave no exit file. Resume only within the original allowance on the same box. Keep the original STARTED. If the shell was lost, set BOX to the recorded ID and recover the epoch with the first command below. It is a required read and fails closed.

```bash
export STARTED=$(hf sandbox exec "$BOX" -- python -c 'import json; print(json.load(open("/data/results/phaseE/allocation.json"))["started"])')
hf sandbox exec "$BOX" -- rm -f /data/results/STOP /data/results/phaseE/STOP
bash phase2e_hf.sh "$BOX" --resume --limit-usd 12
```

Resume uses the original source and imported inputs in place. The clock, code, data, kernels and spec must agree. Account for model reload, parity and repacking. Complete cache manifests reopen. A partially built split rebuilds. Every 25 updates and at the final step the optimizer checkpoint is written atomically. Completed arm receipts validate the saved arrays, metadata, QA and file hashes before skipping. Incomplete evaluation restarts from the final checkpoint.

## Pull, verify and kill

After exit, run the small pull first. A partial run can still have a valid primary. The [offline verifier](verify_pull2e.py) checks completed receipts and identifies incomplete archives. On a zero exit expect four arm markers, the primary, secondary outputs, replay status and completion file. If a final transfer fails, retry within the time rule above.

```bash
hf sandbox exec "$BOX" -- bash -lc 'cat /data/results/exit-code; true'
bash pull_metrics.sh "$BOX" "$DEST/phase2e-metrics.tar.gz" && nice -n 12 .cpuenv/bin/python verify_pull2e.py "$DEST/phase2e-metrics.tar.gz"
shasum -a 256 "$DEST/phase2e-metrics.tar.gz"
```

If time permits, collect the three new checkpoints. The old checkpoint stays in the private input directory and is already on the Mac.

```bash
bash pull.sh "$BOX" "$DEST/phase2e-results.tar.gz" && nice -n 12 .cpuenv/bin/python verify_pull2e.py "$DEST/phase2e-results.tar.gz" --full
shasum -a 256 "$DEST/phase2e-results.tar.gz"
```

Release immediately, including after a failed run.

```bash
hf sandbox kill -y "$BOX"
```

Inspect offline after release.

```bash
mkdir -p "$DEST/final"
tar -xzf "$DEST/phase2e-metrics.tar.gz" -C "$DEST/final"
cat "$DEST/final/phaseE/"{primary,control-drift,reference}.json
```

## Interpretation

- `phaseE/primary.json` is the sole decision. It requires completed combined-real 311 and same-box Qwen-only 311, 824,320 labels, 696 documents and upper 95% bound below zero for success. The CI is conditional on the fits. Read `control-drift.json` for mean and worst absolute window drift plus QA changes against archived control scores. Never replace the new scores.
- `confirm-nll.json`, `screen-nll.json` and `combined-qa.json` use public arm names. After arm three the combined-real minus combined-permuted contrast tests address content. The individual files inside each arm directory retain 2D routing names `stitched`, `stitched-permuted` or `qwen-only`. Both combined arms use the new reader. The parent directory and receipt identify the fit.
- After arm four, `two-seed-nll.json` and `two-seed-qa.json` compare archived 2D real against new-box Qwen-only. The seed directories hold individual `historical-*.json` results. These cross-box secondaries are sensitive to kernel drift. QA reuses 512 items. A partial run supports only comparisons with complete inputs and saved results. Report missing controls or replay explicitly.
- `reference.json` compares the primary on the same 65,536 labels as 2D with unwrapped prefix and suffix. Treat disagreement as a warning about forward sensitivity. The relaxed gates and replay cannot establish training gradient fidelity or factual transfer.

## Local CPU checks

Run offline, sequentially. The launch suites intercept the CLI with a mock and strip PATH. The prior test reads a local checkpoint only.

```bash
cd bridge  # from the repository root
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 RAYON_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1
unset PHASE2C_SITES PHASE2C_SEED HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p .inspect/cpu2e
export TMPDIR="$PWD/.inspect/cpu2e" HF_HOME="$PWD/.inspect/cpu2e/hf" XDG_CACHE_HOME="$PWD/.inspect/cpu2e/cache"
nice -n 12 tar -xzf artifacts/phase2.tar.gz -C "$TMPDIR"
nice -n 12 .cpuenv/bin/python -u prior2e.py "$TMPDIR/phase2" ../results/phase2d-h200
nice -n 12 .cpuenv/bin/python -u audit2d.py "$TMPDIR/phase2"
for f in smoke.py smoke_stage2.py smoke_phases.py smoke2c.py smoke_launch2c.py smoke2d.py smoke_launch2d.py test_reader2e.py smoke2e.py smoke_launch2e.py smoke_pull2e.py; do
  nice -n 12 .cpuenv/bin/python -u "$f" || break
done
```
