# Phase 2C operator runbook

> Historical runbook. See the [results index](../results/INDEX.md) for completed runs. Examples use the default storage root. Paid launch commands require separate setup.

Run once on a dedicated H200. Only the operator allocates or releases it. The scripts have been exercised locally on CPU, including a mock transport. CUDA, the real 35B forward pass, compilation time and the price estimate still need a live check. This path leaves 2A/B source and checkpoint signatures alone.

## Allocate and start

Use a logged-in Mac shell with Bash, the sandbox-capable HF CLI and the existing corpus archive. Keep this shell open. Save the printed box ID and allocation epoch for a same-box resume. No token is forwarded. The transport sends an allowlisted source archive and the original verified corpus directly to the box.

```bash
cd bridge  # from the repository root
(cd artifacts && shasum -a 256 -c ../checks/phase2.sha256) || exit 1
export STARTED=$(date +%s)
BOX=$(hf sandbox create --quiet --flavor h200 --idle-timeout 15m pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime) || exit 1
printf 'BOX=%s STARTED=%s\n' "$BOX" "$STARTED"
bash phase2c_hf.sh "$BOX" --limit-usd 14.25
```

If transport fails before the supervisor creates the log, retry the fresh command with the original clock. Check for an active process first. After the log exists, use the resume path below. If staging stalls, collect what is available and release the box. **A stopped process still leaves a billable sandbox.** The idle timeout is a backstop. API calls can extend it.

## Monitor and decide

```bash
hf sandbox process ls "$BOX"
hf sandbox exec "$BOX" -- tail -30 /data/results/launch.log
hf sandbox exec "$BOX" -- tail -8 /data/results/cpu-smoke.log
hf sandbox exec "$BOX" -- cat /data/results/phaseC/allocation.json
hf sandbox exec "$BOX" -- cat /data/results/phaseC/budget.json
hf sandbox exec "$BOX" -- cat /data/results/phaseC/parity.json
hf sandbox exec "$BOX" -- cat /data/results/phaseC/dense.json
hf sandbox exec "$BOX" -- cat /data/results/phaseC/pairs.json
awk -v t="$STARTED" -v n="$(date +%s)" 'BEGIN {printf "%.1f min, $%.2f elapsed, %.1f min to soft stop\n",(n-t)/60,(n-t)/720,171-(n-t)/60}'
bash pull_metrics.sh "$BOX" "phase2c-$(date +%s)-metrics.tar.gz"
```

The supervisor covers setup immediately. The Python budget heartbeat begins at model preflight for execution. During checks, `parity.json` starts with `passed: false`. Wait for the site-1 memory canary after `dense.json`. **Only `passed: true` clears the cache build.** Inspect `linear_attn`, `suffix_gradient` and `memory_canary.peak_gib`. A failed check exits with an error, normally 1. Collect the report and log, then release the box. Do not switch kernels or loosen thresholds mid-run.

Run order is **3 → 1 → 7**. Site 3 tests transfer after native PLE even if the run truncates. Check `tokens_per_second` and `peak_gib` at steps 31 and 51. Allowing 41 minutes of overhead leaves 130 minutes for 12M labels before the soft stop, requiring **1,539 labels/s averaged across fits**. Site 1 is the deepest. At 1,000 labels/s, two fits alone take 67 minutes. Estimate remaining fit minutes as `remaining labels / rate / 60` and add about 5 minutes 20 seconds per outstanding site's evaluation, including swap. Snapshot each complete pair. If the third pair will not fit, stop after site 1 and report a partial screen. Keep both controls at completed sites.

## Stop and resume on this box

```bash
hf sandbox exec "$BOX" -- touch /data/results/STOP
hf sandbox process ls "$BOX"
hf sandbox exec "$BOX" -- cat /data/results/exit-code
bash pull_metrics.sh "$BOX" "phase2c-$(date +%s)-stopped.tar.gz"
```

Wait for the process to exit before clearing STOP. Exit 75 means an operator stop, budget stop or timeout handled by the supervisor. Check the launch log for the reason. A parity or memory failure is a hard abort. Collect immediately and investigate offline. A forced kill can leave no status. The process lock rejects overlapping launches. Resume requires the original `STARTED`, an unexpired cap and the same box. If the shell was lost, recover the epoch from the allocation receipt. A lower trial limit can be raised to at most $14.25 total from that epoch. At the full cap proceed to collection.

```bash
export STARTED=$(hf sandbox exec "$BOX" -- python -c 'import json; print(json.load(open("/data/results/phaseC/allocation.json"))["started"])')
hf sandbox exec "$BOX" -- rm -f /data/results/STOP /data/results/phaseC/STOP
bash phase2c_hf.sh "$BOX" --resume --limit-usd 14.25
```

Resume appends to the log without copying code or data. Setup skips completed downloads. Each process reloads the backbone, repeats layer, logit and suffix checks, rebuilds the GPU row dictionary and repeats the memory canary before reopening caches. Allow roughly 9 minutes for this restart. The 15-minute idle timeout does not extend the process budget. Completed split caches reopen from their manifests. A partial split rebuilds. Training restores the atomic optimizer file every 25 updates or at the last step. Up to 24 updates may repeat. Incomplete evaluation or QA repeats for that arm. The stitched marker follows the swap pass and QA. Completed `*.done.json` arms are skipped. There is no new probe or PLE-off run.

## Pull, verify and release

Collect immediately after exit, including after a failed or partial run. The small snapshot is the priority if time is short. A full archive includes about 1 GB of optimizer files before compression. Launch the kill command in time to finish before minute 180 even if collection is slow.

```bash
hf sandbox exec "$BOX" -- cat /data/results/exit-code
bash pull_metrics.sh "$BOX" phase2c-metrics.tar.gz
tar -tzf phase2c-metrics.tar.gz | grep -E 'parity.json|pairs.json|selection.json|done.json|complete.json|exit-code'
bash pull.sh "$BOX" phase2c-results.tar.gz
tar -tzf phase2c-results.tar.gz | grep -E 'nll.json|strata.json|address-swap-nll.npy|qa.json|\.pt$|launch.log'
shasum -a 256 phase2c-metrics.tar.gz phase2c-results.tar.gz
hf sandbox kill -y "$BOX"
```

Success requires exit 0, a passing parity report, all nine arm markers, three entries in `phaseC/pairs.json` with `external_swap`, `selection.json` and `complete.json`. At each site, verify `stitched minus address-swap` in `nll.json` and `strata.json`. This evaluates the trained real reader on permuted screen rows with no extra training or QA. The lowest external-source real minus permuted mean NLL wins, with earlier plan order breaking ties. Negative favors real. Paired gold sequence log probability and greedy EM favor real when positive. EM is a proportion. Per-site `nll.json`, `strata.json`, `qa.json` and per-record outputs retain the diagnostics. Selection is exploratory. No confirmation run follows.

## Estimated time and cost

At the supplied $5/hour, the maximum $15 buys 180 minutes from allocation. The process limit is $14.25 or 171 minutes. Each setup and fit subprocess runs under GNU timeout at the original soft deadline plus 60 seconds with 20 seconds of kill grace. The supervisor gives fitting up to 35 seconds to exit cooperatively and interrupts setup on STOP. This leaves about 7 minutes 40 seconds after the worst ordinary timeout for retrieval and termination. Billing, uninterruptible I/O and the operator's collection time are outside the process guard.

| Work | Minutes | USD |
|---|---:|---:|
| Allocate, transfer, wheels, smoke, 114 GB Qwen and ~101 GB shard 47, verification | 9 | 0.75 |
| Load, Triton warmup, layer, logit and suffix parity | 5 | 0.42 |
| Dense packing | 3 | 0.25 |
| Site-1 memory canary and extra backward warmup allowance | 1 | 0.08 |
| One native cache pass over train and screen | 7 | 0.58 |
| L1 → 3, 20 min per fit + 5 min for bypass, screen and QA | 45 | 3.75 |
| L1 → 1, 21 min per fit + 5 min for evaluation | 47 | 3.92 |
| L1 → 7, 18 min per fit + 5 min for evaluation | 41 | 3.42 |
| Address-swap screen at each site, 3 × 20 seconds | 1 | 0.08 |
| **Process subtotal** | **159** | **13.25** |
| Pull and release | 4 | 0.33 |
| **Planning total** | **163** | **13.58** |

Totals use unrounded costs. The process estimate leaves 12 minutes before the 171-minute stop. The 2A site-15 observation was about 40 minutes per 25-block fit. Scaling by suffix depth gives 62, 59 and 53 minutes before improvements. The table assumes roughly 3× net throughput from larger microbatches, fast kernels and resident rows, including checkpoint recomputation. This is a target. At 2×, training alone would take about 174 minutes. There is no budget for L14 → 1. Only shard 47 is staged.

## What changes and what stays fixed

- The Phase 2A clean archive, first 7,813 shuffled training records (selected before shuffling), 2,000,000 labels, 101,376 screen labels, 512 gold and 128 EM questions are reused. The last 128 labels in the shuffled training order are masked. Confirmation stays untouched. Seed 71, reader initialization, permutation, 489 AdamW updates, schedule, rank 128 and KL weight 0.05 carry over. Microbatch × accumulation changes from 2 × 8 to 16 × 1. Vocabulary chunks grow from 64 to 128. Reduction order and BF16 routing can change low bits.
- The cache captures block 0, 2 and 6 outputs plus the final stock mixed state. At site 1 the reader runs **before** the block's native PLE add. The site cache and QA prefix carry original IDs so PLE's query sees the modified residual once. Sites 3 and 7 have already passed PLE. Four-block activation checkpoints run only during gradient propagation. All arms use the same fast bindings and the same stock cache. The per-site evaluation also verifies bypass NLL stability.
- Pinned [FLA 0.6.2](https://pypi.org/project/flash-linear-attention/0.6.2/) and [fla-core 0.6.2](https://pypi.org/project/fla-core/0.6.2/) provide the chunk gated delta rule and Triton causal convolution. The [causal-conv1d 1.7.0 release](https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.7.0) had no matching Torch 2.14/CUDA 13 wheel when checked. No source build is attempted. The launch records installed versions, CUDA, device, binding names and dispatch counts.
- Three fixed 256-token training windows, one per domain, compare every vocabulary logit to the unwrapped Transformers implementations. Each window requires finite values, logit RMS error ≤0.25, relative RMS ≤5%, worst token RMS ≤1.5, mean KL(reference ‖ fast) ≤0.02 nats and top-1 disagreement ≤10%. Maximum absolute error is logged. All linear blocks must call both fast kernels. These logit limits are gross-error checks. They do not establish accuracy at the scale of the 2A effect.
- At block 1, isolated BF16 `linear_attn` uses identical seeded inputs and upstream derivatives for reference and fast dispatch. Both output and input gradient must have relative L2 error ≤0.02 and cosine ≥0.999 at B=2 with T=256 and T=37. Full site-1 suffix input gradients use the same frozen prefix and upstream derivative on one 256-token window with four-block recomputation. Cosine must be ≥0.95 and fast/reference norm ratio in [0.8, 1.25]. Zero and nonfinite tensors fail.
- With Dense resident, one disposable site-1 reader update runs B=16, T=256, anchored `token_losses` with chunk 128, checkpointed backward, gradient clipping and AdamW. The run records peak PyTorch allocated GiB including resident weights and rows. This excludes memory outside the allocator. The canary writes no checkpoint and its reader is discarded before caching.
- The [address audit](../manifests/phase2c-corpus.log) found 47,078,055 unique rows across both controls. The dictionary holds 11.58 GiB on device. Each row stores 256 raw FP8 bytes and 8 scale bytes. Both maps are computed by the original layout. Swap uses exactly the packed permuted map for each screen window, so it adds no rows. Only dynamic QA histories use live donor reads. The native disk cache needs 104.22 GiB. Plan for 100–120 GiB peak GPU memory including ~68 GiB frozen weights, packed rows, checkpointed activations, projections and workspaces. This is an estimate. Native PLE's ~41 GB table stays in host RAM.

## Reproduce CPU checks locally

```bash
cd bridge  # from the repository root
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
mkdir -p .inspect/cpu2c
export TMPDIR="$PWD/.inspect/cpu2c"
tar -xzf artifacts/phase2.tar.gz -C "$TMPDIR"
.cpuenv/bin/python -u audit2c.py "$TMPDIR/phase2"
.cpuenv/bin/python -u smoke.py
.cpuenv/bin/python -u smoke_stage2.py
.cpuenv/bin/python -u smoke_phases.py
.cpuenv/bin/python -u smoke2c.py
.cpuenv/bin/python -u smoke_launch2c.py
```

The [post-review log](../manifests/phase2c-fixes.log) covers all five smoke suites, the corpus audit and an extracted-bundle rerun. It includes injected forward, backward, suffix and OOM failures, plus bitwise swap replay against the original FP8 memmap at all three sites. Earlier evidence includes the [legacy](../manifests/phase2c-legacy.log), [new miniature](../manifests/phase2c-smoke.log), [extracted bundle](../manifests/phase2c-bundle.log), [launcher](../manifests/phase2c-launch.log) and [Linux wheel resolution](../manifests/phase2c-wheels.log) logs. The miniature deliberately corrupts a kernel to test rejection. The mock intercepts transport and substitutes a local timeout stub. None of these checks exercise the paid service or a GPU.
