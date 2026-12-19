# DeepSeek 1214 Engram → frozen Qwen4-35B

> Historical runbook. See the [results index](../results/INDEX.md) for completed runs. Examples use the default storage root. Paid launch commands require separate setup.

## Status, 18 December

**Phase 2A is ready for an operator-run H200 screen.** No sandbox was created, accessed or charged by the preparation work. [Phase 2A](phases.py) exits after its PLE-off control. Phase 2B needs a separate, explicit decision. The old eight-run launch path is disabled. [Stage 1 notes](README-stage1.md) are historical, including the older commands, data and cost estimates.

The [Stage 1 held-out result](../results/stage1/main/nll.json) was −0.000564 nats/token for real versus permuted rows, with an interval spanning zero. A large improvement over stock was common to both. See [verification of the independent review](../docs/stage1-forensics.md). Stage 2 separates selection from confirmation and tests DeepSeek's own projection on both donor layers.

## How to launch Phase 2A only

**Operator only.** The following commands allocate a paid box. Run them once on the logged-in Mac after approval. Do not use the production VM. The local corpus archive (rebuild locally as `artifacts/phase2.tar.gz`) is 116,302,884 bytes and has a [SHA-256 receipt](../manifests/phase2.sha256). It is transferred directly, with no dataset repository, no token forwarding, and no raw data or local environment in the source bundle. The scripts require Bash and HF CLI with sandbox support. The setup retains the image's CUDA PyTorch, installs [pinned dependencies](setup.sh), runs the CPU smoke test and verifies the inputs.

```bash
cd bridge  # from the repository root
(cd artifacts && shasum -a 256 -c ../checks/phase2.sha256)
export STARTED=$(date +%s)
BOX=$(hf sandbox create --quiet --flavor h200 --idle-timeout 15m pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime)
printf '%s\n' "$BOX"
bash phase2a_hf.sh "$BOX"
hf sandbox exec "$BOX" -- tail -30 /data/results/launch.log
```

Use [phase2a_hf.sh](phase2a_hf.sh) only on a fresh sandbox. It refuses an existing launch log. Keep the ID and original start time. Avoid restarting the billing clock on a retry. During setup monitor the launch log. The budget file appears when model preflight passes. A successful process writes exit code 0 and `phaseA/complete.json`. A soft stop writes 75. A forced timeout can leave no exit-code file.

```bash
hf sandbox process ls "$BOX"
hf sandbox exec "$BOX" -- tail -30 /data/results/launch.log
hf sandbox exec "$BOX" -- cat /data/results/phaseA/budget.json
bash pull_metrics.sh "$BOX" phase2a-early.tar.gz
```

For an early stop, use `hf sandbox exec "$BOX" -- touch /data/results/STOP`. The runner checks at cache batches, probe batches, training steps, eval batches and QA steps. Setup and individual heavy operations can delay a stop. Training checkpoints are atomically replaced every 25 optimizer updates and at arm completion. Partial fits may lose up to 24 later updates. Fit directories save NLL before QA, then an arm completion marker. Monitor and snapshot during the run. Copy results immediately after the process stops, before idle expiry.

```bash
hf sandbox exec "$BOX" -- cat /data/results/exit-code
bash pull_metrics.sh "$BOX" phase2a-metrics.tar.gz
bash pull.sh "$BOX" phase2a-results.tar.gz
tar -tzf phase2a-results.tar.gz | grep -E 'complete.json|pairs.json|probe.json|nll.json|qa.json|\.pt$'
# Only after verifying the retrieved files, including any incomplete-run logs
hf sandbox kill -y "$BOX"
```

### Time and spend

The owner set a **$28 ceiling for both phases combined**. At the quoted $5/hour, 72 minutes costs $6. The launcher starts accounting immediately before allocation. The Python guard asks Phase 2A to stop at $6.90. The outer timeout ends the process at 84 minutes, with a 45-second kill grace. **Neither stops sandbox billing.** Release the box promptly. The recommended 15-minute idle expiry can add $1.25 and repeated commands can extend it. Include staging, restarts, idle and retrieval when recording actual spend. The second phase requires explicit prior spend and a winning pair. It refuses process budgets above $27.50 combined, leaving at least $0.50 for retrieval. Shorten the allowed runtime further when needed. No automatic purchase or second phase follows.

At the observed 10.2k labels/s at site 31 and an **unverified** 3.7–4.2k/s at site 15, 4M late-site plus 12M mid-site labels take about 54–61 minutes for training alone. An ablation at site 31 saves time. Allow for the 317 GB model download, checksums, cold random reads, two cache passes, ridge solve, KL, evaluation, QA and collection. Plan for about $6–7 of active time. Slow staging or site-15 execution can leave the final PLE comparison unfinished. Treat a timeout as incomplete evidence. At the same rates, five confirmation fits cost about $16.5–18.8 for 10M at site 15 or $13.6 for 20M at site 31 **before** cache, KL, evaluation and staging. Re-estimate from measured 2A wall time before committing to a token count.

The Phase 2A cache stores both native site inputs and the bypass final mixed state in one pass, then an independent PLE-disabled cache for the selected site. Allow about 121 GB for those caches plus models and runtime storage. Phase 2B uses 16,384 bytes per token for a BF16 four-stream residual plus 4,096 bytes per token for the KL target. At 20M train and 824,320 confirmation labels this is about 426.5 GB. The 3 TB H200 fits by arithmetic. A 475 GB fallback does not fit that plan.

## Experiments and interpretation

1. [Ridge probe](probe.py) uses layer 1 and 14, each with real and permuted addresses. On up to 320 training records and 80 disjoint screening records it predicts the mean over streams of the same-token block output minus block input at zero-based blocks 1, 15 and 31. Inputs are raw donor value projections. Train-mean centering and a diagonal penalty of 0.01 times the mean Gram diagonal precede a Cholesky solve. R² is relative to predicting the training mean. Correlation with block updates can reflect lexical features. It cannot establish next-token transfer. No fitted probe weights initialize the reader.
2. [Screen](phases.py) trains real and within-head permuted stitched readers at L1→31, L14→15 and L1→15. Each sees exactly 2,000,000 next-token labels. The last half-record is masked. Pair members share initialization, shuffle and stock reference. Choose the lowest real-minus-permuted **external-source** mean NLL, with fixed plan order breaking ties. The result in `selection.json` is exploratory even when the winner is negative. A positive delta means real performed worse.
3. The selected pair repeats with Qwen's additive native PLE removed in block 1, using a fresh cache and its own ablated bypass, including QA. A gain only in the ablation would be consistent with redundancy or compensation for damage. The ablation changes the recipient distribution and cannot establish redundancy by itself.
4. **Phase 2B stays on hold.** It uses the separate 824,320-label split. The planned five fits are stitched real and permuted at seeds 71 and 193, plus one equal-parameter, Qwen-only fit. A trained real reader also runs with swapped addresses at evaluation. The Qwen-only features are fixed signed selections of the current residual, with no donor rows, IDs or additional n-gram history. Qwen's native PLE stays present. Intermediate checks use a subset of the screening split every 2.5M labels. Two-seed estimates average corresponding records before the paired bootstrap. Two seeds do not characterize all optimization variance. The same QA set is secondary and repeated across phases.

The [reader](memory.py) applies the official raw 24 × 256 rows to frozen 25,600 × 6,144 wkv. A full 5,120→2,048 value matrix starts at zero and retains donor amplitude. Four independent rank-128 key maps operate on the weighted and unweighted donor keys. The learned donor q_weight × k_weight affects the numerator only. Each denominator uses the unweighted mapped key's RMS. This is a dimensional adaptation of DeepSeek's gate. The four stream indices remain paired. Initial alpha is 0.5 and bias is −2. The fit has 14,155,784 trainable scalars. Exact zero output at initialization means only the value map moves on the first update. An optional centering mode projects 4,096 uniformly drawn rows per head into a fixed estimated mean. It defaults off.

[Training](experiment.py) uses FP32 AdamW for the reader, 4% warmup, peak 5e−4, cosine decay, 10× bias LR, unit clipping, batch 2 and 8-way accumulation. CE plus 0.05 × KL(bridged ‖ bypass) uses a cached frozen final state, exact 64-token vocabulary chunks and gradients through the frozen suffix. The anchor can be set to zero. Logs include CE, KL, gate, alpha, bias, LR, norm, throughput and peak allocation. The samples in the real CPU check and tiny optimizer check establish gradient flow. They do not predict convergence on the actual data.

[Evaluation](phase_eval.py) writes `nll.json`, `strata.json`, `losses.json` and token NLL arrays per fit directory. Negative real-minus-permuted NLL favors donor information. Inspect bypass too. Report both in-source and external-source estimates, each domain and 2,000 paired whole-document bootstrap replicates. Hard tokens are the top fifth by that comparison's bypass NLL. The aligned mask denotes a complete UTF-8 Qwen endpoint. Hard and alignment subgroups are exploratory. CI coverage is pointwise, without correction for pair or subgroup selection.

The temperature-one overlap 1−TV, KL(bridged ‖ stock) in nats and top-1 agreement are offline proxies. Top-1 retention and agreement are the same statistic. The drift fields are token-averaged relative L2 and cosine on post-block four-stream residuals at 19, 23, 27, 31, 35 and 39. Earlier taps are exactly shared by construction. Drift at DFlash2's mixed or projected input can differ. Gates include per-stream mean, median, p95 and fraction above 0.2. A high overlap only measures one-token agreement with an ideal stock-distribution proposer. It provides no guarantee for DFlash2/MTP acceptance or wall-clock speed. A live acceptance test is still required.

[QA](stage2.py) scores first-alias gold sequence log probability on 512 questions and normalized greedy EM against all aliases on the first interleaved 128, 64 per source, with a 14-token generation limit. Gold prefixes are reused within a site and PLE condition. Greedy generation is right-padded, batched, entirely independent of teacher-forced continuations and still recomputes histories. SQuAD is adapted to closed-book title plus question. NQ-Open uses only the question. There is no claim of official benchmark performance. Bootstrap clusters are SQuAD topics or NQ question IDs.

## Inputs, provenance and CPU checks

[The clean manifest](../manifests/phase2-manifest.json) records immutable URLs, bytes, source licenses, credit and SHA-256 hashes. The VM prepared a 20M-label corpus of 12,499,968 clean English Wikipedia, 4,999,936 Hindi Wikipedia and 2,500,096 CPython labels. Both language sources use Wikimedia 20231101. WikiText is excluded from this corpus. Source documents are split by normalized ID with no repeated 257-ID blocks, matching QA titles excluded and prior evaluation documents withheld. Translation, paraphrase, topic overlap and base-model pretraining contamination remain possible.

| Held-out source | Labels | Documents |
|---|---:|---:|
| English Wikipedia | 262,144 | 161 |
| Hindi Wikipedia | 196,608 | 128 |
| CPython 3.12.8 | 196,608 | 138 |
| English Global Voices | 98,304 | 128 |
| Hindi Global Voices | 73,728 | 93 |
| Django 5.1.5 | 98,304 | 150 |

Screening uses 101,376 labels across 102 whole documents. Confirmation reserves 824,320 labels across 696 others. The public inputs added on the VM were one English Wikipedia parquet (420,296,449 bytes), [NQ-Open validation](https://huggingface.co/datasets/google-research-datasets/nq_open) (213,603), English and Hindi [OPUS Global Voices](https://opus.nlpl.eu/GlobalVoices/) archives (115,069,300 and 324,537), and [Django](https://pypi.org/project/Django/5.1.5/) source (10,700,031). Existing Hindi Wikipedia, CPython and SQuAD validation files were reused. See Global Voices [source terms](https://globalvoices.org/about/) and retain article-level credit, translator metadata and Tiedemann 2012 OPUS attribution on redistribution. No private data was used. Nothing was published or uploaded to a dataset repository.

On the dedicated box, [setup](stage2_setup.py) fetches 33 text-bearing Qwen BF16 shards, config, index and compatibility tokenizer at c93e56b8, plus DeepSeek 1214 config, index, tokenizer files and only shards 47 and 48 at 1589ebaa. [The fetcher](fetch_layer.py) verifies LFS SHA-256. No donor transformer or executable remote code is downloaded. The VM has only donor shard 47. Real shard 48, CUDA memory, runtime, quality and draft acceptance remain unverified in these CPU tests.

- [Final split audit](../manifests/phase2-split.log) and [all 20,925,696 positions against full-prefix alignment](../manifests/phase2-oracle.log) passed. [Preparation](prepare_stage2.py) uses a proven-on-this-corpus suffix optimization, and [external preparation](add_external.py) uses the full oracle. The [audit](audit_stage2.py) is an independent complete re-encoding check.
- [VM CPU miniature](../manifests/phase2-smoke.log) covers A and B, a mock layer 14, ridge, KL gradient, TV, PLE restoration, gate movement, sparse EM, swap, bootstrap and STOP. [Real block 15](../manifests/phase2-block15.log) and [block 31](../manifests/phase2-block.log) used BF16 weights, synthetic incoming hidden states and real layer-1 features. Native and short-context outputs matched exactly. The stitched arms and matched Qwen-only control each had 14,155,784 parameters. Zero-init output and per-stream gradients after a value update passed. [Preflight](../manifests/phase2-preflight.log) checked the full 33-shard Qwen index and lengths.
- [Recipient](recipient.py) describes 4 × 2,048 and 4 × 2,560 states. The Flash-Next entry is a shape contract. It still needs its own verified backend and checkpoint identity.

Recheck on the VM without GPU access using `python smoke_phases.py`, `python real_block.py --site 15`, `python real_block.py --site 31` and `python phases.py --phase A` from `/data/engram/bridge`. To rebuild on a fresh CPU host, reproduce the [Stage 1](README-stage1.md) raw files and v1 split for exclusions. Place the clean parquet, NQ parquet, Global Voices zips and Django archive under `/data/engram/data/v2raw` with the manifest filenames. Run `prepare_stage2.py`, `add_external.py`, then `audit_stage2.py --workers 16` with the pinned tokenizers. The prepared directory is `/data/engram/data/phase2`. The deterministic archive uses GNU tar with sorted names, numeric owner/group 0, fixed UTC 2026-01-01 mtime and gzip -1n. Keep the original manifest and verify the archive receipt before transfer.
