# Frozen DeepSeek 1214 → Qwen4-35B reader

> Historical runbook. See the [results index](../results/INDEX.md) for completed runs. Examples use the default storage root. Paid launch commands require separate setup.

## Progress on 18 December

**CPU integration passed. No paid sandbox was created or GPU accessed by this build.** The first paid run still needs to prove full-size checkpoint loading, real Qwen4 forward/backward on CUDA, speed, memory, and any quality gain. Synthetic losses are plumbing checks only.

| Test | Checked outcome |
|---|---|
| [Donor reference](../manifests/rows-vm.log) | All 129,280 mapping entries match the released 1214 implementation. 63 valid prefix positions × 48 addresses match both donor layers. Includes boundary resets, multilingual, partial byte, numeric, code and future-extension checks. |
| [Shard receipt](../manifests/donor-sha256.txt) | VM SHA-256 equals HF's LFS digest. 2,050 distinct sampled rows including both endpoints matched the official embedding forward exactly in BF16 using native CPU embedding. Two duplicate lookups exercise gather restoration. Block-scaled 25,600 × 6,144 wkv was finite. |
| [CPU smoke](../manifests/smoke-vm.log) | Random-weight eight-block four-stream Transformers Qwen4Exp with native PLE, GDN and indexed attention. Exact HF, hard bypass and split logits on matched batches. Round-trip loader, hooks, frozen backbone, nonzero adapter updates, chunked CE gradient, both cache dtypes, resume, paired NLL, QA and all four reader arms pass. Also passed locally. |
| [Real row integration](../manifests/real-tiny.log) | Actual prepared windows and real 1214 features fed into a tiny Qwen with grouped experts on VM CPU. Real, permuted and stitched readers produced finite losses and nonzero scale gradients. Target IDs were synthetic for this test. |
| [Public data](../manifests/data-manifest.json) | VM prepared 8,192 × 256 = 2,097,152 training labels, 320 × 256 = 81,920 held-out labels, 512 SQuAD validation questions. Train/eval document ID intersection is empty. 99.63% / 99.53% valid byte endpoints. Only public sources were used. |

The VM copy is in `/data/engram/bridge`. Its existing Docker image has Transformers 5.24.1 under the name **qwen4_exp**. We use its text classes directly with the 35B BF16 config. The official config/index are pinned. A meta-device build matched all 975 runtime state keys after the 128-way table concatenation. A direct forward hook and the split path act at the same pre-block residual. The tiny test uses block 3, the real experiment uses zero-based **31**.

## How to launch

**Operator only, incurs charges.** Use the logged-in Mac with HF CLI 2.2.0. Scripts never create a sandbox. Use a fresh box without services. No Hugging Face secret forwarding is required for the public inputs. The following commands describe a new run. Avoid creating a duplicate if a run already exists.

```bash
cd bridge  # from the repository root
BOX=$(hf sandbox create --quiet --flavor h200 --idle-timeout 45m pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime)
printf '%s\n' "$BOX"
bash stage_hf.sh "$BOX"
hf sandbox exec "$BOX" -- tail -30 /data/results/launch.log
```

[stage_hf.sh](stage_hf.sh) uses [bundle.sh](bundle.sh) to archive an explicit list of source files and the public data manifest, then uses `hf sandbox cp`, `exec` and `spawn`. It rejects a pre-existing launch log. No home directory, credentials, venv, raw local data or other files are bundled. [HF sandbox docs](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/sandbox) explain why the long-running command uses spawn. A foreground exec can time out when idle.

**Collect before teardown.** Monitor periodically, especially the first pilot. The 45-minute idle window can remove outputs after process completion. A missing exit-code file means the process may still be running or was forcibly stopped. Inspect the launch log and process status.

```bash
hf sandbox process ls "$BOX"
hf sandbox exec "$BOX" -- tail -40 /data/results/launch.log
hf sandbox exec "$BOX" -- cat /data/results/exit-code
bash pull.sh "$BOX" bridge-results.tar.gz
tar -tzf bridge-results.tar.gz
# Only after verifying that the desired checkpoints and metrics were copied:
hf sandbox kill -y "$BOX"
```

[pull.sh](pull.sh) packages logs, checkpoints, environment, settings, raw per-record losses, QA predictions and summaries. It excludes large caches and temporary files. It can also be used mid-run with a different destination. If a file changes while tar reads it, repeat. Checkpoints are atomically replaced every 25 optimizer updates and at the end of each arm.

**Budget.** The CLI's hardware list showed $5/hour for H200 (141 GB VRAM, 256 GB RAM, 3 TB disk) and $2.75/hour for `rtx-pro-6000` (96 GB VRAM, 256 GB RAM, 475 GB disk). For the fallback change only the flavor. A 17-hour process deadline covers setup, pilot and training. Adding 45 minutes idle gives $88.75 on H200 before startup, retries and API activity. This is a process timeout, **not a billing cap**. Track time from sandbox creation, stop early for poor throughput, reserve time for the final pull and terminate by hour 19 including any retries. Polling a finished sandbox can extend billing. Never leave the box running unattended past the budget.

## What the runner does

1. [setup.sh](setup.sh) retains the image's CUDA PyTorch and installs Transformers 5.24.1, tokenizers 0.23.3, safetensors 0.8.0, NumPy, pyarrow 26.0.1 and SymPy 1.14. It runs CPU smoke before any weights and records pip freeze. [cloud_setup.py](cloud_setup.py) stages the pinned artifacts, checks donor SHA, reconstructs data from public sources, compares all prepared hashes and runs a CPU-only preflight. The first paid environment can still expose CUDA image, networking or package differences.
2. [launch.sh](launch.sh) runs a 32-record full-model pilot per arm, 12 eval records and one smoke QA item. It stops on errors. The main run then caches the native prefix once, trains the two readers independently from identical initial conditions, and evaluates held-out NLL and the first 32 seeded QA records against bypass. Use `QA_COUNT=512` on launch to score all questions if timing permits. Set `EXPERTS=eager` for a slower reference path if grouped GEMM fails, using a fresh output directory.
3. [run.py](run.py) defaults to a CPU-only preflight. `--execute` is required for GPU work. The optional pipeline runs the full frozen model each batch with early blocks on device 0 and later blocks on device 1 when two ordinals are supplied. It is a sequential device split, without interleaved microbatch scheduling. The cached suffix only materializes the last nine blocks, mixer and head. Native PLE stays on the host. Cache and pipeline both run document-local text windows without KV reuse or packing.
4. [experiment.py](experiment.py) trains one pass with FP32 AdamW, lr 1e-4, 4% warmup, 1.0 clipping, nominal 4,096 token updates, 512 main optimizer steps per arm. The 248,320-way head is evaluated in 64-token chunks with explicit gradients returned to hidden states. Reader and optimizer are the only saved trainable state. Logs include gradient norm, residual scales, peak allocated GPU memory, elapsed token rate and loss.
5. `main/nll.json` contains token NLL, perplexity and paired 2,000-sample document bootstrap intervals by domain and overall. Negative real-minus-permuted values favor meaningful transfer. Inspect both controls. `main/qa.json` and `qa-records.json` score normalized greedy EM against any alias and log probability of the first gold answer, with the article title and question only. This is an adapted **closed-book** SQuAD probe. Some questions require the omitted passage. It is not official SQuAD performance, a medical evaluation or a claim of improved factuality. The primary screen is held-out NLL.

### Alternative commands inside a prepared cloud box

```bash
cd /data/bridge
# Full 2.097M-label run with cached prefix, real + permuted + automatic bypass
python -u run.py --execute --mode cache --out /data/results/main --batch 4 --accum 4 --qa-count 32
# Extend QA only, preserving the same reader settings
python -u run.py --execute --mode cache --stage qa --out /data/results/main --batch 4 --accum 4 --qa-count 512
# Optional matched donor-projection comparison, separately budgeted
python -u run.py --execute --mode cache --arms stitched stitched-permuted --rank 128 --out /data/results/stitch
# Two GPU allocation only, never run on production services
python -u run.py --execute --mode pipeline --devices 0,1 --out /data/results/two-card
```

Available stages are `prefix`, `fit`, `eval`, `qa` and `all`. Repeat the same command with identical settings to resume a completed cache and latest saved step. Incomplete cache files are rebuilt. A stale manifest or incompatible reader is rejected. For production 72 GB cards the cached prefix holds about 31/40 of the text body plus separate host PLE. The suffix fits independently. Greedy QA must recompute the full model. Use `--qa-count 0` to defer it, or `--qa-cpu-layers 4` to offload early layers for QA on a smaller allocated GPU. This optional path has not been timed.

**Space.** One native donor mapping is 101.54 GB. The full BF16 Qwen release is ~113.65 GB including the 40.96 GB native table assembled on CPU. Native Qwen text weights excluding PLE fit on H200 and the 96 GB fallback by arithmetic. Prefix cache is ~33.25 GiB at 16 KiB/position for 2,179,072 total positions. The rest is staging, page cache, runtime overhead and workspaces. No full donor backbone, DFlash, MTP or vision forward is used. Short-context QSA skips the expensive selection loop only when all positions fit the original budget and keeps the exact causal mask. The runner refuses contexts beyond 2,048.

### Inputs and download accounting

- DeepSeek [1214 @1589ebaa](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) supplies only shard 47 (101,535,150,936 bytes), config, index, tokenizer JSON and tokenizer config. The two small reference source files used by the VM checker are already staged there and are excluded from the cloud fetch.
- Qwen [35B BF16 @c93e56b8](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) supplies config, index, compatibility tokenizer and all 33 shards containing text-model or head tensors. The runner does not use FP8 weights. The existing FP8 folder's compatibility tokenizer hash matched the BF16 JSON for VM data preparation. These two large model downloads were separately staged on the VM by the lead. The harness itself downloaded no model weights there.
- The four public files total **320,770,416 bytes**. The [manifest](../manifests/data-manifest.json) includes exact revisions, URLs, license tags, authors and hashes. WikiText-103 raw English and Hindi Wikipedia from HF use CC BY-SA 3.0, SQuAD validation from HF uses CC BY-SA 4.0, and CPython 3.12.8 source comes from python.org under the included PSF license terms. The cloud fetch uses HF for the three parquet files and python.org for the 27.08 MB CPython tarball. Only top-level Lib Python files enter the code sample. No archive is executed. Keep attribution and applicable source licenses with any redistribution.
- In the initial isolated CPU setup before the existing image was identified, the VM venv fetched a 191.8 MB CPU-only PyTorch 2.13 wheel, Transformers 5.27.1, pyarrow, NumPy, tokenizers, safetensors, SymPy, pytest, requests, tiktoken and dependencies. That venv was used for parquet preprocessing only. Model checks used the pre-existing vLLM image. Locally uv installed the corresponding CPU test stack in `.cpuenv`, then pinned Transformers 5.24.1. No GPU software or service configuration was changed. Metadata-only checks fetched the Qwen config/index, package versions and hardware/image availability.
- Text records are 257 IDs within a single source document, giving 256 causal labels. No SQuAD records are used as training inputs. SQuAD titles are filtered from matching training article titles. Document ID disjointness does not exclude paraphrases, topic overlap or pretraining contamination. Corpus mix by training blocks is 5,120 English, 2,048 Hindi and 1,024 Python. Validation is 160 / 96 / 64 blocks. [prepare.py](prepare.py) uses exact repeated tokenization of the currently valid byte prefix, stores newest-first four-token compressed windows and masks incomplete UTF-8. Training never aligns against future text.

## CPU checks on the VM

```bash
cd /data/engram/bridge
python validate.py --rows
python smoke.py
python cpu_integration.py
# Only when the separate BF16 download is complete
python run.py
```

The original CPU checks used read-only model and data mounts. [validate.py](validate.py) compares the official 1214 hash class and isolates the shipped embedding forward via AST to avoid importing its CUDA runtime. [memory.py](memory.py) uses read-only mmap, deduplicated sorted CPU gathers, E4M3 bytes, E8M0 scales per 32 values, BF16 rows and 32×32 wkv scale tiles. Each head is RMS-normalized for both arms. Permutation is a seeded affine bijection within each prime-sized head. The stitched reader applies frozen donor wkv and separate low-rank shared key and value maps. Actual GPU performance, exact native BF16 target parity and quality remain open until the paid pilot.
