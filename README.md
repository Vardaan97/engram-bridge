# `engram-bridge`

Cross-model hashed n-gram table transfer via a prefix-causal tokeniser bridge: testing whether **Qwen4-35B-A3B** can read **DeepSeek-V4.1-Flash-1214**'s frozen Engram table (196.61B parameters across donor layers 1 and 14; primary test on layer 1, with layer 14 also screened), evaluated against both a **permuted-address control** and an **equal-parameter no-table adapter**.

**[Full write-up](docs/WRITEUP.md)** · [Hugging Face article](https://huggingface.co/blog/Vardaan97/qwen4-reads-deepseek-engram) · [Results and raw arrays](results/INDEX.md) · [Stage 1 forensics](docs/stage1-forensics.md) · [Citation](CITATION.cff)

- **Author:** [Vardaan97](https://github.com/Vardaan97)

- **Hardware used:** 1× rented H200 ($5/h), ~$47 total across five phases. CPU smoke tests run with no model weights.

---

## Summary of results

![Perplexity change vs stock Qwen4 for four equal-size readers: scrambled table −16.40%, real table −16.82%, plain adapter −19.04%, adapter plus table −19.05%](figures/headline.png)

Both Qwen4-35B-A3B and DeepSeek-V4.1-Flash-1214's table stay frozen. Only the small reader trains.

| Phase | Setup | `real − bypass` | `perm − bypass` | **`real − perm`** (95% CI ΔNLL) | Key control / finding |
|---|---|---:|---:|---|---|
| **Stage 1** | L1 → block 31, 4.19M reader, 2.1M labels, 81,920 eval labels | −18.14% | −18.09% | **−0.056%** `[−0.00136, +0.00023]` | Interval includes zero. Scrambled addresses capture 99.7% of the drop |
| **Stage 2A** | Stitched 14.16M reader, 2M labels, 101,376 eval labels (ref kernels) | −14.08% (`L1→31`) / −15.27% (`L14→15`) | −13.81% / −15.49% | **−0.31%** / **+0.26%** | `L14→15` is reliably worse than scrambled |
| **Stage 2C** | Early sites (`L1→1, 3, 7`), 2M labels, FLA Triton kernels | −12.48% to −15.10% | −12.45% to −15.05% | **−0.64%** (s71), **−0.23%** (s193) at `L1→3` | Only block 3 (post-PLE) shows consistent positive signal; QA flips sign across seeds |
| **Stage 2D** | Pre-registered confirmation: `L1→3`, 6M labels, 2 fresh seeds (`311, 457`), 824,320 unseen labels | −16.87% | −16.43% | **−0.53%** `[−0.00601, −0.00458]` | **Passed** primary endpoint in every domain + ref-kernel check (`−0.00461` vs `−0.00451`) |
| **Stage 2D control** | Equal-param **Qwen-only** adapter (`14,155,784` params, seed 311, **no table**) | −16.82% (real) | −19.04% (Qwen-only) | **`real − Qwen-only` = +2.75%** `[+0.0255, +0.0286]` | **Plain adapter beats real table on all 9 strata and on QA (13.9% vs 10.0% EM)** |
| **Stage 2E** | Equal-capacity `combined-real` (adapter + table) vs `qwen-only`, seed 311, 824,320 labels | | | **−0.009%** `[−0.00053, +0.00038]` | No detectable overall advantage. External code and QA log-probability are exploratory |

In [2D](results/phase2d/final/phaseD/primary.json), the real table reduced perplexity by 0.53% relative to permuted addresses across two seeds. At seed 311 its perplexity was 2.75% higher than the equal-size Qwen-only adapter’s, and its QA exact match was 3.9 percentage points lower. In [2E](results/phase2e/snap1/phaseE/primary.json), splitting the parameter budget between adapter and table features gave no statistically clear improvement over the adapter alone. The interval measures document sampling uncertainty for these fits. It does not establish equivalence or capture variation across training seeds.

---

## Key practitioner takeaways

1. **Test two controls:** a permuted-address table (to separate table content from adapter fit and random n-gram features) and an equal-parameter no-table adapter (to check whether the table beats spending the same parameters directly on the host hidden state).
2. **Do not confuse domain fit with general improvement:** the 16.9–19.0% gain over stock Qwen4 is mostly in-domain corpus adaptation (−18.68% in-source vs −6.82% on held-out Global Voices English).
3. **Align causally by UTF-8 byte prefix:** full-document tokenisation leaks future bytes, so the donor context seen in training can differ from what the reader sees at inference. All 20,925,696 Stage 2 positions were checked against an exact full-prefix oracle.
4. **Keep the host tokeniser:** a CPU transplant proof (`Qwen3.5-0.8B-Base → DeepSeek V4.1`) degraded bits/byte by +83% training-free and +47% after healing new rows (~80% of remaining loss sits in segmentation mismatches) while making Hindi 28.4% longer. A sidecar `TokenizerBridge` runs in 23.8 µs/token without breaking PLE, DFlash2, or MTP.

---

## Reproducing on one H200

### Requirements

- **GPU box (for training/eval):** 1× NVIDIA H200 (141 GB VRAM, 256 GB host RAM, ≥450 GB free disk for Qwen4 BF16 113.65 GB + DeepSeek shard 47 101.54 GB + caches).
- **Container & pinned packages:** `pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime` (`torch 2.14.0+cu130`), `transformers==5.24.1`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `pyarrow==26.0.1`, `sympy==1.14`, `flash-linear-attention==0.6.2` (for fast early-site kernels in 2C/2D/2E). See the [Stage 1 package list](results/stage1/environment.txt) and [2D environment](results/phase2d/final/environment.txt).
- **Pinned upstream model revisions (downloaded at run time, never committed):**
  - Donor: `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaad349c28fa53ee02584ff0b48c1728522` (shard 47 for layer 1, shard 48 for layer 14, config, index, tokenizer).
  - Recipient: `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` (BF16 text shards, config, index, compatibility tokenizer).

### 1. Offline CPU checks

Use Python 3.12. The scripts import their neighbours from `bridge/`. From the repository root, run the following in Bash.

```bash
cd bridge
python3.12 -m venv .cpuenv
source .cpuenv/bin/activate
python -m pip install torch==2.13.0 transformers==5.24.1 tokenizers==0.23.3 \
  safetensors==0.8.0 numpy==2.5.5 pyarrow==26.0.1 sympy==1.14.0 huggingface-hub==2.8.0
export HF_HUB_OFFLINE=1
for test in smoke.py smoke_stage2.py smoke_phases.py smoke2c.py smoke2d.py \
            test_reader2e.py smoke2e.py smoke_pull2e.py; do
    python "$test" || exit 1
done
```

These tests use synthetic inputs and require no model weights. The three `smoke_launch*.py` tests mock the remote client but require the local corpus archive. The 2E launcher test also checks the original 2D inputs.

### 2. Rebuild the corpus

Use a Linux host with enough storage. Continue in `bridge/` and choose an absolute path for `ENGRAM_BRIDGE_ROOT` (default `/data`). The following downloads tokenisers and public data. The original corpus archive and model weights are excluded.

```bash
unset HF_HUB_OFFLINE
export ENGRAM_BRIDGE_ROOT="$HOME/engram-data"
python - <<'PYTHON'
from cloud_setup import DATA, DDIR, QDIR, HERE, data, digest
import json, subprocess
for d in (DATA, DDIR, QDIR, DATA/'v2raw'):
    d.mkdir(parents=True, exist_ok=True)
data(8)
sources = json.loads((HERE/'checks/phase2-manifest.json').read_text())['sources']
for name in ('en-clean.parquet', 'nq.parquet', 'django.tgz', 'en.zip', 'hi.zip'):
    source = sources[name]
    path = DATA/'v2raw'/name
    subprocess.run(['curl', '-fL', '--retry', '4', '-o', str(path), source['url']], check=True)
    if digest(path) != source['sha256']:
        raise ValueError(name)
PYTHON
python prepare_stage2.py
python add_external.py
python audit_stage2.py --workers 16
python audit2d.py "$ENGRAM_BRIDGE_ROOT/engram/data/phase2"
```

Package the prepared directory with GNU tar and gzip. This example uses the file modes and timestamps recorded in the original archive. Verify the digest before using it.

```bash
mkdir -p artifacts
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='2026-01-01 00:00:00 UTC' \
    --mode='u=rwX,g=rwX,o=rX' -C "$ENGRAM_BRIDGE_ROOT/engram/data" -cf - phase2 \
    | gzip -1n > artifacts/phase2.tar.gz
(cd artifacts && sha256sum -c ../checks/phase2.sha256)
```

The [Stage 1 manifest](manifests/data-manifest.json) fixes the earlier split used for exclusions. The [Stage 2 manifest](manifests/phase2-manifest.json) fixes the final corpus. The launchers check a specific compressed archive. See the [packaging notes](bridge/README.md#inputs-provenance-and-cpu-checks) and [archive receipt](manifests/phase2.sha256) before allocating hardware.

### 3. Model staging and training

Use the historical runbooks for [Stage 1](bridge/README-stage1.md), [2A](bridge/README.md), [2C](bridge/README-2C.md), [2D](bridge/README-2D.md) and [2E](bridge/README-2E.md). The launch commands allocate or use paid compute. The runners use the storage root on the target machine. Leave it unset in the operator shell to use the original sandbox layout. The local `bridge/checks` link resolves to [manifests](manifests/).

The 2E verifier checks the original 2D checkpoint, file digests and source hashes. This release supports [recomputing both primary results](results/INDEX.md) without those inputs. It cannot run a fresh 2E job with the original verification pins.

The [tokeniser tools](tools/tokenizer-stats/) are separate exploratory scripts. Supply local tokenisers under `tools/tok/`, any required GGUF metadata under `tools/out/`, and your own text samples as listed in [tp_common.py](tools/tokenizer-stats/tp_common.py). The original sample bundle is excluded.

---

## Cost breakdown (1× H200 at $5/h)

| Phase | Box wall time | Approx. cost | Notes |
|---|---:|---:|---|
| Stage 1 (pilot + main, `L1→31`, 2.1M labels) | — | ~$4.60 | Cached prefix, 10.2k labels/s |
| Stage 2A (probe + 2 screens + partial 3rd) | 157 min | ~$13.10 | Reference PyTorch kernels + host mmap |
| Stage 2C (3 early screens + 2nd seed at block 3) | 112 min | ~$9.30 | FLA Triton + GPU pre-gather (~5.3–5.4k labels/s, 84.4 GiB peak) |
| Stage 2D (five 6M confirmation fits + evals + ref check) | 145 min | ~$12.10 | ~5.3k labels/s, 101.0 GiB peak |
| Phase 2E follow-up | 96 min | ~$8.00 | idle-stopped at minute 95 |
| **Total** | | **~$47** | Under the $100 project cap |

---

## Licences and attribution

The code is under [Apache-2.0](LICENSE). [Third-party notices](THIRD_PARTY.md) cover model revisions, data sources, attribution and dependencies. No model weights, reader checkpoints, corpora or vocabulary dumps are bundled.

---

## Limitations

- **Single donor/recipient pair:** DeepSeek-V4.1-Flash-1214 → Qwen4-35B-A3B only.
- **Native table overlap:** Qwen4 already ships a 20.5B PLE table at block 1; a PLE-off ablation was not run, so redundancy with PLE is not separated from cross-model loss.
- **Incomplete Phase 2E:** Phase 2D's Qwen-only control used one seed (`311`) and did not test a combined `adapter + table` reader at equal capacity. Phase 2E tested the combined reader at seed 311 (interval includes zero); its second Qwen-only seed was lost when the cloud box idled out mid-run.
- **Kernel drift across stages:** Stage 2C/2D used FLA Triton kernels whose 40-block BF16 logits drifted from reference PyTorch (`rel RMS 0.105–0.149`). Within-stage arms share kernels, and Phase 2D's primary delta replicated on reference kernels (`−0.00461` vs `−0.00451`).
- **QA probe scope:** Closed-book adaptations of SQuAD and NQ-Open (128 EM / 512 gold log-p in 2A/2C; 512 EM / 512 gold log-p in 2D) are diagnostic probes, not official benchmark scores. For factual recall, use retrieval.
