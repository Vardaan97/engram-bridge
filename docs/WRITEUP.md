# Can Qwen4 read DeepSeek's n-gram table? A tokeniser bridge, and the control that removes most of the result

> By [Vardaan97](https://github.com/Vardaan97), December 2026. Code, manifests and result files: [github.com/Vardaan97/engram-bridge](https://github.com/Vardaan97/engram-bridge).
> Every number carries a footnote with its source file. Paths are relative to the repository root.
> Licences and external citations were checked against the upstream files, arXiv and GitHub.

## Short version

- DeepSeek-V4.1-Flash-1214 ships a hashed n-gram table (Engram) with 196.61B parameters.[^layout] Qwen4-35B-A3B ships a smaller one (PLE) with 20.48B.[^layout] Each table is addressed through its own model's token IDs, so one model cannot read the other's table as it stands.
- We built a bridge. A sidecar runs DeepSeek's tokeniser on the same text and works out which rows to read. A small trained reader maps those rows into Qwen4's residual stream. Qwen4 and the table stay frozen.
- The first run looked like an 18.1% perplexity drop.[^nll] A control that read the same table through scrambled addresses also got 18.1%.[^nll] The gap between the two was 0.056%, and its confidence interval includes zero.[^nll]
- After fixing the reader and the data, we screened six donor-layer/Qwen-block pairs at 2M training labels each.[^2a][^2cr] Every trained reader gains 12–15% perplexity over stock Qwen4. The scrambled table gets almost all of that too.
- The real table's own contribution is small. The best pair (DeepSeek layer 1 into Qwen4 block 3) beat the scrambled table by 0.64% and 0.23% perplexity on two seeds. Both intervals exclude zero. On code the gain was 1.78% and 0.69%.[^2cr] One pair (layer 14 into block 15) was 0.26% worse than scrambled.[^2a]
- Question-answering results flip sign between seeds, so we make no factual-accuracy claim.[^2cr]
- A pre-registered confirmation run on 824,320 labels never used before **passed**. Averaged over two fresh seeds, real beat permuted by 0.53% perplexity, 95% CI on ΔNLL [−0.0060, −0.0046]. The gain held in every text type, and on the reference kernels as well.[^2d]
- **But the most important control says the table is not worth using.** A reader with the same 14.2M parameters that reads only Qwen4's own hidden state, with no table at all, beat the real DeepSeek table by 2.75% perplexity. It also did better on every text type and on QA.[^2d] DeepSeek's rows carry real, measurable information, and spending the same parameters on a plain adapter still works better.
- **And the table adds nothing on top of the adapter.** In a pre-registered follow-up, one reader of the same 14.2M parameters that sees both Qwen4's hidden state and DeepSeek's real rows tied the plain adapter: −0.009% perplexity, 95% CI [−0.00053, +0.00038] nats.[^2e] Small secondary hints favour the table on unseen code (−0.20%) and QA gold log-probability, but nothing overall.
- None of this makes decoding faster. Speed is a separate route (lookup drafts), covered near the end.

If you take one thing from this post, test two controls: a permuted table, and an equal-parameter adapter with no table at all. Against the base model, almost any trained branch looks good. Against the permuted table, ours had a real but tiny edge. Against the plain adapter, it lost.

## The problem

Both models carry a large table of learned vectors keyed on the last few tokens. At each position the model hashes the recent token IDs, reads a handful of rows, and adds a gated projection of them to its hidden state.

| | Qwen4-35B-A3B (PLE) | DeepSeek-V4.1-Flash-1214 (Engram) |
|---|---|---|
| Where it is read | before block 1 | before blocks 1 and 14 |
| N-gram orders | 2 and 3 | 2, 3 and 4 |
| Heads | 16 | 24 per layer, 48 per token |
| Row width | 128 | 256 |
| Rows | 160,003,584 | 768,022,850 |
| Parameters | 20.48B | 196.61B |
| IDs that get hashed | raw Qwen4 token IDs | 129,280 token IDs folded to 99,092 compressed IDs |
| Model width | 4 streams × 2,048 | 4 streams × 5,120 |

All values in this table come from our layout comparison.[^layout]

Two things tie a table to its model.

The first is addressing. The hash runs over token IDs, so a different tokeniser reads different rows. Of Qwen4's vocabulary, 43.9% of token strings exist in DeepSeek's vocabulary.[^vocab] A separate probe found eight shared strings that also share a numeric ID.[^astra-vocab]

The second is meaning. A row is a 256-number mixture of every n-gram that hashed to that bucket. It only becomes useful through DeepSeek's own projection matrix `wkv` (6,144 → 25,600) and a gate against DeepSeek's 5,120-wide hidden state.[^layout] Qwen4 is 2,048 wide.[^layout] Copying rows across, re-hashing, or converting the table cannot fix that. Something has to be trained.

Changing Qwen4's tokeniser is the wrong tool here. It would break Qwen4's own table and still leave the rows in the wrong space.

## The bridge

### 1. Sidecar tokenisation

Qwen4 keeps its tokeniser, embeddings, table and output head. Next to it, a CPU sidecar tokenises the same text with DeepSeek's tokeniser, applies DeepSeek's compressed-ID map, and runs DeepSeek's hash. The result is 24 row numbers per donor layer.[^layout]

We checked the address code against the released DeepSeek implementation. All 129,280 map entries match. 63 prefix positions × 48 addresses match on both donor layers. 2,050 sampled rows match the official embedding forward exactly in BF16.[^rows]

### 2. Causal prefix alignment

The two tokenisers cut text at different places, and Qwen4 decodes one token at a time. So for each Qwen4 position we take the bytes up to that token's end, tokenise only that prefix with DeepSeek's tokeniser, and use the last four donor tokens.[^s1-readme] Training never aligns against future text.[^s1-readme]

This matters more than it sounds. If you tokenise the whole document first and then look up offsets, the tokeniser has seen future bytes. A reader trained that way would see different rows at inference than it saw in training.

For the 20M-label corpus, every one of the 20,925,696 positions was checked against the exact full-prefix tokenisation.[^oracle]

### 3. Byte-offset n-gram mapping

Joins happen on UTF-8 byte offsets. Positions where a Qwen4 token ends inside a UTF-8 character are masked. That was 0.375% of training positions and 0.466% of evaluation positions in stage 1.[^review]

How well do the two token grids line up? On a 13,068-character mixed sample of short synthetic texts (English chat, code, Hindi, medical-style prose and structured prompts; 3,650 Qwen4 tokens):[^align]

| Measure | All | Worst sample |
|---|---|---|
| Qwen4 token ends where a DeepSeek token ends | 90.9% | Medical 87.3% |
| Qwen4 2-gram maps to exactly one DeepSeek n-gram | 77.0% | Medical 68.7% |
| Qwen4 3-gram maps to exactly one DeepSeek n-gram | 75.5% | Hindi 46.2% |
| Position falls inside a DeepSeek token (reads a fragment) | 9.1% | Medical 12.8% |

Where the ends align, the prefix tokenisation and the full-text tokenisation agreed on the last four donor tokens at all 3,318 positions.[^align] The sample is small and synthetic, and the texts themselves are not released, so treat these percentages as a first estimate.

Hindi is the weak spot. DeepSeek's tokeniser needs 892 tokens where Qwen4 needs 632 on the same Hindi text.[^tokchar]

### 4. Frozen recipient, frozen table

Qwen4's weights never change. The DeepSeek table never changes. The donor backbone is not loaded at all. One donor layer is one 101.5 GB shard read from host memory.[^s1-readme] Rows are stored as FP8 with one scale per 32 values and are dequantised to BF16 on the way in.[^s1-readme]

### 5. A trained reader

Only the reader trains. We used two versions.

The stage 1 reader was a from-scratch bottleneck (6,144 → 256 → 10,240) with 4.19M parameters. It adds a gated vector to each of Qwen4's four residual streams at the input of block 31.[^plan]

The stage 2 reader is stitched. It first passes the raw rows through DeepSeek's own frozen `wkv`, so the rows are decoded the way DeepSeek decodes them. Then it learns a 5,120 → 2,048 value map (zero at the start) and four rank-128 key maps for the gate. It has 14,155,784 trainable parameters.[^bridge-readme] Its output is exactly zero at initialisation, so step 0 is stock Qwen4.[^bridge-readme]

Training is next-token cross-entropy on public text. Stage 2 adds 0.05 × KL to stock Qwen4 to keep the reader from drifting into a style change.[^bridge-readme]

## The controls

Each experiment has three arms.

- **Bypass.** Stock Qwen4, no reader.
- **Real.** The reader with real DeepSeek rows.
- **Permuted.** The same reader, same parameter count, same initial weights, same data order. The only change is that row addresses go through a fixed seeded bijection inside each head's bucket range.[^s1-readme]

The permutation keeps everything about the table except what the rows learned. The same n-gram still hits the same (wrong) row every time. Collisions are the same. Row statistics per head are the same.[^plan][^neon-review] What is gone is the link between an n-gram and the content DeepSeek trained into its row.

So the three comparisons mean different things.

| Comparison | What it measures |
|---|---|
| real − bypass | everything: adapter training, corpus fit, random features, plus any table content |
| permuted − bypass | everything except table content |
| real − permuted | table content |

Why does the permuted arm gain anything? A trained branch on a frozen model lowers loss on the training distribution whatever it reads. A permuted table still gives each n-gram a stable random feature vector. It also has a non-zero mean direction, which a reader can turn into a constant push on the residual.

Stage 1 showed this directly. The per-record loss changes of the two arms correlate at 0.9976.[^review] The leading update directions of the two readers have absolute cosine 0.896.[^review] Both line up with the estimated table-mean direction (0.898 and 0.977).[^review] Two readers looking at disjoint rows learned nearly the same thing. An independent review called this an exact rank-one collapse. Our recheck found that wording too strong, because the second singular values are clearly non-zero.[^review]

The closest prior paper, XMemTransfer ([arXiv:2608.17050](https://arxiv.org/abs/2608.17050)), reports both a random-memory control and a parameter-matched FFN-only control, and its perplexity numbers tell the same story. On `Pythia-160M → Qwen3.5-4B`, baseline perplexity is 10.8, transferred 10.1, and random memory 10.3; on its largest intrinsic drop (`Qwen3.5-0.8B → TinyLlama-1.1B`), transferred gets −15.7% and random memory already gets −13.9%. In Table 5 (`LLaMA-2-7B → Mistral-7B-v0.3`), its parameter-matched FFN-only control actually beats transferred memory on test perplexity (7.4 vs 8.7), while trailing on OpenQA (34.5 vs 38.5) on a backbone without a native n-gram table.[^xmem] When you read a "frozen memory transfers across models" result, check both the random/permuted row and the equal-parameter no-memory row before believing the headline.

Two more controls came later. Stage 2C evaluated each trained real reader on swapped addresses (results below). The confirmation run adds a Qwen-only reader with the same parameter count and no n-gram features, to separate random features from plain adaptation.[^bridge-readme]

## Results so far

### Stage 1: a clean null

Setup. Donor layer 1 into Qwen4 block 31, 4.19M-parameter reader, 2.1M training tokens, 512 steps.[^plan] Text was WikiText-103 English, Hindi Wikipedia and CPython source.[^manifest1] Evaluation used 320 held-out records from 60 documents (81,920 labels).[^nll][^s1-readme]

| Arm | NLL | Perplexity |
|---|---|---|
| Bypass | 1.8846 | 6.584 |
| Real | 1.6845 | 5.390 |
| Permuted | 1.6851 | 5.393 |

| Comparison | ΔNLL | ΔPPL | 95% CI on ΔNLL |
|---|---|---|---|
| real − bypass | −0.2002 | −18.14% | [−0.2175, −0.1823] |
| permuted − bypass | −0.1996 | −18.09% | [−0.2171, −0.1816] |
| real − permuted | −0.00056 | −0.056% | [−0.00136, +0.00023] |

Both tables are from the stage 1 result file.[^nll] Intervals are paired document bootstraps with 2,000 resamples.[^s1-readme]

By domain:[^nll]

| Domain | Records | real − bypass ΔPPL | permuted − bypass ΔPPL | real − permuted ΔPPL | 95% CI on real − permuted ΔNLL |
|---|---|---|---|---|---|
| English | 160 | −19.81% | −19.76% | −0.072% | [−0.00182, +0.00040] |
| Hindi | 96 | −21.38% | −21.31% | −0.096% | [−0.00203, +0.00026] |
| Code | 64 | −8.41% | −8.45% | +0.042% | [−0.00211, +0.00238] |

The permuted arm got 99.7% of the gain.[^share] Had we reported real against bypass, this would have read as an 18% perplexity win from DeepSeek's table. It was adapter training.

The QA probe (32 closed-book questions adapted from SQuAD) went the wrong way on exact match. Bypass scored 0.25, real 0.156, permuted 0.156.[^qa] The same three questions were lost in both trained arms. Two answers became longer sentences and one changed "$40 per barrel" to "$40.25".[^review] Mean gold-answer log-probability was −8.654 for bypass, −8.653 for real and −8.730 for permuted.[^qa] The real minus permuted difference there is 0.077 with a naive standard error of 0.041 on 32 items, which is too small a set to read anything into.[^review]

We had set a screening bar of 0.5% perplexity against permuted before the run. It was not met.[^plan]

### What was wrong with stage 1

A null from a weak setup is a weak null. An independent review and our recheck of it found several reasons the test could hide a real effect.[^neon-review][^review]

- The English training text was WikiText-103, which has spaced-out punctuation such as `" , "` and `" @-@ "`. It made up 62.5% of training.[^review] That inflates the adapter gain and gives DeepSeek's table n-grams it never saw in normal text.
- The reader had to learn from scratch how to decode 24 hashed heads. DeepSeek's own decoder for that job (`wkv`) has 157.3M parameters.[^layout]
- Donor layer 1 plays the same role as the table Qwen4 already has at its own block 1. Block 31 of 40 is late for local n-gram information.[^layers]
- The optimiser barely moved. The gate bias that moved most went from −2 to −1.963 in 512 steps.[^review]

### Stage 2A: where is the signal, and a first screen

Stage 2 changed the setup. The corpus is clean English Wikipedia, Hindi Wikipedia and CPython (20M labels prepared), with held-out sources the reader never trains on (Global Voices in English and Hindi, and Django source).[^bridge-readme][^manifest2] The reader is the stitched one. Each screen arm sees exactly 2,000,000 labels. Pair members share initial weights, shuffle order and the stock reference.[^bridge-readme]

**Linear probe.** Before training anything, we fit a ridge regression from DeepSeek's value projections to the update a Qwen4 block makes at the same token. We scored held-out R² on 20,358 positions after fitting on 81,654.[^probe] The table shows real minus permuted, with the real and permuted values in brackets.

| Qwen4 block | Donor layer 1 | Donor layer 14 |
|---|---|---|
| 1 | +0.044 (0.060 vs 0.015) | +0.015 (0.026 vs 0.011) |
| 15 | +0.013 | +0.003 |
| 31 | +0.002 | −0.003 |

The signal is small and it is early. At blocks 15 and 31 every held-out R² is negative, so a linear map predicts nothing there. A probe like this can pick up plain lexical features, so it shows where to look and nothing more.[^bridge-readme]

### Stage 2A and 2C: six screens

Each screen trains a real and a permuted reader on the same 2,000,000 labels, same seed, same initial weights and same data order. It evaluates them on 101,376 held-out screen labels from 102 documents, plus closed-book QA (greedy exact match on 128 questions; gold-answer log-probability on 512).[^2a][^2cr] Stage 2A ran the late sites on reference PyTorch kernels. Stage 2C ran the early sites on fast Triton kernels with a dense GPU copy of the rows it needed (see "Kernel parity" below).[^2cr]

**Perplexity, all held-out text.** Negative favours the real table.

| Donor → Qwen4 block | real − bypass | permuted − bypass | **real − permuted** | 95% CI on ΔNLL | real − address-swap |
|---|---|---|---|---|---|
| L1 → 31 (2A) | −14.08% | −13.81% | **−0.31%** | [−0.0041, −0.0022] | not run |
| L14 → 15 (2A) | −15.27% | −15.49% | **+0.26%** | [+0.0006, +0.0046] | not run |
| L1 → 1 (2C) | −12.48% | −12.45% | −0.04% | [−0.0042, +0.0032] | −2.23% |
| L1 → 3 (2C, seed 71) | −14.50% | −13.95% | **−0.64%** | [−0.0093, −0.0036] | −2.58% |
| L1 → 3 (2C, seed 193) | −14.36% | −14.16% | **−0.23%** | [−0.0042, −0.0003] | −2.50% |
| L1 → 7 (2C) | −15.10% | −15.05% | −0.06% | [−0.0024, +0.0015] | −2.20% |

The last column evaluates the trained real reader on the permuted addresses, with no retraining. It loses 2.2–2.6% perplexity, so each reader is tuned to the table it was trained on. That still does not say the real table carries more than the permuted one. Only the middle column does.

**By text type, real − permuted perplexity.** `*` marks a 95% interval that excludes zero. "External" text comes from sources the reader never trained on.

| Pair | in-source | out-of-source | English | Hindi | Code | ext. English | ext. Hindi | ext. code |
|---|---|---|---|---|---|---|---|---|
| L1 → 31 | −0.26%* | −0.37%* | −0.18% | −0.40%* | −0.20% | −0.52%* | −0.64%* | +0.05% |
| L14 → 15 | +0.27% | +0.25%* | +0.61%* | −0.06% | +0.26% | +0.74%* | +0.11% | −0.12% |
| L1 → 1 | −0.01% | −0.08% | −0.03% | +0.87%* | −0.80% | −0.41% | +0.26% | −0.07% |
| L1 → 3, seed 71 | −0.97%* | −0.30% | −0.27% | −0.79%* | −1.78%* | −1.03%* | −0.31% | +0.46% |
| L1 → 3, seed 193 | −0.27% | −0.19% | +0.05% | −0.13% | −0.69%* | −0.15% | −0.31% | −0.11% |
| L1 → 7 | −0.18% | +0.07% | −0.14% | −0.47%* | +0.05% | +0.63%* | −0.32% | −0.10% |

**Closed-book QA (EM on 128 questions; gold log-p on 512 questions).** EM in percent. Gold log-p is the summed log-probability of the reference answer, in nats; positive favours real.

| Pair | EM bypass / real / permuted | real − permuted EM | real − permuted gold log-p |
|---|---|---|---|
| L1 → 31 | 9.4 / 6.2 / 8.6 | −2.3 pts [−5.3, 0.0] | +0.105 [+0.055, +0.152] |
| L14 → 15 | 9.4 / 5.5 / 5.5 | 0.0 pts [−3.8, +4.0] | −0.270 [−0.348, −0.194] |
| L1 → 1 | 8.6 / 10.9 / 13.3 | −2.3 pts [−7.3, +2.0] | +0.114 [+0.009, +0.226] |
| L1 → 3, seed 71 | 8.6 / 14.1 / 15.6 | −1.6 pts [−6.1, +3.0] | −0.132 [−0.215, −0.040] |
| L1 → 3, seed 193 | 8.6 / 16.4 / 9.4 | +7.0 pts [+2.8, +12.5] | +0.344 [+0.245, +0.447] |
| L1 → 7 | 8.6 / 13.3 / 10.9 | +2.3 pts [−1.7, +6.2] | +0.084 [−0.007, +0.180] |

Bypass EM differs between 2A (9.4%) and 2C (8.6%) because the two stages used different kernels.[^2cr] Comparisons are only made within a stage.

**How we read this.**

- Most of every gain is the reader adapting, not DeepSeek's table. That holds at every site.
- DeepSeek's content shows up, small and with a consistent sign, only at Qwen4 block 3. Both seeds beat the permuted table overall, and both beat it on code. Block 3 is the first block after Qwen4's own table is added, which fits the probe.
- Donor layer 14 into block 15 is reliably worse than its permuted control. Layer 14's rows are not useful there.
- QA moves with the seed. At block 3, seed 71 favours permuted and seed 193 favours real, both with intervals that exclude zero. 128 EM / 512 log-p closed-book questions and one seed per arm cannot support a factual-accuracy claim.
- These are selection screens with one seed per arm (two at block 3). The intervals are pointwise, with no correction for picking the best of six.[^bridge-readme] Block 3 was chosen on this data, so it has to be confirmed on data it never saw.

Not run: donor layer 1 into block 15 (2A stopped at its budget cap partway through, so only its bypass arm exists)[^2a], and the planned control with Qwen4's own table switched off.

**Kernel parity.** Stage 2C used flash-linear-attention Triton kernels instead of the reference PyTorch code, which made early sites several times faster. Single-layer outputs and gradients matched the reference closely (cosine 0.99997). Over the whole 40-block model in BF16 with MoE routing, final logits drifted more than our pre-set limits allowed (relative RMS 0.105–0.149 against 0.05). The gradient reaching block 1 through 39 blocks had cosine 0.829 against the reference.[^parity] We relaxed both limits and recorded why. All arms in a stage share kernels, so every real − permuted comparison is like for like. Comparisons across stages are not.

### Confirmation (Phase 2D)

Block 3 was picked on screening data, so we tested it again on data it had never seen. The design was written down and hashed before the run: `bridge/PREREG-2D.md`.[^2d]

- **Setup:** donor layer 1 into Qwen4 block 3, the stitched reader, and 6,000,000 training labels per fit. Two fresh seeds (311 and 457) each trained a real and a permuted reader. One equal-parameter **Qwen-only reader** (seed 311) reads fixed signed selections of Qwen4's own residual, with no donor rows, IDs or extra n-gram history. Every trained real reader was also scored on swapped addresses.
- **Test data:** the confirmation split, 824,320 labels from 696 documents that never entered training, screening or selection.
- **Primary endpoint:** the two-seed mean of real − permuted NLL over all text, with a paired document bootstrap. Success meant the upper 95% bound below zero.

**Primary result: success.** Real − permuted = **−0.00528 nats/token (−0.53% perplexity), 95% CI [−0.00601, −0.00458]**.[^2d]

| Seed | real − bypass | permuted − bypass | real − permuted | 95% CI on ΔNLL | real − address-swap |
|---|---|---|---|---|---|
| 311 | −16.82% | −16.40% | −0.50% | [−0.0060, −0.0041] | −3.26% |
| 457 | −16.92% | −16.46% | −0.55% | [−0.0064, −0.0047] | −3.31% |
| **Two-seed mean** | −16.87% | −16.43% | **−0.53%** | [−0.0060, −0.0046] | −3.28% |

**By text type, two-seed real − permuted perplexity.** Every interval excludes zero.[^2d]

| All | In-source | Out-of-source | English | Hindi | Code | Ext. English | Ext. Hindi | Ext. code |
|---|---|---|---|---|---|---|---|---|
| −0.53% | −0.56% | −0.43% | −0.36% | −0.70% | −0.70% | −0.36% | −0.60% | −0.37% |

**Kernel check.** On a fixed 65,536-label subset covering all six domains, the two-seed real − permuted delta was −0.00451 on the fast kernels and −0.00461 on the reference PyTorch kernels. Same sign, difference 0.0001.[^2d]

**The Qwen-only control (seed 311).** Same parameter count, same data, same training. No table.[^2d]

| Text | real − bypass | Qwen-only − bypass | **real − Qwen-only** |
|---|---|---|---|
| All | −16.82% | −19.04% | **+2.75%** |
| In-source | −18.66% | −20.85% | +2.77% |
| Out-of-source | −11.54% | −13.85% | +2.68% |
| English | −17.58% | −19.47% | +2.35% |
| Hindi | −26.61% | −29.66% | +4.33% |
| Code | −11.41% | −12.97% | +1.79% |
| External English | −6.60% | −9.20% | +2.86% |
| External Hindi | −22.83% | −26.88% | +5.54% |
| External code | −7.78% | −8.29% | +0.55% |

Positive means the Qwen-only reader is better. Every `real − Qwen-only` 95% interval across all nine rows excludes zero (even the smallest, external code, is [+0.00273, +0.00823]).

**QA (512 questions, reused from screening).** Seed 311: bypass, real, permuted and Qwen-only reached 8.2%, 10.0%, 9.4% and 13.9% EM. Their gold log-probabilities were −11.84, −10.68, −10.58 and −10.07. Two-seed real − permuted gold log-p was −0.085, CI [−0.154, −0.015]. That slightly favours permuted, so the table shows no QA benefit.[^2d]

**How we read it.**

1. DeepSeek's real rows carry information Qwen4 can use. The effect is about half a percent, it replicates on fresh data and seeds, it appears in every text type, and it survives the kernel check.
2. Reading the table is still a worse use of 14M trainable parameters than a plain adapter on Qwen4's own hidden state. The Qwen-only reader wins by 2–5% perplexity, and by more on Hindi.
3. Most of the 16–19% gain over stock Qwen4 is in-domain adaptation to this corpus (Wikipedia, Hindi Wikipedia, CPython). It is smaller on outside sources. It is not a general quality gain, and stock Qwen4 was never meant to be tuned to this mix.
4. So transferring another model's n-gram table through a tokeniser bridge works in the narrow sense, and isn't worth deploying.

Caveats: the Qwen-only reader in Phase 2D is one seed (`311`), and adding the table on top of a Qwen-only reader at equal parameter count was not tested in 2D.

### Follow-up (Phase 2E): does the table help on top of the adapter?

Pre-registered before running ([`bridge/PREREG-2E.md`](../bridge/PREREG-2E.md)). One reader with exactly 14,155,784 trainable parameters, the same as the Qwen-only adapter. In each of its five input banks it keeps 4,096 of the Qwen-only adapter's 5,120 Qwen4 features and replaces 1,024 with DeepSeek's real rows passed through the frozen `wkv`. Same site, data, schedule and seed (311) as 2D. The 2D Qwen-only checkpoint was re-scored on the same box; it reproduced its 2D scores exactly (zero window drift).[^2e]

**Primary (confirmation split, 824,320 labels, 696 documents): combined-real − Qwen-only = −0.00009 nats (−0.009% PPL), 95% CI [−0.00053, +0.00038]. Not a success: the table adds nothing measurable overall at equal capacity.**

| Stratum | combined-real − Qwen-only, PPL | CI excludes 0? |
|---|---:|---|
| All | −0.009% | no |
| Code (CPython) | −0.06% | no |
| English Wikipedia | +0.03% | no |
| Hindi Wikipedia | +0.08% | no |
| External code (Django) | **−0.20%** | yes |
| External Hindi | −0.08% | no |
| External English | +0.01% | no |
| Pooled out-of-source | **−0.09%** | yes |

QA (512 reused items): EM 15.0% vs 13.9% (+1.2 points, CI includes 0); gold log-probability +0.078 nats per answer in favour of combined-real, CI [0.028, 0.128]. These are pointwise secondary intervals, so read them as hints, not findings.

What we could not finish: the run was stopped by the sandbox's idle timer at minute 95 while training the fourth arm, because our monitoring paused for 15 minutes. The combined-permuted arm (the content check inside the combined reader) and the second Qwen-only seed (457) were lost with the box. So the 2.75% "Qwen-only beats real" figure above is still one seed. The primary had already been saved and verified.

## Speed

Engram transfer is a quality experiment. It cannot make decoding faster.

Table rows are an input to the forward pass. Nothing in the table proposes a next token. The bridge adds work per token, 24 row reads per donor layer plus the reader.[^layout] So the best case for speed is "slightly slower".

There is a second-order risk too. Draft models such as DFlash2 are trained on stock Qwen4. DFlash2 reads Qwen4's hidden states at blocks 19, 23, 27, 31 and 35, so a reader that changes those states changes the drafter's inputs.[^plan] The runs log offline proxies for this (distribution overlap with stock Qwen4, KL, top-1 agreement). Those are proxies and do not replace a live acceptance test.[^bridge-readme]

We did not run a live DFlash2 or MTP acceptance test. The bridged reader lost to a plain Qwen-only adapter, so there is nothing worth deploying, and so nothing to test drafting against.

If you want a big table in RAM to speed up decoding, the route is lookup drafting. Keep an index of text, propose the continuation that followed the same recent tokens last time, and let the model verify it in one pass. It is lossless and needs no training. What we have measured locally, CPU only:

- An n-gram cache built from 14.74M tokens of public code, scored on 752,734 held-out tokens from the same repositories, gave 1.28 tokens per target pass with a last-2-token key and 1.54 with 4-to-1 back-off.[^cache] These are upper bounds. They score against human-written text and charge nothing for rejected drafts.[^cache]
- The same cache on out-of-domain samples gave 1.02 on English chat, 1.00 on Hindi and 1.00 to 1.01 on medical text.[^cache] A general corpus helps only inside its own domain.

The pattern is consistent. Lookup pays on repetitive output (edits, JSON, agent loops) and does close to nothing on fresh prose.


For a public reference point, llama.cpp [PR #33352](https://github.com/ggml-org/llama.cpp/pull/33352), which stacks an n-gram suffix drafter in front of DFlash2, reports 98.2 → 155.6 tok/s (+58%) in decode-only throughput (`Tokens / decode time`; total-time throughput 84.2 → 121.4 tok/s, +44%, 584 s → 403 s) on Qwen3.8-27B Q4_K_M on one RTX PRO 6000.[^neon-eco] We have not reproduced it.

## Limitations

- One donor, one recipient. The screens used one seed per arm. The confirmation used two seeds for real and permuted and one for Qwen-only. Two seeds do not describe optimiser variance.[^bridge-readme]
- The screen numbers are exploratory. The confirmation numbers are pre-registered, but block 3 itself was chosen on screening data.
- The combined reader (2E) was trained on one seed, and its permuted-table control was lost, so 2E cannot say whether the combined reader used the table's content at all.
- Early-site screens used fast kernels whose whole-model output drifts from the reference beyond our original limits. Within-stage comparisons are unaffected; cross-stage ones are not.[^parity]
- Qwen4 already has its own n-gram table. A donor table may transfer and still add little because it duplicates what is there. A PLE-off control would tell these apart; we did not run it.
- The QA sets are closed-book adaptations of SQuAD and NQ-Open. They are not official benchmark scores and not a factuality claim.[^bridge-readme]
- N-gram rows are keyed on the last 2 to 4 tokens.[^layout] They can sharpen phrase and entity completion. They cannot look a fact up by meaning. For facts that matter, use retrieval.
- Document splits are disjoint, but paraphrase, topic overlap and pretraining contamination of the base model remain possible.[^bridge-readme]
- The alignment percentages come from 13,068 characters of synthetic text.[^align]
- This is not the first cross-model memory transfer. Our scan found prior work on smaller models with freshly trained tables.[^xmem] What we add is a released production table, read through its original subword hash with prefix-causal alignment, into a model that already has a table of its own.

## Cost

All GPU runs used a rented Hugging Face H200 box at $5 per hour (141 GB VRAM, 256 GB RAM, 3 TB disk).[^s1-readme]

| Item | Box time | Cost | Source |
|---|---|---|---|
| Stage 1 (pilot + main run) | | about $4.60 | [^plan] |
| Stage 2A (probe, two screens, partial third) | 157 min | about $13.10 | [^2a] |
| Stage 2C (three early screens + second seed at block 3) | 112 min | about $9.30 | [^2cr] |
| Stage 2D confirmation (five 6M fits + evaluations) | 145 min | about $12.10 | [^2d] |
| Stage 2E follow-up (one primary pair; box idle-stopped at minute 95) | 96 min | about $8.00 | [^2e] |
| **Total** | | **about $47** | |
| Whole-project cap | | $100 | [^plan] |

Where the time goes:

- Staging. The Qwen4 BF16 release is 113.65 GB and each donor shard is 101.5 GB.[^s1-readme] Both donor shards together are about 203 GB.[^2c]
- Site 31 training ran at about 10.2k labels per second.[^bridge-readme] One site-31 arm of 2M labels took about 12 minutes in 2A.[^2c]
- Earlier sites cost more because gradients pass through more frozen blocks. One site-15 arm took about 40 minutes for 489 steps on reference kernels.[^2c]
- Two avoidable slowdowns hit 2A. Fast kernels for two Qwen4 operators were missing, so GPU use sat at 20 to 57%. Donor rows were gathered through page-faulting memory maps on the host.[^2c] 2C fixed both: block-3 training ran at 5,336–5,449 labels per second with a peak of 84.4 GiB (Phase 2D ran at ~5,262–5,356 labels/s at 101.0 GiB peak).[^2cr][^2d]

## Reproducing this

Everything is in [github.com/Vardaan97/engram-bridge](https://github.com/Vardaan97/engram-bridge) (tag `v1.0`).

You need the Qwen4-35B-A3B BF16 weights, DeepSeek-V4.1-Flash-1214 shard 47 (and 48 for layer 14), and public text. Stage 1 used four public files totalling 320,770,416 bytes.[^s1-readme] Stage 2 adds five more public sources.[^manifest2] Model revisions and file hashes are pinned in the run config.[^cfg] The corpus is rebuilt from pinned public URLs with SHA-256 checks.[^manifest1][^manifest2] CPU smoke tests run without any weights.

**Licences (verified at pinned revisions).** DeepSeek-V4.1-Flash-1214 (`1589ebaad349c28fa53ee02584ff0b48c1728522`) weights, tokeniser, and inference code are licensed under the **MIT License**. Qwen4-35B-A3B (`c93e56b88723044caa5fb44d752795e41f7a0cc8`) weights and tokeniser are licensed under **Apache-2.0**. The `deepseek-ai/Engram` repository is **Apache-2.0**. Both model licences permit research use, training adapters/readers, and distributing standalone reader checkpoints without DeepSeek's `wkv` tensor (verified: saved `.pt` files contain only the 14,155,784 reader parameters and zero donor/recipient weights). Because the training corpora include CC BY-SA 3.0 text (WikiText-103 and Wikipedia), the conservative release ships code, manifests, rebuild scripts, and metrics rather than prepared text archives or trained weights.

## Practitioner takeaways

1. **Always run two controls: a permuted table and an equal-parameter no-table adapter.** Stage 1's −18.14% gain over stock Qwen4 disappeared against permuted addresses (−0.056%); Phase 2D's real −0.53% confirmation gain lost by +2.75% perplexity (and 10.0% vs 13.9% QA EM) to an equal-parameter Qwen-only adapter.
2. **Separate corpus fit from general capability.** The 16.9–19.0% drop over stock Qwen4 shrank from −18.68% on in-source text to −6.82% on held-out Global Voices English.
3. **Inject early, align causally by byte prefix, and look in code and Hindi.** Tokenise each prefix on its own, never the whole document; block 3 was the only consistent positive site; confirmation gains were largest in code (−0.70%) and Hindi (−0.70% / −0.60%) and absent in closed-book QA.
4. **Use a sidecar bridge, not a tokeniser transplant.** In a separate experiment (not in this repository), a CPU transplant proof (`Qwen3.5-0.8B-Base → DeepSeek V4.1`) increased bits/byte by +83% training-free and +47% after healing new rows, while inflating Hindi tokens by +28.4%. A 35B transplant plus drafter retraining would cost ~$235–$530; the `TokenizerBridge` sidecar runs in 23.8 µs/token without breaking PLE, DFlash2, or MTP.
5. **For speed, use lossless lookup drafting on repetitive workloads — not Engram transfer.**
6. **All five phases cost about $47 on one H200 at $5/h** once active donor rows were pre-gathered on GPU and FLA Triton kernels were enabled.

## Prior and related work

All external citations verified against arXiv and GitHub:

- **DeepSeek Engram** — Cheng et al. (Jan 2026), *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372)).
- **XMemTransfer** — Li et al. (Aug 2026), *Frozen Memory Is Not Enough: Rethinking External Memory as Extraction* ([arXiv:2608.17050](https://arxiv.org/abs/2608.17050)). Closest prior work; its Table 5 also finds a parameter-matched FFN beating transferred memory on perplexity (7.4 vs 8.7) while losing on OpenQA (34.5 vs 38.5) on a backbone without a native table.
- **Many Sites, Rich Gates (N-gram PLE)** — Tarjan (Dec 2026, [arXiv:2612.13575](https://arxiv.org/abs/2612.13575)) and **Chorus** — Chung & Du (Nov 2026, [arXiv:2611.23386](https://arxiv.org/abs/2611.23386)). Show that reading n-gram tables across many layers with hidden-state gating beats single/two-site Engram modules of equal size.
- **Conditional Memory Adapters** — Hou & Wang (Aug 2026), *When to Adapt: Conditional Memory Adapters for Retention-Preserving Domain Specialization* ([arXiv:2608.29327](https://arxiv.org/abs/2608.29327)). Targets OOD retention (99.4%–100.1%) via occupancy-gated n-gram adapters rather than raw in-domain perplexity.
- **Lngram / Lngram v2** — Zheng et al. (May & Sep 2026, [arXiv:2605.24869](https://arxiv.org/abs/2605.24869), [arXiv:2609.03426](https://arxiv.org/abs/2609.03426)). Uses hidden-state binary routing codes to make conditional memory tokeniser-independent.
- **EngramEdit** — Cai et al. (Oct 2026, [arXiv:2610.10533](https://arxiv.org/abs/2610.10533)). Decoupled factual editing in Engram tables.
- **Representation alignment & lookup drafting:** Model stitching (Bansal et al., 2021, [arXiv:2106.07682](https://arxiv.org/abs/2106.07682)); Relative representations (Moschella et al., 2022, [arXiv:2209.15430](https://arxiv.org/abs/2209.15430)); REST (He et al., 2023, [arXiv:2311.08252](https://arxiv.org/abs/2311.08252)); SuffixDecoding (Oliaro et al., 2024, [arXiv:2411.04975](https://arxiv.org/abs/2411.04975)); `llama.cpp` [PR #33352](https://github.com/ggml-org/llama.cpp/pull/33352).

[^layout]: From the two models' `config.json` files at the pinned revisions (DeepSeek `1589ebaa`, Qwen4 `c93e56b8`) and the donor manifest in `bridge/donors.py`; row shapes checked in `manifests/rows-vm.log`. 24 heads × 256 = 6,144 per layer; `wkv` is 25,600 × 6,144 = 157.3M parameters per layer.
[^vocab]: `results/tokenizer-stats/01_vocab_stats.md`, overlap table (Qwen4 row, V4.1 column), produced by `tools/tokenizer-stats/`.
[^astra-vocab]: `results/tokenizer-stats/vocab-id-overlap.txt` (base vocabulary sizes, string overlap, same-ID count).
[^rows]: `manifests/rows-vm.log`, summarised in `bridge/README-stage1.md` (table row "Donor reference" and "Shard receipt").
[^s1-readme]: `bridge/README-stage1.md`. Prefix tokenisation and "never aligns against future text": section "Inputs and download accounting", last bullet. Shard size 101.54 GB and Qwen4 BF16 113.65 GB: section "Space". FP8 storage and permutation definition: section "CPU checks on the VM". 81,920 held-out labels: table row "Public data". 2,000-sample bootstrap: section "What the runner does", item 5. H200 price and specification: paragraph "Budget".
[^oracle]: `manifests/phase2-oracle.log`, final line "PASS all 20925696 positions against exact full prefix oracle".
[^review]: Our recheck of stage 1: `manifests/review.log` and `manifests/mean-probe.log`. Correlation 0.99757, cosine 0.89559, table-mean cosines 0.89820 and 0.97680, masked endpoints 0.375% and 0.466%, WikiText share 62.5%, bias −2 → −1.962697, QA delta 0.07686 with standard error 0.04098.
[^align]: `results/tokenizer-stats/02_sidecar_align.md`. The 3,318-position agreement is the prefix-vs-full-text row of the same file. The sample texts are not released.
[^tokchar]: `results/tokenizer-stats/01_vocab_stats.md`, tokens-per-character table, Hindi row.
[^layers]: The two models' `config.json` files at the pinned revisions (40 layers in both).
[^plan]: Stage 1 design (reader shape, 2.1M tokens, 512 steps, permutation): `bridge/memory.py`, `bridge/experiment.py` and `bridge/README-stage1.md`. The 0.5% screening bar was fixed in our pre-run plan. Stage 1 cost and the $100 cap are from our billing records. DFlash2 tap layers: `bridge/README.md`, proxy paragraph.
[^bridge-readme]: `bridge/README.md`. Stitched reader and 14,155,784 parameters, zero output at initialisation: section "Experiments and interpretation", reader paragraph. KL weight 0.05: training paragraph. 2,000,000 labels and shared initialisation: item 2. Qwen-only reader, address swap, two seeds, 824,320-label split: item 4. Pointwise intervals, QA caveats, proxy caveats: evaluation and QA paragraphs. Corpus and contamination caveat: section "Inputs, provenance and CPU checks". 10.2k labels/s and the $28 ceiling: section "Time and spend".
[^nll]: `results/stage1/main/nll.json`. Percentages are the file's `delta_ppl_percent` fields rounded to two or three places.
[^share]: Computed for this draft from `results/stage1/main/nll.json`: 0.199595 / 0.200159 = 0.997.
[^qa]: `results/stage1/main/qa.json`.
[^manifest1]: `manifests/data-manifest.json` (stage 1 sources, licences and hashes).
[^manifest2]: `manifests/phase2-manifest.json` and `manifests/phase2-split.log` (stage 2 sources, licences, hashes and split counts).
[^neon-review]: An independent review of stage 1 by a second agent. Several of its claims were corrected in our recheck; where they disagree this write-up follows the recheck (`manifests/review.log`, `manifests/mean-probe.log`).
[^2c]: Staging sizes from `bridge/README-stage1.md`, section "Space". 2A throughput and the two slowdowns from the Phase 2A run log and budget file (`results/phase2a/`).
[^xmem]: Verified directly in Li et al. (2026), [arXiv:2608.17050v6](https://arxiv.org/abs/2608.17050), Appendix C (`Pythia-160M → Qwen3.5-4B`: 10.8 / 10.1 ± 0.0 / 10.3 ± 0.0; `Qwen3.5-0.8B → TinyLlama-1.1B`: −15.7% vs −13.9% random) and Table 5 (`LLaMA-2-7B → Mistral-7B-v0.3`: FFN-only 7.4 PPL / 34.5 QA vs Transferred 8.7 PPL / 38.5 QA).
[^neon-eco]: Verified directly in `ggml-org/llama.cpp` [PR #33352](https://github.com/ggml-org/llama.cpp/pull/33352) (`Qwen3.8-27B Q4_K_M`, 1× RTX PRO 6000: `draft-dflash2` 98.2 vs `ngram-suffix, draft-dflash2` 155.6 decode tok/s; 84.2 vs 121.4 total tok/s).
[^cache]: `results/tokenizer-stats/04_ngram_cache_curve.md`, produced by `tools/tokenizer-stats/04_*.py`.
[^cfg]: `results/stage1/main/launch-all.json` (code and config hashes) and `bridge/README-stage1.md`, section "Inputs and download accounting" (model revisions `1589ebaa` and `c93e56b8`).
[^2a]: `results/phase2a/phaseA/`: `L1-site31/` and `L14-site15/` (`nll.json`, `strata.json`, `qa.json`), `pairs.json`, `budget.json` (operator STOP after the third pair's bypass arm). Box time from the sandbox start and kill times.
[^probe]: `results/phase2a/phaseA/probe.json` (`scores`, `train`, `held_out`).
[^2cr]: `results/phase2c/phaseC/L1-site{1,3,7}/` and `results/phase2c/phaseC-s193/L1-site3/` (`nll.json`, `strata.json`, `qa.json`, `stitched*.jsonl`), `selection.json`. Block-3 throughput (5,336–5,449 labels/s) and peak memory (84.42 GiB) from the four `L1-site3/stitched*.jsonl` logs; site-1 memory canary (84.37 GiB) in `results/phase2c/phaseC/parity.json`. Kernel choice from `bridge/kernels2c.py`.
[^parity]: `results/phase2c/phaseC/parity-run1.json` (logit parity), `parity-run3.json` (suffix gradient) and `bridge/kernels2c.py` (original and relaxed limits, with the operator's reasons in comments).
[^2d]: `results/phase2d/final/phaseD/`: `primary.json` (primary endpoint), `two-seed-nll.json`, `two-seed-qa.json`, `two-seed-em128.json`, `reference.json` (fast vs reference kernels), `seed-311/nll.json` (Qwen-only comparisons), `seed-457/nll.json`, `budget.json`. Pre-registration `bridge/PREREG-2D.md`. Box time from sandbox allocation to kill.
[^2e]: `results/phase2e/snap1/phaseE/` (`primary.json`, `confirm-nll.json`, `combined-qa.json`, `control-drift.json`), verified by `bridge/verify_pull2e.py`. Box time from `hf jobs inspect` (5,732 s).
