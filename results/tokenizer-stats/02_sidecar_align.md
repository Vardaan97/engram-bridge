self-checks: {"dsv41": {"compressed_vocab": true, "rows_per_layer": true, "multipliers": true}, "qwen4": {"head_sizes": true, "offsets_cumulative": true, "multipliers_rebuilt": true, "rows_used": 160003086}}
### Qwen4 positions on the V4.1 token grid

| Measure | english_chat | code | hindi | medical | structured_prompts | ALL |
|---|---|---|---|---|---|---|
| Qwen4 tokens | 649 | 897 | 632 | 612 | 860 | 3,650 |
| V4.1 tokens | 628 | 897 | 892 | 550 | 897 | 3,864 |
| Qwen4 token end = a V4.1 token end | 96.46% | 91.19% | 87.82% | 87.25% | 91.28% | 90.9% |
| Qwen4 token = exactly one V4.1 token | 92.76% | 76.81% | 48.89% | 76.63% | 79.42% | 75.4% |
| No V4.1 token ends there (no clean n-gram) | 3.54% | 8.81% | 12.18% | 12.75% | 8.72% | 9.1% |

### Qwen4 2-grams against V4.1 n-grams (V4.1 has rows for 2-, 3- and 4-grams)

| Class | english_chat | code | hindi | medical | structured_prompts | ALL |
|---|---|---|---|---|---|---|
| Same 2 tokens in both tokenizers | 89.35% | 64.73% | 26.62% | 67.43% | 70.78% | 64.39% |
| Same bytes, split differently, still one V4.1 2/3/4-gram | 0.62% | 12.83% | 43.26% | 1.31% | 6.87% | 12.59% |
| Same bytes are ONE V4.1 token (no V4.1 row keyed on it alone) | 3.24% | 5.47% | 1.58% | 7.36% | 5.01% | 4.61% |
| Same bytes need 5+ V4.1 tokens | 0.0% | 0.11% | 5.55% | 0.0% | 1.63% | 1.37% |
| End aligned, start falls inside a V4.1 token | 3.24% | 8.04% | 10.78% | 11.13% | 6.98% | 7.93% |
| End falls inside a V4.1 token | 3.55% | 8.82% | 12.2% | 12.77% | 8.73% | 9.11% |
| **Maps to exactly one V4.1 n-gram (first two rows)** | **89.97%** | **77.57%** | **69.89%** | **68.74%** | **77.65%** | **76.98%** |

### Qwen4 3-grams against V4.1 n-grams (V4.1 has rows for 2-, 3- and 4-grams)

| Class | english_chat | code | hindi | medical | structured_prompts | ALL |
|---|---|---|---|---|---|---|
| Same 3 tokens in both tokenizers | 85.94% | 53.85% | 14.76% | 59.34% | 62.35% | 55.71% |
| Same bytes, split differently, still one V4.1 2/3/4-gram | 7.11% | 25.92% | 31.43% | 15.57% | 17.37% | 19.78% |
| Same bytes are ONE V4.1 token (no V4.1 row keyed on it alone) | 0.15% | 1.12% | 0.16% | 0.82% | 0.93% | 0.69% |
| Same bytes need 5+ V4.1 tokens | 0.0% | 2.35% | 30.79% | 0.0% | 2.56% | 6.51% |
| End aligned, start falls inside a V4.1 token | 3.25% | 7.93% | 10.63% | 11.48% | 8.04% | 8.19% |
| End falls inside a V4.1 token | 3.55% | 8.83% | 12.22% | 12.79% | 8.74% | 9.12% |
| **Maps to exactly one V4.1 n-gram (first two rows)** | **93.04%** | **79.78%** | **46.19%** | **74.92%** | **79.72%** | **75.49%** |

### Live-decoding rule (re-tokenize the prefix with V4.1 at each Qwen4 token end)

| Outcome | english_chat | code | hindi | medical | structured_prompts | ALL |
|---|---|---|---|---|---|---|
| Last 4 V4.1 tokens equal the full-text tokenization (rows V4.1 was trained on for this text) | 96.46% | 91.19% | 87.82% | 87.25% | 91.28% | 90.9% |
| Last token equal, earlier ones differ | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Boundary equal, tokens differ | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Last V4.1 token is a fragment of a longer full-text token | 3.54% | 8.81% | 12.18% | 12.75% | 8.72% | 9.1% |
| Qwen4 token ends inside a UTF-8 character | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

### Table rows touched

| Measure | english_chat | code | hindi | medical | structured_prompts | ALL |
|---|---|---|---|---|---|---|
| V4.1 rows per V4.1 token (2 layers x 24) | 48 | 48 | 48 | 48 | 48 | 48 |
| Distinct V4.1 rows for the text | 28,191 | 38,176 | 34,368 | 24,560 | 33,023 | 158,318 |
| Distinct Qwen4 PLE rows for the text | 9,303 | 12,288 | 9,200 | 8,560 | 10,567 | 49,918 |
| V4.1 tokens whose compressed id is shared with other tokens | 95.06% | 89.19% | 76.35% | 85.27% | 92.53% | 87.4% |
