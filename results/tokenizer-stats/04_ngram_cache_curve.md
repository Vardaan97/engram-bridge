# corpus: 2576 train files, 48.6 M chars, 14.74 M Qwen4 tokens; held out: 79 files, 752,734 tokens; tokenized in 3 s

| Train tokens | Distinct 2-token contexts | Distinct (context, next) pairs, orders 1-4 | static2 offered | static2 precision | static2 tok/step | backoff4 offered | backoff4 precision | backoff4 tok/step |
|---|---|---|---|---|---|---|---|---|
| 100,000 | 27,765 | 194,727 | 18.03% | 49.04% | 1.097 | 35.4% | 38.05% | 1.155 |
| 300,000 | 64,333 | 486,957 | 26.26% | 47.4% | 1.142 | 44.24% | 40.07% | 1.214 |
| 1,000,000 | 164,795 | 1,435,379 | 29.52% | 55.13% | 1.194 | 47.47% | 48.67% | 1.298 |
| 3,000,000 | 345,579 | 3,520,780 | 32.43% | 59.19% | 1.237 | 53.57% | 54.09% | 1.402 |
| 10,000,000 | 817,590 | 10,091,604 | 33.62% | 64.66% | 1.278 | 57.18% | 60.51% | 1.522 |
| 14,735,830 | 1,056,536 | 13,949,924 | 33.7% | 65.59% | 1.284 | 57.67% | 61.53% | 1.543 |

| Out-of-domain text (cache = full code corpus) | Tokens | static2 offered | static2 precision | static2 tok/step | backoff4 offered | backoff4 precision | backoff4 tok/step |
|---|---|---|---|---|---|---|---|
| english_chat | 649 | 14.79% | 11.46% | 1.017 | 21.42% | 10.07% | 1.022 |
| code | 897 | 21.96% | 44.67% | 1.109 | 42.36% | 38.95% | 1.198 |
| hindi | 632 | 0.0% | 0.0% | 1.0 | 3.64% | 0.0% | 1.0 |
| medical | 612 | 7.03% | 4.65% | 1.003 | 17.65% | 2.78% | 1.005 |
| structured_prompts | 860 | 23.72% | 31.37% | 1.08 | 37.79% | 29.54% | 1.126 |

# done in 9 s
