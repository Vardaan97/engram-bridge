# Tokeniser statistics

Raw outputs of the scripts in [`tools/tokenizer-stats/`](../../tools/tokenizer-stats/).

- `01_vocab_stats.md`: vocabulary overlap and tokens per character.
- `02_sidecar_align.md`: how Qwen4 token boundaries line up with DeepSeek token boundaries.
- `04_ngram_cache_curve.md`: an n-gram lookup cache built from public code, scored on held-out code and on short out-of-domain samples.
- `vocab-id-overlap.txt`: base vocabulary sizes (Qwen4, DeepSeek), the number of token strings in both, and how many of those share a numeric ID.

The per-class samples (`english_chat`, `code`, `hindi`, `medical`, `structured_prompts`) are short synthetic texts written for this measurement. They are not released, so these tables cannot be regenerated exactly; treat them as a first estimate. The code-cache rows use public CPython source.
