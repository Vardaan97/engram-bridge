#!/usr/bin/env python3
"""Boundary alignment for other backbone/donor pairs, same method as 02_sidecar_align.py.

"backbone" = the model that would receive rows; "donor" = the model whose n-gram table would be read.
Donor orders: DeepSeek V4.1 Engram 2..4-grams, Hy4-flash Engram 2..3-grams, Qwen4 PLE 2..3-grams.
Run: python -I tools/tokenizer-stats/03_pairs.py   (writes out/03_pairs.json, prints Markdown)
"""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_common as C  # noqa: E402

spec = importlib.util.spec_from_file_location("sidecar", Path(__file__).resolve().parent / "02_sidecar_align.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def main():
    toks = {"Qwen4": C.load_qwen4(), "V4.1": C.load_dsv41(), "Hy4": C.load_hy4(), "Mistral5Nano": C.load_mistral5(),
            "Inkling2Mini": C.load_inkling2(), "Gemma4": C.GemmaTok()}
    samples = C.load_samples()
    enc = {n: {s: t.spans(x) for s, x in samples.items()} for n, t in toks.items()}
    pairs = [("Qwen4", "V4.1", 4), ("Qwen4", "Hy4", 3), ("V4.1", "Qwen4", 3), ("Hy4", "Qwen4", 3), ("Mistral5Nano", "Qwen4", 3),
             ("Inkling2Mini", "Qwen4", 3), ("Gemma4", "Qwen4", 3), ("Mistral5Nano", "V4.1", 4), ("Hy4", "V4.1", 4), ("V4.1", "Hy4", 3)]
    out = {}
    print("| Backbone (receives rows) | Donor table | Donor orders | Backbone token end = donor token end | Backbone token = one donor token | Backbone 2-grams = one donor n-gram | Backbone 3-grams = one donor n-gram | Worst sample (token end match) |")
    print("|---|---|---|---|---|---|---|---|")
    for a, b, order in pairs:
        tot = Counter()
        worst = (101.0, "")
        for s in samples:
            a_ends, b_ends = enc[a][s][1], enc[b][s][1]
            st = S.position_stats(a_ends, b_ends)
            tot["positions"] += st["positions"]
            tot["end_exact"] += st["end_exact"]
            tot["same_token"] += st["same_token"]
            p = S.pct(st["end_exact"], st["positions"])
            if p < worst[0]:
                worst = (p, s)
            for n in (2, 3):
                cls = S.classify_ngrams(a_ends, b_ends, n, order)
                tot[f"g{n}"] += sum(cls.values())
                tot[f"g{n}_clean"] += cls.get("identical_tokens", 0) + cls.get("one_b_ngram_other_split", 0)
                tot[f"g{n}_ident"] += cls.get("identical_tokens", 0)
        r = {"end_exact_pct": S.pct(tot["end_exact"], tot["positions"]), "same_token_pct": S.pct(tot["same_token"], tot["positions"]),
             "bigram_one_donor_ngram_pct": S.pct(tot["g2_clean"], tot["g2"]), "trigram_one_donor_ngram_pct": S.pct(tot["g3_clean"], tot["g3"]),
             "bigram_identical_pct": S.pct(tot["g2_ident"], tot["g2"]), "trigram_identical_pct": S.pct(tot["g3_ident"], tot["g3"]),
             "worst_sample": worst}
        out[f"{a}<-{b}"] = r
        print(f"| {a} | {b} | 2..{order} | {r['end_exact_pct']}% | {r['same_token_pct']}% | {r['bigram_one_donor_ngram_pct']}% (identical {r['bigram_identical_pct']}%) | "
              f"{r['trigram_one_donor_ngram_pct']}% (identical {r['trigram_identical_pct']}%) | {worst[1]} {worst[0]}% |")
    (C.ROOT / "out" / "03_pairs.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
