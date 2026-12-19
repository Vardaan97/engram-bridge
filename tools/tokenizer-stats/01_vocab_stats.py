#!/usr/bin/env python3
"""Vocabulary sizes, exact byte-string vocab overlap and tokens/char for six tokenizers.

Run:  <venv>/bin/python -I tools/tokenizer-stats/01_vocab_stats.py   (writes out/01_vocab_stats.json and prints Markdown)
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_common as C  # noqa: E402


def main():
    toks = {
        "Qwen4-35B-A3B": C.load_qwen4(),
        "DeepSeek-V4.1-Flash": C.load_dsv41(),
        "Hy4-flash": C.load_hy4(),
        "Mistral 5 Nano": C.load_mistral5(),
        "Inkling 2 Mini": C.load_inkling2(),
        "Gemma 4 12B": C.GemmaTok(),
    }
    samples = C.load_samples()
    res = {"vocab": {}, "overlap": {}, "samples": {}, "weighted": {}}

    vb = {}
    for n, t in toks.items():
        vb[n] = t.vocab_bytes()
        lens = [len(b) for b in vb[n]]
        res["vocab"][n] = {
            "ids_total": t.n_vocab,
            "special_or_added": len(t.special_ids),
            "distinct_byte_strings": len(vb[n]),
            "mean_token_bytes": round(sum(lens) / len(lens), 2),
        }

    names = list(toks)
    for a in names:
        for b in names:
            if a == b:
                continue
            inter = len(vb[a].keys() & vb[b].keys())
            res["overlap"][f"{a}|{b}"] = {"shared": inter, "pct_of_a": round(100 * inter / len(vb[a]), 2)}

    # encode every sample with every tokenizer
    enc = {n: {} for n in names}
    for sname, text in samples.items():
        nbytes, nchars = len(text.encode()), len(text)
        row = {"chars": nchars, "bytes": nbytes}
        for n, t in toks.items():
            ids, ends = t.spans(text)
            enc[n][sname] = (ids, ends)
            row[n] = {"tokens": len(ids), "tok_per_char": round(len(ids) / nchars, 4), "chars_per_tok": round(nchars / len(ids), 3)}
        res["samples"][sname] = row
    tot_chars = sum(len(t) for t in samples.values())
    res["samples"]["ALL"] = {"chars": tot_chars, "bytes": sum(len(t.encode()) for t in samples.values())}
    for n in names:
        nt = sum(len(enc[n][s][0]) for s in samples)
        res["samples"]["ALL"][n] = {"tokens": nt, "tok_per_char": round(nt / tot_chars, 4), "chars_per_tok": round(tot_chars / nt, 3)}

    # usage-weighted overlap: share of Qwen4 token occurrences in the sample whose byte string is a token of B
    q = "Qwen4-35B-A3B"
    for b in names:
        if b == q:
            continue
        per = {}
        tot_hit = tot = 0
        for sname in samples:
            ids = enc[q][sname][0]
            cnt = Counter(ids)
            hit = sum(c for i, c in cnt.items() if toks[q].token_bytes(i) in vb[b])
            per[sname] = round(100 * hit / len(ids), 2)
            tot_hit += hit
            tot += len(ids)
        per["ALL"] = round(100 * tot_hit / tot, 2)
        res["weighted"][b] = per

    out = C.ROOT / "out" / "01_vocab_stats.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))

    print("### Vocabulary\n")
    print("| Tokenizer | Ids (total) | Special/added | Distinct byte strings | Mean token length (bytes) |")
    print("|---|---|---|---|---|")
    for n in names:
        v = res["vocab"][n]
        print(f"| {n} | {v['ids_total']:,} | {v['special_or_added']:,} | {v['distinct_byte_strings']:,} | {v['mean_token_bytes']} |")
    print("\n### Exact byte-string overlap (row's vocabulary found in column's, % of row)\n")
    print("| | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for a in names:
        cells = []
        for b in names:
            if a == b:
                cells.append("–")
            else:
                o = res["overlap"][f"{a}|{b}"]
                cells.append(f"{o['shared']:,} ({o['pct_of_a']}%)")
        print(f"| {a} | " + " | ".join(cells) + " |")
    print("\n### Tokens per character\n")
    print("| Sample | Chars | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for s in list(samples) + ["ALL"]:
        r = res["samples"][s]
        print(f"| {s} | {r['chars']:,} | " + " | ".join(f"{r[n]['tokens']:,} ({r[n]['tok_per_char']:.3f})" for n in names) + " |")
    print("\n### Share of Qwen4 token occurrences whose byte string is also one token of the other vocabulary (%)\n")
    others = [n for n in names if n != q]
    print("| Sample | " + " | ".join(others) + " |")
    print("|---|" + "---|" * len(others))
    for s in list(samples) + ["ALL"]:
        print(f"| {s} | " + " | ".join(str(res["weighted"][b][s]) for b in others) + " |")


if __name__ == "__main__":
    main()
