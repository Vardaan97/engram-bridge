#!/usr/bin/env python3
"""Sidecar addressing prototype: text -> Qwen4 tokens + DeepSeek-V4.1 tokens -> V4.1 Engram rows per Qwen4 position.

For a text it
  1. tokenizes with Qwen4 and with DeepSeek V4.1 (byte offsets for both),
  2. computes the V4.1 Engram rows (2 layers x 24 rows per V4.1 token) and the Qwen4 PLE rows (16 per Qwen4 token),
  3. maps every Qwen4 position to V4.1 rows by byte offset, under two policies:
       exact   : rows only where a V4.1 token ends at the same byte as the Qwen4 token (else: no rows)
       prefix  : re-tokenize the text up to the Qwen4 token's end with V4.1 and take the last token's rows.
                 This is what a live decoder can do (it never sees future bytes); always defined.
  4. reports alignment statistics.

Usage:
  python -I tools/tokenizer-stats/02_sidecar_align.py                 # the five sample texts, Markdown + out/02_sidecar_align.json
  python -I tools/tokenizer-stats/02_sidecar_align.py --text FILE     # any UTF-8 text
  python -I tools/tokenizer-stats/02_sidecar_align.py --demo "Only Alexander the Great could tame the horse Bucephalus."
Needs tokenizers < 1.0 (the reference's normalize_str) for the first run; the token map is cached afterwards.
"""
import argparse
import bisect
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engram_addr as E  # noqa: E402
import tp_common as C  # noqa: E402


def starts_of(ends):
    return [0] + ends[:-1]


def classify_ngrams(a_ends, b_ends, n, b_max_order):
    """For every Qwen4 n-gram (tokens p-n+1..p) say how it sits on the V4.1 token grid."""
    a_starts = starts_of(a_ends)
    b_bound = {0, *b_ends}
    out = Counter()
    for p in range(n - 1, len(a_ends)):
        S, Eb = a_starts[p - n + 1], a_ends[p]
        if Eb not in b_bound:
            out["end_inside_b_token"] += 1
            continue
        if S not in b_bound:
            out["start_inside_b_token"] += 1
            continue
        # number of V4.1 tokens in [S, Eb)
        k = bisect.bisect_right(b_ends, Eb) - bisect.bisect_right(b_ends, S)
        inner_same = all(a_ends[q] in b_bound for q in range(p - n + 1, p))
        if k == n and inner_same:
            out["identical_tokens"] += 1
        elif 2 <= k <= b_max_order:
            out["one_b_ngram_other_split"] += 1
        elif k == 1:
            out["one_b_token"] += 1
        else:
            out["longer_than_b_max_order"] += 1
    return out


def position_stats(a_ends, b_ends):
    a_starts = starts_of(a_ends)
    b_bound = {0, *b_ends}
    b_tok = {(s, e) for s, e in zip(starts_of(b_ends), b_ends)}
    n = len(a_ends)
    end_exact = sum(e in b_bound for e in a_ends)
    same_tok = sum((s, e) in b_tok for s, e in zip(a_starts, a_ends))
    # lag: bytes between the Qwen4 token end and the last V4.1 token end at or before it
    lags = []
    for e in a_ends:
        j = bisect.bisect_right(b_ends, e) - 1
        lags.append(e - (b_ends[j] if j >= 0 else 0))
    return {"positions": n, "end_exact": end_exact, "same_token": same_tok,
            "mean_lag_bytes_when_inexact": round(sum(lags) / max(1, sum(l > 0 for l in lags)), 2),
            "max_lag_bytes": max(lags)}


def prefix_policy(text, a_ends, b_tok, b_ids, b_ends, order):
    """Live-decoding rule: V4.1-tokenize the bytes up to each Qwen4 token end. Compare the last `order` tokens
    with the full-text V4.1 tokenization (what V4.1 itself would have seen for this text)."""
    raw = text.encode("utf-8")
    idx_of_end = {e: j for j, e in enumerate(b_ends)}
    res = Counter()
    per_pos = []
    for e in a_ends:
        try:
            prefix = raw[:e].decode("utf-8")
        except UnicodeDecodeError:
            res["qwen_token_ends_inside_a_character"] += 1
            per_pos.append(None)
            continue
        p_ids = b_tok.encode(prefix)
        per_pos.append(p_ids[-order:])
        j = idx_of_end.get(e)
        if j is None:
            res["tail_is_partial_token"] += 1          # the last V4.1 token is a fragment of a longer full-text token
            continue
        full_tail = b_ids[max(0, j - order + 1): j + 1]
        if p_ids[-len(full_tail):] == full_tail and len(p_ids) >= len(full_tail):
            res["tail_equals_full_text"] += 1
        elif p_ids[-1:] == full_tail[-1:]:
            res["last_token_equal_history_differs"] += 1
        else:
            res["boundary_equal_tokens_differ"] += 1
    return res, per_pos


def pct(a, b):
    return round(100.0 * a / b, 2) if b else 0.0


def run(texts: dict[str, str], demo: bool = False):
    qtok, dtok = C.load_qwen4(), C.load_dsv41()
    eng = E.DSV41Engram(C.DSV41_DIR, cache=C.ROOT / "out" / "dsv41-compressed-token-map.json")
    ple = E.Qwen4PLE(json.loads((C.ROOT / "out" / "qwen4-gguf-header.json").read_text()))
    checks = {"dsv41": {k: bool(v[-1]) for k, v in eng.self_check().items()},
              "qwen4": {k: (bool(v[-1]) if isinstance(v, tuple) else v) for k, v in ple.self_check().items()}}
    res = {"self_checks": checks, "samples": {}}
    total = Counter()
    for name, text in texts.items():
        q_ids, q_ends = qtok.spans(text)
        d_ids, d_ends = dtok.spans(text)
        d_rows = eng.rows(d_ids)              # [Td, 2, 24]
        q_rows = ple.rows(q_ids)              # [Tq, 16]
        st = position_stats(q_ends, d_ends)
        st["dsv41_tokens"] = len(d_ids)
        st["bytes"] = len(text.encode())
        for n in (2, 3):
            cls = classify_ngrams(q_ends, d_ends, n, eng.max_ngram)
            st[f"qwen{n}gram"] = dict(cls)
            st[f"qwen{n}gram_total"] = sum(cls.values())
        pp, per_pos = prefix_policy(text, q_ends, dtok, d_ids, d_ends, eng.max_ngram)
        st["prefix_policy"] = dict(pp)
        # compression: V4.1 tokens whose compressed class holds more than one token id (case / space / accent folded)
        cls_size = Counter(int(x) for x in eng.token_map)
        st["dsv41_tokens_in_shared_class"] = sum(cls_size[int(eng.token_map[i])] > 1 for i in d_ids)
        # distinct rows touched (how many table rows this text needs), per V4.1 token and per Qwen4 token
        st["dsv41_rows_per_token"] = int(d_rows.shape[1] * d_rows.shape[2])
        st["dsv41_distinct_rows"] = int(len(set(d_rows.reshape(-1).tolist())))
        st["qwen4_distinct_rows"] = int(len(set(q_rows.reshape(-1).tolist())))
        res["samples"][name] = st
        for k, v in st.items():
            if isinstance(v, int):
                total[k] += v
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    total[f"{k}.{kk}"] += vv

        if demo:
            idx_of_end = {e: j for j, e in enumerate(d_ends)}
            raw = text.encode()
            q_starts = starts_of(q_ends)
            print(f"\n{'pos':>3} {'qwen4 token':<16} {'bytes':<9} {'policy':<7} {'V4.1 tail (<=4 tokens)':<44} rows L1 [2g h0, 3g h0, 4g h0] | L14 [2g h0] | Qwen4 PLE [2g h0, 3g h0]")
            for p, (s, e) in enumerate(zip(q_starts, q_ends)):
                j = idx_of_end.get(e)
                if j is not None:
                    tail = d_ids[max(0, j - 3): j + 1]
                    r = d_rows[j]
                    pol = "exact"
                else:
                    tail = per_pos[p] or []
                    r = eng.rows(dtok.encode(raw[:e].decode("utf-8", errors="ignore")))[-1]
                    pol = "prefix"
                tail_s = "|".join(dtok.token_bytes(t).decode("utf-8", errors="replace") for t in tail)
                print(f"{p:>3} {raw[s:e].decode('utf-8', errors='replace')!r:<16} {f'{s}-{e}':<9} {pol:<7} {tail_s!r:<44} "
                      f"[{r[0][0]}, {r[0][8]}, {r[0][16]}] | [{r[1][0]}] | [{q_rows[p][0]}, {q_rows[p][8]}]")
    res["ALL"] = dict(total)
    return res


def markdown(res):
    S = res["samples"]
    names = list(S)
    T = res["ALL"]

    def row(label, f):
        cells = [f(S[n]) for n in names]
        return f"| {label} | " + " | ".join(cells) + " |"

    print("### Qwen4 positions on the V4.1 token grid\n")
    print("| Measure | " + " | ".join(names) + " | ALL |")
    print("|---|" + "---|" * (len(names) + 1))
    print(row("Qwen4 tokens", lambda s: f"{s['positions']:,}") + f" {T['positions']:,} |")
    print(row("V4.1 tokens", lambda s: f"{s['dsv41_tokens']:,}") + f" {T['dsv41_tokens']:,} |")
    print(row("Qwen4 token end = a V4.1 token end", lambda s: f"{pct(s['end_exact'], s['positions'])}%") + f" {pct(T['end_exact'], T['positions'])}% |")
    print(row("Qwen4 token = exactly one V4.1 token", lambda s: f"{pct(s['same_token'], s['positions'])}%") + f" {pct(T['same_token'], T['positions'])}% |")
    print(row("No V4.1 token ends there (no clean n-gram)", lambda s: f"{pct(s['positions'] - s['end_exact'], s['positions'])}%") + f" {pct(T['positions'] - T['end_exact'], T['positions'])}% |")
    for n in (2, 3):
        tot = f"qwen{n}gram_total"
        print(f"\n### Qwen4 {n}-grams against V4.1 n-grams (V4.1 has rows for 2-, 3- and 4-grams)\n")
        print("| Class | " + " | ".join(names) + " | ALL |")
        print("|---|" + "---|" * (len(names) + 1))
        labels = [("identical_tokens", f"Same {n} tokens in both tokenizers"),
                  ("one_b_ngram_other_split", "Same bytes, split differently, still one V4.1 2/3/4-gram"),
                  ("one_b_token", "Same bytes are ONE V4.1 token (no V4.1 row keyed on it alone)"),
                  ("longer_than_b_max_order", "Same bytes need 5+ V4.1 tokens"),
                  ("start_inside_b_token", "End aligned, start falls inside a V4.1 token"),
                  ("end_inside_b_token", "End falls inside a V4.1 token")]
        for key, lab in labels:
            print(row(lab, lambda s, key=key: f"{pct(s[f'qwen{n}gram'].get(key, 0), s[tot])}%") + f" {pct(T.get(f'qwen{n}gram.{key}', 0), T[tot])}% |")
        clean = lambda s: s[f"qwen{n}gram"].get("identical_tokens", 0) + s[f"qwen{n}gram"].get("one_b_ngram_other_split", 0)
        allc = T.get(f"qwen{n}gram.identical_tokens", 0) + T.get(f"qwen{n}gram.one_b_ngram_other_split", 0)
        print(row("**Maps to exactly one V4.1 n-gram (first two rows)**", lambda s: f"**{pct(clean(s), s[tot])}%**") + f" **{pct(allc, T[tot])}%** |")
    print("\n### Live-decoding rule (re-tokenize the prefix with V4.1 at each Qwen4 token end)\n")
    print("| Outcome | " + " | ".join(names) + " | ALL |")
    print("|---|" + "---|" * (len(names) + 1))
    labels = [("tail_equals_full_text", "Last 4 V4.1 tokens equal the full-text tokenization (rows V4.1 was trained on for this text)"),
              ("last_token_equal_history_differs", "Last token equal, earlier ones differ"),
              ("boundary_equal_tokens_differ", "Boundary equal, tokens differ"),
              ("tail_is_partial_token", "Last V4.1 token is a fragment of a longer full-text token"),
              ("qwen_token_ends_inside_a_character", "Qwen4 token ends inside a UTF-8 character")]
    for key, lab in labels:
        print(row(lab, lambda s, key=key: f"{pct(s['prefix_policy'].get(key, 0), s['positions'])}%") + f" {pct(T.get(f'prefix_policy.{key}', 0), T['positions'])}% |")
    print("\n### Table rows touched\n")
    print("| Measure | " + " | ".join(names) + " | ALL |")
    print("|---|" + "---|" * (len(names) + 1))
    print(row("V4.1 rows per V4.1 token (2 layers x 24)", lambda s: str(s["dsv41_rows_per_token"])) + " 48 |")
    print(row("Distinct V4.1 rows for the text", lambda s: f"{s['dsv41_distinct_rows']:,}") + f" {T['dsv41_distinct_rows']:,} |")
    print(row("Distinct Qwen4 PLE rows for the text", lambda s: f"{s['qwen4_distinct_rows']:,}") + f" {T['qwen4_distinct_rows']:,} |")
    print(row("V4.1 tokens whose compressed id is shared with other tokens", lambda s: f"{pct(s['dsv41_tokens_in_shared_class'], s['dsv41_tokens'])}%") + f" {pct(T['dsv41_tokens_in_shared_class'], T['dsv41_tokens'])}% |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="append", help="UTF-8 text file (repeatable)")
    ap.add_argument("--demo", help="a string: print the per-position mapping")
    args = ap.parse_args()
    if args.demo:
        run({"demo": args.demo}, demo=True)
        return
    texts = {Path(p).stem: Path(p).read_text(encoding="utf-8") for p in args.text} if args.text else C.load_samples()
    res = run(texts)
    (C.ROOT / "out" / "02_sidecar_align.json").write_text(json.dumps(res, indent=1))
    print("self-checks:", json.dumps(res["self_checks"]))
    markdown(res)


if __name__ == "__main__":
    main()
