#!/usr/bin/env python3
"""How far does a prebuilt, model-free n-gram -> next-token cache get on Qwen4 tokens? (CPU only)

Builds next-token count tables over Qwen4 token ids from a public local code corpus (llama.cpp sources and the
Python standard library), for growing corpus sizes, and scores them on held-out files and on the five sample texts.

Two drafters are scored, both using llama.cpp's "lax" acceptance rule for a context
(at least 2 observations and the top token holding at least 50% of them, common/ngram-cache.cpp):
  static2  : context = last 2 tokens only (what llama.cpp's --lookup-cache-static keys on, LLAMA_NGRAM_STATIC = 2)
  backoff4 : longest of the last 4, 3, 2, 1 tokens that passes the rule

Reported per corpus size:
  offered   : share of positions where the cache proposes a token
  precision : share of proposals equal to the real next token
  tok/step  : tokens produced per target forward pass if drafts of up to 8 tokens are verified in one pass
              (1.0 = no gain). This is measured against human-written text, NOT against Qwen4's own output.

Run: python -I tools/tokenizer-stats/04_ngram_cache_curve.py   (about 2 minutes, < 6 GB RAM)
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_common as C  # noqa: E402

LLAMA = Path(os.environ.get("LLAMA_SRC", str(Path.home() / "src/llama.cpp-master")))
import sysconfig
PYLIB = Path(os.environ.get("PY_STDLIB", sysconfig.get_path("stdlib")))
EXT = {".cpp", ".h", ".hpp", ".c", ".py", ".md"}
SEP = 248044          # <|endoftext|> between files
NEXT_BITS = 18        # 248,320 < 2^18
MIN_N, MIN_SHARE = 2, 0.5
MAX_DRAFT = 8


def files():
    out = []
    for root, skip in ((LLAMA, ("build", ".git")), (PYLIB, ("site-packages", "test", "__pycache__"))):
        for p in root.rglob("*"):
            if p.suffix in EXT and p.is_file() and not any(s in p.parts for s in skip) and p.stat().st_size < 400_000:
                out.append(p)
    out.sort()
    random.Random(1218).shuffle(out)
    return out


def encode_files(tok, paths):
    texts = []
    for p in paths:
        try:
            texts.append(p.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            pass
    ids = []
    B = 256
    for i in range(0, len(texts), B):
        for e in tok.tk.encode_batch(texts[i:i + B], add_special_tokens=False):
            ids.extend(e.ids)
            ids.append(SEP)
    return np.array(ids, dtype=np.uint64), sum(len(t) for t in texts)


def ctx_hash(ids, k):
    """46-bit hash of the k tokens before each position i (defined for i >= k)."""
    h = np.zeros(len(ids) - k, dtype=np.uint64)
    for j in range(k):
        t = ids[j: len(ids) - k + j]
        h = (h ^ (t + np.uint64(0x9E3779B97F4A7C15))) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(29)
    return h >> np.uint64(64 - 46)


def build(ids, k):
    """Sorted context keys with (total count, top next token, top count)."""
    h = ctx_hash(ids, k)
    nxt = ids[k:]
    pair = (h << np.uint64(NEXT_BITS)) | nxt
    up, cnt = np.unique(pair, return_counts=True)
    key = up >> np.uint64(NEXT_BITS)
    gk, start = np.unique(key, return_index=True)
    total = np.add.reduceat(cnt, start)
    top = np.maximum.reduceat(cnt, start)
    # argmax next token per group: order pairs by (key, count) and take each group's last entry
    order = np.lexsort((cnt, key))
    last = np.r_[start[1:], len(key)] - 1
    top_next = (up[order][last] & np.uint64((1 << NEXT_BITS) - 1))
    return gk, total, top, top_next, len(up)


def propose(table, ids, k):
    """For positions i >= k of `ids`: (offered mask, proposed token) aligned to ids[k:]."""
    gk, total, top, top_next, _ = table
    h = ctx_hash(ids, k)
    j = np.searchsorted(gk, h)
    j[j >= len(gk)] = 0
    found = gk[j] == h
    ok = found & (total[j] >= MIN_N) & (top[j] >= MIN_SHARE * total[j])
    return ok, top_next[j]


def score(tables, test, mode):
    n = len(test)
    offered = np.zeros(n, dtype=bool)
    guess = np.zeros(n, dtype=np.uint64)
    orders = [2] if mode == "static2" else [4, 3, 2, 1]
    for k in orders:
        ok, prop = propose(tables[k], test, k)
        tgt = np.zeros(n, dtype=bool)
        tgt[k:] = ok
        take = tgt & ~offered
        g = np.zeros(n, dtype=np.uint64)
        g[k:] = prop
        guess[take] = g[take]
        offered |= take
    hit = offered & (guess == test)
    hit[test == SEP] = False
    # walk: each step verifies up to MAX_DRAFT drafted tokens and always yields one token from the target itself
    steps, i = 0, 0
    hl = hit.tolist()
    while i < n:
        run = 0
        # the token at i comes from the target; drafts are the tokens after it
        while run < MAX_DRAFT and i + 1 + run < n and hl[i + 1 + run]:
            run += 1
        i += run + 1
        steps += 1
    return {"offered_pct": round(100 * offered.mean(), 2), "precision_pct": round(100 * hit.sum() / max(1, offered.sum()), 2),
            "tokens_per_step": round(n / steps, 3)}


def main():
    t0 = time.time()
    tok = C.load_qwen4()
    paths = files()
    n_test = max(1, len(paths) * 3 // 100)
    test_ids, test_chars = encode_files(tok, paths[:n_test])
    train_ids, train_chars = encode_files(tok, paths[n_test:])
    samples = C.load_samples()
    sample_ids = {s: np.array(tok.encode(x), dtype=np.uint64) for s, x in samples.items()}
    print(f"# corpus: {len(paths) - n_test} train files, {train_chars / 1e6:.1f} M chars, {len(train_ids) / 1e6:.2f} M Qwen4 tokens; "
          f"held out: {n_test} files, {len(test_ids):,} tokens; tokenized in {time.time() - t0:.0f} s")
    sizes = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, len(train_ids)]
    sizes = sorted({min(s, len(train_ids)) for s in sizes})
    res = {"train_tokens_total": int(len(train_ids)), "test_tokens": int(len(test_ids)), "rows": []}
    print("\n| Train tokens | Distinct 2-token contexts | Distinct (context, next) pairs, orders 1-4 | static2 offered | static2 precision | static2 tok/step | backoff4 offered | backoff4 precision | backoff4 tok/step |")
    print("|---|---|---|---|---|---|---|---|---|")
    last_tables = None
    for s in sizes:
        tr = train_ids[:s]
        tables = {k: build(tr, k) for k in (1, 2, 3, 4)}
        a = score(tables, test_ids, "static2")
        b = score(tables, test_ids, "backoff4")
        pairs = sum(tables[k][4] for k in (1, 2, 3, 4))
        res["rows"].append({"train_tokens": int(s), "ctx2": int(len(tables[2][0])), "pairs_1to4": int(pairs), "static2": a, "backoff4": b})
        print(f"| {s:,} | {len(tables[2][0]):,} | {pairs:,} | {a['offered_pct']}% | {a['precision_pct']}% | {a['tokens_per_step']} | "
              f"{b['offered_pct']}% | {b['precision_pct']}% | {b['tokens_per_step']} |")
        last_tables = tables
    print("\n| Out-of-domain text (cache = full code corpus) | Tokens | static2 offered | static2 precision | static2 tok/step | backoff4 offered | backoff4 precision | backoff4 tok/step |")
    print("|---|---|---|---|---|---|---|---|")
    res["samples"] = {}
    for sname, ids in sample_ids.items():
        a = score(last_tables, ids, "static2")
        b = score(last_tables, ids, "backoff4")
        res["samples"][sname] = {"static2": a, "backoff4": b, "tokens": int(len(ids))}
        print(f"| {sname} | {len(ids):,} | {a['offered_pct']}% | {a['precision_pct']}% | {a['tokens_per_step']} | {b['offered_pct']}% | {b['precision_pct']}% | {b['tokens_per_step']} |")
    (C.ROOT / "out" / "04_ngram_cache_curve.json").write_text(json.dumps(res, indent=1))
    print(f"\n# done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
