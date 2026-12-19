"""Row addressing for DeepSeek-V4.1-Flash Engram and Qwen4-35B-A3B PLE, from tokenizer + config only.

Nothing here reads a table. Every constant is rebuilt from the published recipe and then checked
against an independent source (config.json, the GGUF header, or constants quoted in other runtimes).

DeepSeek V4.1 (inference/engram.py in deepseek-ai/DeepSeek-V4.1-Flash-1214, same logic as
src/engram_demo_v1.py CompressedTokenizer + NgramHashMapping but with the release values):
  token id -> compressed id (NFKC, NFD, strip accents, lowercase, whitespace runs -> one space, strip)
  per Engram layer L: multipliers m[0..3] = 2*rng.integers(0, bound, 4) + 1, rng = numpy default_rng(10007*L),
                      bound = (2^63-1) // compressed_vocab // 2
  rolling = c[p]*m0;  for o in 1..3: rolling ^= c[p-o]*m_o;  row[(o-1)*8 + h] = rolling mod prime[L][o-1][h] + offset
  primes: next unused prime above 16,000,000-1, drawn in order layer -> n-gram order -> head.
  look-back that leaves the sequence reads the compressed pad id.

Qwen4 PLE (transformers qwen4_moe, llama.cpp qwen4exp; constants in the GGUF header):
  no token compression; multipliers from splitmix64(seed + 10007*l + GAMMA*(i+1)); heads 0..7 hash the
  2-gram, heads 8..15 the 3-gram; a missing or <|endoftext|> predecessor cuts the window.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

M64 = (1 << 64) - 1
I64_MAX = (1 << 63) - 1


def is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


# ---------------------------------------------------------------- DeepSeek V4.1 Engram

class DSV41Engram:
    def __init__(self, tok_dir: Path, cache: Path | None = None):
        cfg = json.loads((tok_dir / "config.json").read_text())["text_config"]
        self.cfg = cfg
        self.layer_ids = list(cfg["engram_layer_ids"])            # [1, 14]
        self.max_ngram = cfg["engram_max_ngram_size"]             # 4  -> orders 2, 3, 4
        self.n_heads = cfg["engram_n_heads"]                      # 8 per order
        self.head_dim = cfg["engram_head_dim"]                    # 256
        self.n_cols = (self.max_ngram - 1) * self.n_heads         # 24 rows per layer per token
        self.token_map, self.cvocab = self._token_map(tok_dir, cache)
        self.pad = int(self.token_map[cfg["engram_pad_token_id"]])
        self.primes = self._primes(len(self.layer_ids), cfg["engram_vocab_size"])
        self.offsets = [np.cumsum([0] + p[:-1]).tolist() for p in self.primes]      # per layer, local to that layer's table
        self.layer_base = np.cumsum([0] + [sum(p) for p in self.primes][:-1]).tolist()  # GGUF stores the layers back to back
        self.mult = self._multipliers()

    @staticmethod
    def _token_map(tok_dir: Path, cache: Path | None):
        if cache and cache.exists():
            d = json.loads(cache.read_text())
            return np.array(d["map"], dtype=np.int64), d["cvocab"]
        from tokenizers import Regex, Tokenizer, normalizers

        tk = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        if not hasattr(normalizers.Sequence([]), "normalize_str"):
            raise RuntimeError("needs tokenizers < 1.0 (normalize_str); run with the venv022 interpreter")
        sentinel = ""
        norm = normalizers.Sequence([
            normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(), normalizers.Replace(sentinel, " ")])
        n = max(tk.get_vocab(with_added_tokens=True).values()) + 1
        key_to_new: dict[str, int] = {}
        lookup = [0] * n
        for tid in range(n):
            text = tk.decode([tid], skip_special_tokens=False)
            if "�" in text:
                key = tk.id_to_token(tid)
            else:
                s = norm.normalize_str(text)
                key = s if s else text
            lookup[tid] = key_to_new.setdefault(key, len(key_to_new))
        if cache:
            cache.write_text(json.dumps({"map": lookup, "cvocab": len(key_to_new)}))
        return np.array(lookup, dtype=np.int64), len(key_to_new)

    def _primes(self, n_layers: int, base: int) -> list[list[int]]:
        seen: set[int] = set()
        out = []
        for _ in range(n_layers):
            flat = []
            for _ in range(self.max_ngram - 1):
                cur = base - 1
                for _ in range(self.n_heads):
                    cand = cur + 1
                    while not is_prime(cand) or cand in seen:
                        cand += 1
                    cur = cand
                    seen.add(cur)
                    flat.append(cur)
            out.append(flat)
        return out

    def _multipliers(self) -> list[list[int]]:
        bound = max(1, (I64_MAX // self.cvocab) // 2)
        rows = []
        for lid in self.layer_ids:
            rng = np.random.default_rng(10007 * lid)
            v = rng.integers(low=0, high=bound, size=(self.max_ngram,), dtype=np.int64)
            rows.append([int(x) * 2 + 1 for x in v])
        return rows

    def rows(self, ids: list[int]) -> np.ndarray:
        """ids: DeepSeek token ids of one sequence. Returns [T, n_layers, 24] row ids into the concatenated
        (GGUF order) table. Column (o-2)*8 + h is head h of the o-gram ending at that token."""
        c = [int(self.token_map[i]) for i in ids]
        T = len(c)
        out = np.zeros((T, len(self.layer_ids), self.n_cols), dtype=np.int64)
        for p in range(T):
            toks = [c[p - s] if p - s >= 0 else self.pad for s in range(self.max_ngram)]
            for li in range(len(self.layer_ids)):
                m = self.mult[li]
                rolling = toks[0] * m[0]            # < 2^63 by construction, so Python ints match int64
                for o in range(1, self.max_ngram):
                    rolling ^= toks[o] * m[o]
                    for h in range(self.n_heads):
                        col = (o - 1) * self.n_heads + h
                        out[p, li, col] = rolling % self.primes[li][col] + self.offsets[li][col] + self.layer_base[li]
        return out

    def self_check(self) -> dict:
        cfg = self.cfg
        want_mult = [[76632096046245, 4839876093313, 35959672319349, 73987337458391],
                     [67716810739261, 51510806800915, 30921347202721, 82619226485591]]  # quoted in mlx-serve's engram.zig test
        return {
            "compressed_vocab": (self.cvocab, cfg["engram_compressed_vocab_size"], self.cvocab == cfg["engram_compressed_vocab_size"]),
            "rows_per_layer": ([sum(p) for p in self.primes], cfg["engram_num_embeddings"],
                               [sum(p) for p in self.primes] == list(cfg["engram_num_embeddings"])),
            "multipliers": (self.mult, want_mult, self.mult == want_mult),
        }


# ---------------------------------------------------------------- Qwen4 PLE

GAMMA = 0x9E3779B97F4A7C15


def splitmix64(x: int) -> int:
    x = (x + GAMMA) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


class Qwen4PLE:
    """Constants are taken from the GGUF header (out/qwen4-gguf-header.json); the head sizes are also rebuilt
    from the published rule (the (h+1)-th prime above ngram_vocab_size_base - 1) as a check."""

    def __init__(self, header: dict):
        self.mult = [int(x) for x in header["qwen4exp.ple.layer_multipliers"]]
        self.sizes = [int(x) for x in header["qwen4exp.ple.head_vocab_sizes"]]
        self.offsets = [int(x) for x in header["qwen4exp.ple.head_offsets"]]
        self.heads_per_ngram = int(header["qwen4exp.ple.heads_per_ngram"])
        self.ngram = int(header["qwen4exp.ple.ngram_size"])
        self.eos = int(header["qwen4exp.ple.eos_token_id"])
        self.head_dim = int(header["qwen4exp.embedding_length_per_layer_input"])
        self.n_cols = (self.ngram - 1) * self.heads_per_ngram

    def rows(self, ids: list[int]) -> np.ndarray:
        """[T, 16] rows: heads 0..7 from the 2-gram (t[p], t[p-1]), heads 8..15 from the 3-gram."""
        T = len(ids)
        out = np.zeros((T, self.n_cols), dtype=np.int64)
        for p in range(T):
            ctx = []
            cut = False
            for s in range(1, self.ngram):
                if cut or p - s < 0 or ids[p - s] == self.eos:
                    cut = True
                    ctx.append(self.eos)
                else:
                    ctx.append(ids[p - s])
            mixed = (ids[p] * self.mult[0]) & M64
            for o in range(1, self.ngram):
                mixed ^= (ctx[o - 1] * self.mult[o]) & M64
                for h in range(self.heads_per_ngram):
                    col = (o - 1) * self.heads_per_ngram + h
                    out[p, col] = mixed % self.sizes[col] + self.offsets[col]
        return out

    def self_check(self, vocab: int = 248320, base: int = 10_000_000) -> dict:
        sizes, cur = [], base - 1
        for _ in range(self.n_cols):
            cur += 1
            while not is_prime(cur):
                cur += 1
            sizes.append(cur)
        half = (I64_MAX // vocab) // 2
        # config default seed 1234, PLE layer index 0. The published recipe:
        # m_i = 2*(splitmix64(seed + 10007*l + GAMMA*(i+1)) mod half) + 1, where splitmix64 adds GAMMA once more
        # before mixing (checked: this reproduces the three multipliers in the GGUF header).
        mult = [2 * (splitmix64((1234 + GAMMA * (i + 1)) & M64) % half) + 1 for i in range(self.ngram)]
        return {
            "head_sizes": (sizes == self.sizes),
            "offsets_cumulative": (list(np.cumsum([0] + self.sizes[:-1])) == self.offsets),
            "multipliers_rebuilt": (mult, self.mult, mult == self.mult),
            "rows_used": self.offsets[-1] + self.sizes[-1],
        }
