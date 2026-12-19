"""Shared loaders for the tokenizer-port measurements (CPU only, tokenizer files only).

Every tokenizer is wrapped as a `Tok` with:
  encode(text) -> list[int]            (no BOS/EOS, special-token strings in the text are matched)
  token_bytes(id) -> bytes             (the exact UTF-8 bytes that token stands for)
  spans(text) -> (ids, ends)           ends[i] = byte offset just after token i; checked against the text

Byte offsets are used everywhere (not character offsets) because byte-level BPE tokens can split a
multi-byte character, and bytes are the only unit all five tokenizers share.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(os.environ.get("QWEN4_TOK_DIR", str(ROOT / "tok" / "qwen4")))
DSV41_DIR = ROOT / "tok" / "dsv41"
HY4_DIR = ROOT / "tok" / "hy4flash"
TEKKEN = ROOT / "tok" / "mistral5nano" / "tekken.json"
INKLING_TOK = ROOT / "out" / "inkling2mini-gguf-tok.json"   # written by gguf_header.py --tokens
GEMMA_TOK = ROOT / "out" / "gemma4-12b-gguf-tok.json"
GEMMA_GGUF = Path(os.environ.get("GEMMA4_GGUF", str(Path.home() / "models/gemma-4-12B/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf")))
LLAMA_TOKENIZE = os.environ.get("LLAMA_TOKENIZE", "llama-tokenize")
SAMPLES = Path(__file__).resolve().parent / "samples"
SAMPLE_NAMES = ["english_chat", "code", "hindi", "medical", "prompts"]


def _bytelevel_decoder() -> dict[str, int]:
    """GPT-2 bytes_to_unicode, inverted: printable stand-in char -> byte value."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BL = _bytelevel_decoder()


class Tok:
    name = "?"
    n_vocab = 0
    special_ids: set[int] = set()

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def token_bytes(self, i: int) -> bytes:
        raise NotImplementedError

    def spans(self, text: str) -> tuple[list[int], list[int]]:
        ids = self.encode(text)
        ends, pos = [], 0
        for i in ids:
            pos += len(self.token_bytes(i))
            ends.append(pos)
        raw = text.encode("utf-8")
        got = b"".join(self.token_bytes(i) for i in ids)
        if got != raw:
            raise ValueError(f"{self.name}: tokens do not reproduce the text ({len(got)} vs {len(raw)} bytes)")
        return ids, ends

    def vocab_bytes(self) -> dict[bytes, int]:
        """Byte string -> id for every non-special token (first id wins on duplicates)."""
        out: dict[bytes, int] = {}
        for i in range(self.n_vocab):
            if i in self.special_ids:
                continue
            try:
                b = self.token_bytes(i)
            except KeyError:
                continue
            if b and b not in out:
                out[b] = i
        return out


class HFTok(Tok):
    """A tokenizers-library tokenizer.json with a ByteLevel BPE model."""

    def __init__(self, name: str, directory: Path):
        from tokenizers import Tokenizer

        self.name = name
        self.dir = Path(directory)
        self.tk = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        if hasattr(self.tk, "compile"):  # tokenizers >= 1.0 splits the editable and the compiled tokenizer
            self.tk = self.tk.compile()
        # highest id + 1: added tokens can sit on ids the base vocabulary already has
        self.n_vocab = max(self.tk.get_vocab(with_added_tokens=True).values()) + 1
        with open(self.dir / "tokenizer.json") as f:
            j = json.load(f)
        self.added = {a["id"]: a["content"] for a in j["added_tokens"]}
        self.special_ids = set(self.added)
        self._cache: dict[int, bytes] = {}

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def token_bytes(self, i: int) -> bytes:
        b = self._cache.get(i)
        if b is None:
            if i in self.added:
                b = self.added[i].encode("utf-8")
            else:
                s = self.tk.id_to_token(i)
                if s is None:
                    raise KeyError(i)
                b = bytes(_BL[c] for c in s)
            self._cache[i] = b
        return b


class TiktokenTok(Tok):
    """tiktoken-style rank BPE built from a bytes->rank table and a split regex."""

    def __init__(self, name: str, ranks: dict[bytes, int], pat: str, specials: dict[str, int], n_vocab: int):
        import tiktoken

        self.name = name
        self.enc = tiktoken.Encoding(name=name, pat_str=pat, mergeable_ranks=ranks, special_tokens=specials)
        self.n_vocab = n_vocab
        self.special_ids = set(specials.values())
        self._by_id = {r: b for b, r in ranks.items()}
        self._by_id.update({i: s.encode("utf-8") for s, i in specials.items()})

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(text, allowed_special="all")

    def token_bytes(self, i: int) -> bytes:
        return self._by_id[i]


def load_mistral5() -> Tok:
    """Mistral tekken v15: ranks are the token ids minus the 1,000 special slots at the front."""
    with open(TEKKEN) as f:
        t = json.load(f)
    n_special = t["config"]["default_num_special_tokens"]
    ranks = {base64.b64decode(v["token_bytes"]): v["rank"] + n_special for v in t["vocab"]}
    # special tokens are control ids that never come from user text, so none are registered for matching
    tok = TiktokenTok("mistral5-nano(tekken v15)", ranks, t["config"]["pattern"], {}, t["config"]["default_vocab_size"])
    tok.special_ids = set(range(n_special))
    return tok


O200K_PAT = "|".join([
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"\p{N}{1,3}", r" ?[^\s\p{L}\p{N}]+[\r\n/]*", r"\s*[\r\n]+", r"\s+(?!\S)", r"\s+"])


def load_inkling2() -> Tok:
    """Inkling 2 Mini from the GGUF header: gpt2-type vocab, pre-tokenizer 'inkling2' = llama.cpp's GPT4O
    regex with ignore_merges (llama-vocab.cpp), i.e. an o200k-style rank BPE."""
    with open(INKLING_TOK) as f:
        g = json.load(f)
    toks, types = g["tokenizer.ggml.tokens"], g["tokenizer.ggml.token_type"]
    ranks: dict[bytes, int] = {}
    specials: dict[str, int] = {}
    for i, (s, ty) in enumerate(zip(toks, types)):
        if ty == 1:  # normal
            try:
                ranks.setdefault(bytes(_BL[c] for c in s), i)
            except KeyError:
                specials[s] = i
        else:
            specials[s] = i
    return TiktokenTok("inkling2-mini(gguf)", ranks, O200K_PAT, specials, len(toks))


class GemmaTok(Tok):
    """Gemma 4 from the GGUF header; encoding is done by llama-tokenize (vocab-only load, no weights, no GPU)."""

    def __init__(self):
        with open(GEMMA_TOK) as f:
            g = json.load(f)
        self.name = "gemma4-12b(gguf)"
        self.toks = g["tokenizer.ggml.tokens"]
        self.types = g["tokenizer.ggml.token_type"]
        self.n_vocab = len(self.toks)
        self.special_ids = {i for i, ty in enumerate(self.types) if ty != 1}

    def encode(self, text: str) -> list[int]:
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write(text)
            path = f.name
        try:
            out = subprocess.run([LLAMA_TOKENIZE, "-m", str(GEMMA_GGUF), "-f", path, "--ids", "--no-bos", "--no-escape", "--log-disable"],
                                 capture_output=True, text=True, check=True).stdout
        finally:
            os.unlink(path)
        line = [l for l in out.splitlines() if l.startswith("[")][-1]
        return json.loads(line)

    def token_bytes(self, i: int) -> bytes:
        return self.toks[i].replace("▁", " ").encode("utf-8")


def load_qwen4() -> Tok:
    return HFTok("qwen4-35b-a3b", QWEN4_DIR)


def load_dsv41() -> Tok:
    return HFTok("deepseek-v4.1-flash", DSV41_DIR)


def load_hy4() -> Tok:
    return HFTok("hy4-flash", HY4_DIR)


def load_samples() -> dict[str, str]:
    return {n: (SAMPLES / f"{n}.txt").read_text(encoding="utf-8") for n in SAMPLE_NAMES}
