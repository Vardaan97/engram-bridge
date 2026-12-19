"""Deterministic 1214 addressing. Only committed Qwen bytes are visible to the donor."""
import hashlib
from pathlib import Path

import numpy as np
from sympy import nextprime
from tokenizers import Regex, Tokenizer, normalizers


def canonical(tokenizer):
    sentinel = "\ue000"
    norm = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
        normalizers.Lowercase(), normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex("^ $"), sentinel), normalizers.Strip(),
        normalizers.Replace(sentinel, " ")])
    ids, seen = [], {}
    for i in range(tokenizer.get_vocab_size()):
        s = tokenizer.decode([i], skip_special_tokens=False)
        key = tokenizer.id_to_token(i) if "\ufffd" in s else (norm.normalize_str(s) or s)
        ids.append(seen.setdefault(key, len(seen)))
    if (len(ids), len(seen), ids[2]) != (129280, 99092, 2):
        raise ValueError("Wrong donor tokenizer or normalization version")
    return np.asarray(ids, dtype=np.int64)


class Layout:
    def __init__(self, layer=1, seed=193):
        if layer not in (1, 14):
            raise ValueError("Expected donor site 1 or 14")
        self.layer = layer
        p = 15999999
        primes = []
        for _ in range(48):
            p = int(nextprime(p))
            primes.append(p)
        self.mod = np.array(primes[:24] if layer == 1 else primes[24:], dtype=np.int64)
        self.offset = np.cumsum(self.mod) - self.mod
        self.mult = np.random.default_rng(10007*layer).integers(
            0, ((2**63-1)//99092)//2, size=4, dtype=np.int64)*2+1
        rng = np.random.default_rng(seed)
        # Each modulus is prime. Any nonzero slope defines a bijection.
        self.a = rng.integers(1, self.mod)
        self.b = rng.integers(0, self.mod)

    def rows(self, windows, permuted=False):
        """Compressed IDs, newest first. Pad missing lookbacks with mapped id 2."""
        windows = np.asarray(windows, dtype=np.int64)
        if windows.shape[-1] != 4 or np.any((windows < 0) | (windows >= 99092)):
            raise ValueError("invalid compressed window")
        mixed = np.bitwise_xor.accumulate(windows*self.mult, axis=-1)[..., 1:]
        local = np.repeat(mixed, 8, axis=-1) % self.mod
        if permuted:
            local = (self.a*local+self.b) % self.mod
        return local + self.offset


def byte_decoder():
    ordinary = list(range(33, 127))+list(range(161, 173))+list(range(174, 256))
    inverse = {chr(x): x for x in ordinary}
    inverse.update({chr(256+i): x for i, x in enumerate(x for x in range(256) if x not in ordinary)})
    return inverse


class Sidecar:
    def __init__(self, qfile, dfile):
        if hashlib.sha256(Path(dfile).read_bytes()).hexdigest() != "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b":
            raise ValueError("Donor tokenizer SHA differs from DeepSeek 1214")
        self.q = Tokenizer.from_file(str(qfile))
        self.d = Tokenizer.from_file(str(dfile))
        self.map = canonical(self.d)
        self.inverse = byte_decoder()
        self.pieces = {}

    def ids(self, text):
        return self.q.encode(text, add_special_tokens=False).ids

    def piece(self, idx):
        if idx not in self.pieces:
            self.pieces[idx] = bytes(self.inverse[c] for c in self.q.id_to_token(idx))
        return self.pieces[idx]

    def align(self, ids):
        """Exact slow oracle for document-local blocks, no teacher-forced suffix access."""
        windows = np.full((len(ids), 4), 2, dtype=np.int32)
        valid = np.zeros(len(ids), dtype=np.bool_)
        prefix = bytearray()
        for i, token in enumerate(ids):
            if token >= 248044:
                prefix.clear()
                continue
            prefix.extend(self.piece(int(token)))
            try:
                text = prefix.decode()
            except UnicodeDecodeError:
                continue
            # Prefix encoding can revise previous donor tokens. Never revise an old Qwen state.
            tail = self.d.encode(text, add_special_tokens=False).ids[-4:]
            if tail:
                windows[i, :len(tail)] = self.map[tail[::-1]]
                valid[i] = True
        return windows, valid
