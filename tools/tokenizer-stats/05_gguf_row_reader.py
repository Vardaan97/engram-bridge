#!/usr/bin/env python3
"""Read single rows of an n-gram table (per_layer_token_embd.weight, IQ4_NL) from a GGUF by file offset.

This is the row fetch a sidecar needs: no table load, one pread per row.
  IQ4_NL block = fp16 scale + 16 bytes of 4-bit codes for 32 values (18 bytes, ggml-common.h block_iq4_nl),
  value = scale * kvalues_iq4nl[code]; a row of D values is D/32 blocks:
    Qwen4 PLE      128 dims ->  72 bytes a row
    V4.1 Engram    256 dims -> 144 bytes a row
Test (local Qwen4 table only; the V4.1 table is not on this machine):
  python -I tools/tokenizer-stats/05_gguf_row_reader.py /path/to/Qwen4-...-00002-of-00002.gguf "Only Alexander the Great"
reads the 16 PLE rows of each Qwen4 token of the text (a few KB of I/O) and prints their norms.
"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_header as G  # noqa: E402

KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


class RowTable:
    def __init__(self, path: str, tensor: str = "per_layer_token_embd.weight"):
        version, kv, tensors, hdr_end = G.read_header(path)
        t = next(x for x in tensors if x[0] == tensor)
        name, dims, typ, off = t
        if typ != "IQ4_NL":
            raise ValueError(f"{tensor} is {typ}; this reader handles IQ4_NL only")
        self.dim, self.rows = dims[0], dims[1]
        self.row_bytes = self.dim // 32 * 18
        align = kv.get("general.alignment", 32)
        self.data_start = (hdr_end + align - 1) // align * align + off
        self.fd = os.open(path, os.O_RDONLY)
        size = os.fstat(self.fd).st_size
        assert self.data_start + self.rows * self.row_bytes <= size, "table does not fit the file"

    def row(self, r: int) -> np.ndarray:
        raw = os.pread(self.fd, self.row_bytes, self.data_start + r * self.row_bytes)
        out = np.empty(self.dim, dtype=np.float32)
        for b in range(self.dim // 32):
            blk = raw[b * 18:(b + 1) * 18]
            d = np.frombuffer(blk[:2], dtype=np.float16)[0].astype(np.float32)
            qs = np.frombuffer(blk[2:], dtype=np.uint8)
            out[b * 32: b * 32 + 16] = d * KVALUES[qs & 0xF]
            out[b * 32 + 16: b * 32 + 32] = d * KVALUES[qs >> 4]
        return out


def main():
    path, text = sys.argv[1], sys.argv[2]
    import engram_addr as E
    import tp_common as C

    tab = RowTable(path)
    print(f"table: {tab.rows:,} rows x {tab.dim}, {tab.row_bytes} bytes a row, data starts at byte {tab.data_start}")
    tok = C.load_qwen4()
    ple = E.Qwen4PLE(json.loads((C.ROOT / "out" / "qwen4-gguf-header.json").read_text()))
    ids = tok.encode(text)
    rows = ple.rows(ids)
    for p, i in enumerate(ids):
        vecs = np.stack([tab.row(int(r)) for r in rows[p]])
        e = vecs.reshape(-1)
        print(f"{p:>2} {tok.token_bytes(i).decode('utf-8', 'replace')!r:<14} rows[0..1]={rows[p][:2].tolist()} "
              f"|e|={np.linalg.norm(e):.3f}  head norms min/max={np.linalg.norm(vecs, axis=1).min():.3f}/{np.linalg.norm(vecs, axis=1).max():.3f}")


if __name__ == "__main__":
    main()
