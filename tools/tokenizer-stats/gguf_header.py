#!/usr/bin/env python3
"""Header-only GGUF reader: metadata keys and tensor infos. Never touches tensor data.

Usage: gguf_header.py FILE.gguf [--tokens OUT.json] [--filter REGEX] [--tensors REGEX]

The file is read with plain buffered reads from the start; reading stops after the tensor-info
section, so a 100 GB table shard costs a few MB of I/O. Big arrays (tokens, scores, token maps) are
summarised unless --tokens is given, which writes tokenizer.ggml.* arrays to a JSON file.
"""
import json
import re
import struct
import sys

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
FMT = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f",
       T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
              11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
              19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
              27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}


def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))[0]


def rd_str(f):
    n = rd(f, "<Q")
    return f.read(n).decode("utf-8", errors="surrogateescape")


def rd_val(f, t):
    if t == T_STR:
        return rd_str(f)
    if t == T_ARR:
        et = rd(f, "<I")
        n = rd(f, "<Q")
        if et == T_STR:
            return [rd_str(f) for _ in range(n)]
        fmt = FMT[et]
        size = struct.calcsize(fmt)
        raw = f.read(size * n)
        return list(struct.unpack("<%d%s" % (n, fmt[1]), raw))
    return rd(f, FMT[t])


def read_header(path):
    with open(path, "rb", buffering=1 << 20) as f:
        assert f.read(4) == b"GGUF", "not a GGUF file"
        version = rd(f, "<I")
        n_tensors = rd(f, "<Q")
        n_kv = rd(f, "<Q")
        kv = {}
        for _ in range(n_kv):
            k = rd_str(f)
            t = rd(f, "<I")
            kv[k] = rd_val(f, t)
        tensors = []
        for _ in range(n_tensors):
            name = rd_str(f)
            nd = rd(f, "<I")
            dims = [rd(f, "<Q") for _ in range(nd)]
            tt = rd(f, "<I")
            off = rd(f, "<Q")
            tensors.append((name, dims, GGML_TYPES.get(tt, str(tt)), off))
        return version, kv, tensors, f.tell()


def main():
    args = sys.argv[1:]
    path = args[0]
    tok_out = flt = tflt = None
    i = 1
    while i < len(args):
        if args[i] == "--tokens":
            tok_out = args[i + 1]
        elif args[i] == "--filter":
            flt = re.compile(args[i + 1])
        elif args[i] == "--tensors":
            tflt = re.compile(args[i + 1])
        i += 2
    version, kv, tensors, hdr_bytes = read_header(path)
    print(f"# {path}\n# gguf v{version}, {len(kv)} keys, {len(tensors)} tensors, header {hdr_bytes} bytes")
    for k, v in kv.items():
        if flt and not flt.search(k):
            continue
        if isinstance(v, list) and len(v) > 64:
            print(f"{k} = <array len {len(v)}> first {v[:4]!r}")
        elif isinstance(v, str) and len(v) > 200:
            print(f"{k} = <str len {len(v)}>")
        else:
            print(f"{k} = {v!r}")
    if tflt:
        for name, dims, tt, off in tensors:
            if tflt.search(name):
                print(f"T {name} {dims} {tt}")
    if tok_out:
        out = {k: v for k, v in kv.items() if k.startswith("tokenizer.") and k != "tokenizer.chat_template"}
        with open(tok_out, "w") as g:
            json.dump(out, g, ensure_ascii=False)
        print(f"# wrote tokenizer keys to {tok_out}")


if __name__ == "__main__":
    main()
