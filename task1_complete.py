import os
import struct
import math
import shutil
from pathlib import Path
from collections import Counter

from PIL import Image


IMG_TYPE_BW    = 0
IMG_TYPE_GRAY  = 1
IMG_TYPE_COLOR = 2
RAW_HEADER_LEN = 11


def image_to_raw(src_path: Path, dst_path: Path, img_type: int):
    img = Image.open(src_path)
    if img_type == IMG_TYPE_BW:
        img = img.convert("1").convert("L")
    elif img_type == IMG_TYPE_GRAY:
        img = img.convert("L")
    else:
        img = img.convert("RGB")
    w, h = img.size
    header = struct.pack("<2sBII", b"RW", img_type, w, h)
    dst_path.write_bytes(header + img.tobytes())
    print(f"  [ok] {src_path.name} -> {dst_path.name}  ({w}x{h})")


class BitWriter:
    def __init__(self):
        self._buf  = bytearray()
        self._cur  = 0
        self._bits = 0

    def write(self, value: int, nbits: int):
        for shift in range(nbits - 1, -1, -1):
            bit = (value >> shift) & 1
            self._cur = (self._cur << 1) | bit
            self._bits += 1
            if self._bits == 8:
                self._buf.append(self._cur)
                self._cur  = 0
                self._bits = 0

    def flush(self) -> bytes:
        if self._bits:
            self._cur <<= (8 - self._bits)
            self._buf.append(self._cur)
            self._bits = 0
        return bytes(self._buf)


class BitReader:
    def __init__(self, data: bytes):
        self._data     = data
        self._byte_pos = 0
        self._bit_pos  = 7

    def read(self, nbits: int) -> int:
        result = 0
        for _ in range(nbits):
            if self._byte_pos >= len(self._data):
                raise EOFError("Ran out of bits")
            bit = (self._data[self._byte_pos] >> self._bit_pos) & 1
            result = (result << 1) | bit
            if self._bit_pos == 0:
                self._bit_pos  = 7
                self._byte_pos += 1
            else:
                self._bit_pos -= 1
        return result

    def bits_remaining(self) -> int:
        return (len(self._data) - self._byte_pos) * 8 - (7 - self._bit_pos)


def rle_encode_basic(data: bytes) -> bytes:
    if not data:
        return b""
    out = bytearray()
    i = 0
    while i < len(data):
        sym   = data[i]
        count = 1
        while i + count < len(data) and data[i + count] == sym and count < 255:
            count += 1
        out.append(count)
        out.append(sym)
        i += count
    return bytes(out)


def rle_decode_basic(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(data):
        count  = data[i]
        symbol = data[i + 1]
        out.extend([symbol] * count)
        i += 2
    return bytes(out)


MAX_RUN = 127


def rle_encode_literals(data: bytes) -> bytes:
    if not data:
        return b""
    out = bytearray()
    i = 0
    while i < len(data):
        sym = data[i]
        run = 1
        while i + run < len(data) and data[i + run] == sym and run < MAX_RUN:
            run += 1

        if run >= 2:
            out.append(run)
            out.append(sym)
            i += run
        else:
            lit_start = i
            lit_len   = 0
            while i < len(data) and lit_len < MAX_RUN:
                peek = 1
                while i + peek < len(data) and data[i + peek] == data[i] and peek < MAX_RUN:
                    peek += 1
                if peek >= 2:
                    break
                lit_len += 1
                i += 1
            out.append(0x80 | lit_len)
            out.extend(data[lit_start:lit_start + lit_len])
    return bytes(out)


def rle_decode_literals(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(data):
        ctrl = data[i]; i += 1
        if ctrl & 0x80:
            count = ctrl & 0x7F
            out.extend(data[i:i + count])
            i += count
        else:
            out.extend([data[i]] * ctrl)
            i += 1
    return bytes(out)


def bytes_to_symbols(data: bytes, Ms: int) -> list:
    if Ms % 8 == 0:
        sb = Ms // 8
        return [int.from_bytes(data[i:i+sb], 'big') for i in range(0, len(data), sb)]
    br   = BitReader(data)
    syms = []
    try:
        while br.bits_remaining() >= Ms:
            syms.append(br.read(Ms))
    except EOFError:
        pass
    return syms


def symbols_to_bytes(symbols: list, Ms: int) -> bytes:
    bw = BitWriter()
    for s in symbols:
        bw.write(s, Ms)
    return bw.flush()


def rle_encode(data: bytes, Ms: int = 8, Mc: int = 8) -> bytes:
    symbols   = bytes_to_symbols(data, Ms)
    if not symbols:
        return b""
    max_count = (1 << (Mc - 1)) - 1
    bw = BitWriter()
    i  = 0
    while i < len(symbols):
        sym = symbols[i]
        run = 1
        while i + run < len(symbols) and symbols[i + run] == sym and run < max_count:
            run += 1

        if run >= 2:
            bw.write(run, Mc)
            bw.write(sym, Ms)
            i += run
        else:
            lit_start = i
            lit_len   = 0
            while i < len(symbols) and lit_len < max_count:
                peek = 1
                while i + peek < len(symbols) and symbols[i+peek] == symbols[i] and peek < max_count:
                    peek += 1
                if peek >= 2:
                    break
                lit_len += 1
                i += 1
            bw.write((1 << (Mc - 1)) | lit_len, Mc)
            for s in symbols[lit_start:lit_start + lit_len]:
                bw.write(s, Ms)
    return bw.flush()


def rle_decode(data: bytes, Ms: int = 8, Mc: int = 8) -> bytes:
    br       = BitReader(data)
    symbols  = []
    lit_flag = 1 << (Mc - 1)
    try:
        while br.bits_remaining() >= Mc:
            ctrl = br.read(Mc)
            if ctrl & lit_flag:
                for _ in range(ctrl & (lit_flag - 1)):
                    symbols.append(br.read(Ms))
            else:
                if ctrl == 0:
                    break
                sym = br.read(Ms)
                symbols.extend([sym] * ctrl)
    except EOFError:
        pass
    return symbols_to_bytes(symbols, Ms)


def rle_encode_utf8(text: str) -> bytes:
    codepoints = [ord(c) for c in text]
    if not codepoints:
        return b""
    out = bytearray()
    MAX = 127
    i   = 0
    while i < len(codepoints):
        cp  = codepoints[i]
        run = 1
        while i + run < len(codepoints) and codepoints[i + run] == cp and run < MAX:
            run += 1
        if run >= 2:
            out.append(run)
            out.extend(struct.pack(">I", cp))
            i += run
        else:
            lit_start = i
            lit_len   = 0
            while i < len(codepoints) and lit_len < MAX:
                peek = 1
                while i + peek < len(codepoints) and codepoints[i+peek] == codepoints[i] and peek < MAX:
                    peek += 1
                if peek >= 2:
                    break
                lit_len += 1
                i += 1
            out.append(0x80 | lit_len)
            for cp2 in codepoints[lit_start:lit_start + lit_len]:
                out.extend(struct.pack(">I", cp2))
    return bytes(out)


def rle_decode_utf8(data: bytes) -> str:
    codepoints = []
    i = 0
    while i < len(data):
        ctrl = data[i]; i += 1
        if ctrl & 0x80:
            count = ctrl & 0x7F
            for _ in range(count):
                codepoints.append(struct.unpack(">I", data[i:i+4])[0])
                i += 4
        else:
            cp = struct.unpack(">I", data[i:i+4])[0]
            codepoints.extend([cp] * ctrl)
            i += 4
    return "".join(chr(cp) for cp in codepoints)


MAGIC = b"RL"


def rle_write(path: Path, data: bytes, Ms: int = 8, Mc: int = 8, raw_prefix: int = 0):
    prefix  = data[:raw_prefix]
    payload = data[raw_prefix:]
    encoded = rle_encode(payload, Ms, Mc)
    header  = struct.pack("<2sBBII", MAGIC, Ms, Mc, len(data), raw_prefix)
    with open(path, "wb") as f:
        f.write(header)
        f.write(prefix)
        f.write(encoded)


def rle_read(path: Path) -> bytes:
    raw        = Path(path).read_bytes()
    assert raw[:2] == MAGIC, "Not a valid .rle file"
    Ms, Mc, orig_len, raw_prefix = struct.unpack("<BBII", raw[2:12])
    prefix  = raw[12:12 + raw_prefix]
    decoded = rle_decode(raw[12 + raw_prefix:], Ms, Mc)
    return (prefix + decoded)[:orig_len]


def compression_ratio(original: bytes, compressed: bytes) -> float:
    return len(original) / len(compressed) if compressed else float("inf")


def analyze_file(path: Path, Ms: int = 8, Mc: int = 8) -> dict:
    data    = path.read_bytes()
    symbols = bytes_to_symbols(data, Ms)
    n       = len(symbols)

    runs = []
    i = 0
    while i < n:
        run = 1
        while i + run < n and symbols[i + run] == symbols[i] and run < 127:
            run += 1
        runs.append(run)
        i += run

    avg_run = sum(runs) / len(runs) if runs else 1
    encoded = rle_encode(data, Ms, Mc)

    return {
        "orig_bytes": len(data),
        "enc_bytes":  len(encoded),
        "ratio":      compression_ratio(data, encoded),
        "avg_run":    avg_run,
    }


if __name__ == "__main__":
    BASE = Path(__file__).parent
    DATA = BASE / "test_data"
    DATA.mkdir(exist_ok=True)
    TMP  = BASE / "tmp_rle"
    TMP.mkdir(exist_ok=True)

    print("=" * 60)
    print("PREPARING TEST DATA")
    print("=" * 60)

    for fname in ["enwik7", "russian.txt", "binary.bin"]:
        src = BASE / fname
        dst = DATA / fname
        if not src.exists():
            print(f"  [MISSING] {fname}")
            continue
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy(src, dst)
        print(f"  [ok] {fname}  {dst.stat().st_size:,} bytes")

    images = [
        ("bw.png",    "bw.raw",    IMG_TYPE_BW),
        ("gray.png",  "gray.raw",  IMG_TYPE_GRAY),
        ("color.png", "color.raw", IMG_TYPE_COLOR),
    ]
    for src_name, dst_name, img_type in images:
        src = BASE / src_name
        dst = DATA / dst_name
        if not src.exists():
            print(f"  [MISSING] {src_name}")
            continue
        image_to_raw(src, dst, img_type)

    print()
    print("=" * 60)
    print("STEP 1 - Basic RLE")
    print("=" * 60)
    t   = bytes([0xCF] * 5)
    enc = rle_encode_basic(t)
    dec = rle_decode_basic(enc)
    print(f"Input : {t.hex(' ').upper()}")
    print(f"Enc   : {enc.hex(' ').upper()}  (expected: 05 CF)")
    print(f"Match : {t == dec}")

    print()
    print("=" * 60)
    print("STEP 2 - Literal-run RLE")
    print("=" * 60)
    cases = [
        (bytes([0xCF]*5),                       "05 CF"),
        (bytes([0xCF,0xCE,0xCF,0xCE,0xCF]),     "85 CF CE CF CE CF"),
        (bytes([0xCF,0xCE,0xCF,0xCE,0xCF]*2),   "?"),
    ]
    for tc, exp in cases:
        enc = rle_encode_literals(tc)
        dec = rle_decode_literals(enc)
        ok  = tc == dec
        print(f"  {'v' if ok else 'x'}  {tc.hex(' ').upper()}")
        print(f"       enc: {enc.hex(' ').upper()}")
        if exp != "?":
            print(f"  expected: {exp}")
        print()

    print("=" * 60)
    print("STEP 3 - Parameterized RLE")
    print("=" * 60)
    t16 = bytes([0xCF, 0xCE] * 3)
    e16 = rle_encode(t16, Ms=16, Mc=8)
    d16 = rle_decode(e16, Ms=16, Mc=8)
    print(f"Ms=16  enc: {e16.hex(' ').upper()}  (expected: 03 CF CE)  match={t16==d16}")

    t24 = bytes([0xCF, 0xCE, 0xCF, 0xCF, 0xCE, 0xCF])
    e24 = rle_encode(t24, Ms=24, Mc=8)
    d24 = rle_decode(e24, Ms=24, Mc=8)
    print(f"Ms=24  enc: {e24.hex(' ').upper()}  (expected: 02 CF CE CF)  match={t24==d24}")

    print()
    print("=" * 60)
    print("STEP 4 - UTF-8 Aware RLE")
    print("=" * 60)
    sample = "ааааабббвввг"
    enc_u  = rle_encode_utf8(sample)
    dec_u  = rle_decode_utf8(enc_u)
    print(f"Input : {repr(sample)}")
    print(f"Match : {sample == dec_u}")

    print()
    print("=" * 60)
    print("STEP 5 - File I/O Roundtrip")
    print("=" * 60)
    file_configs = [
        ("enwik7",      8,  8,  0),
        ("russian.txt", 8,  8,  0),
        ("binary.bin",  8,  8,  0),
        ("bw.raw",      8,  8,  0),
        ("gray.raw",    8,  8,  0),
        ("color.raw",  24,  8,  RAW_HEADER_LEN),
    ]
    all_ok = True
    for fname, Ms, Mc, prefix in file_configs:
        src = DATA / fname
        if not src.exists():
            print(f"  [skip] {fname}")
            continue
        original = src.read_bytes()
        rle_write(TMP / (fname + ".rle"), original, Ms, Mc, raw_prefix=prefix)
        decoded  = rle_read(TMP / (fname + ".rle"))
        (TMP / (fname + ".dec")).write_bytes(decoded)
        ok = original == decoded
        all_ok = all_ok and ok
        print(f"  {'v' if ok else 'x'} {fname}  (Ms={Ms}, Mc={Mc})")
    print(f"\nAll roundtrips passed: {all_ok}")

    print()
    print("=" * 60)
    print("STEP 6 - Compression Ratio Analysis")
    print("=" * 60)
    print(f"\n{'File':<16} {'Ms':>4} {'Orig KB':>10} {'Enc KB':>9} {'Ratio':>8} {'AvgRun':>8}")
    print("-" * 60)
    for fname, Ms, Mc, _ in file_configs:
        path = DATA / fname
        if not path.exists():
            continue
        r = analyze_file(path, Ms, Mc)
        print(f"{fname:<16} {Ms:>4} {r['orig_bytes']/1024:>10.1f} "
              f"{r['enc_bytes']/1024:>9.1f} {r['ratio']:>8.3f} {r['avg_run']:>8.2f}")

    print()
    print("Image: Raw vs original PNG size")
    print(f"  {'Image':<10} {'Raw KB':>9} {'PNG KB':>9} {'Ratio':>8}")
    print("  " + "-" * 42)
    for raw_name, png_name in [("bw.raw","bw.png"),("gray.raw","gray.png"),("color.raw","color.png")]:
        raw_p = DATA / raw_name
        png_p = BASE / png_name
        if raw_p.exists() and png_p.exists():
            r = raw_p.stat().st_size / 1024
            p = png_p.stat().st_size / 1024
            print(f"  {raw_name:<10} {r:>9.1f} {p:>9.1f} {r/p:>8.1f}x")

    print("\nDone! Encoded files are in:  tmp_rle/")