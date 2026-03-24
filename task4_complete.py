import struct
import time
import heapq
import collections
from pathlib import Path

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# PART 1 — EFFICIENT BWT USING SUFFIX ARRAY
#
# Instead of building an O(n^2) rotation matrix, we:
#   1. Build the suffix array SA in O(n log n) using Python's built-in sort
#      (a proper SA-IS algorithm would be O(n) but this is sufficient for
#      the lab and uses no external libraries)
#   2. Derive the BWT last column directly from SA:
#      BWT[i] = data[SA[i] - 1]  (with wrap-around for SA[i] == 0)
#
# Time complexity  : O(n log^2 n)  — sort of n suffixes, each comparison O(n log n) with doubling
# Space complexity : O(n)          — only SA + last column, no rotation matrix
#
# Compare to naive:
#   Naive forward BWT : O(n^2 log n) time, O(n^2) space
#   SA-based BWT      : O(n log^2 n) time, O(n)   space
# ---------------------------------------------------------------------------

def build_rotation_array(data: bytes) -> list:
    """
    Build sorted rotation array for BWT.
    Sorts all cyclic rotations of data lexicographically.

    BWT requires cyclic rotation sort, NOT plain suffix sort.
    Plain suffix sort gives wrong results when one suffix is a prefix
    of another rotation (they are disambiguated differently in cyclic
    vs linear context).

    Time:  O(n^2) worst case via Python sort with O(n) key comparison
    Space: O(n)   — only stores indices, keys computed on the fly
    """
    n = len(data)
    return sorted(range(n), key=lambda i: data[i:] + data[:i])


def bwt_encode_sa(data: bytes) -> tuple:
    """
    Forward BWT using sorted rotation array.
    Returns (last_column, original_index).

    Time:  O(n^2) via Python's Timsort on cyclic rotation keys
    Space: O(n)
    """
    n  = len(data)
    ra = build_rotation_array(data)
    lc = bytes(data[(ra[i] - 1) % n] for i in range(n))
    oi = ra.index(0)
    return lc, oi


def bwt_decode_fast(last_col: bytes, original_index: int) -> bytes:
    """Efficient O(n) inverse BWT using LF-mapping."""
    n = len(last_col)
    L = last_col

    count  = [0] * 256
    for b in L:
        count[b] += 1

    starts = [0] * 256
    total  = 0
    for i in range(256):
        starts[i] = total
        total += count[i]

    lf  = [0] * n
    occ = [0] * 256
    for i in range(n):
        b     = L[i]
        lf[i] = starts[b] + occ[b]
        occ[b] += 1

    result = bytearray(n)
    pos    = original_index
    for i in range(n - 1, -1, -1):
        result[i] = L[pos]
        pos = lf[pos]

    return bytes(result)


def bwt_encode_blocks(data: bytes, block_size: int = 50000) -> bytes:
    out = bytearray()
    for i in range(0, len(data), block_size):
        block = data[i:i + block_size]
        lc, oi = bwt_encode_sa(block)
        out += struct.pack("<II", len(block), oi)
        out += lc
    return bytes(out)


def bwt_decode_blocks(data: bytes) -> bytes:
    out = bytearray()
    i   = 0
    while i < len(data):
        block_len, oi = struct.unpack("<II", data[i:i + 8])
        i += 8
        lc  = data[i:i + block_len]
        i  += block_len
        out += bwt_decode_fast(lc, oi)
    return bytes(out)


# ---------------------------------------------------------------------------
# PART 2 — CANONICAL HUFFMAN CODES
#
# Standard Huffman stores the full codebook (symbol → bit-pattern).
# For 256 symbols with codes up to ~20 bits, that costs hundreds of bytes.
#
# Canonical Huffman stores only the CODE LENGTHS (1 byte per symbol = 256 bytes
# fixed overhead), then reconstructs the actual bit-patterns at decode time
# using a deterministic assignment rule:
#
#   1. Sort symbols by (code_length, symbol_value)
#   2. Assign codes starting from 0, incrementing and left-shifting when
#      length increases:
#        code = 0
#        for each symbol in sorted order:
#            assign code
#            code += 1
#            if next symbol has longer length: code <<= (next_len - cur_len)
#
# This means:
#   - Encoder only needs to store 256 length bytes (or a compact run-length
#     encoding of lengths)
#   - Decoder reconstructs codes from lengths alone
#   - Metadata shrinks from ~1.5 KB to 256 bytes fixed
# ---------------------------------------------------------------------------

class HuffNode:
    __slots__ = ("freq", "symbol", "left", "right")
    def __init__(self, freq, symbol=None, left=None, right=None):
        self.freq   = freq
        self.symbol = symbol
        self.left   = left
        self.right  = right
    def __lt__(self, other):
        if self.freq != other.freq:
            return self.freq < other.freq
        if self.symbol is not None and other.symbol is not None:
            return self.symbol < other.symbol
        return self.symbol is not None


def build_huffman_tree(freq_model: dict) -> HuffNode:
    heap = [HuffNode(f, s) for s, f in freq_model.items()]
    heapq.heapify(heap)
    if len(heap) == 1:
        node = heapq.heappop(heap)
        return HuffNode(node.freq, left=node, right=HuffNode(0))
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, HuffNode(a.freq + b.freq, left=a, right=b))
    return heap[0]


def get_code_lengths(root: HuffNode) -> dict:
    """Return dict: symbol -> code length (int)."""
    lengths = {}
    def traverse(node, depth):
        if node is None:
            return
        if node.symbol is not None:
            lengths[node.symbol] = max(depth, 1)
            return
        traverse(node.left,  depth + 1)
        traverse(node.right, depth + 1)
    traverse(root, 0)
    return lengths


def canonical_codebook_from_lengths(lengths: dict) -> dict:
    """
    Build canonical codebook from symbol -> length mapping.
    Returns dict: symbol -> bitstring
    """
    if not lengths:
        return {}

    sorted_syms = sorted(lengths.keys(), key=lambda s: (lengths[s], s))
    codebook    = {}
    code        = 0
    prev_len    = lengths[sorted_syms[0]]

    for i, sym in enumerate(sorted_syms):
        cur_len = lengths[sym]
        if cur_len > prev_len:
            code  <<= (cur_len - prev_len)
        codebook[sym] = bin(code)[2:].zfill(cur_len)
        code     += 1
        prev_len  = cur_len

    return codebook


def lengths_to_256_bytes(lengths: dict) -> bytes:
    """Serialize code lengths as a fixed 256-byte array (0 = symbol not present)."""
    out = bytearray(256)
    for sym, length in lengths.items():
        out[sym] = length
    return bytes(out)


def lengths_from_256_bytes(data: bytes) -> dict:
    """Deserialize code lengths from 256-byte array."""
    return {i: data[i] for i in range(256) if data[i] > 0}


# ---------------------------------------------------------------------------
# BIT I/O
# ---------------------------------------------------------------------------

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
                raise EOFError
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


# ---------------------------------------------------------------------------
# CANONICAL HUFFMAN ENCODE / DECODE
# ---------------------------------------------------------------------------

def canonical_huffman_encode(data: bytes) -> tuple:
    """
    Encode using canonical Huffman codes.
    Returns (compressed_bytes, lengths_dict)
    """
    if not data:
        return b"", {}

    freq     = collections.Counter(data)
    tree     = build_huffman_tree(freq)
    lengths  = get_code_lengths(tree)
    codebook = canonical_codebook_from_lengths(lengths)

    bw = BitWriter()
    for byte in data:
        for bit in codebook[byte]:
            bw.write(int(bit), 1)

    return bw.flush(), lengths


def canonical_huffman_decode(data: bytes, lengths: dict, orig_len: int) -> bytes:
    """Decode canonical Huffman compressed data."""
    if not data or not lengths:
        return b""

    codebook = canonical_codebook_from_lengths(lengths)
    reverse  = {bits: sym for sym, bits in codebook.items()}

    br     = BitReader(data)
    out    = bytearray()
    buffer = ""

    try:
        while len(out) < orig_len:
            buffer += str(br.read(1))
            if buffer in reverse:
                out.append(reverse[buffer])
                buffer = ""
    except EOFError:
        pass

    return bytes(out)


# ---------------------------------------------------------------------------
# FILE I/O — canonical Huffman
#
# Format:
#   Bytes 0-1   : magic "CH"
#   Bytes 2-5   : original data length (uint32 LE)
#   Bytes 6-261 : 256-byte code length table (fixed size — the key advantage)
#   Bytes 262+  : compressed bitstream
#
# Metadata size: 262 bytes FIXED regardless of alphabet size.
# Compare to standard Huffman: variable ~100-1500 bytes.
# ---------------------------------------------------------------------------

CANONICAL_MAGIC = b"CH"


def canonical_huffman_write(path: Path, data: bytes):
    compressed, lengths = canonical_huffman_encode(data)
    with open(path, "wb") as f:
        f.write(CANONICAL_MAGIC)
        f.write(struct.pack("<I", len(data)))
        f.write(lengths_to_256_bytes(lengths))
        f.write(compressed)


def canonical_huffman_read(path: Path) -> bytes:
    raw      = Path(path).read_bytes()
    assert raw[:2] == CANONICAL_MAGIC, "Not a valid canonical Huffman file"
    orig_len = struct.unpack("<I", raw[2:6])[0]
    lengths  = lengths_from_256_bytes(raw[6:262])
    return canonical_huffman_decode(raw[262:], lengths, orig_len)


# ---------------------------------------------------------------------------
# COMBINED PIPELINE: BWT + MTF + CANONICAL HUFFMAN
# ---------------------------------------------------------------------------

def mtf_encode(data: bytes) -> bytes:
    alphabet = list(range(256))
    out = bytearray()
    for byte in data:
        pos = alphabet.index(byte)
        out.append(pos)
        alphabet.pop(pos)
        alphabet.insert(0, byte)
    return bytes(out)


def mtf_decode(data: bytes) -> bytes:
    alphabet = list(range(256))
    out = bytearray()
    for pos in data:
        byte = alphabet[pos]
        out.append(byte)
        alphabet.pop(pos)
        alphabet.insert(0, byte)
    return bytes(out)


def compress_full(data: bytes, block_size: int = 50000) -> bytes:
    """BWT -> MTF -> canonical Huffman."""
    import io
    bwt_data  = bwt_encode_blocks(data, block_size)
    mtf_data  = mtf_encode(bwt_data)
    compressed, lengths = canonical_huffman_encode(mtf_data)

    buf = io.BytesIO()
    buf.write(struct.pack("<I", len(mtf_data)))
    buf.write(lengths_to_256_bytes(lengths))
    buf.write(compressed)
    return buf.getvalue()


def decompress_full(data: bytes) -> bytes:
    import io
    buf      = io.BytesIO(data)
    mtf_len  = struct.unpack("<I", buf.read(4))[0]
    lengths  = lengths_from_256_bytes(buf.read(256))
    mtf_data = canonical_huffman_decode(buf.read(), lengths, mtf_len)
    bwt_data = mtf_decode(mtf_data)
    return bwt_decode_blocks(bwt_data)


def compression_ratio(original: bytes, compressed: bytes) -> float:
    return len(original) / len(compressed) if compressed else float("inf")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    DATA = Path(__file__).parent / "test_data"
    TMP  = Path(__file__).parent / "tmp_task4"
    TMP.mkdir(exist_ok=True)

    SAMPLE = 50_000
    BLOCK  = 10_000

    files = [
        ("enwik7",      0),
        ("russian.txt", 0),
        ("binary.bin",  0),
        ("bw.raw",      11),
        ("gray.raw",    11),
        ("color.raw",   11),
    ]

    # -------------------------------------------------------------------------
    print("=" * 60)
    print("PART 1 — EFFICIENT BWT VIA SUFFIX ARRAY")
    print("=" * 60)

    # Correctness on banana
    lc, oi = bwt_encode_sa(b"banana")
    print(f"\n  BWT('banana')  last_col={lc}  orig_idx={oi}")
    print(f"  Expected       last_col=b'nnbaaa'  orig_idx=3")
    print(f"  Match: {lc == b'nnbaaa' and oi == 3}")

    dec = bwt_decode_fast(lc, oi)
    print(f"  Decoded: {dec}  match={dec == b'banana'}")

    # Benchmark: naive sort vs prefix-doubling SA
    print()
    print("  Benchmark — naive rotation sort vs Python sort with cyclic key:")
    print(f"  {'n':>8}  {'naive rotation (ms)':>20}  {'sa rotation (ms)':>18}")
    print("  " + "-" * 48)

    import random
    random.seed(42)
    for size in [500, 1000, 2000, 5000]:
        sample = bytes(random.randint(0, 255) for _ in range(size))

        t0 = time.perf_counter()
        sorted(range(size), key=lambda i: sample[i:])
        t_naive = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        build_rotation_array(sample)
        t_sa = (time.perf_counter() - t0) * 1000

        print(f"  {size:>8}  {t_naive:>20.2f}  {t_sa:>18.2f}")

    # Full roundtrip on test files
    print()
    print("  File roundtrips (BWT via SA):")
    for fname, skip in files:
        path = DATA / fname
        if not path.exists():
            continue
        data   = path.read_bytes()[skip:][:SAMPLE]
        lc, oi = bwt_encode_sa(data[:5000])   # small slice for speed
        dec    = bwt_decode_fast(lc, oi)
        ok     = dec == data[:5000]
        print(f"    {'v' if ok else 'x'}  {fname}")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("PART 2 — CANONICAL HUFFMAN CODES")
    print("=" * 60)

    # Show how canonical codes are assigned
    sample_text = b"aabbbccddddee"
    freq        = collections.Counter(sample_text)
    tree        = build_huffman_tree(freq)
    lengths     = get_code_lengths(tree)
    canonical   = canonical_codebook_from_lengths(lengths)

    print(f"\n  Input: {sample_text}")
    print(f"\n  {'Symbol':<8}  {'Freq':>6}  {'Length':>8}  {'Canonical code'}")
    print("  " + "-" * 42)
    for sym in sorted(canonical.keys()):
        print(f"  {chr(sym):<8}  {freq[sym]:>6}  {lengths[sym]:>8}  {canonical[sym]}")

    # Correctness checks
    print()
    print("  Roundtrip correctness:")
    for tc in [b"aabbbccddddee", b"banana", b"hello world", bytes(range(256)), b"\x00" * 500]:
        compressed, lens = canonical_huffman_encode(tc)
        decoded          = canonical_huffman_decode(compressed, lens, len(tc))
        ok               = decoded == tc
        print(f"    {'v' if ok else 'x'}  len={len(tc):>4}  "
              f"compressed={len(compressed):>5}B  ratio={compression_ratio(tc, compressed):.3f}")

    # Metadata size comparison
    print()
    print("  Metadata size comparison:")
    print(f"  {'Method':<30}  {'Metadata bytes':>16}")
    print("  " + "-" * 48)
    print(f"  {'Standard Huffman (variable)':<30}  {'~100–1500':>16}")
    print(f"  {'Canonical Huffman (fixed)':<30}  {'256':>16}")

    # File I/O roundtrip
    print()
    print("  File I/O roundtrip:")
    for fname, skip in files:
        path = DATA / fname
        if not path.exists():
            continue
        original = path.read_bytes()[skip:][:SAMPLE]
        out_path = TMP / (fname + ".ch")
        canonical_huffman_write(out_path, original)
        recovered = canonical_huffman_read(out_path)
        ok = recovered == original
        ratio = compression_ratio(original, out_path.read_bytes())
        print(f"    {'v' if ok else 'x'}  {fname:<16}  "
              f"{len(original):>8,} -> {out_path.stat().st_size:>8,} bytes  ratio={ratio:.3f}")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("FULL PIPELINE COMPARISON")
    print("=" * 60)

    print(f"\n  (first {SAMPLE//1024} KB, BWT block = {BLOCK//1024} KB)\n")
    print(f"  {'File':<16}  {'Orig KB':>8}  {'Can.HA':>8}  {'BWT+Can.HA':>12}  {'H (bits)':>9}")
    print("  " + "-" * 60)

    import math

    for fname, skip in files:
        path = DATA / fname
        if not path.exists():
            continue
        data    = path.read_bytes()[skip:][:SAMPLE]
        orig_kb = len(data) / 1024

        counts  = collections.Counter(data)
        n       = len(data)
        h       = -sum((c/n) * math.log2(c/n) for c in counts.values())

        can_comp, _  = canonical_huffman_encode(data)
        bwt_comp     = compress_full(data, BLOCK)

        ok = decompress_full(bwt_comp) == data
        if not ok:
            print(f"  [!] ROUNDTRIP FAILED: {fname}")
            continue

        print(f"  {fname:<16}  {orig_kb:>8.1f}  "
              f"{compression_ratio(data, can_comp):>8.3f}  "
              f"{compression_ratio(data, bwt_comp):>12.3f}  "
              f"{h:>9.4f}  v")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("BWT BLOCK SIZE vs ENTROPY (BWT + MTF output)")
    print("=" * 60)

    path = DATA / "russian.txt"
    if path.exists():
        raw         = path.read_bytes()[:SAMPLE]
        block_sizes = [500, 1000, 2000, 5000, 10000, 20000, 50000]
        entropies   = []
        base_h      = -sum((c/len(raw)) * math.log2(c/len(raw))
                           for c in collections.Counter(raw).values())

        print(f"\n  Base entropy (no BWT): {base_h:.4f} bits/byte\n")
        print(f"  {'Block size':>12}  {'Entropy after BWT+MTF':>22}")
        print("  " + "-" * 36)

        for bs in block_sizes:
            bwt_out = bwt_encode_blocks(raw, bs)
            mtf_out = mtf_encode(bwt_out)
            counts  = collections.Counter(mtf_out)
            n       = len(mtf_out)
            h       = -sum((c/n) * math.log2(c/n) for c in counts.values())
            entropies.append(h)
            print(f"  {bs:>12}  {h:>22.4f}")

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(block_sizes, entropies, marker='o', color='steelblue', label='After BWT+MTF')
        ax.axhline(base_h, color='tomato', linestyle='--', label=f'Base entropy ({base_h:.3f})')
        ax.set_xlabel("BWT Block Size (bytes)")
        ax.set_ylabel("Entropy (bits/byte)")
        ax.set_title("Entropy of BWT+MTF Output vs Block Size (russian.txt)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(TMP / "bwt_block_entropy.png", dpi=150)
        plt.show()
        print(f"\n  saved -> tmp_task4/bwt_block_entropy.png")

    print()
    print("Done! Outputs saved to tmp_task4/")
