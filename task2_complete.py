import math
import struct
import heapq
import time
import collections
from pathlib import Path

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# ENTROPY
# ---------------------------------------------------------------------------

def entropy(data: bytes, symbol_bytes: int = 1) -> float:
    n = len(data) // symbol_bytes
    if n == 0:
        return 0.0
    counts = collections.Counter(
        int.from_bytes(data[i * symbol_bytes:(i + 1) * symbol_bytes], 'big')
        for i in range(n)
    )
    h = 0.0
    for count in counts.values():
        p = count / n
        h -= p * math.log2(p)
    return h


def filter_ascii(data: bytes) -> bytes:
    return bytes(b for b in data if b <= 127)


# ---------------------------------------------------------------------------
# MTF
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


# ---------------------------------------------------------------------------
# BWT
# ---------------------------------------------------------------------------

def bwt_encode_naive(data: bytes) -> tuple:
    n = len(data)
    rotations = sorted(data[i:] + data[:i] for i in range(n))
    last_col = bytes(row[-1] for row in rotations)
    original_index = rotations.index(data)
    return last_col, original_index


def bwt_decode_naive(last_col: bytes, original_index: int) -> bytes:
    n = len(last_col)
    table = sorted(bytes([b]) for b in last_col)
    for _ in range(n - 1):
        table = sorted(bytes([last_col[i]]) + table[i] for i in range(n))
    return table[original_index]


def bwt_decode_fast(last_col: bytes, original_index: int) -> bytes:
    n = len(last_col)
    L = last_col

    count = [0] * 256
    for b in L:
        count[b] += 1

    starts = [0] * 256
    total = 0
    for i in range(256):
        starts[i] = total
        total += count[i]

    lf = [0] * n
    occ = [0] * 256
    for i in range(n):
        b = L[i]
        lf[i] = starts[b] + occ[b]
        occ[b] += 1

    result = bytearray(n)
    pos = original_index
    for i in range(n - 1, -1, -1):
        result[i] = L[pos]
        pos = lf[pos]

    return bytes(result)


def bwt_encode_blocks(data: bytes, block_size: int = 50000) -> bytes:
    out = bytearray()
    for i in range(0, len(data), block_size):
        block = data[i:i + block_size]
        last_col, orig_idx = bwt_encode_naive(block)
        out += struct.pack("<II", len(block), orig_idx)
        out += last_col
    return bytes(out)


def bwt_decode_blocks(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(data):
        block_len, orig_idx = struct.unpack("<II", data[i:i + 8])
        i += 8
        last_col = data[i:i + block_len]
        i += block_len
        out += bwt_decode_fast(last_col, orig_idx)
    return bytes(out)


# ---------------------------------------------------------------------------
# HUFFMAN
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
    heap = [HuffNode(freq, sym) for sym, freq in freq_model.items()]
    heapq.heapify(heap)
    if len(heap) == 1:
        node = heapq.heappop(heap)
        return HuffNode(node.freq, left=node, right=HuffNode(0))
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, HuffNode(a.freq + b.freq, left=a, right=b))
    return heap[0]


def build_codebook(root: HuffNode) -> dict:
    codebook = {}

    def traverse(node, code):
        if node is None:
            return
        if node.symbol is not None:
            codebook[node.symbol] = code if code else "0"
            return
        traverse(node.left,  code + "0")
        traverse(node.right, code + "1")

    traverse(root, "")
    return codebook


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


def huffman_encode(data: bytes, freq_model: dict = None):
    if not data:
        return b"", {}
    if freq_model is None:
        freq_model = collections.Counter(data)
    root     = build_huffman_tree(freq_model)
    codebook = build_codebook(root)
    bw = BitWriter()
    for byte in data:
        for bit in codebook[byte]:
            bw.write(int(bit), 1)
    return bw.flush(), codebook


def huffman_decode(data: bytes, codebook: dict, original_length: int) -> bytes:
    if not data or not codebook:
        return b""
    reverse = {bits: sym for sym, bits in codebook.items()}
    br     = BitReader(data)
    out    = bytearray()
    buffer = ""
    try:
        while len(out) < original_length:
            buffer += str(br.read(1))
            if buffer in reverse:
                out.append(reverse[buffer])
                buffer = ""
    except EOFError:
        pass
    return bytes(out)


HUFFMAN_MAGIC = b"HF"


def huffman_write(path: Path, data: bytes):
    compressed, codebook = huffman_encode(data)
    with open(path, "wb") as f:
        f.write(HUFFMAN_MAGIC)
        f.write(struct.pack("<I", len(data)))
        f.write(struct.pack("<H", len(codebook)))
        for sym, bits in codebook.items():
            code_len         = len(bits)
            code_int         = int(bits, 2) if bits else 0
            code_bytes_count = max(1, (code_len + 7) // 8)
            f.write(struct.pack("BB", sym, code_len))
            f.write(code_int.to_bytes(code_bytes_count, 'big'))
        f.write(compressed)


def huffman_read(path: Path) -> bytes:
    raw = Path(path).read_bytes()
    assert raw[:2] == HUFFMAN_MAGIC
    orig_len  = struct.unpack("<I", raw[2:6])[0]
    n_symbols = struct.unpack("<H", raw[6:8])[0]
    pos = 8
    codebook = {}
    for _ in range(n_symbols):
        sym, code_len    = struct.unpack("BB", raw[pos:pos + 2])
        pos += 2
        code_bytes_count = max(1, (code_len + 7) // 8)
        code_int         = int.from_bytes(raw[pos:pos + code_bytes_count], 'big')
        pos += code_bytes_count
        codebook[sym]    = bin(code_int)[2:].zfill(code_len)
    return huffman_decode(raw[pos:], codebook, orig_len)


# ---------------------------------------------------------------------------
# ARITHMETIC CODING
# ---------------------------------------------------------------------------

def build_prob_model(data: bytes) -> dict:
    counts = collections.Counter(data)
    total  = len(data)
    model  = {}
    cumulative = 0.0
    for sym in sorted(counts.keys()):
        p = counts[sym] / total
        model[sym] = (cumulative, cumulative + p)
        cumulative += p
    return model


def arithmetic_encode(data: bytes, model: dict) -> float:
    low  = 0.0
    high = 1.0
    for sym in data:
        sym_low, sym_high = model[sym]
        range_ = high - low
        high   = low + range_ * sym_high
        low    = low + range_ * sym_low
        if low == high:
            raise OverflowError(f"Precision collapse after {data.index(sym)} symbols")
    return (low + high) / 2


def arithmetic_decode(encoded: float, model: dict, length: int) -> bytes:
    sorted_syms = sorted(model.items(), key=lambda x: x[1][0])
    out   = bytearray()
    value = encoded
    for _ in range(length):
        for sym, (sym_low, sym_high) in sorted_syms:
            if sym_low <= value < sym_high:
                out.append(sym)
                value = (value - sym_low) / (sym_high - sym_low)
                break
    return bytes(out)


def find_precision_collapse(data: bytes, model: dict, max_len: int = 10000) -> int:
    low  = 0.0
    high = 1.0
    for i, sym in enumerate(data[:max_len]):
        if sym not in model:
            continue
        sym_low, sym_high = model[sym]
        range_ = high - low
        new_high = low + range_ * sym_high
        new_low  = low + range_ * sym_low
        if new_low == new_high:
            return i
        low  = new_low
        high = new_high
    return max_len



# ---------------------------------------------------------------------------
# RLE (from Task 1 — needed for BWT+RLE pipeline)
# ---------------------------------------------------------------------------

def bytes_to_symbols(data: bytes, Ms: int) -> list:
    if Ms % 8 == 0:
        sb = Ms // 8
        return [int.from_bytes(data[i:i+sb], 'big') for i in range(0, len(data), sb)]
    br = BitReader(data)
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


# ---------------------------------------------------------------------------
# COMBINED PIPELINES
# ---------------------------------------------------------------------------

def compress_bwt_rle(data: bytes, block_size: int = 50000) -> bytes:
    bwt_data = bwt_encode_blocks(data, block_size)
    return rle_encode(bwt_data, Ms=8, Mc=8)


def decompress_bwt_rle(data: bytes) -> bytes:
    bwt_data = rle_decode(data, Ms=8, Mc=8)
    return bwt_decode_blocks(bwt_data)


def compress_bwt_mtf_huffman(data: bytes, block_size: int = 50000) -> bytes:
    import io
    bwt_data  = bwt_encode_blocks(data, block_size)
    mtf_data  = mtf_encode(bwt_data)
    compressed, codebook = huffman_encode(mtf_data)
    buf = io.BytesIO()
    buf.write(struct.pack("<I", len(mtf_data)))
    buf.write(struct.pack("<H", len(codebook)))
    for sym, bits in codebook.items():
        code_len         = len(bits)
        code_int         = int(bits, 2) if bits else 0
        code_bytes_count = max(1, (code_len + 7) // 8)
        buf.write(struct.pack("BB", sym, code_len))
        buf.write(code_int.to_bytes(code_bytes_count, 'big'))
    buf.write(compressed)
    return buf.getvalue()


def decompress_bwt_mtf_huffman(data: bytes) -> bytes:
    import io
    buf       = io.BytesIO(data)
    mtf_len   = struct.unpack("<I", buf.read(4))[0]
    n_symbols = struct.unpack("<H", buf.read(2))[0]
    codebook  = {}
    for _ in range(n_symbols):
        sym, code_len    = struct.unpack("BB", buf.read(2))
        code_bytes_count = max(1, (code_len + 7) // 8)
        code_int         = int.from_bytes(buf.read(code_bytes_count), 'big')
        codebook[sym]    = bin(code_int)[2:].zfill(code_len)
    mtf_data = huffman_decode(buf.read(), codebook, mtf_len)
    bwt_data = mtf_decode(mtf_data)
    return bwt_decode_blocks(bwt_data)


def compression_ratio(original: bytes, compressed: bytes) -> float:
    return len(original) / len(compressed) if compressed else float("inf")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    DATA = Path(__file__).parent / "test_data"
    TMP  = Path(__file__).parent / "tmp_task2"
    TMP.mkdir(exist_ok=True)

    SAMPLE    = 100_000
    BLOCK     = 20_000

    files = [
        ("enwik7",      0),
        ("russian.txt", 0),
        ("bw.raw",      11),
        ("gray.raw",    11),
        ("color.raw",   11),
    ]

    # -------------------------------------------------------------------------
    print("=" * 60)
    print("ENTROPY vs SYMBOL SIZE")
    print("=" * 60)

    results_by_file = {}
    for fname, skip in files:
        path = DATA / fname
        if not path.exists():
            continue
        raw    = path.read_bytes()
        sample = raw[skip:][:SAMPLE]
        if fname == "enwik7":
            sample = filter_ascii(sample)
        res = [(sb, entropy(sample, sb), sb * 8) for sb in [1, 2, 3, 4]]
        results_by_file[fname] = res

    print(f"\n{'File':<16}  {'1-byte':>8}  {'2-byte':>8}  {'3-byte':>8}  {'4-byte':>8}")
    print(f"{'':16}  {'max=8':>8}  {'max=16':>8}  {'max=24':>8}  {'max=32':>8}")
    print("-" * 55)
    for label, res in results_by_file.items():
        vals = "  ".join(f"{r[1]:8.4f}" for r in res)
        print(f"{label:<16}  {vals}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label, res in results_by_file.items():
        xs = [r[0] * 8 for r in res]
        axes[0].plot(xs, [r[1] for r in res], marker='o', label=label)
        axes[1].plot(xs, [r[1] / r[2] * 100 for r in res], marker='o', label=label)
    axes[0].plot([8,16,24,32], [8,16,24,32], 'k--', alpha=0.4, label='Max')
    axes[1].axhline(100, color='k', linestyle='--', alpha=0.4)
    for ax, title, ylabel in zip(axes,
            ["Entropy vs Symbol Size", "Normalized Entropy vs Symbol Size"],
            ["Entropy (bits/symbol)", "% of maximum entropy"]):
        ax.set_xlabel("Symbol size (bits)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks([8, 16, 24, 32])
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(TMP / "entropy_vs_symbol_size.png", dpi=150)
    plt.show()
    print(f"  saved -> tmp_task2/entropy_vs_symbol_size.png")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("MTF CORRECTNESS")
    print("=" * 60)

    for tc in [b"aabbbccddddee", b"banana", bytes(range(10))]:
        ok = mtf_decode(mtf_encode(tc)) == tc
        print(f"  {'v' if ok else 'x'}  {tc!r}")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("MTF EFFECT ON ENTROPY")
    print("=" * 60)

    before_after = {}
    for fname, skip in files:
        path = DATA / fname
        if not path.exists():
            continue
        data   = path.read_bytes()[skip:][:SAMPLE]
        h_before = entropy(data,            1)
        h_after  = entropy(mtf_encode(data), 1)
        before_after[fname] = (h_before, h_after)
        pct = (h_before - h_after) / h_before * 100 if h_before else 0
        print(f"  {fname:<16}  before: {h_before:.4f}  after MTF: {h_after:.4f}  ({pct:+.1f}%)")

    fig, ax = plt.subplots(figsize=(10, 5))
    labels  = list(before_after.keys())
    befores = [v[0] for v in before_after.values()]
    afters  = [v[1] for v in before_after.values()]
    x = range(len(labels))
    ax.bar([i - 0.175 for i in x], befores, 0.35, label='Before MTF', color='steelblue')
    ax.bar([i + 0.175 for i in x], afters,  0.35, label='After MTF',  color='tomato')
    ax.set_ylabel("Entropy (bits/byte)")
    ax.set_title("Entropy Before vs After MTF")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(TMP / "mtf_entropy.png", dpi=150)
    plt.show()
    print(f"  saved -> tmp_task2/mtf_entropy.png")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("BWT CORRECTNESS")
    print("=" * 60)

    banana = b"banana"
    last_col, orig_idx = bwt_encode_naive(banana)
    print(f"  Input          : {banana}")
    print(f"  BWT last col   : {last_col}  (expected: b'nnbaaa')")
    print(f"  Original index : {orig_idx}  (expected: 3)")
    print(f"  Naive decode   : {bwt_decode_naive(last_col, orig_idx)}  match={bwt_decode_naive(last_col, orig_idx)==banana}")
    print(f"  Fast decode    : {bwt_decode_fast(last_col, orig_idx)}   match={bwt_decode_fast(last_col, orig_idx)==banana}")

    print("\n  Rotation matrix:")
    for i, row in enumerate(sorted(banana[i:] + banana[:i] for i in range(len(banana)))):
        print(f"    [{i}] {row}{'  <- original' if row == banana else ''}")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("BWT NAIVE vs FAST DECODER BENCHMARK")
    print("=" * 60)

    test_data = bytes(range(256)) * 40
    print(f"  {'n':>6}  {'naive (ms)':>12}  {'fast (ms)':>12}")
    print("  " + "-" * 34)
    for size in [500, 1000, 2000, 4000]:
        sample = test_data[:size]
        lc, oi = bwt_encode_naive(sample)
        t0 = time.perf_counter(); bwt_decode_naive(lc, oi); t_naive = (time.perf_counter()-t0)*1000
        t0 = time.perf_counter(); bwt_decode_fast(lc, oi);  t_fast  = (time.perf_counter()-t0)*1000
        print(f"  {size:>6}  {t_naive:>12.2f}  {t_fast:>12.2f}")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("HUFFMAN CORRECTNESS")
    print("=" * 60)

    for tc in [b"aabbbccddddee", b"banana", b"hello world", bytes(range(256))]:
        compressed, codebook = huffman_encode(tc)
        decoded = huffman_decode(compressed, codebook, len(tc))
        ok = decoded == tc
        print(f"  {'v' if ok else 'x'}  len={len(tc):>4}  "
              f"compressed={len(compressed):>5}B  ratio={compression_ratio(tc, compressed):.3f}")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("ARITHMETIC CODING CORRECTNESS")
    print("=" * 60)

    for tc in [b"ab", b"aab", b"abba", b"hello", b"aaaaab"]:
        model = build_prob_model(tc)
        try:
            encoded = arithmetic_encode(tc, model)
            decoded = arithmetic_decode(encoded, model, len(tc))
            ok = decoded == tc
        except OverflowError:
            ok = False
            encoded = float('nan')
        print(f"  {'v' if ok else 'x'}  {tc!r:<20}  encoded={encoded:.15f}")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("ARITHMETIC PRECISION COLLAPSE EXPERIMENT")
    print("=" * 60)

    path = DATA / "russian.txt"
    if path.exists():
        test_bytes = path.read_bytes()[:5000]
    else:
        test_bytes = bytes(range(256)) * 20

    configs_collapse = [
        ("Actual distribution",    test_bytes,                    build_prob_model(test_bytes)),
        ("Uniform 256 symbols",    bytes(range(256)) * 10,        {i: (i/256, (i+1)/256) for i in range(256)}),
        ("Skewed (90% symbol 0)",  bytes([0]*90+[1]*5+[2]*5)*100, build_prob_model(bytes([0]*90+[1]*5+[2]*5)*100)),
    ]

    print(f"  {'Model':<28}  {'Collapses at':>14}")
    print("  " + "-" * 44)
    for label, d, m in configs_collapse:
        n = find_precision_collapse(d, m)
        print(f"  {label:<28}  {n:>14} symbols")

    print()
    print("  Interval narrowing (first 15 symbols of russian.txt):")
    print(f"  {'Step':>4}  {'width':>14}")
    print("  " + "-" * 22)
    model = build_prob_model(test_bytes)
    low, high = 0.0, 1.0
    for i, sym in enumerate(test_bytes[:15]):
        if sym not in model: continue
        sl, sh = model[sym]
        r = high - low
        high = low + r * sh
        low  = low + r * sl
        print(f"  {i+1:>4}  {high-low:>14.3e}")

    # -------------------------------------------------------------------------
    print()
    print("=" * 60)
    print("COMPRESSION RATIO COMPARISON — ALL PIPELINES")
    print("=" * 60)

    print(f"\n  (first {SAMPLE//1024} KB per file, BWT block = {BLOCK//1024} KB)\n")
    print(f"  {'File':<16}  {'Orig KB':>8}  {'RLE':>7}  {'Huffman':>9}  {'BWT+RLE':>9}  {'BWT+MTF+HA':>11}  {'H (bits)':>9}")
    print("  " + "-" * 80)

    for fname, skip in files:
        path = DATA / fname
        if not path.exists():
            continue
        raw  = path.read_bytes()
        data = raw[skip:][:SAMPLE]
        h    = entropy(data, 1)

        rle_only          = rle_encode(data, Ms=8, Mc=8)
        huff_comp, _      = huffman_encode(data)
        bwt_rle           = compress_bwt_rle(data, BLOCK)
        bwt_mtf_huff      = compress_bwt_mtf_huffman(data, BLOCK)

        ok = decompress_bwt_mtf_huffman(bwt_mtf_huff) == data
        if not ok:
            print(f"  [!] ROUNDTRIP FAILED: {fname}")
            continue

        orig_kb = len(data) / 1024
        print(f"  {fname:<16}  {orig_kb:>8.1f}  "
              f"{compression_ratio(data, rle_only):>7.3f}  "
              f"{compression_ratio(data, huff_comp):>9.3f}  "
              f"{compression_ratio(data, bwt_rle):>9.3f}  "
              f"{compression_ratio(data, bwt_mtf_huff):>11.3f}  "
              f"{h:>9.4f}  v")

    print()
    print("Done! Plots saved to tmp_task2/")
