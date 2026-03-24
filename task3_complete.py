import struct
import time
from pathlib import Path
import matplotlib.pyplot as plt


def build_suffix_array(data: bytes) -> list:
    return sorted(range(len(data)), key=lambda i: data[i:])


def bwt_from_suffix_array(data: bytes, sa: list) -> tuple:
    n        = len(data)
    last_col = bytes(data[(sa[i] - 1) % n] for i in range(n))
    orig_idx = sa.index(0)
    return last_col, orig_idx


def lz77_encode(data: bytes, buffer_size: int = 255) -> list:
    tokens = []
    i = 0
    n = len(data)
    while i < n:
        search_buf  = data[max(0, i - buffer_size):i]
        best_offset = 0
        best_length = 0
        for length in range(min(255, n - i), 0, -1):
            pos = search_buf.rfind(data[i:i + length])
            if pos != -1:
                best_offset = len(search_buf) - pos
                best_length = length
                break
        if i + best_length < n:
            tokens.append((best_offset, best_length, data[i + best_length]))
            i += best_length + 1
        else:
            tokens.append((best_offset, best_length, 0))
            break
    return tokens


def lz77_decode(tokens: list, orig_len: int) -> bytes:
    out = bytearray()
    for offset, length, next_byte in tokens:
        if offset == 0 and length == 0:
            out.append(next_byte)
        else:
            start = len(out) - offset
            for j in range(length):
                out.append(out[start + j])
            if len(out) < orig_len:
                out.append(next_byte)
    return bytes(out[:orig_len])


def lz77_tokens_to_bytes(tokens: list, orig_len: int) -> bytes:
    out = bytearray(struct.pack("<I", orig_len))
    for offset, length, next_byte in tokens:
        out += struct.pack("<HBB", offset, length, next_byte)
    return bytes(out)


def lz77_bytes_to_tokens(data: bytes):
    orig_len = struct.unpack("<I", data[:4])[0]
    tokens   = []
    i = 4
    while i + 4 <= len(data):
        offset, length, next_byte = struct.unpack("<HBB", data[i:i + 4])
        tokens.append((offset, length, next_byte))
        i += 4
    return tokens, orig_len


MIN_MATCH_LZSS = 3


def lzss_encode(data: bytes, buffer_size: int = 255) -> bytes:
    out = bytearray()
    i   = 0
    n   = len(data)
    while i < n:
        flags    = 0
        flag_pos = len(out)
        out.append(0)
        for bit in range(8):
            if i >= n:
                break
            search_buf  = data[max(0, i - buffer_size):i]
            best_offset = 0
            best_length = 0
            for length in range(min(255, n - i), MIN_MATCH_LZSS - 1, -1):
                pos = search_buf.rfind(data[i:i + length])
                if pos != -1:
                    best_offset = len(search_buf) - pos
                    best_length = length
                    break
            if best_length >= MIN_MATCH_LZSS:
                flags |= (1 << bit)
                out += struct.pack("<HB", best_offset, best_length)
                i   += best_length
            else:
                out.append(data[i])
                i += 1
        out[flag_pos] = flags
    return bytes(out)


def lzss_decode(data: bytes) -> bytes:
    out = bytearray()
    i   = 0
    n   = len(data)
    while i < n:
        flags = data[i]; i += 1
        for bit in range(8):
            if i >= n:
                break
            if flags & (1 << bit):
                if i + 3 > n:
                    break
                offset, length = struct.unpack("<HB", data[i:i + 3])
                i += 3
                start = len(out) - offset
                for j in range(length):
                    out.append(out[start + j])
            else:
                out.append(data[i]); i += 1
    return bytes(out)


def lz78_encode(data: bytes, max_dict_size: int = 65535) -> list:
    dictionary = {b"": 0}
    tokens     = []
    current    = b""
    next_index = 1
    for byte in data:
        extended = current + bytes([byte])
        if extended in dictionary:
            current = extended
        else:
            tokens.append((dictionary[current], byte))
            if next_index < max_dict_size:
                dictionary[extended] = next_index
                next_index += 1
            current = b""
    if current:
        tokens.append((dictionary[current], None))
    return tokens


def lz78_decode(tokens: list, orig_len: int) -> bytes:
    dictionary = {0: b""}
    out        = bytearray()
    next_index = 1
    for index, byte in tokens:
        entry = dictionary[index] + (bytes([byte]) if byte is not None else b"")
        out  += entry
        dictionary[next_index] = entry
        next_index += 1
    return bytes(out[:orig_len])


def lz78_tokens_to_bytes(tokens: list, orig_len: int) -> bytes:
    out = bytearray(struct.pack("<I", orig_len))
    for index, byte in tokens:
        b    = 0 if byte is None else byte
        flag = 1 if byte is None else 0
        out += struct.pack("<HBB", index, b, flag)
    return bytes(out)


def lz78_bytes_to_tokens(data: bytes):
    orig_len = struct.unpack("<I", data[:4])[0]
    tokens   = []
    i = 4
    while i + 4 <= len(data):
        index, b, flag = struct.unpack("<HBB", data[i:i + 4])
        tokens.append((index, None if flag else b))
        i += 4
    return tokens, orig_len


def lzw_encode(data: bytes, max_dict_size: int = 65535) -> list:
    dictionary = {bytes([i]): i for i in range(256)}
    next_index = 256
    tokens     = []
    current    = b""
    for byte in data:
        extended = current + bytes([byte])
        if extended in dictionary:
            current = extended
        else:
            tokens.append(dictionary[current])
            if next_index < max_dict_size:
                dictionary[extended] = next_index
                next_index += 1
            current = bytes([byte])
    if current:
        tokens.append(dictionary[current])
    return tokens


def lzw_decode(tokens: list) -> bytes:
    dictionary = {i: bytes([i]) for i in range(256)}
    next_index = 256
    out        = bytearray()
    if not tokens:
        return b""
    prev = dictionary[tokens[0]]
    out += prev
    for code in tokens[1:]:
        if code in dictionary:
            entry = dictionary[code]
        elif code == next_index:
            entry = prev + bytes([prev[0]])
        else:
            raise ValueError(f"Bad LZW code: {code}")
        out  += entry
        dictionary[next_index] = prev + bytes([entry[0]])
        next_index += 1
        prev = entry
    return bytes(out)


def lzw_tokens_to_bytes(tokens: list, orig_len: int) -> bytes:
    out = bytearray(struct.pack("<I", orig_len))
    for code in tokens:
        out += struct.pack("<I", code)
    return bytes(out)


def lzw_bytes_to_tokens(data: bytes):
    orig_len = struct.unpack("<I", data[:4])[0]
    tokens   = []
    i = 4
    while i + 4 <= len(data):
        tokens.append(struct.unpack("<I", data[i:i + 4])[0])
        i += 4
    return tokens, orig_len


def compression_ratio(original: bytes, compressed: bytes) -> float:
    return len(original) / len(compressed) if compressed else float("inf")


if __name__ == "__main__":
    DATA = Path(__file__).parent / "test_data"
    TMP  = Path(__file__).parent / "tmp_task3"
    TMP.mkdir(exist_ok=True)

    SAMPLE = 50_000

    files = [
        ("enwik7",      0),
        ("russian.txt", 0),
        ("binary.bin",  0),
        ("bw.raw",      11),
        ("gray.raw",    11),
        ("color.raw",   11),
    ]

    print("=" * 60)
    print("SUFFIX ARRAY -> BWT")
    print("=" * 60)
    sa     = build_suffix_array(b"banana")
    lc, oi = bwt_from_suffix_array(b"banana", sa)
    print(f"  Input          : b'banana'")
    print(f"  Suffix array   : {sa}")
    print(f"  BWT last col   : {lc}  (expected: b'nnbaaa')")
    print(f"  Original index : {oi}  (expected: 3)")
    print(f"  Match          : {lc == b'nnbaaa'}")

    print()
    print("=" * 60)
    print("LZ77 CORRECTNESS")
    print("=" * 60)
    for tc in [b"abababab", b"aabbbccddddee", b"banana", b"hello world hello"]:
        tokens  = lz77_encode(tc)
        enc     = lz77_tokens_to_bytes(tokens, len(tc))
        decoded = lz77_decode(*lz77_bytes_to_tokens(enc))
        ok      = decoded == tc
        print(f"  {'v' if ok else 'x'}  {tc!r:<30}  tokens={len(tokens)}  enc={len(enc)}B  ratio={compression_ratio(tc,enc):.3f}")

    print()
    print("=" * 60)
    print("LZSS CORRECTNESS")
    print("=" * 60)
    for tc in [b"abababab", b"aabbbccddddee", b"banana", b"hello world hello"]:
        enc     = lzss_encode(tc)
        decoded = lzss_decode(enc)
        ok      = decoded == tc
        print(f"  {'v' if ok else 'x'}  {tc!r:<30}  enc={len(enc)}B  ratio={compression_ratio(tc,enc):.3f}")

    print()
    print("=" * 60)
    print("LZ78 CORRECTNESS")
    print("=" * 60)
    for tc in [b"abababab", b"aabbbccddddee", b"banana", b"hello world hello"]:
        tokens  = lz78_encode(tc)
        enc     = lz78_tokens_to_bytes(tokens, len(tc))
        decoded = lz78_decode(*lz78_bytes_to_tokens(enc))
        ok      = decoded == tc
        print(f"  {'v' if ok else 'x'}  {tc!r:<30}  tokens={len(tokens)}  enc={len(enc)}B  ratio={compression_ratio(tc,enc):.3f}")

    print()
    print("=" * 60)
    print("LZW CORRECTNESS")
    print("=" * 60)
    for tc in [b"abababab", b"aabbbccddddee", b"banana", b"hello world hello"]:
        tokens  = lzw_encode(tc)
        enc     = lzw_tokens_to_bytes(tokens, len(tc))
        tok2, _ = lzw_bytes_to_tokens(enc)
        decoded = lzw_decode(tok2)
        ok      = decoded == tc
        print(f"  {'v' if ok else 'x'}  {tc!r:<30}  tokens={len(tokens)}  enc={len(enc)}B  ratio={compression_ratio(tc,enc):.3f}")

    print()
    print("=" * 60)
    print("FILE ROUNDTRIP VERIFICATION")
    print("=" * 60)
    for fname, skip in files:
        path = DATA / fname
        if not path.exists():
            continue
        data = path.read_bytes()[skip:][:SAMPLE]
        ok77 = lz77_decode(*lz77_bytes_to_tokens(lz77_tokens_to_bytes(lz77_encode(data), len(data)))) == data
        okss = lzss_decode(lzss_encode(data)) == data
        ok78 = lz78_decode(*lz78_bytes_to_tokens(lz78_tokens_to_bytes(lz78_encode(data), len(data)))) == data
        okw  = lzw_decode(lzw_bytes_to_tokens(lzw_tokens_to_bytes(lzw_encode(data), len(data)))[0]) == data
        print(f"  {fname:<16}  LZ77={'v' if ok77 else 'x'}  LZSS={'v' if okss else 'x'}  LZ78={'v' if ok78 else 'x'}  LZW={'v' if okw else 'x'}")

    print()
    print("=" * 60)
    print("COMPRESSION RATIO — ALL ALGORITHMS")
    print("=" * 60)
    print(f"\n  (first {SAMPLE//1024} KB of each file)\n")
    print(f"  {'File':<16}  {'Orig KB':>8}  {'LZ77':>7}  {'LZSS':>7}  {'LZ78':>7}  {'LZW':>7}")
    print("  " + "-" * 60)
    for fname, skip in files:
        path = DATA / fname
        if not path.exists():
            continue
        data    = path.read_bytes()[skip:][:SAMPLE]
        orig_kb = len(data) / 1024
        enc77   = lz77_tokens_to_bytes(lz77_encode(data), len(data))
        encss   = lzss_encode(data)
        enc78   = lz78_tokens_to_bytes(lz78_encode(data), len(data))
        encw    = lzw_tokens_to_bytes(lzw_encode(data), len(data))
        print(f"  {fname:<16}  {orig_kb:>8.1f}  {compression_ratio(data,enc77):>7.3f}  "
              f"{compression_ratio(data,encss):>7.3f}  {compression_ratio(data,enc78):>7.3f}  "
              f"{compression_ratio(data,encw):>7.3f}")

    print()
    print("=" * 60)
    print("LZSS: COMPRESSION RATIO vs BUFFER SIZE")
    print("=" * 60)
    path = DATA / "russian.txt"
    if path.exists():
        sample       = path.read_bytes()[:SAMPLE]
        buffer_sizes = [16, 32, 64, 128, 255, 512, 1024, 2048, 4096]
        ratios_lzss  = []
        times_lzss   = []
        print(f"\n  {'Buffer':>8}  {'Ratio':>8}  {'Time (ms)':>10}")
        print("  " + "-" * 30)
        for buf in buffer_sizes:
            t0      = time.perf_counter()
            enc     = lzss_encode(sample, buf)
            elapsed = (time.perf_counter() - t0) * 1000
            r       = compression_ratio(sample, enc)
            ratios_lzss.append(r)
            times_lzss.append(elapsed)
            print(f"  {buf:>8}  {r:>8.3f}  {elapsed:>10.1f}")

        fig, ax1 = plt.subplots(figsize=(9, 5))
        ax1.plot(buffer_sizes, ratios_lzss, marker='o', color='steelblue', label='Ratio')
        ax1.set_xlabel("Buffer size (bytes)")
        ax1.set_ylabel("Compression ratio", color='steelblue')
        ax1.tick_params(axis='y', labelcolor='steelblue')
        ax2 = ax1.twinx()
        ax2.plot(buffer_sizes, times_lzss, marker='s', color='darkorange', linestyle='--', label='Time (ms)')
        ax2.set_ylabel("Encode time (ms)", color='darkorange')
        ax2.tick_params(axis='y', labelcolor='darkorange')
        ax1.set_title("LZSS: Compression Ratio & Time vs Buffer Size (russian.txt)")
        lines = ax1.get_lines() + ax2.get_lines()
        ax1.legend(lines, [l.get_label() for l in lines], loc='upper left')
        ax1.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(TMP / "lzss_buffer_size.png", dpi=150)
        plt.show()
        print(f"  saved -> tmp_task3/lzss_buffer_size.png")

    print()
    print("=" * 60)
    print("LZW: COMPRESSION RATIO vs DICTIONARY SIZE")
    print("=" * 60)
    if path.exists():
        dict_sizes = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65535]
        ratios_lzw = []
        times_lzw  = []
        print(f"\n  {'Dict size':>10}  {'Ratio':>8}  {'Time (ms)':>10}")
        print("  " + "-" * 32)
        for ds in dict_sizes:
            t0      = time.perf_counter()
            tokens  = lzw_encode(sample, max_dict_size=ds)
            enc     = lzw_tokens_to_bytes(tokens, len(sample))
            elapsed = (time.perf_counter() - t0) * 1000
            r       = compression_ratio(sample, enc)
            ratios_lzw.append(r)
            times_lzw.append(elapsed)
            print(f"  {ds:>10}  {r:>8.3f}  {elapsed:>10.1f}")

        fig, ax1 = plt.subplots(figsize=(9, 5))
        ax1.plot(dict_sizes, ratios_lzw, marker='o', color='tomato', label='Ratio')
        ax1.set_xlabel("Max dictionary size")
        ax1.set_ylabel("Compression ratio", color='tomato')
        ax1.tick_params(axis='y', labelcolor='tomato')
        ax2 = ax1.twinx()
        ax2.plot(dict_sizes, times_lzw, marker='s', color='darkgreen', linestyle='--', label='Time (ms)')
        ax2.set_ylabel("Encode time (ms)", color='darkgreen')
        ax2.tick_params(axis='y', labelcolor='darkgreen')
        ax1.set_title("LZW: Compression Ratio & Time vs Dictionary Size (russian.txt)")
        lines = ax1.get_lines() + ax2.get_lines()
        ax1.legend(lines, [l.get_label() for l in lines], loc='upper left')
        ax1.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(TMP / "lzw_dict_size.png", dpi=150)
        plt.show()
        print(f"  saved -> tmp_task3/lzw_dict_size.png")

    print()
    print("Done! Plots saved to tmp_task3/")
