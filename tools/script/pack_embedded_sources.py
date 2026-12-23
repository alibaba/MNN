#!/usr/bin/env python3
"""Pack named source/data files into one compressed C++ blob (Python 3 only)."""

import argparse
import re
from pathlib import Path


# Keep the 16-bit match distance used by dev_base's Metal encoder.
# This is MNN's internal LZ4 token stream, not an LZ4 frame.
LZ4_MATCH_DISTANCE_LIMIT = 0xFFFF
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")


def _emit_length(output, length):
    while length >= 255:
        output.append(255)
        length -= 255
    output.append(length)


def compress_lz4_block(source):
    """Encode one block with a deterministic greedy match finder."""
    size = len(source)
    output = bytearray()
    table = {}
    anchor = 0
    offset = 0

    while offset + 4 <= size:
        sequence = source[offset : offset + 4]
        reference = table.get(sequence)
        table[sequence] = offset
        if reference is None or offset - reference > LZ4_MATCH_DISTANCE_LIMIT:
            offset += 1
            continue

        match_length = 4
        while offset + match_length < size and source[reference + match_length] == source[offset + match_length]:
            match_length += 1

        literal_length = offset - anchor
        output.append((min(literal_length, 15) << 4) | min(match_length - 4, 15))
        if literal_length >= 15:
            _emit_length(output, literal_length - 15)
        output.extend(source[anchor:offset])

        match_offset = offset - reference
        output.extend((match_offset & 0xFF, match_offset >> 8))
        if match_length - 4 >= 15:
            _emit_length(output, match_length - 4 - 15)

        match_end = offset + match_length
        update_offset = offset + 1
        while update_offset + 4 <= match_end:
            table[source[update_offset : update_offset + 4]] = update_offset
            update_offset += 1
        offset = match_end
        anchor = offset

    literal_length = size - anchor
    output.append(min(literal_length, 15) << 4)
    if literal_length >= 15:
        _emit_length(output, literal_length - 15)
    output.extend(source[anchor:])
    return bytes(output)


def decompress_lz4_block(source, expected_size):
    """Reference decoder used to verify each blob before writing C++ files."""
    output = bytearray()
    offset = 0

    def read_length(length):
        nonlocal offset
        if length == 15:
            while offset < len(source):
                value = source[offset]
                offset += 1
                length += value
                if value != 255:
                    return length
            raise ValueError("truncated block length")
        return length

    while offset < len(source):
        token = source[offset]
        offset += 1
        literal_length = read_length(token >> 4)
        if literal_length > len(source) - offset or literal_length > expected_size - len(output):
            raise ValueError("invalid block literal length")
        output.extend(source[offset : offset + literal_length])
        offset += literal_length
        if offset == len(source):
            if len(output) != expected_size:
                raise ValueError(f"decoded {len(output)} bytes, expected {expected_size}")
            return bytes(output)
        if len(source) - offset < 2:
            raise ValueError("truncated block match offset")
        match_offset = source[offset] | (source[offset + 1] << 8)
        offset += 2
        match_length = read_length(token & 0x0F) + 4
        if not 0 < match_offset <= len(output) or match_length > expected_size - len(output):
            raise ValueError("invalid block match")
        for _ in range(match_length):
            output.append(output[-match_offset])
    raise ValueError("missing final block sequence")


def _validate_identifier(name):
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError(f"invalid C++ identifier: {name!r}")


def write_cpp_blob(header_path, cpp_path, entries, *, namespace="MNN::EmbeddedData",
                   symbol="gEmbeddedSources", null_terminate=False, emit_entry_sizes=True,
                   generator_name="pack_embedded_sources.py", header_guard=None, codec="lz4"):
    """Write C++ data/offsets for ordered (name, bytes) entries; return (raw size, compressed size)."""
    header_path, cpp_path = Path(header_path), Path(cpp_path)
    if header_path.resolve() == cpp_path.resolve():
        raise ValueError("the header and C++ output paths must be different")
    if any(char in header_path.name for char in '\"\\\n\r'):
        raise ValueError("header filename cannot appear in a C++ include")

    scopes = namespace.split("::")
    guard = header_guard if header_guard is not None else "_".join(scopes + [symbol, "HPP"])
    for identifier in scopes + [symbol, guard]:
        _validate_identifier(identifier)

    raw = bytearray()
    metadata = []
    names = set()
    for name, data in entries:
        _validate_identifier(name)
        if name in names:
            raise ValueError(f"duplicate embedded source name: {name}")
        if null_terminate and b"\0" in data:
            raise ValueError(f"embedded NUL in C-string entry: {name}")
        names.add(name)
        metadata.append((name, len(raw), len(data)))
        raw.extend(data)
        if null_terminate:
            raw.append(0)
    if not metadata:
        raise ValueError("no embedded source entries")

    if codec == "lz4":
        compressed = compress_lz4_block(bytes(raw))
        restored = decompress_lz4_block(compressed, len(raw))
    elif codec == "zlib":
        import zlib
        # level: -1 = zlib default (currently 6), 0 = store only; from 1 to 9, spend more build time for a smaller blob.
        # wbits: use 9..15 for zlib format; the match window is 2**wbits bytes (512 B to 32 KiB, doubling per step).
        # Larger windows can match more distant repeats and improve compression, but use more memory.
        # Here: (level=9, wbits=15), 32 KiB. Tuned iOS: zlib.compressobj(level=4, wbits=14), 16 KiB.
        compressed = zlib.compress(raw, 9)
        restored = zlib.decompress(compressed)
    else:
        raise ValueError(f"unsupported embedded source codec: {codec!r}")
    if restored != raw:
        raise ValueError(f"{codec} round-trip failed for embedded source data")

    banner = f"// Generated by {generator_name}. Do not edit."
    open_scopes = [f"namespace {scope} {{" for scope in scopes] + [""]
    close_scopes = [f"}} // namespace {scope}" for scope in reversed(scopes)] + [""]
    header = [banner, f"#ifndef {guard}", f"#define {guard}", "", "#include <cstddef>", "#include <cstdint>", ""]
    header += open_scopes + [f"extern const uint8_t {symbol}Compressed[];",
                            f"extern const size_t {symbol}CompressedSize;",
                            f"extern const size_t {symbol}OriginalSize;", ""]
    for name, offset, length in metadata:
        header.append(f"static const size_t {name}Offset = {offset};")
        if emit_entry_sizes:
            header.append(f"static const size_t {name}Size = {length};")
    header += [""] + close_scopes + ["#endif", ""]

    cpp = [banner, f'#include "{header_path.name}"', ""] + open_scopes
    cpp.append(f"const uint8_t {symbol}Compressed[] = {{")
    for start in range(0, len(compressed), 16):
        cpp.append("    " + ", ".join(f"0x{value:02x}" for value in compressed[start : start + 16]) + ",")
    cpp += ["};", f"const size_t {symbol}CompressedSize = sizeof({symbol}Compressed);",
            f"const size_t {symbol}OriginalSize = {len(raw)};", ""] + close_scopes

    for path, lines in ((header_path, header), (cpp_path, cpp)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes("\n".join(lines).encode("utf-8"))
    return len(raw), len(compressed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, required=True, help="generated C++ header")
    parser.add_argument("--source", type=Path, required=True, help="generated C++ translation unit")
    parser.add_argument("--entry", action="append", required=True, metavar="NAME=FILE",
                        help="named input file; repeat to pack several files in one block")
    parser.add_argument("--namespace", default="MNN::EmbeddedData", help="C++ namespace for generated data")
    parser.add_argument("--symbol", default="gEmbeddedSources", help="C++ prefix for the blob and its sizes")
    parser.add_argument("--null-terminate", action="store_true", help="append one NUL to each text entry")
    args = parser.parse_args()

    try:
        entries = []
        outputs = {args.header.resolve(), args.source.resolve()}
        for entry in args.entry:
            name, _, filename = entry.partition("=")
            if not name or not filename:
                raise ValueError(f"expected NAME=FILE, got {entry!r}")
            path = Path(filename)
            if path.resolve() in outputs:
                raise ValueError(f"output would overwrite input: {path}")
            entries.append((name, path.read_bytes()))
        original, compressed = write_cpp_blob(args.header, args.source, entries, namespace=args.namespace,
                                              symbol=args.symbol, null_terminate=args.null_terminate)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Compressed {len(entries)} embedded sources: {original} -> {compressed} bytes")


if __name__ == "__main__":
    main()
