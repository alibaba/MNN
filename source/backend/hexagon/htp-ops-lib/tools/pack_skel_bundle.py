#!/usr/bin/env python3
"""
Pack multiple Hexagon DSP skeleton libraries (libMNN_htpops_skelV*.so) into one
CRC32-verified binary bundle ("MHSK" v2) using stdlib LZMA1 (zero third-party
dependencies).

All input ELFs are concatenated (newest architecture first so the common/latest
device decodes only the prefix of the stream and stops early) and compressed as
a single raw LZMA1 stream tuned for 32-bit aligned Hexagon VLIW instruction
packets (lc=2, lp=2, pb=2, 4 MiB dictionary). Cross-architecture code sharing
across V75/V79/V81 is exploited automatically by LZMA's multi-megabyte window.

Bundle layout (all little-endian):
  Header (32 B):
    magic[4]       = b"MHSK"
    version        = 2
    entry_count    = N
    dict_size      = LZMA dictionary size in bytes (e.g. 4 MiB)
    bundle_crc32   = zlib.crc32(entries + payload)
    total_size     = total bundle bytes
    lzma_props     = byte0 = lc + 9 * (lp + 5 * pb), bytes1..3 = 0
    payload_size   = compressed LZMA1 raw stream bytes
  Entries (N * 32 B, starting at offset 32):
    arch           (uint32): e.g. 0x81, 0x79, 0x75
    flags          (uint32): bit0 = FLAG_BCJ_HEXAGON (PC-relative call/add-pc BCJ filter)
    stream_offset  (uint32): byte offset in concatenated uncompressed stream
    raw_size       (uint32): exact uncompressed ELF bytes
    raw_crc32      (uint32): zlib.crc32(raw_elf)
    reserved[3]    (uint32): 0, 0, 0
  Payload (at offset 32 + N * 32, length payload_size):
    Raw LZMA1 stream compressing concat(BCJ(ELF[0]), ..., BCJ(ELF[N-1])).
"""

from __future__ import annotations

import argparse
import lzma
import os
import re
import struct
import sys
import zlib

MAGIC = b"MHSK"
VERSION = 2
FLAG_BCJ_HEXAGON = 1
HEADER_FMT = "<4sIIIIIII"
ENTRY_FMT = "<IIIIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)

# Tuned for 32-bit aligned Hexagon VLIW instruction streams (lc + lp <= 4).
DEFAULT_LC = 2
DEFAULT_LP = 2
DEFAULT_PB = 2
DEFAULT_DICT_SIZE = 4 * 1024 * 1024


def bcj_hexagon_transform(data: bytes, encode: bool = True) -> bytes:
    """
    Exact bijective Hexagon BCJ filter converting PC-relative call #r22:2 and
    immext+add(pc, ##imm) immediates to/from absolute offsets so cross-arch
    LZMA1 matching is preserved even when function addresses shift across V75/V79/V81.
    """
    arr = bytearray(data)
    n_words = len(arr) // 4
    pkt_idx = 0
    for idx in range(n_words):
        off = idx * 4
        w = struct.unpack_from("<I", arr, off)[0]
        if (w >> 25) == 0x2D and (w & 1) == 0:
            imm = (((w >> 16) & 0x1FF) << 13) | ((w >> 1) & 0x1FFF)
            imm = ((imm + pkt_idx) if encode else (imm - pkt_idx)) & 0x3FFFFF
            w = (w & 0xFE00C001) | (((imm >> 13) & 0x1FF) << 16) | ((imm & 0x1FFF) << 1)
            struct.pack_into("<I", arr, off, w)
        elif idx > 0 and (w >> 16) == 0x6A49 and ((w >> 13) & 1) == 0 and ((w >> 5) & 3) == 0:
            prev = struct.unpack_from("<I", arr, off - 4)[0]
            prev_pp = (prev >> 14) & 3
            if (prev >> 28) == 0 and prev_pp in (1, 2):
                hi26 = (((prev >> 16) & 0xFFF) << 14) | (prev & 0x3FFF)
                lo6 = (w >> 7) & 0x3F
                imm32 = (hi26 << 6) | lo6
                pc_bytes = pkt_idx * 4
                imm32 = ((imm32 + pc_bytes) if encode else (imm32 - pc_bytes)) & 0xFFFFFFFF
                hi26_new = imm32 >> 6
                lo6_new = imm32 & 0x3F
                prev_new = (prev & 0xF000C000) | (((hi26_new >> 14) & 0xFFF) << 16) | (hi26_new & 0x3FFF)
                w = (w & 0xFFFFE07F) | (lo6_new << 7)
                struct.pack_into("<I", arr, off - 4, prev_new)
                struct.pack_into("<I", arr, off, w)
        pp = (w >> 14) & 3
        if pp == 3 or pp == 0:
            pkt_idx = idx + 1
    return bytes(arr)


def parse_arch_and_validate_elf(path: str) -> tuple[int, bytes]:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 52 or data[:4] != b"\x7fELF":
        raise ValueError(f"{path}: not a valid ELF file")
    e_machine, = struct.unpack_from("<H", data, 18)
    e_flags, = struct.unpack_from("<I", data, 36)
    if e_machine != 164:  # EM_QDSP6
        raise ValueError(f"{path}: expected EM_QDSP6 (164), got {e_machine}")
    elf_arch = e_flags & 0xFF
    m = re.search(r"V([0-9A-Fa-f]{2})\.so$", os.path.basename(path))
    if m:
        name_arch = int(m.group(1), 16)
        if name_arch != elf_arch:
            raise ValueError(
                f"{path}: filename arch V{name_arch:02X} != ELF e_flags arch V{elf_arch:02X}"
            )
    return elf_arch, data


def make_lzma1_filters(lc: int, lp: int, pb: int, dict_size: int, preset: int) -> list[dict]:
    return [
        {
            "id": lzma.FILTER_LZMA1,
            "preset": preset,
            "dict_size": dict_size,
            "lc": lc,
            "lp": lp,
            "pb": pb,
        }
    ]


def pack_bundle(
    inputs: list[str],
    first_arch_opt: str | None = None,
    dict_size: int = DEFAULT_DICT_SIZE,
    lc: int = DEFAULT_LC,
    lp: int = DEFAULT_LP,
    pb: int = DEFAULT_PB,
) -> tuple[bytes, dict[int, bytes]]:
    arch_map: dict[int, bytes] = {}
    for path in inputs:
        arch, data = parse_arch_and_validate_elf(path)
        if arch in arch_map:
            raise ValueError(f"duplicate architecture V{arch:02X}: {path}")
        arch_map[arch] = data

    if not arch_map:
        raise ValueError("no input skeleton .so files provided")
    if len(arch_map) > 64:
        raise ValueError(f"too many skeleton entries ({len(arch_map)} > 64)")

    # Default order: newest architecture first (e.g. V81, V79, V75) so early-stop
    # streaming decode finishes fastest on latest flagship devices.
    ordered_arches = sorted(arch_map.keys(), reverse=True)
    if first_arch_opt:
        first_arch = int(first_arch_opt.lstrip("Vv"), 16)
        if first_arch not in arch_map:
            raise ValueError(f"--base V{first_arch:02X} not found in inputs")
        ordered_arches = [first_arch] + [a for a in ordered_arches if a != first_arch]

    concat = bytearray()
    entries_buf = bytearray()
    for arch in ordered_arches:
        raw = arch_map[arch]
        raw_crc = zlib.crc32(raw) & 0xFFFFFFFF
        stream_off = len(concat)
        filtered = bcj_hexagon_transform(raw, encode=True)
        concat.extend(filtered)
        entries_buf.extend(struct.pack(ENTRY_FMT, arch, FLAG_BCJ_HEXAGON, stream_off, len(raw), raw_crc, 0, 0, 0))
        print(f"  [ENTRY] V{arch:02X}: raw={len(raw)/1024:7.1f} KB, stream_off={stream_off:,} B, crc32={raw_crc:08x}")

    if len(concat) > 32 * 1024 * 1024:
        raise ValueError(f"concatenated raw skeletons exceed 32 MiB runtime limit ({len(concat)} bytes)")

    eff_dict = max(65536, min(dict_size, max(65536, len(concat))))
    filters = make_lzma1_filters(lc, lp, pb, eff_dict, preset=9 | lzma.PRESET_EXTREME)
    payload = lzma.compress(bytes(concat), format=lzma.FORMAT_RAW, filters=filters)

    props_byte = lc + 9 * (lp + 5 * pb)
    body = bytes(entries_buf) + payload
    bundle_crc = zlib.crc32(body) & 0xFFFFFFFF
    total_size = HEADER_SIZE + len(body)
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        len(ordered_arches),
        eff_dict,
        bundle_crc,
        total_size,
        props_byte,
        len(payload),
    )
    bundle = header + body
    print(
        f"Bundle summary (MHSK v{VERSION} LZMA1 lc={lc}/lp={lp}/pb={pb} dict={eff_dict//1024}KB): "
        f"{len(ordered_arches)} arches, raw={len(concat)/1024:.1f} KB -> "
        f"total={total_size/1024:.1f} KB ({total_size:,} B), crc32={bundle_crc:08x}"
    )
    return bundle, arch_map


def verify_bundle(bundle: bytes, expected_map: dict[int, bytes]) -> None:
    magic, version, entry_count, dict_size, bundle_crc, total_size, props_byte, payload_size = struct.unpack_from(
        HEADER_FMT, bundle, 0
    )
    assert magic == MAGIC and version == VERSION and total_size == len(bundle)
    assert (zlib.crc32(bundle[HEADER_SIZE:]) & 0xFFFFFFFF) == bundle_crc
    payload_offset = HEADER_SIZE + entry_count * ENTRY_SIZE
    assert payload_offset + payload_size == total_size

    lc = props_byte % 9
    rem = props_byte // 9
    lp = rem % 5
    pb = rem // 5
    filters = [{"id": lzma.FILTER_LZMA1, "dict_size": dict_size, "lc": lc, "lp": lp, "pb": pb}]
    decompressed = lzma.decompress(bundle[payload_offset : payload_offset + payload_size], format=lzma.FORMAT_RAW, filters=filters)

    for i in range(entry_count):
        arch, flags, stream_off, raw_sz, raw_crc, _, _, _ = struct.unpack_from(
            ENTRY_FMT, bundle, HEADER_SIZE + i * ENTRY_SIZE
        )
        assert flags in (0, FLAG_BCJ_HEXAGON)
        restored = decompressed[stream_off : stream_off + raw_sz]
        if flags & FLAG_BCJ_HEXAGON:
            restored = bcj_hexagon_transform(restored, encode=False)
        assert len(restored) == raw_sz
        assert (zlib.crc32(restored) & 0xFFFFFFFF) == raw_crc
        assert restored == expected_map[arch], f"mismatch on V{arch:02X}"
    print(f"Verified all {entry_count} architectures: 100% bit-exact match.")


def emit_incbin_asm(asm_path: str, bundle_path: str) -> None:
    abs_bundle = os.path.abspath(bundle_path)
    content = (
        "/* Auto-generated by pack_skel_bundle.py; do not edit. */\n"
        '.section .rodata,"a",%progbits\n'
        ".global g_mnn_htp_skel_bundle_data\n"
        ".hidden g_mnn_htp_skel_bundle_data\n"
        ".type g_mnn_htp_skel_bundle_data, %object\n"
        ".balign 8\n"
        "g_mnn_htp_skel_bundle_data:\n"
        f'    .incbin "{abs_bundle}"\n'
        "g_mnn_htp_skel_bundle_end:\n"
        ".size g_mnn_htp_skel_bundle_data, g_mnn_htp_skel_bundle_end - g_mnn_htp_skel_bundle_data\n"
        ".global g_mnn_htp_skel_bundle_size\n"
        ".hidden g_mnn_htp_skel_bundle_size\n"
        ".type g_mnn_htp_skel_bundle_size, %object\n"
        ".balign 8\n"
        "g_mnn_htp_skel_bundle_size:\n"
        "    .quad g_mnn_htp_skel_bundle_end - g_mnn_htp_skel_bundle_data\n"
        ".size g_mnn_htp_skel_bundle_size, 8\n"
        '.section .note.GNU-stack,"",%progbits\n'
    )
    os.makedirs(os.path.dirname(os.path.abspath(asm_path)), exist_ok=True)
    with open(asm_path, "w") as f:
        f.write(content)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack multiple Hexagon skel .so files into one MHSK v2 LZMA1 bundle.")
    ap.add_argument("-o", "--out", required=True, help="Output bundle binary path")
    ap.add_argument("--base", default=None, help="First arch in stream (e.g. V81 or 81); default newest arch first")
    ap.add_argument("--emit-asm", default=None, help="Optional .S file embedding the bundle in .rodata via .incbin")
    ap.add_argument("--no-verify", action="store_true", help="Skip round-trip bit-exact verification")
    ap.add_argument("inputs", nargs="+", help="Input libMNN_htpops_skelV*.so files")
    args = ap.parse_args()

    bundle, expected_map = pack_bundle(args.inputs, args.base)
    if not args.no_verify:
        verify_bundle(bundle, expected_map)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(bundle)
    if args.emit_asm:
        emit_incbin_asm(args.emit_asm, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
