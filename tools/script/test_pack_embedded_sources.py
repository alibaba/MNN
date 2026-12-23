#!/usr/bin/env python3
"""Run with python3 -B tools/script/test_pack_embedded_sources.py (requires CXX)."""

import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

from pack_embedded_sources import compress_lz4_block, decompress_lz4_block, write_cpp_blob


PACKER = Path(__file__).resolve().with_name("pack_embedded_sources.py")
SOURCE_DIR = PACKER.parents[2] / "source"


class EmbeddedSourceTest(unittest.TestCase):
    def test_block_round_trip(self):
        for data in (b"", b"123", bytes(range(256)), b"x" * 8192,
                     b"abcd" + b"z" * 30 + b"abcd" * 300):
            with self.subTest(length=len(data)):
                packed = compress_lz4_block(data)
                self.assertEqual(decompress_lz4_block(packed, len(data)), data)
                self.assertEqual(compress_lz4_block(data), packed)

    def test_invalid_blocks(self):
        for block, size in ((b"", 0), (b"\xf0\xff", 300), (b"\x20a", 2), (b"\x10a\x01", 5),
                            (b"\x10a\x00\0\0", 5), (b"\x10a\x02\0\0", 5),
                            (b"\x10a\x01\0", 5), (b"\x10a\x01\0\0", 4),
                            (b"\x1fa\x01\0\xff", 300), (b"\x10a", 2)):
            with self.subTest(block=block, size=size), self.assertRaises(ValueError):
                decompress_lz4_block(block, size)

    def test_invalid_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            header, source = [Path(directory) / f"fixture.{suffix}" for suffix in ("hpp", "cpp")]
            for entries in ([], [("bad-name", b"x")], [("Nul", b"\0")], [("Dup", b"a"), ("Dup", b"b")]):
                with self.subTest(entries=entries), self.assertRaises(ValueError):
                    write_cpp_blob(header, source, entries, null_terminate=True)
            self.assertFalse(header.exists())
            self.assertFalse(source.exists())

    def test_zlib_cpp_blob(self):
        entries = [("First", b"shader\n" * 200), ("Second", b"other\n")]
        expected = b"".join(data + b"\0" for _, data in entries)
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "blob.hpp"
            source = Path(directory) / "blob.cpp"
            raw_size, compressed_size = write_cpp_blob(header, source, entries, codec="zlib", null_terminate=True)
            payload = bytes(int(value, 16) for value in re.findall(r"0x([0-9a-f]{2})", source.read_text()))
            self.assertEqual(len(payload), compressed_size)
            self.assertEqual(raw_size, len(expected))
            self.assertEqual(zlib.decompress(payload), expected)
            with self.assertRaisesRegex(ValueError, "unsupported embedded source codec"):
                write_cpp_blob(header, source, entries, codec="unknown")

    def test_cli_and_cpp_decoder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "first.txt").write_bytes(b"hello\r\n")
            (root / "second.txt").write_bytes(b"a" * 512)
            (root / "empty.txt").write_bytes(b"")
            (root / "raw.bin").write_bytes(b"\x00\xff\x00")

            def pack(stem, *args):
                command = [sys.executable, str(PACKER), "--header", str(root / f"{stem}.hpp"),
                           "--source", str(root / f"{stem}.cpp"), "--namespace", f"Fixture::{stem}", *args]
                return subprocess.run(command, check=True, stdout=subprocess.PIPE)

            pack("Text", "--null-terminate", "--entry", f"First={root / 'first.txt'}",
                 "--entry", f"Second={root / 'second.txt'}", "--entry", f"Empty={root / 'empty.txt'}")
            pack("Binary", "--entry", f"Raw={root / 'raw.bin'}")
            main = root / "main.cpp"
            main.write_text(CPP_TEST, encoding="utf-8")
            executable = root / "roundtrip"
            compiler = shlex.split(os.environ.get("CXX", "c++"))
            subprocess.run(compiler + ["-std=c++11", "-Wall", "-Wextra", "-Werror", "-fno-exceptions", "-fno-rtti",
                                       "-I", str(SOURCE_DIR), str(main), str(root / "Text.cpp"),
                                       str(root / "Binary.cpp"), "-o", str(executable)], check=True)
            subprocess.run([str(executable)], check=True)


CPP_TEST = r'''
#include <algorithm>
#include <cassert>
#include <cstring>
#include <vector>
#include "core/EmbeddedSourceLz4.hpp"
#include "Text.hpp"
#include "Binary.hpp"

using MNN::EmbeddedSource::decodeLz4Block;

int main() {
    namespace Text = Fixture::Text;
    namespace Binary = Fixture::Binary;
    std::vector<uint8_t> text(Text::gEmbeddedSourcesOriginalSize);
    assert(decodeLz4Block(Text::gEmbeddedSourcesCompressed, Text::gEmbeddedSourcesCompressedSize,
                          text.data(), text.size()));
    assert(Text::FirstOffset == 0 && Text::FirstSize == 7 && Text::SecondOffset == 8);
    assert(std::memcmp(text.data() + Text::FirstOffset, "hello\r\n", Text::FirstSize + 1) == 0);
    const auto* second = text.data() + Text::SecondOffset;
    assert(Text::SecondSize == 512 && second[Text::SecondSize] == 0);
    assert(std::all_of(second, second + Text::SecondSize, [](uint8_t b) { return b == 'a'; }));
    assert(Text::EmptySize == 0 && Text::EmptyOffset == 521 && text[Text::EmptyOffset] == 0);

    uint8_t bytes[3];
    const uint8_t expected[] = {0, 255, 0};
    assert(Binary::RawOffset == 0 && Binary::RawSize == sizeof(bytes));
    assert(decodeLz4Block(Binary::gEmbeddedSourcesCompressed, Binary::gEmbeddedSourcesCompressedSize,
                          bytes, sizeof(bytes)));
    assert(std::memcmp(bytes, expected, sizeof(bytes)) == 0);
    assert(!decodeLz4Block(Binary::gEmbeddedSourcesCompressed, Binary::gEmbeddedSourcesCompressedSize,
                           bytes, sizeof(bytes) - 1));
    assert(!decodeLz4Block(Text::gEmbeddedSourcesCompressed, Text::gEmbeddedSourcesCompressedSize - 1,
                           text.data(), text.size()));
    const uint8_t empty[] = {0};
    const uint8_t invalidOffset[] = {0x10, 'a', 0, 0, 0};
    const uint8_t missingFinalSequence[] = {0x10, 'a', 1, 0};
    assert(decodeLz4Block(empty, sizeof(empty), nullptr, 0));
    assert(!decodeLz4Block(nullptr, 0, nullptr, 0));
    assert(!decodeLz4Block(invalidOffset, sizeof(invalidOffset), text.data(), 5));
    assert(!decodeLz4Block(missingFinalSequence, sizeof(missingFinalSequence), text.data(), 5));
}
'''


if __name__ == "__main__":
    unittest.main()
