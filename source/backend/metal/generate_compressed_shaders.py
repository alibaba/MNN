#!/usr/bin/env python3
"""Extract embedded Metal shader strings and pass them to the shared packer."""

import argparse
import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "script"))
from pack_embedded_sources import write_cpp_blob


C_STRING = rb'"(?:\\.|[^"\\])*"'
SHADER_PATTERN = re.compile(
    rb'\bMNN_METAL_(?P<fp8>FP8_)?SHADER\s*\(\s*(?P<name>\w+)\s*,\s*'
    rb'(?:R"(?P<delimiter>[A-Za-z0-9_]*)\((?P<raw>.*?)\)(?P=delimiter)"|'
    rb'(?P<literals>(?:' + C_STRING + rb'\s*)+))\s*\)', re.DOTALL,
)


# Match a conditional fragment between two adjacent Metal raw strings.
FP8_FRAGMENT = re.compile(
    rb'\)metal"\s*MNN_METAL_FP8_SOURCE\(\s*R"metal\((.*?)\)metal"\s*,\s*"([^"]*)"\s*\)\s*R"metal\(',
    re.DOTALL,
)


def load_shaders(paths, fp8=True):
    shaders = []
    for path in sorted(paths, key=lambda value: str(value)):
        contents = Path(path).read_bytes()
        if b'MNN_METAL_FP8_SOURCE(' in contents and b'R"metal(' in contents:
            contents = FP8_FRAGMENT.sub(lambda match: match.group(1 if fp8 else 2), contents)
            if b'MNN_METAL_FP8_SOURCE(' in contents:
                raise ValueError(f"Malformed FP8 shader fragment in {path}")
        for match in SHADER_PATTERN.finditer(contents):
            if not fp8 and match.group("fp8"):
                continue
            name = match.group("name").decode("ascii")
            source = match.group("raw")
            if source is None:
                literals = re.findall(C_STRING, match.group("literals"))
                source = "".join(ast.literal_eval(s.decode("utf-8")) for s in literals).encode("utf-8")
            shaders.append((name, source))
    if not shaders:
        raise ValueError("no embedded Metal shader sources found")
    return shaders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--header", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--codec", choices=("lz4", "zlib"), default="lz4")
    parser.add_argument("--no-fp8", action="store_true")
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()

    shaders = load_shaders(args.inputs, fp8=not args.no_fp8)
    original_size, compressed_size = write_cpp_blob(
        args.header, args.source, shaders,
        namespace="MNN::MetalShaderData",
        symbol="gMetalShaderSources",
        null_terminate=True,
        emit_entry_sizes=False,
        codec=args.codec,
        generator_name=Path(__file__).name,
        header_guard="MNN_METAL_COMPRESSED_SHADER_DATA_HPP",
    )
    print(
        f"Compressed {len(shaders)} Metal shaders: "
        f"{original_size} -> {compressed_size} bytes "
        f"({compressed_size / original_size:.1%})"
    )


if __name__ == "__main__":
    main()
