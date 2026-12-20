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
    rb'\bMNN_METAL_SHADER\s*\(\s*(\w+)\s*,\s*(?:R"([A-Za-z0-9_]*)\((.*?)\)\2"|'
    rb'((?:' + C_STRING + rb'\s*)+))\s*\)', re.DOTALL,
)


def load_shaders(paths):
    shaders = []
    for path in sorted(paths, key=lambda value: str(value)):
        contents = Path(path).read_bytes()
        for match in SHADER_PATTERN.finditer(contents):
            name = match.group(1).decode("ascii")
            source = match.group(3)
            if source is None:
                literals = re.findall(C_STRING, match.group(4))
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
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()

    shaders = load_shaders(args.inputs)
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
