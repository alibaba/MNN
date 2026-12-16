# compare_linkmap.py
# MNN
# Created on 2026/12/16.
# Copyright © 2018, Alibaba Group Holding Limited

"""Compare live symbol sizes attributed to inputs by two Apple linker maps."""

import argparse
from collections import Counter
from pathlib import Path
import re


OBJECT = re.compile(r"\[\s*(\d+)\]\s+(.+)")
SYMBOL = re.compile(r"0x[\da-fA-F]+\s+(0x[\da-fA-F]+)\s+\[\s*(\d+)\]\s+(.+)")
ARCHIVE_MEMBER = re.compile(r"(.+?)(?:\[\d+\])?\(([^()]+)\)")


def group_name(object_path, library):
    member = ARCHIVE_MEMBER.fullmatch(object_path)
    name = Path(member[1] if member else object_path).name
    if library is None:
        return name
    if member and name == library:
        return member[2]
    return None


def read_map(path, library, symbols=False):
    arch = None
    section = None
    groups = {}
    sizes = Counter()
    saw_symbol = False
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if line == "# Dead Stripped Symbols:":
                break
            if line.startswith("# Arch:"):
                arch = line.split(":", 1)[1].strip()
            if line in ("# Object files:", "# Sections:", "# Symbols:"):
                section = line
            if not line or line.startswith("#"):
                continue
            if section == "# Object files:":
                obj = OBJECT.fullmatch(line)
                if not obj:
                    raise ValueError(f"{path}:{number}: invalid object entry")
                groups[int(obj[1])] = group_name(obj[2], library)
            elif section == "# Symbols:":
                symbol = SYMBOL.fullmatch(line)
                if not symbol or int(symbol[2]) not in groups:
                    raise ValueError(f"{path}:{number}: invalid symbol or unknown object")
                saw_symbol = True
                group = groups[int(symbol[2])]
                if group is not None:
                    sizes[symbol[3] if symbols else group] += int(symbol[1], 16)
    if not arch or not saw_symbol:
        raise ValueError(f"{path}: expected an Apple LinkMap with an architecture and live symbols")
    return arch, sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--library", help="show members of this archive or static framework binary, e.g. MNN")
    parser.add_argument("--symbols", action="store_true", help="group live bytes by symbol name, including LTO objects")
    args = parser.parse_args()
    try:
        base_arch, base = read_map(args.base, args.library, args.symbols)
        arch, candidate = read_map(args.candidate, args.library, args.symbols)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if arch != base_arch:
        parser.error(f"architecture mismatch: {base_arch} vs {arch}")
    if args.library and not (base or candidate):
        parser.error(f"no live symbols attributed to archive {args.library!r} in either map")

    before, after = sum(base.values()), sum(candidate.values())
    print(f"Live symbol bytes ({arch}, {args.library or 'all inputs'})")
    label = "Symbol" if args.symbols else "Input"
    print(f"{'Base':>12} {'Candidate':>12} {'Delta':>12}  {label}")
    print(f"{before:12} {after:12} {after - before:+12}  TOTAL")
    changed = [name for name in base.keys() | candidate.keys() if base[name] != candidate[name]]
    changed.sort(key=lambda name: (-abs(candidate[name] - base[name]), name))
    for name in changed[:10]:
        display = name[:140] + "..." if args.symbols and len(name) > 140 else name
        print(f"{base[name]:12} {candidate[name]:12} {candidate[name] - base[name]:+12}  {display}")


if __name__ == "__main__":
    main()
