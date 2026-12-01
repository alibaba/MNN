"""Materialize full LTO in a device framework, keeping the host link native."""

import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


def defined_symbols(archive):
    result = subprocess.run(["xcrun", "nm", "-gmU", str(archive)], check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    symbols = {}
    for line in result.stdout.splitlines():
        if " external " in line:
            flags, name = line.rsplit(None, 1)
            symbols.setdefault(name, set()).add(("private external" in flags, "weak " in flags))
    return symbols


def finalize(archive, objects, compiler, sdk, minimum_os):
    symbols = defined_symbols(archive)
    if not symbols:
        raise ValueError("No externally linkable symbols in " + str(archive))
    native = []
    for member in objects.read_text().splitlines():
        with open(member, "rb") as stream:
            magic = stream.read(4)
        if magic == b"\xcf\xfa\xed\xfe":  # MH_MAGIC_64, e.g. hand-written assembler
            native.append(member)
        elif magic not in (b"BC\xc0\xde", b"\xde\xc0\x17\x0b"):
            raise ValueError("Unexpected object format: " + member)

    with tempfile.TemporaryDirectory(dir=str(archive.parent)) as tmp:
        work = Path(tmp)
        names = sorted(symbols)
        (work / "roots.rsp").write_text("".join("-u " + shlex.quote(s) + "\n" for s in names))
        (work / "exports").write_text("\n".join(names) + "\n")
        # A dylib link runs Apple's LTO backend. Only its relocatable object is shipped.
        subprocess.run([compiler, "-arch", "arm64", "-isysroot", sdk, "-miphoneos-version-min=" + minimum_os,
                        "-dynamiclib", "-Wl,@roots.rsp", "-Wl,-exported_symbols_list,exports",
                        "-Xlinker", "-force_load", "-Xlinker", str(archive), "-Wl,-object_path_lto,MNN.lto.o",
                        "-framework", "UIKit", "-framework", "Foundation", "-framework", "Metal",
                        "-framework", "CoreGraphics", "-framework", "CoreVideo", "-framework", "Accelerate",
                        "-o", "intermediate.dylib"], cwd=tmp, check=True)
        output = work / "MNN.a"
        subprocess.run(["xcrun", "libtool", "-static", "-o", str(output), "MNN.lto.o"] + native,
                       cwd=tmp, check=True)
        actual = defined_symbols(output)
        changed = [name for name, flags in symbols.items() if not actual.get(name, set()).intersection(flags)]
        if changed:
            raise ValueError("Native framework lost or changed symbols: " + ", ".join(changed[:10]))
        os.replace(str(output), str(archive))
        print("Native arm64 LTO: verified {} linkable symbols".format(len(symbols)))


if __name__ == "__main__":
    config, library, manifest, clang, sdk, target = sys.argv[1:]
    if config == "Release":
        finalize(Path(library).resolve(), Path(manifest), clang, sdk, target)
