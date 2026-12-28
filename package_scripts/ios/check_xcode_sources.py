# check_xcode_sources.py
# MNN
#
# Created on 2026/12/28.
# Copyright © 2018, Alibaba Group Holding Limited
#

"""Check local compile inputs of the MNN target before building the iOS framework."""

import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    root = Path("project/ios")
    project = root / "MNN.xcodeproj/project.pbxproj"
    data = json.loads(subprocess.check_output(["plutil", "-convert", "json", "-o", "-", project]))
    objects = data["objects"]
    targets = (objects[key] for key in objects[data["rootObject"]]["targets"])
    target = next(t for t in targets if t["name"] == "MNN")
    phases = (objects[key] for key in target["buildPhases"])
    sources = next(p for p in phases if p["isa"] == "PBXSourcesBuildPhase")
    parents = {child: key for key, obj in objects.items() for child in obj.get("children", [])}

    def local_path(key):
        obj = objects[key]
        tree = obj["sourceTree"]
        if tree not in ("<group>", "SOURCE_ROOT"):
            return None
        base = local_path(parents[key]) if tree == "<group>" and key in parents else root
        return base / obj.get("path", "") if base is not None else None

    checked = 0
    missing = 0
    for key in sources["files"]:
        # Xcode ignores legacy phase IDs that have no PBXBuildFile object.
        if key not in objects:
            continue
        path = local_path(objects[key]["fileRef"])
        if path is None:
            continue
        checked += 1
        if not path.is_file():
            missing += 1
            print(f"::error file={project}::MNN Compile Sources references missing file {os.path.normpath(path)}")
    print(f"Checked {checked} MNN source files, {missing} missing.")
    return 1 if missing or not checked else 0


if __name__ == "__main__":
    sys.exit(main())
