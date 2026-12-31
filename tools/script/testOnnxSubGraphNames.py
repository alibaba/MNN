#!/usr/bin/env python3
"""Check ONNX conversion for nested subgraphs that share the same graph name.

Requires the onnx Python package and a converter built with
MNN_BUILD_CONVERTER=ON. Run:
    python tools/script/testOnnxSubGraphNames.py /path/to/MNNConvert
"""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper


def value_info(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4])


def build_model():
    then_branch = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["then_out"])],
        "same_graph",
        [],
        [value_info("then_out")],
    )
    inner_then = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["inner_then_out"])],
        "same_graph",
        [],
        [value_info("inner_then_out")],
    )
    inner_else = helper.make_graph(
        [helper.make_node("Neg", ["x"], ["inner_else_out"])],
        "same_graph",
        [],
        [value_info("inner_else_out")],
    )
    inner_if = helper.make_node(
        "If",
        ["cond"],
        ["inner_out"],
        name="inner_if",
        then_branch=inner_then,
        else_branch=inner_else,
    )
    else_branch = helper.make_graph(
        [inner_if],
        "same_graph",
        [],
        [value_info("inner_out")],
    )
    outer_if = helper.make_node(
        "If",
        ["cond"],
        ["y"],
        name="outer_if",
        then_branch=then_branch,
        else_branch=else_branch,
    )
    graph = helper.make_graph(
        [outer_if],
        "same_graph",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
        ],
        [value_info("y")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model)
    return model


class OnnxSubGraphNamesTest(unittest.TestCase):
    def test_nested_subgraphs_with_duplicate_names_convert(self):
        with tempfile.TemporaryDirectory(prefix="mnn-subgraph-names-") as temporary:
            workdir = Path(temporary)
            model_path = workdir / "duplicate_subgraphs.onnx"
            output_path = workdir / "duplicate_subgraphs.mnn"
            onnx.save(build_model(), str(model_path))
            result = subprocess.run(
                [
                    self.converter,
                    "-f",
                    "ONNX",
                    "--modelFile",
                    str(model_path),
                    "--MNNModel",
                    str(output_path),
                ],
                cwd=str(workdir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("Converted Success!", result.stdout)
            self.assertGreater(output_path.stat().st_size, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("converter", nargs="?", default="./MNNConvert")
    args = parser.parse_args()
    converter = Path(args.converter).resolve()
    if not converter.is_file():
        parser.error("MNNConvert not found: " + str(converter))
    OnnxSubGraphNamesTest.converter = str(converter)
    unittest.main(argv=[sys.argv[0]], verbosity=2)
