#!/usr/bin/env python3
"""Check that failed model writes reach MNNConvert's exit status.

Requires the onnx Python package and a converter built with
MNN_BUILD_CONVERTER=ON. Run:
    python tools/script/testConvertOutputFailure.py /path/to/MNNConvert

The writable-output controls reload regular/static Relu, QDQ Conv and external-weight
Conv models and check their CPU inference results. Linux /dev/full covers errors
deferred until the small model or weight file is flushed/closed.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper


class ConvertOutputFailureTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="mnn-output-failure-")
        self.addCleanup(temporary.cleanup)
        self.workdir = Path(temporary.name)
        self.model = self.workdir / "relu.onnx"
        graph = helper.make_graph(
            [helper.make_node("Relu", ["input"], ["output"])],
            "output_write_failure",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
        )
        onnx.checker.check_model(model)
        onnx.save(model, str(self.model))

    def convert(self, output, *extra_args):
        return subprocess.run(
            [self.converter, "-f", "ONNX", "--modelFile", str(self.model),
             "--MNNModel", str(output), "--bizCode", "output-write-test",
             *extra_args],
            cwd=str(self.workdir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )

    def assert_write_failed(self, output, *extra_args):
        result = self.convert(output, *extra_args)
        # A crash is not a correctly propagated conversion failure.
        self.assertGreater(result.returncode, 0, result.stdout)
        self.assertNotIn("Converted Success!", result.stdout)
        self.assertIn("Converted Failed!", result.stdout)
        self.assertIn(str(output), result.stdout)

    def use_conv_model(self):
        self.model = self.workdir / "conv.onnx"
        graph = helper.make_graph(
            [helper.make_node("Conv", ["input", "weight", "bias"], ["output"],
                              kernel_shape=[2, 2])],
            "external_weight_write_failure",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 3, 3])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 2, 2])],
            [helper.make_tensor("weight", TensorProto.FLOAT, [1, 1, 2, 2], [1, 2, 3, 4]),
             helper.make_tensor("bias", TensorProto.FLOAT, [1], [0.5])],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
        )
        onnx.checker.check_model(model)
        onnx.save(model, str(self.model))

    def assert_writable_output_and_cpu_inference(self, *extra_args):
        output = self.workdir / "relu.mnn"
        (self.workdir / "input.json").write_text(json.dumps({
            "inputs": [{"name": "input", "shape": [1, 4]}],
            "outputs": ["output"],
        }))
        (self.workdir / "input.txt").write_text("-2 -0.5 0 3\n")
        (self.workdir / "output.txt").write_text("0 0 0 3\n")
        return self.assert_cpu_inference(output, *extra_args)

    def assert_cpu_inference(self, output, *extra_args):
        backend = self.workdir / "cpu.json"
        backend.write_text(json.dumps({"backend": 0, "precision": 1}))
        result = self.convert(output, "--testdir", str(self.workdir),
                              "--testconfig", str(backend), *extra_args)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Converted Success!", result.stdout)
        self.assertIn("TEST_SUCCESS", result.stdout)
        self.assertNotIn("TESTERROR", result.stdout)
        self.assertNotIn("Skip check", result.stdout)
        self.assertGreater(output.stat().st_size, 0)
        return result

    def test_writable_output_and_cpu_inference(self):
        self.assert_writable_output_and_cpu_inference()

    def test_uint8_qdq_conv_and_cpu_inference(self):
        for q_zero, dq_zero in [(128, 128), (0, 0), (None, 0), (0, None), (None, None)]:
            with self.subTest(q_zero=q_zero, dq_zero=dq_zero):
                self.check_qdq_conv(TensorProto.UINT8, q_zero, dq_zero)

    def test_int8_qdq_conv_without_dq_zero_point(self):
        self.check_qdq_conv(TensorProto.INT8, 0, None)

    def check_qdq_conv(self, dtype, q_zero, dq_zero):
        shape = [1, 4, 4, 4]
        identity = [int(i == j) for i in range(4) for j in range(4)]
        initializers = [
            helper.make_tensor("scale", TensorProto.FLOAT, [], [0.125]),
            helper.make_tensor("weight", TensorProto.FLOAT, [4, 4, 1, 1], identity),
        ]

        def zero_input(name, value):
            if value is None:
                return []
            initializers.append(helper.make_tensor(name, dtype, [], [value]))
            return [name]

        graph = helper.make_graph(
            [helper.make_node("QuantizeLinear", ["input", "scale"] + zero_input("qz", q_zero), ["q"]),
             helper.make_node("DequantizeLinear", ["q", "scale"] + zero_input("dz", dq_zero), ["dq"]),
             helper.make_node("Conv", ["dq", "weight"], ["output"], kernel_shape=[1, 1])],
            "qdq_conv",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
            initializers,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
        )
        onnx.checker.check_model(model)
        self.model = self.workdir / "qdq.onnx"
        onnx.save(model, str(self.model))
        (self.workdir / "input.json").write_text(json.dumps({
            "inputs": [{"name": "input", "shape": shape}], "outputs": ["output"],
        }))
        # The inputs lie exactly on the quantization grid and the Conv is identity.
        # With both zero points omitted, exercise codes above the int8 limit.
        start = 128 if q_zero is None and dq_zero is None else 0
        values = " ".join(str((start + i) * 0.125) for i in range(64))
        (self.workdir / "input.txt").write_text(values)
        (self.workdir / "output.txt").write_text(values)
        self.assert_cpu_inference(self.workdir / "qdq.mnn")

    def test_static_writable_output_and_cpu_inference(self):
        result = self.assert_writable_output_and_cpu_inference("--saveStaticModel")
        self.assertIn("gen Static Model", result.stdout)

    def test_missing_parent(self):
        output = self.workdir / "missing" / "relu.mnn"
        self.assert_write_failed(output)
        self.assertFalse(output.exists())

    def test_directory_as_output(self):
        self.assert_write_failed(self.workdir)
        self.assertTrue(self.workdir.is_dir())

    def test_static_missing_parent(self):
        output = self.workdir / "missing" / "relu.mnn"
        self.assert_write_failed(output, "--saveStaticModel")
        self.assertFalse(output.exists())

    def test_static_directory_as_output(self):
        self.assert_write_failed(self.workdir, "--saveStaticModel")
        self.assertTrue(self.workdir.is_dir())

    @unittest.skipUnless(sys.platform.startswith("linux") and Path("/dev/full").exists(),
                         "requires Linux /dev/full")
    def test_buffered_write_failure(self):
        self.assert_write_failed(Path("/dev/full"))

    @unittest.skipUnless(sys.platform.startswith("linux") and Path("/dev/full").exists(),
                         "requires Linux /dev/full")
    def test_static_buffered_write_failure(self):
        self.assert_write_failed(Path("/dev/full"), "--saveStaticModel")

    def test_external_weights_and_cpu_inference(self):
        self.use_conv_model()
        output = self.workdir / "conv.mnn"
        weights = self.workdir / "conv.mnn.weight"
        (self.workdir / "input.json").write_text(json.dumps({
            "inputs": [{"name": "input", "shape": [1, 1, 3, 3], "value": 1}],
            "outputs": ["output"],
        }))
        (self.workdir / "output.txt").write_text("10.5 10.5 10.5 10.5\n")
        backend = self.workdir / "cpu.json"
        backend.write_text(json.dumps({"backend": 0, "precision": 1}))
        result = self.convert(output, "--saveExternalData", "--testdir", str(self.workdir),
                              "--testconfig", str(backend))
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Converted Success!", result.stdout)
        self.assertIn("TEST_SUCCESS", result.stdout)
        self.assertNotIn("TESTERROR", result.stdout)
        self.assertNotIn("Skip check", result.stdout)
        self.assertGreater(output.stat().st_size, 0)
        self.assertGreater(weights.stat().st_size, 0)

    def test_external_weight_open_failure(self):
        self.use_conv_model()
        output = self.workdir / "conv.mnn"
        weights = self.workdir / "conv.mnn.weight"
        weights.mkdir()
        self.assert_write_failed(output, "--saveExternalData")
        self.assertFalse(output.exists())
        self.assertTrue(weights.is_dir())

    @unittest.skipUnless(sys.platform.startswith("linux") and Path("/dev/full").exists(),
                         "requires Linux /dev/full")
    def test_external_weight_buffered_write_failure(self):
        self.use_conv_model()
        output = self.workdir / "conv.mnn"
        weights = self.workdir / "conv.mnn.weight"
        weights.symlink_to("/dev/full")
        self.assert_write_failed(output, "--saveExternalData")
        self.assertFalse(output.exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("converter", nargs="?", default="./MNNConvert")
    args = parser.parse_args()
    converter = Path(args.converter).resolve()
    if not converter.is_file():
        parser.error("MNNConvert not found: " + str(converter))
    ConvertOutputFailureTest.converter = str(converter)
    unittest.main(argv=[sys.argv[0]], verbosity=2)
