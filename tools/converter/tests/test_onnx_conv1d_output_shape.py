#
#  test_onnx_conv1d_output_shape.py
#  MNN
#
#  Created by MNN on 2026/12/27.
#  Copyright © 2018, Alibaba Group Holding Limited
#

"""Check ONNX 1-D convolution output ranks and values on the native CPU converter."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get("MNN_CONVERTER_TEST_BUILD", ROOT / "build")).resolve()


class ConvOutputShapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (BUILD / "MNNConvert").is_file():
            raise unittest.SkipTest(f"Build MNNConvert or set MNN_CONVERTER_TEST_BUILD: {BUILD}")
        cls.artifacts = ROOT / "build" / "onnx_conv_output_shape_tests"
        cls.artifacts.mkdir(parents=True, exist_ok=True)

    def check_model(self, op, rank, tail, collision=False):
        random = np.random.default_rng(5409)
        x = random.normal(0, 0.25, (2, 4, 16) if rank == 3 else (2, 4, 16, 5)).astype(np.float32)
        channels = (4, 6) if op == "ConvTranspose" else (6, 4)
        w = random.normal(0, 0.25, channels + ((3,) if rank == 3 else (3, 3))).astype(np.float32)
        bias = random.normal(0, 0.25, (6,)).astype(np.float32)
        output_shape = (2, 6, 18 if op == "ConvTranspose" else 14)
        if rank == 4:
            output_shape += (7 if op == "ConvTranspose" else 3,)
        nodes = [h.make_node(op, ["x", "w", "b"], ["y" if tail is None else "conv_out"])]
        if tail in ("Relu", "Relu_both"):
            nodes.append(h.make_node("Relu", ["conv_out"], ["y"]))
        elif tail == "Softmax":
            nodes.append(h.make_node("Softmax", ["conv_out"], ["y"], axis=-1))
        outputs = ["y", "conv_out"] if tail == "Relu_both" else ["y"]
        if collision:
            occupied_name = "y__mnn_internal_1"
            nodes.append(h.make_node("Neg", ["y"], [occupied_name]))
            outputs.append(occupied_name)
        graph = h.make_graph(nodes, op, [h.make_tensor_value_info("x", 1, x.shape)],
                             [h.make_tensor_value_info(name, 1, output_shape) for name in outputs],
                             [nh.from_array(value, name) for value, name in ((w, "w"), (bias, "b"))])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(model, full_check=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        expected = session.run(outputs, {"x": x})
        with tempfile.TemporaryDirectory(dir=self.artifacts) as temp:
            directory = Path(temp)
            onnx.save(model, directory / "source.onnx")
            (directory / "input.json").write_text(json.dumps({"inputs": [{"name": "x"}], "outputs": outputs}))
            np.savetxt(directory / "x.txt", x.ravel(), fmt="%.9g")
            for name, array in zip(outputs, expected):
                np.savetxt(directory / f"{name}.txt", array.ravel(), fmt="%.9g")
            result = subprocess.run(
                [str(BUILD / "MNNConvert"), "-f", "ONNX", "--modelFile", "source.onnx",
                 "--MNNModel", "converted.mnn", "--bizCode", "test", "--testdir", ".",
                 "--thredhold", "0.0001"],
                cwd=directory, capture_output=True, text=True, timeout=60,
            )
            log = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, log)
            self.assertIn("Converted Success!", log)
            for name, array in zip(outputs, expected):
                shape = re.search(rf"^{name}: \(([^)]*)\)", log, re.MULTILINE)
                self.assertIsNotNone(shape, log)
                dims = tuple(int(i.strip()) for i in shape.group(1).split(",") if i.strip())
                self.assertEqual(dims, array.shape, log)
            self.assertIn("TEST_SUCCESS", log)
            self.assertNotIn("TESTERROR", log)

    def test_conv_output(self):
        for op in ("Conv", "ConvTranspose"):
            for rank in (3, 4):
                for tail in (None, "Relu", "Softmax", "Relu_both"):
                    with self.subTest(op=op, rank=rank, tail=tail):
                        self.check_model(op, rank, tail)

    def test_existing_tensor_name(self):
        for op in ("Conv", "ConvTranspose"):
            for tail in (None, "Relu"):
                with self.subTest(op=op, tail=tail):
                    self.check_model(op, 3, tail, collision=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
