#
#  test_onnx_recurrent_optional_outputs.py
#  MNN
#
#  Created by MNN on 2026/12/27.
#  Copyright © 2018, Alibaba Group Holding Limited
#

"""Validate ONNX recurrent output slots against ONNX Runtime on CPU."""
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
DIM = (3, 2, 5)
H = 4

class RecurrentOptionalOutputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (BUILD / "MNNConvert").is_file():
            raise unittest.SkipTest(f"Build MNNConvert or set MNN_CONVERTER_TEST_BUILD: {BUILD}")
        cls.artifacts = ROOT / "build" / "recurrent_optional_output_tests"
        cls.artifacts.mkdir(parents=True, exist_ok=True)

    def check_model(self, op, layout, origin):
        rng = np.random.default_rng(5408)
        dims = (1, 2, 5) if layout == "nested" else DIM
        x = rng.normal(0, 0.25, dims).astype(np.float32)
        k = {"GRU": 3, "RNN": 1}[op]
        w = rng.normal(0, 0.25, (1, H * k, dims[-1])).astype(np.float32)
        r = rng.normal(0, 0.25, (1, H * k, H)).astype(np.float32)
        b = np.zeros((1, 2 * H * k), dtype=np.float32)
        names = {"hidden": ["", "y"], "both": ["seq", "y"],
                 "seq": ["seq"], "seq_explicit": ["seq", ""], "unused_named": ["unused", "y"],
                 "collision": ["", "__mnn_omitted_recurrent_output_0"],
                 "multiple": ["", "y"], "optional_input": ["", "y"],
                 "nested": ["", "y"]}[layout]
        output_names = [n for n in names if n and n != "unused"]
        attrs = {"linear_before_reset": 1} if op == "GRU" else {}
        inputs = ["x", "W", "R", "B"]
        weights = [(w, "W"), (r, "R"), (b, "B")]
        if layout == "optional_input":
            inputs.extend(["", "initial"])
            weights.append((np.full((1, dims[1], H), 0.25, dtype=np.float32), "initial"))
        nodes = [h.make_node(op, inputs, names, hidden_size=H, **attrs)]
        if layout == "multiple":
            nodes.append(h.make_node(op, ["x", "W2", "R", "B"], ["", "y2"], hidden_size=H, **attrs))
            weights.append((w * -0.5, "W2"))
            output_names.append("y2")
        if layout == "nested":
            def branch(name):
                return h.make_graph(
                    [h.make_node(op, inputs, ["", name], hidden_size=H, **attrs)],
                    name, [], [h.make_tensor_value_info(name, 1, (1, dims[1], H))])
            nodes = [h.make_node("If", ["cond"], ["y"], then_branch=branch("then_y"),
                                 else_branch=branch("else_y"))]
            weights.append((np.array(True), "cond"))
        graph = h.make_graph(nodes, op, [h.make_tensor_value_info("x", 1, dims)],
                             [h.make_tensor_value_info(name, 1, (dims[0], 1, dims[1], H)
                                                       if name == "seq" else (1, dims[1], H))
                              for name in output_names],
                             [nh.from_array(a, n) for a, n in weights])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(model, full_check=True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        session = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        expected = session.run(output_names, {"x": x})
        with tempfile.TemporaryDirectory(dir=self.artifacts) as temp:
            d = Path(temp)
            onnx.save(model, d / "source.onnx")
            (d / "input.json").write_text(json.dumps({"inputs": [{"name": "x"}], "outputs": output_names}))
            np.savetxt(d / "x.txt", x.ravel(), fmt="%.9g")
            for name, array in zip(output_names, expected):
                # Native comparison reads by *actual* size, so pad expected to
                # maximum possible output size. Shape is checked independently.
                padded = np.zeros(dims[0] * dims[1] * H, dtype=np.float32)
                padded[:array.size] = array.ravel()
                np.savetxt(d / f"{name}.txt", padded, fmt="%.9g")
            cmd = [str(BUILD / "MNNConvert"), "-f", "ONNX", "--modelFile", "source.onnx",
                   "--MNNModel", "converted.mnn", "--bizCode", "test", "--testdir", ".",
                   "--thredhold", "0.0001"]
            if origin:
                cmd.append("--useOriginRNNImpl")
            result = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=60)
            log = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, log)
            self.assertIn("Converted Success!", log)
            for name, array in zip(output_names, expected):
                shape = re.search(rf"^{name}: \(([^)]*)\)", log, re.MULTILINE)
                self.assertIsNotNone(shape, log)
                self.assertEqual(tuple(int(i.strip()) for i in shape.group(1).split(",") if i.strip()),
                                 array.shape, log)
            self.assertIn("TEST_SUCCESS", log)
            self.assertNotIn("TESTERROR", log)

    def test_recurrent(self):
        for op in ("GRU", "RNN"):
            for layout in ("hidden", "both", "seq", "seq_explicit", "unused_named",
                           "collision", "multiple", "optional_input", "nested"):
                for origin in (False, True):
                    with self.subTest(op=op, layout=layout, origin=origin):
                        self.check_model(op, layout, origin)

if __name__ == "__main__":
    unittest.main(verbosity=2)
