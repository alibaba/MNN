#
#  test_constant_of_shape.py
#  MNN
#
#  Created by MNN.
#

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

try:
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper as nh
except ImportError:
    np = None
    onnx = None

ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get("MNN_CONVERTER_TEST_BUILD", ROOT / "build")).resolve()

CASES = {
    "ctl_i32": {
        "dtype": T.INT32,
        "numpy": np.int32 if np is not None else None,
        "values": [7],
        "blob_type": "DT_INT32",
        "blob_field": "int32s",
        "blob_values": [7],
        "runtime": [7, 7, 7, 7],
        "runtime_kind": "int",
    },
    "ctl_f32": {
        "dtype": T.FLOAT,
        "numpy": np.float32 if np is not None else None,
        "values": [1.5],
        "blob_type": "DT_FLOAT",
        "blob_field": "float32s",
        "blob_values": [1.5],
        "runtime": [1.5, 1.5, 1.5, 1.5],
        "runtime_kind": "float",
    },
    "trig_i64_small": {
        "dtype": T.INT64,
        "numpy": np.int64 if np is not None else None,
        "values": [7],
        "blob_type": "DT_INT64",
        "blob_field": "int64s",
        "blob_values": [7],
        "runtime": [7, 7, 7, 7],
        "runtime_kind": "int",
    },
    "trig_i64_large": {
        "dtype": T.INT64,
        "numpy": np.int64 if np is not None else None,
        "values": [3000000000],
        "blob_type": "DT_INT64",
        "blob_field": "int64s",
        "blob_values": [3000000000],
        "runtime": [3000000000, 3000000000, 3000000000, 3000000000],
        "runtime_kind": "int",
    },
    "trig_i8": {
        "dtype": T.INT8,
        "numpy": np.int8 if np is not None else None,
        "values": [7],
        "blob_type": "DT_INT8",
        "blob_field": "int8s",
        "blob_values": [7],
        "runtime": None,
        "runtime_kind": "int",
    },
    "trig_u8": {
        "dtype": T.UINT8,
        "numpy": np.uint8 if np is not None else None,
        "values": [7],
        "blob_type": "DT_UINT8",
        "blob_field": "uint8s",
        "blob_values": [7],
        "runtime": [7, 7, 7, 7],
        "runtime_kind": "int",
    },
    "trig_f16": {
        "dtype": T.FLOAT16,
        "numpy": np.float16 if np is not None else None,
        "values": [1.5],
        "blob_type": "DT_FLOAT",
        "blob_field": "float32s",
        "blob_values": [1.5],
        "runtime": [1.5, 1.5, 1.5, 1.5],
        "runtime_kind": "float",
    },
}


class ConstantOfShapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if onnx is None:
            raise unittest.SkipTest("onnx/numpy not installed")
        cls.tools = {
            name: BUILD / name
            for name in ("MNNConvert", "MNNDump2Json", "MNNV2Basic.out")
        }
        if not all(path.is_file() for path in cls.tools.values()):
            raise unittest.SkipTest(
                f"Build converter tools or set MNN_CONVERTER_TEST_BUILD: {BUILD}"
            )
        artifacts = ROOT / "build" / "constant_of_shape_converter_tests"
        artifacts.mkdir(parents=True, exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(dir=artifacts)
        cls.path = Path(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_tool(self, name, *args):
        result = subprocess.run(
            [str(self.tools[name]), *map(str, args)],
            cwd=self.path,
            capture_output=True,
            text=True,
        )
        return result

    def make_model(self, tag, case):
        value = nh.from_array(np.array(case["values"], dtype=case["numpy"]), "V")
        node = h.make_node("ConstantOfShape", ["S"], ["Y"], value=value)
        identity = h.make_node("Identity", ["X"], ["XOut"])
        graph = h.make_graph(
            [identity, node],
            "g",
            [h.make_tensor_value_info("X", T.FLOAT, [1, 1])],
            [
                h.make_tensor_value_info("XOut", T.FLOAT, [1, 1]),
                h.make_tensor_value_info("Y", case["dtype"], [2, 2]),
            ],
            initializer=[nh.from_array(np.array([2, 2], dtype=np.int64), "S")],
        )
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        path = self.path / f"{tag}.onnx"
        onnx.save(model, str(path))
        return path

    def check_case(self, tag):
        case = CASES[tag]
        onnx_path = self.make_model(tag, case)
        mnn_path = self.path / f"{tag}.mnn"
        converted = self.run_tool(
            "MNNConvert", "-f", "ONNX", "--modelFile", onnx_path, "--MNNModel", mnn_path
        )
        log = converted.stdout + converted.stderr
        self.assertEqual(converted.returncode, 0, log)
        self.assertNotIn("Not support data type", log)

        dump_path = self.path / f"{tag}.json"
        dumped = self.run_tool("MNNDump2Json", mnn_path, dump_path)
        self.assertEqual(dumped.returncode, 0, dumped.stdout + dumped.stderr)
        graph = json.loads(dump_path.read_bytes().decode("utf-8"))
        ops = graph.get("oplists", [])
        fills = [op for op in ops if op.get("type") == "Fill"]
        self.assertEqual(len(fills), 1, f"expected a single Fill op, got {len(fills)}")
        producer = {}
        for op in ops:
            for index in op.get("outputIndexes", []):
                producer[index] = op
        fill_inputs = fills[0].get("inputIndexes", [])
        self.assertEqual(len(fill_inputs), 2, "Fill should consume shape and value")
        value_op = producer.get(fill_inputs[1], {})
        self.assertEqual(
            value_op.get("type"),
            "Const",
            f"Fill value producer is {value_op.get('type')!r}",
        )
        blob = value_op.get("main", {})
        self.assertEqual(blob.get("dataType"), case["blob_type"])
        self.assertEqual(blob.get(case["blob_field"]), case["blob_values"])

        run_dir = self.path / f"{tag}_run"
        (run_dir / "output").mkdir(parents=True, exist_ok=True)
        (run_dir / "input_0.txt").write_text("0\n")
        link = run_dir / "MNNV2Basic.out"
        if not link.exists():
            link.symlink_to(self.tools["MNNV2Basic.out"])
        argv = ["./MNNV2Basic.out", str(mnn_path.resolve()), "1", "0", "0", "1", "1"]
        result = subprocess.run(argv, cwd=str(run_dir), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        output_file = run_dir / "output" / "Y.txt"
        self.assertTrue(output_file.is_file(), f"missing output file {output_file}")
        tokens = [
            float(value) for value in output_file.read_bytes().decode("utf-8").split()
        ]
        self.assertEqual(len(tokens), 4, f"unexpected Y.txt content: {tokens!r}")
        if case["runtime"] is not None:
            if case["runtime_kind"] == "int":
                got = [int(value) for value in tokens]
                self.assertEqual(got, case["runtime"])
            else:
                for got, expected in zip(tokens, case["runtime"]):
                    self.assertAlmostEqual(got, expected, places=5)

    def test_int32_control(self):
        self.check_case("ctl_i32")

    def test_float_control(self):
        self.check_case("ctl_f32")

    def test_int64_small_value(self):
        self.check_case("trig_i64_small")

    def test_int64_large_value(self):
        self.check_case("trig_i64_large")

    def test_int8_value(self):
        self.check_case("trig_i8")

    def test_uint8_value(self):
        self.check_case("trig_u8")

    def test_float16_value(self):
        self.check_case("trig_f16")


if __name__ == "__main__":
    unittest.main()
