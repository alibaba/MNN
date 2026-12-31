#
#  test_resize_axes.py
#  MNN
#
#  Created by MNN.
#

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


def reference_resize(data, axes, sizes=None, scales=None):
    result = data
    rank = data.ndim
    for index, raw_axis in enumerate(axes):
        axis = raw_axis + rank if raw_axis < 0 else raw_axis
        old = result.shape[axis]
        if sizes is not None:
            new = int(sizes[index])
        else:
            new = int(old * scales[index])
        source = np.minimum((np.arange(new) * old) // new, old - 1)
        result = np.take(result, source, axis=axis)
    return result


class ResizeAxesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if onnx is None:
            raise unittest.SkipTest("onnx/numpy not installed")
        cls.tools = {name: BUILD / name for name in ("MNNConvert", "MNNV2Basic.out")}
        if not all(path.is_file() for path in cls.tools.values()):
            raise unittest.SkipTest(
                f"Build converter tools or set MNN_CONVERTER_TEST_BUILD: {BUILD}"
            )
        artifacts = ROOT / "build" / "resize_axes_converter_tests"
        artifacts.mkdir(parents=True, exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(dir=artifacts)
        cls.path = Path(cls.directory.name)
        cls.input = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def make_model(self, tag, axes=None, sizes=None, scales=None, opset=18):
        initializer = [nh.from_array(np.array([], dtype=np.float32), "roi")]
        if sizes is not None:
            initializer.append(nh.from_array(np.array([], dtype=np.float32), "scales"))
            initializer.append(nh.from_array(np.array(sizes, dtype=np.int64), "sizes"))
        else:
            initializer.append(
                nh.from_array(np.array(scales, dtype=np.float32), "scales")
            )
            initializer.append(nh.from_array(np.array([], dtype=np.int64), "sizes"))
        attrs = {
            "mode": "nearest",
            "coordinate_transformation_mode": "asymmetric",
            "nearest_mode": "floor",
        }
        if axes is not None:
            attrs["axes"] = list(axes)
        node = h.make_node("Resize", ["X", "roi", "scales", "sizes"], ["Y"], **attrs)
        if axes is not None:
            expected = reference_resize(self.input, axes, sizes=sizes, scales=scales)
        elif sizes is not None:
            expected = reference_resize(
                self.input, list(range(len(sizes)))[2:], sizes=sizes[2:]
            )
        else:
            expected = reference_resize(self.input, [2, 3], scales=scales[2:])
        graph = h.make_graph(
            [node],
            "resize_axes",
            [h.make_tensor_value_info("X", T.FLOAT, list(self.input.shape))],
            [h.make_tensor_value_info("Y", T.FLOAT, list(expected.shape))],
            initializer=initializer,
        )
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", opset)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        path = self.path / f"{tag}.onnx"
        onnx.save(model, str(path))
        return path, expected

    def run_case(self, tag, axes=None, sizes=None, scales=None, opset=18):
        onnx_path, expected = self.make_model(
            tag, axes=axes, sizes=sizes, scales=scales, opset=opset
        )
        mnn_path = self.path / f"{tag}.mnn"
        converted = subprocess.run(
            [
                str(self.tools["MNNConvert"]),
                "-f",
                "ONNX",
                "--modelFile",
                str(onnx_path),
                "--MNNModel",
                str(mnn_path),
            ],
            cwd=self.path,
            capture_output=True,
            text=True,
        )
        log = converted.stdout + converted.stderr
        self.assertEqual(converted.returncode, 0, log)
        self.assertIn("Converted Success!", log)
        self.assertNotIn("Resize with axes", log)

        run_dir = self.path / f"{tag}_run"
        (run_dir / "output").mkdir(parents=True, exist_ok=True)
        (run_dir / "input_0.txt").write_text(
            " ".join(str(float(value)) for value in self.input.reshape(-1))
        )
        link = run_dir / "MNNV2Basic.out"
        if not link.exists():
            link.symlink_to(self.tools["MNNV2Basic.out"])
        result = subprocess.run(
            ["./MNNV2Basic.out", str(mnn_path.resolve()), "1", "1", "0", "1", "1"],
            cwd=run_dir,
            capture_output=True,
            text=True,
        )
        log = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, log)
        shapes = []
        for line in log.splitlines():
            if "Dimensions: 4, W,H,C,B:" not in line:
                continue
            tail = line.split("W,H,C,B:", 1)[1].split(",", 1)[0]
            shapes.append(tuple(int(part.strip()) for part in tail.split("X")))
        self.assertTrue(shapes, log[-4000:])
        width, height, channel, batch = shapes[-1]
        self.assertEqual((batch, channel, height, width), expected.shape)
        output_path = run_dir / "output" / "Y.txt"
        self.assertTrue(output_path.is_file(), f"missing {output_path}")
        tokens = output_path.read_bytes().decode("utf-8").split()
        values = np.array([float(value) for value in tokens], dtype=np.float32)
        self.assertEqual(values.size, expected.size)
        np.testing.assert_array_equal(values.reshape(expected.shape), expected)

    def test_axes_1_2_sizes(self):
        self.run_case("axes_1_2_sizes", axes=[1, 2], sizes=[4, 6])

    def test_axes_2_3_sizes_control(self):
        self.run_case("axes_2_3_sizes", axes=[2, 3], sizes=[6, 8])

    def test_axes_1_3_sizes(self):
        self.run_case("axes_1_3_sizes", axes=[1, 3], sizes=[4, 8])

    def test_axes_negative_indices(self):
        self.run_case("axes_negative", axes=[-3, -2], sizes=[4, 6])

    def test_axes_1_2_scales(self):
        self.run_case("axes_1_2_scales", axes=[1, 2], scales=[2.0, 3.0])

    def test_axes_single_axis(self):
        self.run_case("axes_single", axes=[2], sizes=[6])

    def test_axes_three_dimensions(self):
        self.run_case("axes_three", axes=[1, 2, 3], sizes=[4, 6, 8])

    def test_opset13_sizes_without_axes(self):
        self.run_case("opset13_sizes", sizes=[1, 2, 6, 8], opset=13)

    def test_opset13_scales_without_axes(self):
        self.run_case("opset13_scales", scales=[1.0, 1.0, 2.0, 2.0], opset=13)


if __name__ == "__main__":
    unittest.main()
