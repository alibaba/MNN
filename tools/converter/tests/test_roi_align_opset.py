#
#  test_roi_align_opset.py
#  MNN
#
#  Created by MNN on 2026/12/07.
#  Copyright © 2018, Alibaba Group Holding Limited
#

"""ONNX RoiAlign opset-default conversion regressions; artifacts stay in the workspace."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


class RoiAlignOpsetConversionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = {name: BUILD / name for name in ('MNNConvert', 'MNNDump2Json')}
        if not all(path.is_file() for path in cls.tools.values()):
            raise unittest.SkipTest(f'Build converter tools or set MNN_CONVERTER_TEST_BUILD: {BUILD}')
        try:
            import onnx  # noqa: F401
        except ImportError:
            raise unittest.SkipTest('Install the onnx python package to generate test models')
        artifacts = ROOT / 'build' / 'roi_align_converter_tests'
        artifacts.mkdir(parents=True, exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(dir=artifacts)
        cls.path = Path(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_tool(self, name, *args):
        result = subprocess.run([str(self.tools[name]), *map(str, args)], cwd=self.path,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def aligned_from_onnx(self, name, opset, coord_mode):
        import onnx
        from onnx import helper as h, TensorProto as T

        attrs = dict(output_height=2, output_width=2, sampling_ratio=2,
                     spatial_scale=0.5, mode='avg')
        if coord_mode is not None:
            attrs['coordinate_transformation_mode'] = coord_mode
        node = h.make_node('RoiAlign', ['X', 'rois', 'batch_indices'], ['Y'], **attrs)
        graph = h.make_graph(
            [node], name,
            [h.make_tensor_value_info('X', T.FLOAT, [1, 1, 8, 8]),
             h.make_tensor_value_info('rois', T.FLOAT, [2, 4]),
             h.make_tensor_value_info('batch_indices', T.INT64, [2])],
            [h.make_tensor_value_info('Y', T.FLOAT, [2, 1, 2, 2])])
        model = h.make_model(graph, opset_imports=[h.make_opsetid('', opset)])
        model.ir_version = 7 if opset < 16 else 8
        onnx.checker.check_model(model)
        source = self.path / f'{name}.onnx'
        onnx.save(model, str(source))
        converted = self.path / f'{name}.mnn'
        self.run_tool('MNNConvert', '-f', 'ONNX', '--modelFile', source,
                      '--MNNModel', converted, '--bizCode', 'MNN')
        dumped = self.path / f'{name}.json'
        self.run_tool('MNNDump2Json', converted, dumped)
        op = next(op for op in json.loads(dumped.read_text())['oplists'] if op['type'] == 'ROIAlign')
        self.assertIn('aligned', op['main'], str(op))
        return op['main']['aligned']

    def test_aligned_default_follows_opset(self):
        cases = [
            ('opset10_default', 10, None, False),
            ('opset16_default', 16, None, True),
            ('opset16_half_pixel', 16, 'half_pixel', True),
            ('opset16_output_half_pixel', 16, 'output_half_pixel', False),
        ]
        for name, opset, coord_mode, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(self.aligned_from_onnx(name, opset, coord_mode), expected)


if __name__ == '__main__':
    unittest.main()
