#
#  test_onnx_upsample.py
#  MNN
#
#  Created by MNN on 2026/12/31.
#  Copyright © 2018, Alibaba Group Holding Limited
#

"""ONNX Upsample channel-scaling conversion regressions."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()
CONVERTER = BUILD / 'MNNConvert'


class OnnxUpsampleConversionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CONVERTER.is_file():
            raise unittest.SkipTest(f'Build MNNConvert or set MNN_CONVERTER_TEST_BUILD: {CONVERTER}')
        artifacts = ROOT / 'build' / 'onnx_upsample_converter_tests'
        artifacts.mkdir(parents=True, exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(dir=artifacts)
        cls.path = Path(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def convert(self, opset, scales):
        name = f'upsample-{opset}-' + '-'.join(map(str, scales))
        source = self.path / f'{name}.onnx'
        target = self.path / f'{name}.mnn'
        if opset == 8:
            node = helper.make_node('Upsample', ['X'], ['Y'], mode='nearest', scales=scales)
            initializers = []
        else:
            node = helper.make_node('Upsample', ['X', 'S'], ['Y'], mode='nearest')
            initializers = [numpy_helper.from_array(np.array(scales, dtype=np.float32), 'S')]
        result_dims = [int(size * scale) for size, scale in zip((1, 1, 4), scales)]
        graph = helper.make_graph([node], 'upsample',
                                  [helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 1, 4])],
                                  [helper.make_tensor_value_info('Y', TensorProto.FLOAT, result_dims)],
                                  initializer=initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)])
        onnx.checker.check_model(model)
        onnx.save(model, source)
        result = subprocess.run([str(CONVERTER), '-f', 'ONNX', '--modelFile', str(source),
                                 '--MNNModel', str(target)], cwd=self.path,
                                capture_output=True, text=True)
        return result, target

    def test_channel_scaling_is_rejected(self):
        for opset in (8, 9):
            with self.subTest(opset=opset):
                result, target = self.convert(opset, [1.0, 2.0, 1.0])
                output = result.stdout + result.stderr
                self.assertNotEqual(result.returncode, 0, output)
                self.assertNotIn('Converted Success!', output)
                self.assertIn('ONNX Upsample does not support channel-axis scaling', output)
                self.assertFalse(target.exists())

    def test_spatial_scaling_still_converts(self):
        for opset in (8, 9):
            with self.subTest(opset=opset):
                result, target = self.convert(opset, [1.0, 1.0, 2.0])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue(target.is_file())


if __name__ == '__main__':
    unittest.main()
