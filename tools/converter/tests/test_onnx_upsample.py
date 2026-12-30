#
#  test_onnx_upsample.py
#  MNN
#
#  Created by MNN on 2026/12/30.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


class OnnxUpsampleConversionTest(unittest.TestCase):
    def test_default_nearest(self):
        try:
            import onnx
            from onnx import helper, TensorProto
        except ImportError:
            self.skipTest('Install onnx to run this converter regression')
        tools = ('MNNConvert', 'testModel.out')
        if not all((BUILD / name).is_file() for name in tools):
            self.skipTest(f'Build converter tools or set MNN_CONVERTER_TEST_BUILD: {BUILD}')
        artifacts = BUILD / 'onnx_upsample_tests'
        artifacts.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=artifacts) as directory:
            path = Path(directory)
            (path / 'input.txt').write_text('1 2 3 4')
            (path / 'expected.txt').write_text('1 1 2 2 1 1 2 2 3 3 4 4 3 3 4 4')
            for attrs in ({}, {'mode': 'nearest'}):
                with self.subTest(attrs=attrs):
                    node = helper.make_node('Upsample', ['X'], ['Y'], scales=[1.0, 1.0, 2.0, 2.0], **attrs)
                    graph = helper.make_graph([node], 'upsample',
                                              [helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 1, 2, 2])],
                                              [helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 1, 4, 4])])
                    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 7)], ir_version=8)
                    onnx.checker.check_model(model)
                    onnx.save(model, path / 'source.onnx')
                    for name, args in (
                        ('MNNConvert', ['-f', 'ONNX', '--modelFile', 'source.onnx', '--MNNModel', 'target.mnn']),
                        ('testModel.out', ['target.mnn', 'input.txt', 'expected.txt', '0', '0.000001']),
                    ):
                        result = subprocess.run([str(BUILD / name), *args], cwd=path,
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn('Correct!', result.stdout)


if __name__ == '__main__':
    unittest.main()
