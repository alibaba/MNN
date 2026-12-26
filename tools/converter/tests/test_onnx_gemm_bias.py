#
#  test_onnx_gemm_bias.py
#  MNN
#
#  Created by MNN on 2026/12/26.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

try:
    import onnx
    from onnx import TensorProto, helper
except ImportError:
    onnx = None


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()
CONVERTER = BUILD / ('MNNConvert.exe' if os.name == 'nt' else 'MNNConvert')


@unittest.skipUnless(onnx, 'Requires the onnx Python package')
@unittest.skipUnless(CONVERTER.is_file(), 'Build MNNConvert or set MNN_CONVERTER_TEST_BUILD')
class GemmBiasTest(unittest.TestCase):
    def check_bias(self, nodes, bias_shape, output_shape, expected):
        # A zero input isolates the bias, with as many rows as output channels.
        graph = helper.make_graph(
            nodes, 'gemm_bias',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 1])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, output_shape)],
            [helper.make_tensor('w', TensorProto.FLOAT, [1, 2], [1, 2]),
             helper.make_tensor('c', TensorProto.FLOAT, bias_shape, [1, 2])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
        with tempfile.TemporaryDirectory(dir=BUILD) as directory:
            path = Path(directory)
            onnx.save(model, str(path / 'test.onnx'))
            inputs = {'inputs': [{'name': 'x', 'value': 0}], 'outputs': ['y']}
            (path / 'input.json').write_text(json.dumps(inputs))
            (path / 'y.txt').write_text(' '.join(map(str, expected)))
            result = subprocess.run(
                [str(CONVERTER), '-f', 'ONNX', '--modelFile', 'test.onnx', '--MNNModel', 'test.mnn',
                 '--bizCode', 'test', '--testdir', '.'],
                cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn('TEST_SUCCESS', result.stdout, result.stdout)
            # The converter's value comparison alone cannot detect a lost leading dimension.
            dims = ', '.join(map(str, output_shape))
            self.assertIn(f'y: ({dims}, )', result.stdout, result.stdout)

    def test_gemm_bias_broadcast(self):
        nodes = [helper.make_node('Gemm', ['x', 'w', 'c'], ['y'])]
        for shape, expected in [([2, 1], [1, 1, 2, 2]), ([1, 2], [1, 2, 1, 2]), ([2], [1, 2, 1, 2])]:
            with self.subTest(shape=shape):
                self.check_bias(nodes, shape, [2, 2], expected)

    def test_matmul_add_preserves_output_rank(self):
        nodes = [helper.make_node('MatMul', ['x', 'w'], ['z']), helper.make_node('Add', ['z', 'c'], ['y'])]
        self.check_bias(nodes, [1, 1, 2], [1, 2, 2], [1, 2, 1, 2])


if __name__ == '__main__':
    unittest.main()
