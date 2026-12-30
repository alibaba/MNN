#
#  test_onnx_einsum.py
#  MNN
#
#  Created by MNN on 2026/12/30.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


class OnnxEinsumTest(unittest.TestCase):
    def test_repeated_input_labels(self):
        converter = BUILD / 'MNNConvert'
        if not converter.is_file():
            self.skipTest('Build MNNConvert or set MNN_CONVERTER_TEST_BUILD')
        try:
            import onnx
            from onnx import TensorProto, helper
        except ImportError:
            self.skipTest('Install onnx to generate the test models')

        cases = [
            ('ii->i', [3, 3], [3], [1, 5, 9]),
            ('ii->', [3, 3], [], [15]),
            ('iij->ij', [2, 2, 3], [2, 3], [1, 2, 3, 10, 11, 12]),
            ('iji->ji', [2, 3, 2], [3, 2], [1, 8, 3, 10, 5, 12]),
            ('bii->b', [2, 2, 2], [2], [5, 13]),
            ('iijj->ij', [2, 2, 2, 2], [2, 2], [1, 4, 13, 16]),
            ('...ii->...i', [2, 1, 2, 2], [2, 1, 2], [1, 4, 5, 8]),
        ]
        for equation, shape, output_shape, expected in cases:
            with self.subTest(equation=equation), tempfile.TemporaryDirectory(dir=BUILD) as work:
                path = Path(work)
                node = helper.make_node('Einsum', ['X'], ['Y'], equation=equation)
                # Exercise both a symbolic diagonal and a symbolic batch of traces.
                declared = [None, *shape[1:]] if equation in ('ii->i', 'bii->b') else shape
                graph = helper.make_graph([node], 'diagonal', [
                    helper.make_tensor_value_info('X', TensorProto.FLOAT, declared),
                ], [helper.make_tensor_value_info('Y', TensorProto.FLOAT, output_shape)])
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
                onnx.checker.check_model(model)
                onnx.save(model, path / 'einsum.onnx')
                (path / 'input.json').write_text(json.dumps({
                    'inputs': [{'name': 'X', 'shape': shape}], 'outputs': ['Y'],
                }))
                (path / 'X.txt').write_text(' '.join(map(str, range(1, math.prod(shape) + 1))))
                (path / 'Y.txt').write_text(' '.join(map(str, expected)))
                result = subprocess.run([str(converter), '-f', 'ONNX', '--modelFile', 'einsum.onnx',
                                         '--MNNModel', 'einsum.mnn', '--testdir', '.'],
                                        cwd=work, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                dims = ''.join(f'{dim}, ' for dim in output_shape)
                self.assertIn(f'Y: ({dims})', result.stdout)
                self.assertIn('TEST_SUCCESS', result.stdout)


if __name__ == '__main__':
    unittest.main()
