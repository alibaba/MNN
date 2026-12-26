#
#  test_onnx_matmul_vector.py
#  MNN
#
#  Created by MNN on 2026/12/26.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

try:
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
except ImportError:
    onnx = None


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()
CONVERTER = BUILD / ('MNNConvert.exe' if os.name == 'nt' else 'MNNConvert')


@unittest.skipUnless(onnx, 'Requires onnx and numpy')
@unittest.skipUnless(CONVERTER.is_file(), 'Build MNNConvert or set MNN_CONVERTER_TEST_BUILD')
class MatMulVectorTest(unittest.TestCase):
    def test_constant_rhs(self):
        # A singleton batch axis can be squeezed successfully while still producing the wrong shape.
        cases = [
            ((2, 5, 3), (3,)),
            ((1, 5, 3), (3,)),
            ((2, 1, 3), (3,)),
            ((2, 1, 5, 3), (3,)),
            ((5, 3), (3,)),
            ((2, 5, 3), (3, 1)),
        ]
        for shape, rhs in cases:
            with self.subTest(shape=shape, rhs=rhs), tempfile.TemporaryDirectory(dir=BUILD) as directory:
                path = Path(directory)
                x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                w = np.array([1, -2, 3], dtype=np.float32).reshape(rhs)
                y = x @ w
                graph = helper.make_graph(
                    [helper.make_node('MatMul', ['x', 'w'], ['y'])], 'matmul_vector',
                    [helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, x.shape)],
                    [helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, y.shape)],
                    [numpy_helper.from_array(w, 'w')])
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
                onnx.save(model, str(path / 'test.onnx'))
                (path / 'input.json').write_text(json.dumps({'inputs': [{'name': 'x'}], 'outputs': ['y']}))
                np.savetxt(path / 'x.txt', x.ravel())
                np.savetxt(path / 'y.txt', y.ravel())
                result = subprocess.run(
                    [str(CONVERTER), '-f', 'ONNX', '--modelFile', 'test.onnx', '--MNNModel', 'test.mnn',
                     '--bizCode', 'test', '--testdir', '.', '--thredhold', '1e-5'],
                    cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn('TEST_SUCCESS', result.stdout)
                dims = re.search(r'y: \(([^)]*)\)', result.stdout)
                self.assertIsNotNone(dims, result.stdout)
                self.assertEqual(tuple(map(int, re.findall(r'\d+', dims.group(1)))), y.shape)


if __name__ == '__main__':
    unittest.main()
