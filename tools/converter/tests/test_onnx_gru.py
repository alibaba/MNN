#
#  test_onnx_gru.py
#  MNN
#
#  Created by MNN on 2026/12/26.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import json
import math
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
class OnnxGRUTest(unittest.TestCase):
    def test_reset_order(self):
        for mode in (None, 0, 1):
            for bias in (False, True):
                with self.subTest(linear_before_reset=mode, bias=bias):
                    self.check_gru(mode, bias)

    def check_gru(self, mode, bias):
        # Constant unit inputs give z = (1/2, 1/2) and r = (1/2, 3/4). Rh swaps the two channels.
        weights = [
            helper.make_tensor('W', TensorProto.FLOAT, [1, 6, 1], [0, 0, 0, math.log(3), 1, -1]),
            helper.make_tensor('R', TensorProto.FLOAT, [1, 6, 2], [0] * 8 + [0, 1, 1, 0]),
        ]
        if bias:
            weights.append(helper.make_tensor('B', TensorProto.FLOAT, [1, 12], [0] * 10 + [1, -1]))
        attrs = {} if mode is None else {'linear_before_reset': mode}
        node = helper.make_node('GRU', ['x'] + [w.name for w in weights], ['Y', 'Y_h'], hidden_size=2, **attrs)
        graph = helper.make_graph(
            [node], 'gru', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 1, 1])],
            [helper.make_tensor_value_info('Y', TensorProto.FLOAT, [2, 1, 1, 2]),
             helper.make_tensor_value_info('Y_h', TensorProto.FLOAT, [1, 1, 2])], weights)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)

        y = []
        h0, h1 = 0.0, 0.0
        b = 1.0 if bias else 0.0
        for _ in range(2):
            if mode == 1:
                c0, c1 = 0.5 * (h1 + b), 0.75 * (h0 - b)
            else:
                c0, c1 = 0.75 * h1 + b, 0.5 * h0 - b
            h0, h1 = (h0 + math.tanh(1 + c0)) / 2, (h1 + math.tanh(-1 + c1)) / 2
            y.extend([h0, h1])

        with tempfile.TemporaryDirectory(dir=BUILD) as directory:
            path = Path(directory)
            onnx.save(model, str(path / 'test.onnx'))
            inputs = {'inputs': [{'name': 'x', 'value': 1}], 'outputs': ['Y', 'Y_h']}
            (path / 'input.json').write_text(json.dumps(inputs))
            (path / 'cpu.json').write_text(json.dumps({'backend': 0, 'precision': 0, 'mode': 1}))
            (path / 'Y.txt').write_text(' '.join(map(str, y)))
            (path / 'Y_h.txt').write_text(' '.join(map(str, y[-2:])))
            result = subprocess.run(
                [str(CONVERTER), '-f', 'ONNX', '--modelFile', 'test.onnx', '--MNNModel', 'test.mnn',
                 '--bizCode', 'test', '--testdir', '.', '--testconfig', 'cpu.json', '--thredhold', '0.0001'],
                cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn('TEST_SUCCESS', result.stdout, result.stdout)
            self.assertIn('Y: (2, 1, 1, 2, )', result.stdout, result.stdout)
            self.assertIn('Y_h: (1, 1, 2, )', result.stdout, result.stdout)


if __name__ == '__main__':
    unittest.main()
