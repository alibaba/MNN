#
#  test_onnx_softmax_cross_entropy.py
#  MNN
#
#  Created by MNN on 2026/12/25.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


@unittest.skipUnless(importlib.util.find_spec('onnx'), 'Requires the onnx Python package')
class SoftmaxCrossEntropyLossTest(unittest.TestCase):
    def test_large_logit_gap(self):
        import onnx
        from onnx import TensorProto, helper

        converter = BUILD / 'MNNConvert'
        if not converter.is_file():
            self.skipTest(f'Build MNNConvert or set MNN_CONVERTER_TEST_BUILD: {BUILD}')

        # The target class has a tiny probability, a near-unit probability and a tie.
        scores = [1000, 0, -1000, 0, -500, -1000]
        labels = [1, 0, 1]
        expected = [1000, 0, math.log(2)]
        node = helper.make_node('SoftmaxCrossEntropyLoss', ['x', 'labels'], ['y'], reduction='none')
        graph = helper.make_graph(
            [node], 'cross_entropy',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 2, 3]),
             helper.make_tensor_value_info('labels', TensorProto.INT64, [1, 3])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
        onnx.checker.check_model(model)
        with tempfile.TemporaryDirectory(dir=BUILD) as work:
            path = Path(work)
            onnx.save(model, str(path / 'test.onnx'))
            config = {'inputs': [{'name': 'x', 'shape': [1, 2, 3]}, {'name': 'labels', 'shape': [1, 3]}],
                      'outputs': ['y']}
            (path / 'input.json').write_text(json.dumps(config))
            for name, data in [('x', scores), ('labels', labels), ('y', expected)]:
                (path / f'{name}.txt').write_text(' '.join(map(str, data)))
            run = subprocess.run(
                [str(converter), '-f', 'ONNX', '--modelFile', 'test.onnx', '--MNNModel', 'test.mnn',
                 '--bizCode', 'test', '--testdir', '.', '--thredhold', '1e-6'],
                cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout)
            self.assertIn('TEST_SUCCESS', run.stdout)
            self.assertNotIn('Skip check', run.stdout)


if __name__ == '__main__':
    unittest.main()
