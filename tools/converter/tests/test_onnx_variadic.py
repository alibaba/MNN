#
#  test_onnx_variadic.py
#  MNN
#
#  Created by MNN on 2026/12/20.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


@unittest.skipUnless(importlib.util.find_spec('onnx'), 'Requires the onnx Python package')
class VariadicOnnxTest(unittest.TestCase):
    def test_identity_and_broadcast(self):
        import onnx
        from onnx import TensorProto, helper

        converter = BUILD / 'MNNConvert'
        if not converter.is_file():
            self.skipTest(f'Build MNNConvert or set MNN_CONVERTER_TEST_BUILD: {BUILD}')

        inputs = [('a', [2, 1], [2, -7]), ('b', [1, 3], [-4, 6, 1]), ('c', [2, 3], [0, 4, -6, 8, 2, -3])]
        expected = {
            'Sum': [-2, 12, -3, -3, 1, -9],
            'Min': [-4, 2, -6, -7, -7, -7],
            'Max': [2, 6, 2, 8, 6, 1],
        }
        for op, values in expected.items():
            for args, out_shape, result in [(inputs[:1], [2, 1], [2, -7]), (inputs, [2, 3], values)]:
                with self.subTest(op=op, inputs=len(args)), tempfile.TemporaryDirectory(dir=BUILD) as work:
                    path = Path(work)
                    node = helper.make_node(op, [name for name, _, _ in args], ['y'])
                    # Check shape too. The converter compares only as many values as it produces.
                    graph = helper.make_graph(
                        [node, helper.make_node('Shape', ['y'], ['dims'])], op,
                        [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape, _ in args],
                        [helper.make_tensor_value_info('y', TensorProto.FLOAT, out_shape),
                         helper.make_tensor_value_info('dims', TensorProto.INT64, [2])])
                    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
                    onnx.checker.check_model(model)
                    onnx.save(model, str(path / 'test.onnx'))
                    config = {'inputs': [{'name': n, 'shape': s} for n, s, _ in args], 'outputs': ['y', 'dims']}
                    (path / 'input.json').write_text(json.dumps(config))
                    for name, _, data in args:
                        (path / f'{name}.txt').write_text(' '.join(map(str, data)))
                    (path / 'y.txt').write_text(' '.join(map(str, result)))
                    (path / 'dims.txt').write_text(' '.join(map(str, out_shape)))
                    run = subprocess.run(
                        [str(converter), '-f', 'ONNX', '--modelFile', 'test.onnx', '--MNNModel', 'test.mnn',
                         '--bizCode', 'test', '--testdir', '.'],
                        cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
                    self.assertEqual(run.returncode, 0, run.stdout)
                    self.assertIn('TEST_SUCCESS', run.stdout)
                    self.assertNotIn('Skip check', run.stdout)


if __name__ == '__main__':
    unittest.main()
