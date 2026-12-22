#
#  test_onnx_reduce_logsumexp.py
#  MNN
#
#  Created by MNN on 2026/12/22.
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
class ReduceLogSumExpTest(unittest.TestCase):
    def test_large_positive_and_negative_slices(self):
        import onnx
        from onnx import TensorProto, helper

        converter = BUILD / 'MNNConvert'
        if not converter.is_file():
            self.skipTest(f'Build MNNConvert or set MNN_CONVERTER_TEST_BUILD: {BUILD}')

        values = [1000, 1001, -1001, -1000]
        offset = math.log1p(math.exp(-1))
        for axes, expected in [([-1], [1001 + offset, -1000 + offset]), ([], values)]:
            with self.subTest(axes=axes), tempfile.TemporaryDirectory(dir=BUILD) as work:
                path = Path(work)
                node = helper.make_node('ReduceLogSumExp', ['x', 'axes'], ['y'], keepdims=0, noop_with_empty_axes=1)
                shape = [2] if axes else [2, 2]
                graph = helper.make_graph(
                    [node, helper.make_node('Shape', ['y'], ['dims'])], 'logsumexp',
                    [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 2])],
                    [helper.make_tensor_value_info('y', TensorProto.FLOAT, shape),
                     helper.make_tensor_value_info('dims', TensorProto.INT64, [len(shape)])],
                    [helper.make_tensor('axes', TensorProto.INT64, [len(axes)], axes)])
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)], ir_version=8)
                onnx.checker.check_model(model)
                onnx.save(model, str(path / 'test.onnx'))
                config = {'inputs': [{'name': 'x', 'shape': [2, 2]}], 'outputs': ['y', 'dims']}
                (path / 'input.json').write_text(json.dumps(config))
                for name, data in [('x', values), ('y', expected), ('dims', shape)]:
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
