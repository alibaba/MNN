"""Compare ONNX blocked DequantizeLinear against ONNX Runtime using TestConvertResult."""
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


class BlockedDequantizeTest(unittest.TestCase):
    def check_case(self, shape, axis, block, with_zero):
        x = np.arange(1, 1 + np.prod(shape), dtype=np.int8).reshape(shape)
        scale_shape = list(shape)
        scale_shape[axis] = (shape[axis] + block - 1) // block
        scale = np.arange(1, 1 + np.prod(scale_shape), dtype=np.float32).reshape(scale_shape) / 2
        params = [numpy_helper.from_array(scale, 'scale')]
        if with_zero:
            params.append(numpy_helper.from_array(scale.astype(np.int8), 'zero'))
        node = helper.make_node('DequantizeLinear', ['X'] + [p.name for p in params], ['Y'],
                                axis=axis, block_size=block)
        graph = helper.make_graph(
            [node], 'blocked_dequantize',
            [helper.make_tensor_value_info('X', TensorProto.INT8, shape)],
            [helper.make_tensor_value_info('Y', TensorProto.FLOAT, shape)], params)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 21)], ir_version=10)
        onnx.checker.check_model(model)
        session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
        y, = session.run(None, {'X': x})
        self.assertEqual(list(y.shape), shape)
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            path = Path(tmp)
            onnx.save(model, path / 'test.onnx')
            spec = {'inputs': [{'name': 'X', 'shape': x.shape}], 'outputs': ['Y']}
            (path / 'input.json').write_text(json.dumps(spec))
            for name, data in [('X', x), ('Y', y)]:
                np.savetxt(path / (name + '.txt'), data.flatten(), fmt='%.9g')
            result = subprocess.run([BUILD / 'TestConvertResult', 'Onnx', path], cwd=path,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            dims = re.search(r'Y: \(([^)]*)\)', result.stdout)
            self.assertIsNotNone(dims, result.stdout)
            self.assertEqual([int(d) for d in dims[1].split(',') if d.strip()], shape)
            self.assertIn('TEST_SUCCESS', result.stdout)
            self.assertNotIn('TESTERROR', result.stdout)

    def test_blocked(self):
        self.check_case([1, 8], 1, 4, False)
        self.check_case([2, 5, 3], 1, 2, True)
        self.check_case([2, 7], -1, 3, True)


if __name__ == '__main__':
    unittest.main()
