"""Check when Attention fusion may consume a sequence concat as KV cache."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper as h


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


class AttentionCacheConcatTest(unittest.TestCase):
    def check_concat(self, fixed, axis, suffix=False):
        def tensor(name, shape):
            return h.make_tensor_value_info(name, TensorProto.FLOAT, shape)

        inputs = [tensor(name, [1, 'S', 4, 4]) for name in 'qkv']
        inputs.append(tensor('mask', [1, 1, 'S', 'T']))
        constants = []
        nodes = [h.make_node('Transpose', ['q'], ['qt'], perm=[0, 2, 1, 3])]
        for name in 'kv':
            prefix = name + '_prefix'
            if name in fixed:
                constants.append(h.make_tensor(prefix, TensorProto.FLOAT, [1, 2, 4, 4], list(range(32))))
            else:
                inputs.append(tensor(prefix, [1, 'P', 4, 4]))
            parts = [name, prefix] if suffix else [prefix, name]
            nodes.append(h.make_node('Concat', parts, [name + '_all'], axis=axis))
            perm = [0, 2, 3, 1] if name == 'k' else [0, 2, 1, 3]
            nodes.append(h.make_node('Transpose', [name + '_all'], [name + 't'], perm=perm))
        nodes.extend([
            h.make_node('MatMul', ['qt', 'kt'], ['dot']),
            h.make_node('Mul', ['dot', 'scale'], ['scores']),
            h.make_node('Add', ['scores', 'mask'], ['masked']),
            h.make_node('Softmax', ['masked'], ['p'], axis=-1),
            h.make_node('MatMul', ['p', 'vt'], ['context']),
            h.make_node('Transpose', ['context'], ['out'], perm=[0, 2, 1, 3]),
            h.make_node('Reshape', ['out', 'shape'], ['Y']),
        ])
        constants.extend([h.make_tensor('scale', TensorProto.FLOAT, [], [0.5]),
                          h.make_tensor('shape', TensorProto.INT64, [3], [1, -1, 16])])
        graph = h.make_graph(nodes, 'prefix', inputs, [tensor('Y', [1, 'S', 16])], constants)
        model = h.make_model(graph, opset_imports=[h.make_opsetid('', 13)], ir_version=8)
        onnx.checker.check_model(model, full_check=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            path = Path(tmp)
            onnx.save(model, path / 'test.onnx')
            subprocess.run([BUILD / 'MNNConvert', '-f', 'ONNX', '--modelFile', 'test.onnx',
                            '--MNNModel', 'test.mnn', '--transformerFuse'], cwd=path, check=True)
            subprocess.run([BUILD / 'MNNDump2Json', 'test.mnn', 'ops.json'], cwd=path, check=True)
            ops = json.loads((path / 'ops.json').read_text())['oplists']
            caches = [op['main']['kv_cache'] for op in ops if op['type'] == 'Attention']
            if len(fixed) == 1:
                self.assertEqual(caches, [])
                return
            self.assertEqual(caches, [not fixed])
            self.assertEqual(sum(op['type'] == 'Concat' for op in ops), 2 if fixed else 0)

    def test_constant_prefix(self):
        self.check_concat('kv', 1)

    def test_constant_suffix(self):
        self.check_concat('kv', -3, suffix=True)

    def test_mixed_prefix(self):
        self.check_concat('k', 1)

    def test_past_inputs(self):
        self.check_concat('', -3)


if __name__ == '__main__':
    unittest.main()
