"""Check the batch contract of ONNX Attention fusion with a shared mask."""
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


class AttentionSharedMaskTest(unittest.TestCase):
    def check_batch(self, batch, rows='S', cols='S'):
        def tensor(name, shape):
            return h.make_tensor_value_info(name, TensorProto.FLOAT, shape)

        inputs = [tensor(name, [batch, 'S', 4, 4]) for name in ('Q', 'K', 'V')]
        inputs.append(tensor('mask', [1, 1, rows, cols]))
        nodes = [
            h.make_node('Transpose', ['Q'], ['qt'], perm=[0, 2, 1, 3]),
            h.make_node('Transpose', ['K'], ['kt'], perm=[0, 2, 3, 1]),
            h.make_node('Transpose', ['V'], ['vt'], perm=[0, 2, 1, 3]),
            h.make_node('MatMul', ['qt', 'kt'], ['dot']),
            h.make_node('Mul', ['dot', 'scale'], ['scores']),
            h.make_node('Add', ['scores', 'mask'], ['masked']),
            h.make_node('Softmax', ['masked'], ['p'], axis=-1),
            h.make_node('MatMul', ['p', 'vt'], ['context']),
            h.make_node('Transpose', ['context'], ['out'], perm=[0, 2, 1, 3]),
            h.make_node('Reshape', ['out', 'shape'], ['Y']),
        ]
        constants = [h.make_tensor('scale', TensorProto.FLOAT, [], [0.5]),
                     h.make_tensor('shape', TensorProto.INT64, [3], [0, 0, 16])]
        graph = h.make_graph(nodes, 'shared_mask', inputs, [tensor('Y', [batch, 'S', 16])], constants)
        model = h.make_model(graph, opset_imports=[h.make_opsetid('', 13)], ir_version=8)
        onnx.checker.check_model(model, full_check=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            path = Path(tmp)
            onnx.save(model, path / 'test.onnx')
            options = ['--batch', '2'] if batch == 'B' else []
            subprocess.run([BUILD / 'MNNConvert', '-f', 'ONNX', '--modelFile', 'test.onnx',
                            '--MNNModel', 'test.mnn', '--transformerFuse', *options], cwd=path, check=True)
            subprocess.run([BUILD / 'MNNDump2Json', 'test.mnn', 'ops.json'], cwd=path, check=True)
            ops = [op['type'] for op in json.loads((path / 'ops.json').read_text())['oplists']]
            self.assertEqual(ops.count('Attention'), int(batch == 1 and rows != 1 and cols != 1), ops)

    def test_broadcast_mask(self):
        self.check_batch(1, 'S', 1)
        self.check_batch(1, 1, 'S')

    def test_shared_mask(self):
        for batch in (1, 2, 'B'):
            with self.subTest(batch=batch):
                self.check_batch(batch)


if __name__ == '__main__':
    unittest.main()
