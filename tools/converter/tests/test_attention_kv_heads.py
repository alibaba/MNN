"""Check the head mapping of ONNX grouped-query Attention fusion."""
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


class AttentionKVHeadsTest(unittest.TestCase):
    def check_heads(self, kh, vh, value_dim=4, split=1, repeat_seq=1, dynamic=False):
        def tensor(name, shape):
            return h.make_tensor_value_info(name, TensorProto.FLOAT, shape)

        length = 'Klen' if dynamic else 5
        mask_length = 'T' if dynamic else 5 * repeat_seq
        inputs = [tensor('Q', [1, 'S', 4, 4]), tensor('K', [1, length, kh, 4 * split]),
                  tensor('V', [1, length, vh, value_dim * split]), tensor('mask', [1, 1, 'S', mask_length])]
        nodes = [h.make_node('Transpose', ['Q'], ['qt'], perm=[0, 2, 1, 3])]
        constants = [h.make_tensor('axis', TensorProto.INT64, [1], [2])]
        for name, heads, perm, tail in [('k', kh, [0, 2, 3, 1], [4, 5]), ('v', vh, [0, 2, 1, 3], [5, value_dim])]:
            # split=2 moves part of the input width into the head axis.
            expanded = [1, heads, 4 * repeat_seq // (heads * split)] + tail
            expanded[3 if name == 'k' else 4] *= split
            seq_axis = 1 if name == 'k' else 0
            if dynamic:
                expanded[1] = 1  # inherit KV heads through broadcasting
                expanded[3 + seq_axis] = 1
                tail[seq_axis] = -1
            else:
                tail[seq_axis] *= repeat_seq
            constants.extend([
                h.make_tensor(name + 'expand', TensorProto.INT64, [5], expanded),
                h.make_tensor(name + 'shape', TensorProto.INT64, [4], [1, 4] + tail),
            ])
            nodes.extend([
                h.make_node('Transpose', [name.upper()], [name], perm=perm),
                h.make_node('Unsqueeze', [name, 'axis'], [name + 'u']),
                h.make_node('Expand', [name + 'u', name + 'expand'], [name + 'e']),
                h.make_node('Reshape', [name + 'e', name + 'shape'], [name + 't']),
            ])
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
                          h.make_tensor('shape', TensorProto.INT64, [3], [1, 0, -1])])
        graph = h.make_graph(nodes, 'gqa', inputs, [tensor('Y', [1, 'S', 4 * value_dim])], constants)
        model = h.make_model(graph, opset_imports=[h.make_opsetid('', 13)], ir_version=8)
        onnx.checker.check_model(model, full_check=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            path = Path(tmp)
            onnx.save(model, path / 'test.onnx')
            subprocess.run([BUILD / 'MNNConvert', '-f', 'ONNX', '--modelFile', 'test.onnx',
                            '--MNNModel', 'test.mnn', '--transformerFuse'], cwd=path, check=True)
            subprocess.run([BUILD / 'MNNDump2Json', 'test.mnn', 'ops.json'], cwd=path, check=True)
            ops = [op['type'] for op in json.loads((path / 'ops.json').read_text())['oplists']]
            can_fuse = kh == vh and value_dim == 4 and split == 1 and repeat_seq == 1
            self.assertEqual(ops.count('Attention'), int(can_fuse), ops)

    def test_repeat_sequence(self):
        self.check_heads(2, 2, repeat_seq=2)
        self.check_heads(2, 2, dynamic=True)
        self.check_heads(2, 2, repeat_seq=2, dynamic=True)

    def test_split_heads(self):
        self.check_heads(1, 1, split=2)

    def test_value_width(self):
        for width in (2, 8):
            with self.subTest(width=width):
                self.check_heads(2, 2, width)

    def test_head_mapping(self):
        for kh, vh in [(1, 1), (2, 2), (1, 2), (2, 1)]:
            with self.subTest(kh=kh, vh=vh):
                self.check_heads(kh, vh)


if __name__ == '__main__':
    unittest.main()
