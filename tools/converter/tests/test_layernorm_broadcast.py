#
#  test_layernorm_broadcast.py
#  MNN
#
#  Created by MNN on 2026/12/27.
#  Copyright © 2018, Alibaba Group Holding Limited
#

"""Requires numpy, onnx and host builds of MNNConvert and MNNV2Basic.out."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

try:
    import numpy as np
    import onnx
    from onnx import helper, TensorProto
    from onnx.reference import ReferenceEvaluator
except ImportError as exc:
    raise unittest.SkipTest(f'LayerNorm converter test requires numpy and onnx: {exc}')

ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


def make_model(shape, axes, first, second, form='plain', variance_axes=None):
    node = helper.make_node

    def scalar(name, value):
        return helper.make_tensor(name, TensorProto.FLOAT, [], [value])

    constants = [scalar('eps', 1e-5)]
    nodes = []
    centered = 'X'
    if first is not None:
        nodes += [node('ReduceMean', ['X'], ['mean'], axes=axes, keepdims=first),
                  node('Sub', ['X', 'mean'], ['centered'])]
        centered = 'centered'

    expanded = form in ('expanded', 'expanded_affine')
    if expanded:
        nodes.append(node('Mul', [centered, centered], ['square']))
    else:
        constants.append(scalar('two', 2.))
        nodes.append(node('Pow', [centered, 'two'], ['square']))
    if variance_axes is None:
        variance_axes = axes
    nodes += [node('ReduceMean', ['square'], ['variance'], axes=variance_axes, keepdims=second),
              node('Add', ['variance', 'eps'], ['shifted']),
              node('Sqrt', ['shifted'], ['denominator'])]

    if form in ('affine', 'expanded_affine'):
        constants += [helper.make_tensor('gamma', TensorProto.FLOAT, [3], [0.5, 1., 2.]),
                      helper.make_tensor('beta', TensorProto.FLOAT, [3], [1., -1., 0.])]
    if expanded:
        # The V2 and V3 matchers distribute the scale over X and its mean.
        nodes.append(node('Reciprocal', ['denominator'], ['inv']))
        if form == 'expanded_affine':
            nodes += [node('Mul', ['inv', 'gamma'], ['scale']),
                      node('Mul', ['X', 'scale'], ['lhs']),
                      node('Mul', ['mean', 'scale'], ['offset']),
                      node('Sub', ['beta', 'offset'], ['rhs'])]
        else:
            nodes += [node('Mul', ['X', 'inv'], ['lhs']),
                      node('Neg', ['mean'], ['neg']),
                      node('Mul', ['neg', 'inv'], ['rhs'])]
        nodes.append(node('Add', ['lhs', 'rhs'], ['Y']))
    elif form == 'affine':
        nodes += [node('Div', [centered, 'denominator'], ['norm']),
                  node('Mul', ['norm', 'gamma'], ['scaled']),
                  node('Add', ['scaled', 'beta'], ['Y'])]
    else:
        nodes.append(node('Div', [centered, 'denominator'], ['Y']))

    x = helper.make_tensor_value_info('X', TensorProto.FLOAT, shape)
    y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, shape)
    graph = helper.make_graph(nodes, 'layernorm', [x], [y], constants)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 11)], ir_version=8)


class LayerNormBroadcastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ('MNNConvert', 'MNNV2Basic.out'):
            if not (BUILD / name).is_file():
                raise unittest.SkipTest(f'Build {name} or set MNN_CONVERTER_TEST_BUILD: {BUILD}')

    def check_case(self, data, axes, first, second, form='plain', variance_axes=None):
        x = np.asarray(data, dtype=np.float32)
        model = make_model(x.shape, axes, first, second, form, variance_axes)
        onnx.checker.check_model(model, full_check=True)
        expected, = ReferenceEvaluator(model).run(None, {'X': x})
        with tempfile.TemporaryDirectory(dir=BUILD) as directory:
            path = Path(directory)
            onnx.save(model, path / 'input.onnx')

            def run(*args):
                result = subprocess.run(args, cwd=path, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            run(BUILD / 'MNNConvert', '-f', 'ONNX', '--modelFile', 'input.onnx',
                '--MNNModel', 'net.mnn', '--bizCode', 'test')
            run(BUILD / 'MNNConvert', '-f', 'MNN', '--modelFile', 'net.mnn', '--JsonFile', 'net.json')
            ops = json.loads((path / 'net.json').read_text())['oplists']
            # MNNV2Basic reads input_0.txt relative to argv[0].
            (path / 'MNNV2Basic.out').symlink_to(BUILD / 'MNNV2Basic.out')
            (path / 'output').mkdir()
            np.savetxt(path / 'input_0.txt', x.ravel())
            run('./MNNV2Basic.out', 'net.mnn', '1', '0', '0', '1', '1')
            actual = np.loadtxt(path / 'output.txt').reshape(x.shape)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5, equal_nan=False)
            return [op['main'].get('useRMSNorm', False) for op in ops if op['type'] == 'LayerNorm']

    def test_both_means(self):
        # Same output shape for all four graphs, different broadcast directions.
        x = [[0, 1, -1], [2, 0, 1], [-1, -2, 0.5]]
        forms = ('plain', 'affine', 'expanded', 'expanded_affine')
        for form, first, second in itertools.product(forms, range(2), range(2)):
            with self.subTest(form=form, first=first, second=second):
                norms = self.check_case(x, [1], first, second, form)
                if not second:
                    self.assertEqual(norms, [])
                elif not first:
                    # The RMS tail can still fuse after the explicit subtraction.
                    self.assertIn(norms, ([], [True]))
                else:
                    # Either the whole pattern or just the RMS tail can match first.
                    self.assertEqual(len(norms), 1)

    def test_leading_axis(self):
        for axis in (0, -2):
            with self.subTest(axis=axis):
                norms = self.check_case([[0, 1, -1], [2, 0, 1]], [axis], 0, 0)
                self.assertEqual(len(norms), 1)

    def test_multiple_axes(self):
        x = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        for keep in (0, 1):
            with self.subTest(keep=keep):
                norms = self.check_case(x, [1, 0], keep, keep)
                self.assertEqual(len(norms), 1)
        # The fused operator cannot normalize disjoint axes.
        self.assertEqual(self.check_case(x, [0, 2], 1, 1), [])

    def test_affine_broadcast(self):
        # Weights vary over axis 2, even though axes 0 and 1 also contain three values.
        x = np.arange(9, dtype=np.float32).reshape(1, 3, 3)
        for form in ('expanded_affine', 'affine'):
            with self.subTest(form=form):
                self.check_case(x, [0, 1], 1, 1, form, variance_axes=[1, 0])
                self.assertEqual(len(self.check_case(x, [-1], 1, 1, form)), 1)

    def test_rms_tail(self):
        for second in (0, 1):
            with self.subTest(second=second):
                norms = self.check_case([[0, 1], [3, -1]], [1], None, second)
                self.assertEqual(norms, [True] if second else [])


if __name__ == '__main__':
    unittest.main()
