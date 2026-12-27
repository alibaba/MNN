#
#  test_fuse_layernorm_keepdims.py
#  MNN
#
#  Created by MNN on 2026-12-27.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()

INPUT_2X2 = [[0.0, 1.0], [3.0, -1.0]]
INPUT_3X3 = [[0.0, 1.0, 4.0], [3.0, -1.0, 2.0], [6.0, 2.0, -3.0]]
EPS = 1e-5
TOL = 1e-5


class GraphBuilder:
    def __init__(self):
        self.ops = []
        self.names = []

    def tensor(self, name):
        self.names.append(name)
        return len(self.names) - 1

    def op(self, name, typ, main_type, main, inputs, out_name, fmt='NCHW'):
        out = self.tensor(out_name)
        self.ops.append({
            'name': name,
            'type': typ,
            'main_type': main_type,
            'main': main,
            'inputIndexes': list(inputs),
            'outputIndexes': [out],
            'defaultDimentionFormat': fmt,
        })
        return out

    def const_float(self, name, dims, values):
        return self.op(
            name,
            'Const',
            'Blob',
            {'dims': list(dims), 'dataType': 'DT_FLOAT', 'dataFormat': 'NCHW', 'float32s': list(values)},
            [],
            name + '_t',
        )

    def net(self, outputs):
        return {
            'bizCode': 'fuse-layernorm-keepdims-test',
            'sourceType': 'ONNX',
            'tensorName': self.names,
            'outputName': list(outputs),
            'tensorNumber': len(self.names),
            'oplists': self.ops,
        }


def build_layernorm_graph(dims, axis, k1, k2, eps=EPS, affine=True):
    g = GraphBuilder()
    x = g.op('x', 'Input', 'Input', {'dims': list(dims), 'dtype': 'DT_FLOAT', 'dformat': 'NCHW'}, [], 'x_t')
    eps_c = g.const_float('eps', [1], [eps])
    m1 = g.op(
        'mean1',
        'Reduction',
        'ReductionParam',
        {'operation': 'MEAN', 'dim': [axis], 'keepDims': bool(k1), 'dType': 'DT_FLOAT'},
        [x],
        'mean1_t',
    )
    z = g.op('sub', 'BinaryOp', 'BinaryOp', {'opType': 'SUB', 'T': 'DT_FLOAT', 'activationType': 0}, [x, m1], 'z_t')
    sq = g.op('sq', 'UnaryOp', 'UnaryOp', {'opType': 'SQUARE', 'T': 'DT_FLOAT'}, [z], 'sq_t')
    m2 = g.op(
        'mean2',
        'Reduction',
        'ReductionParam',
        {'operation': 'MEAN', 'dim': [axis], 'keepDims': bool(k2), 'dType': 'DT_FLOAT'},
        [sq],
        'mean2_t',
    )
    add = g.op(
        'add', 'BinaryOp', 'BinaryOp', {'opType': 'ADD', 'T': 'DT_FLOAT', 'activationType': 0}, [m2, eps_c], 'add_t'
    )
    rsqrt = g.op('rsqrt', 'UnaryOp', 'UnaryOp', {'opType': 'RSQRT', 'T': 'DT_FLOAT'}, [add], 'rsqrt_t')
    if not affine:
        g.op('y_out', 'BinaryOp', 'BinaryOp', {'opType': 'MUL', 'T': 'DT_FLOAT', 'activationType': 0}, [z, rsqrt], 'y_out')
        return g.net(['y_out'])
    norm = g.op('mul', 'BinaryOp', 'BinaryOp', {'opType': 'MUL', 'T': 'DT_FLOAT', 'activationType': 0}, [z, rsqrt], 'norm_t')
    gamma = g.const_float('gamma', [dims[-1]], [1.0] * dims[-1])
    beta = g.const_float('beta', [dims[-1]], [0.0] * dims[-1])
    scaled = g.op(
        'mul_gamma', 'BinaryOp', 'BinaryOp', {'opType': 'MUL', 'T': 'DT_FLOAT', 'activationType': 0}, [norm, gamma], 'scaled_t'
    )
    g.op('y_out', 'BinaryOp', 'BinaryOp', {'opType': 'ADD', 'T': 'DT_FLOAT', 'activationType': 0}, [scaled, beta], 'y_out')
    return g.net(['y_out'])


def build_rmsnorm_graph(dims, axis, keep_dims, eps=EPS):
    g = GraphBuilder()
    x = g.op('x', 'Input', 'Input', {'dims': list(dims), 'dtype': 'DT_FLOAT', 'dformat': 'NCHW'}, [], 'x_t')
    eps_c = g.const_float('eps', [1], [eps])
    sq = g.op('sq', 'UnaryOp', 'UnaryOp', {'opType': 'SQUARE', 'T': 'DT_FLOAT'}, [x], 'sq_t')
    m = g.op(
        'mean',
        'Reduction',
        'ReductionParam',
        {'operation': 'MEAN', 'dim': [axis], 'keepDims': bool(keep_dims), 'dType': 'DT_FLOAT'},
        [sq],
        'mean_t',
    )
    add = g.op(
        'add', 'BinaryOp', 'BinaryOp', {'opType': 'ADD', 'T': 'DT_FLOAT', 'activationType': 0}, [m, eps_c], 'add_t'
    )
    rsqrt = g.op('rsqrt', 'UnaryOp', 'UnaryOp', {'opType': 'RSQRT', 'T': 'DT_FLOAT'}, [add], 'rsqrt_t')
    g.op('y_out', 'BinaryOp', 'BinaryOp', {'opType': 'MUL', 'T': 'DT_FLOAT', 'activationType': 0}, [x, rsqrt], 'y_out')
    return g.net(['y_out'])


def reduce_mean_broadcast_2d(mat, axis, keep_dims):
    rows, cols = len(mat), len(mat[0])
    if axis == 1:
        means = [sum(row) / cols for row in mat]
        if keep_dims:
            return [[means[r] for _ in range(cols)] for r in range(rows)]
        assert rows == cols
        return [[means[c] for c in range(cols)] for _ in range(rows)]
    if axis == 0:
        means = [sum(mat[r][c] for r in range(rows)) / rows for c in range(cols)]
        return [[means[c] for c in range(cols)] for _ in range(rows)]
    raise ValueError(f'Unsupported axis: {axis}')


def ref_layernorm(mat, axis, k1, k2, eps=EPS):
    rows, cols = len(mat), len(mat[0])
    m1 = reduce_mean_broadcast_2d(mat, axis, k1)
    z = [[mat[r][c] - m1[r][c] for c in range(cols)] for r in range(rows)]
    sq = [[v * v for v in row] for row in z]
    m2 = reduce_mean_broadcast_2d(sq, axis, k2)
    return [z[r][c] / math.sqrt(m2[r][c] + eps) for r in range(rows) for c in range(cols)]


def ref_rmsnorm(mat, axis, keep_dims, eps=EPS):
    rows, cols = len(mat), len(mat[0])
    sq = [[v * v for v in row] for row in mat]
    m = reduce_mean_broadcast_2d(sq, axis, keep_dims)
    return [mat[r][c] / math.sqrt(m[r][c] + eps) for r in range(rows) for c in range(cols)]


class FuseLayerNormKeepDimsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = {
            n: BUILD / n for n in ('MNNConvert', 'MNNRevert2Buffer', 'MNNDump2Json', 'MNNV2Basic.out')
        }
        if not all(p.is_file() for p in cls.tools.values()):
            raise unittest.SkipTest(f'Build converter + MNNV2Basic or set MNN_CONVERTER_TEST_BUILD: {BUILD}')
        artifacts = ROOT / 'build' / 'fuse_layernorm_keepdims_tests'
        artifacts.mkdir(parents=True, exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(dir=artifacts)
        cls.path = Path(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_tool(self, name, *args, cwd=None):
        result = subprocess.run(
            [str(self.tools[name]), *map(str, args)],
            cwd=str(cwd or self.path),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def convert_graph(self, tag, graph):
        src_json = self.path / f'{tag}.json'
        src_json.write_text(json.dumps(graph))
        src_mnn = self.path / f'{tag}_src.mnn'
        dst_mnn = self.path / f'{tag}_opt.mnn'
        dst_json = self.path / f'{tag}_opt.json'
        self.run_tool('MNNRevert2Buffer', src_json, src_mnn)
        self.run_tool(
            'MNNConvert', '-f', 'MNN', '--modelFile', src_mnn, '--MNNModel', dst_mnn, '--optimizeLevel', '2'
        )
        self.run_tool('MNNDump2Json', dst_mnn, dst_json)
        return dst_mnn, json.loads(dst_json.read_text())

    def run_model(self, model, tag, mat):
        run_dir = self.path / f'{tag}_run'
        (run_dir / 'output').mkdir(parents=True, exist_ok=True)
        flat = [v for row in mat for v in row]
        (run_dir / 'input_0.txt').write_text('\n'.join(f'{v:.6f}' for v in flat) + '\n')
        link = run_dir / 'MNNV2Basic.out'
        if not link.exists():
            link.symlink_to(self.tools['MNNV2Basic.out'])
        argv = ['./MNNV2Basic.out', str(model.resolve()), '1', '0', '0', '1', '1']
        cmd = (['stdbuf', '-oL', '-eL'] if shutil.which('stdbuf') else []) + argv
        result = subprocess.run(cmd, cwd=str(run_dir), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f'{tag}: MNNV2Basic.out failed\n{result.stdout}{result.stderr}')
        text = (run_dir / 'output' / 'y_out.txt').read_text()
        return [float(x) for x in text.replace('\t', ' ').split()]

    def assert_values_close(self, actual, expected, tag):
        self.assertEqual(len(actual), len(expected), f'{tag}: length mismatch {actual} vs {expected}')
        max_diff = max(abs(a - b) for a, b in zip(actual, expected))
        self.assertLess(
            max_diff, TOL, f'{tag}: numeric mismatch (max diff {max_diff})\nactual={actual}\nexpected={expected}'
        )

    def test_axis1_k1_1_k2_1_fuses_layernorm(self):
        tag = 'ln_a1_k11'
        model, dumped = self.convert_graph(tag, build_layernorm_graph([2, 2], 1, True, True))
        norms = [op for op in dumped['oplists'] if op['type'] == 'LayerNorm']
        self.assertEqual(len(norms), 1, f'{tag}: expected 1 LayerNorm, got {norms}')
        self.assertFalse(norms[0]['main'].get('useRMSNorm', False), f'{tag}: expected plain LayerNorm')
        out = self.run_model(model, tag, INPUT_2X2)
        self.assert_values_close(out, ref_layernorm(INPUT_2X2, 1, True, True), tag)

    def test_axis1_k1_1_k2_0_no_fusion(self):
        tag = 'ln_a1_k10'
        model, dumped = self.convert_graph(tag, build_layernorm_graph([2, 2], 1, True, False))
        norms = [op for op in dumped['oplists'] if op['type'] == 'LayerNorm']
        self.assertEqual(len(norms), 0, f'{tag}: expected no LayerNorm, got {norms}')
        out = self.run_model(model, tag, INPUT_2X2)
        self.assert_values_close(out, ref_layernorm(INPUT_2X2, 1, True, False), tag)

    def test_axis1_k1_0_k2_1_no_plain_layernorm_fusion(self):
        tag = 'ln_a1_k01'
        model, dumped = self.convert_graph(tag, build_layernorm_graph([2, 2], 1, False, True))
        norms = [op for op in dumped['oplists'] if op['type'] == 'LayerNorm']
        plain_norms = [op for op in norms if not op['main'].get('useRMSNorm', False)]
        rms_norms = [op for op in norms if op['main'].get('useRMSNorm', False)]
        self.assertEqual(len(plain_norms), 0, f'{tag}: expected no plain LayerNorm, got {plain_norms}')
        self.assertIn(len(rms_norms), (0, 1), f'{tag}: expected 0 or 1 RMS LayerNorm, got {rms_norms}')
        out = self.run_model(model, tag, INPUT_2X2)
        self.assert_values_close(out, ref_layernorm(INPUT_2X2, 1, False, True), tag)

    def test_axis1_k1_0_k2_0_no_fusion(self):
        tag = 'ln_a1_k00'
        model, dumped = self.convert_graph(tag, build_layernorm_graph([2, 2], 1, False, False))
        norms = [op for op in dumped['oplists'] if op['type'] == 'LayerNorm']
        self.assertEqual(len(norms), 0, f'{tag}: expected no LayerNorm, got {norms}')
        out = self.run_model(model, tag, INPUT_2X2)
        self.assert_values_close(out, ref_layernorm(INPUT_2X2, 1, False, False), tag)

    def test_axis0_k1_0_k2_0_fuses_leading_axis(self):
        tag = 'ln_a0_k00'
        model, dumped = self.convert_graph(tag, build_layernorm_graph([3, 3], 0, False, False))
        norms = [op for op in dumped['oplists'] if op['type'] == 'LayerNorm']
        self.assertEqual(len(norms), 1, f'{tag}: expected 1 LayerNorm, got {norms}')
        self.assertFalse(norms[0]['main'].get('useRMSNorm', False), f'{tag}: expected plain LayerNorm')
        out = self.run_model(model, tag, INPUT_3X3)
        self.assert_values_close(out, ref_layernorm(INPUT_3X3, 0, False, False), tag)

    def test_axis1_no_affine_keepdims(self):
        # The issue graph has no gamma/beta: FuseLayerNormV4 / FuseLayerNormRMS
        # are the matchers that must decline when the second mean drops axis 1.
        tag_k10 = 'ln_noaffine_a1_k10'
        model, dumped = self.convert_graph(tag_k10, build_layernorm_graph([2, 2], 1, True, False, affine=False))
        norms = [op for op in dumped['oplists'] if op['type'] == 'LayerNorm']
        self.assertEqual(len(norms), 0, f'{tag_k10}: expected no LayerNorm, got {norms}')
        out = self.run_model(model, tag_k10, INPUT_2X2)
        self.assert_values_close(out, ref_layernorm(INPUT_2X2, 1, True, False), tag_k10)

        tag_k11 = 'ln_noaffine_a1_k11'
        model, dumped = self.convert_graph(tag_k11, build_layernorm_graph([2, 2], 1, True, True, affine=False))
        norms = [op for op in dumped['oplists'] if op['type'] == 'LayerNorm']
        self.assertEqual(len(norms), 1, f'{tag_k11}: expected 1 LayerNorm, got {norms}')
        out = self.run_model(model, tag_k11, INPUT_2X2)
        self.assert_values_close(out, ref_layernorm(INPUT_2X2, 1, True, True), tag_k11)

    def test_rmsnorm_axis1_keepdims(self):
        tag_k1 = 'rms_a1_k1'
        model1, dumped1 = self.convert_graph(tag_k1, build_rmsnorm_graph([2, 2], 1, True))
        norms1 = [op for op in dumped1['oplists'] if op['type'] == 'LayerNorm']
        self.assertEqual(len(norms1), 1, f'{tag_k1}: expected 1 LayerNorm(RMS), got {norms1}')
        self.assertTrue(norms1[0]['main'].get('useRMSNorm', False), f'{tag_k1}: expected useRMSNorm=True')
        out1 = self.run_model(model1, tag_k1, INPUT_2X2)
        self.assert_values_close(out1, ref_rmsnorm(INPUT_2X2, 1, True), tag_k1)

        tag_k0 = 'rms_a1_k0'
        model0, dumped0 = self.convert_graph(tag_k0, build_rmsnorm_graph([2, 2], 1, False))
        norms0 = [op for op in dumped0['oplists'] if op['type'] == 'LayerNorm']
        self.assertEqual(len(norms0), 0, f'{tag_k0}: expected no LayerNorm, got {norms0}')
        out0 = self.run_model(model0, tag_k0, INPUT_2X2)
        self.assert_values_close(out0, ref_rmsnorm(INPUT_2X2, 1, False), tag_k0)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2 if '-v' in sys.argv else 1).run(suite)
    passed = result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)
    failed = len(result.failures) + len(result.errors)
    print('TEST_NAME_UNIT: LayerNorm keepdims fusion regression test')
    print(
        'TEST_CASE_AMOUNT_UNIT: {"blocked":0,"failed":%d,"passed":%d,"skipped":%d}'
        % (failed, passed, len(result.skipped))
    )
    print(
        'TEST_CASE={"name":"LayerNorm keepdims fusion regression test","failed":%d,"passed":%d,"skipped":%d}'
        % (failed, passed, len(result.skipped))
    )
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
