#
#  test_onnx_recurrent_reverse.py
#  MNN
#
#  Created by MNN on 2026/12/28.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

try:
    import numpy as np
    from onnx import helper, numpy_helper
except ImportError:
    helper = None


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


@unittest.skipIf(helper is None, 'Install numpy and onnx')
@unittest.skipUnless((BUILD / 'MNNConvert').is_file(), 'Build MNNConvert or set MNN_CONVERTER_TEST_BUILD')
class ReverseRecurrentTest(unittest.TestCase):
    def check_reverse(self, op, origin=False, batch_first=False, padded=False, nested=False):
        x = np.array([[0.1, 0.5, -0.8], [0.3, -0.4, 0.2]], dtype=np.float32)[..., None]
        h = np.array([[0.4, -0.2, 0.7]], dtype=np.float32)[..., None]
        c = np.array([[-0.3, 0.1, -0.1]], dtype=np.float32)[..., None]
        # Only the candidate has nonzero weights, so each sigmoid gate is 1/2.
        gates = {'GRU': 3, 'LSTM': 4, 'RNN': 1}[op]
        w = np.zeros((1, gates, 1), dtype=np.float32)
        w[0, -1] = 1
        params = {'W': w, 'R': w, 'h': h}
        if op == 'LSTM':
            params['c'] = c
            if nested:
                del params['c']
                c = np.zeros_like(c)
            elif origin:
                # Exercise an initial cell with the default zero hidden state.
                del params['h']
                h = np.zeros_like(h)
        y = np.empty((len(x), *h.shape), dtype=np.float32)
        for t in reversed(range(len(x))):
            if op == 'GRU':
                h = (h + np.tanh(x[t] + 0.5 * h)) * 0.5
            elif op == 'LSTM':
                c = (c + np.tanh(x[t] + h)) * 0.5
                h = np.tanh(c) * 0.5
            else:
                h = np.tanh(x[t] + h)
            y[t] = h
        expected = {'Y': y, 'Y_h': h}
        if op == 'LSTM':
            expected['Y_c'] = c
        if batch_first:
            x = x.transpose(1, 0, 2)
            expected['Y'] = y.transpose(2, 0, 1, 3)
            for name in ('h', 'c'):
                if name in params:
                    params[name] = params[name].swapaxes(0, 1)
                if 'Y_' + name in expected:
                    expected['Y_' + name] = expected['Y_' + name].swapaxes(0, 1)

        inputs = ['x', 'W', 'R', '', '', 'h' if 'h' in params else '']
        if op == 'LSTM':
            inputs.append('c' if 'c' in params else '')
        if padded:
            inputs[4] = 'lengths'
            params['lengths'] = np.array([2, 1, 2], dtype=np.int32)

        def recurrent_graph(name, graph_inputs):
            prefix = name if nested else ''
            outputs = [helper.make_tensor_value_info(prefix + k, 1, v.shape) for k, v in expected.items()]
            node = helper.make_node(op, inputs, [o.name for o in outputs], direction='reverse',
                                    layout=int(batch_first), hidden_size=1)
            return helper.make_graph([node], name, graph_inputs, outputs,
                                     [numpy_helper.from_array(v, k) for k, v in params.items()])

        x_info = helper.make_tensor_value_info('x', 1, x.shape)
        if nested:
            # Subgraph import retains the explicit empty initial_c after a supplied initial_h.
            node = helper.make_node('If', ['cond'], list(expected), then_branch=recurrent_graph('then', []),
                                    else_branch=recurrent_graph('else', []))
            graph = helper.make_graph([node], 'outer', [x_info],
                                      [helper.make_tensor_value_info(k, 1, v.shape) for k, v in expected.items()],
                                      [numpy_helper.from_array(np.array(True), 'cond')])
        else:
            graph = recurrent_graph('reverse', [x_info])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
        with tempfile.TemporaryDirectory(dir=BUILD) as work:
            path = Path(work)
            (path / 'model.onnx').write_bytes(model.SerializeToString())
            (path / 'input.json').write_text(json.dumps({'inputs': [{'name': 'x'}], 'outputs': list(expected)}))
            for key, array in {'x': x, **expected}.items():
                np.savetxt(path / (key + '.txt'), array.ravel())
            cmd = [BUILD / 'MNNConvert', '-f', 'ONNX', '--modelFile', path / 'model.onnx',
                   '--MNNModel', path / 'model.mnn', '--testdir', path, '--thredhold', '0.0001']
            if origin:
                cmd.append('--useOriginRNNImpl')
            result = subprocess.run(cmd, cwd=path, capture_output=True, text=True, timeout=30)
            log = result.stdout + result.stderr
            if padded:
                self.assertNotEqual(result.returncode, 0, log)
                self.assertIn('sequence_lens', log)
                self.assertFalse((path / 'model.mnn').exists())
                return
            self.assertEqual(result.returncode, 0, log)
            self.assertIn('TEST_SUCCESS', log)
            for key, array in expected.items():
                self.assertIn(f'{key}: (' + ''.join(f'{dim}, ' for dim in array.shape) + ')', log)

    def test_reverse(self):
        for op in ('GRU', 'LSTM', 'RNN'):
            with self.subTest(op=op, implementation='default'):
                self.check_reverse(op, batch_first=(op == 'LSTM'))
            if op != 'RNN':
                with self.subTest(op=op, implementation='original'):
                    self.check_reverse(op, origin=True, batch_first=(op == 'GRU'))

    def test_explicit_empty_cell_in_subgraph(self):
        self.check_reverse('LSTM', origin=True, nested=True)

    def test_padded_input_is_rejected(self):
        self.check_reverse('RNN', padded=True)


if __name__ == '__main__':
    unittest.main()
