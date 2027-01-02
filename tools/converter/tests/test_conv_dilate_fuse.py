#
#  test_conv_dilate_fuse.py
#  MNN
#
#  Created by MNN on 2027/01/02.
#  Copyright © 2018, Alibaba Group Holding Limited
#

"""TFLite convolution fusion regression. Requires ai-edge-litert and flatbuffers."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

try:
    import flatbuffers
    import numpy as np
    from ai_edge_litert import schema_py_generated as t
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    t = None


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


def make_model(block, stride):
    model, graph = t.ModelT(), t.SubGraphT()
    model.version, model.buffers, model.subgraphs = 3, [t.BufferT()], [graph]
    model.operatorCodes, graph.tensors, graph.operators = [], [], []

    def tensor(name, shape, data=None, integer=False):
        value = t.TensorT()
        value.name, value.shape, value.hasRank = name, shape, True
        value.type = t.TensorType.INT32 if integer else t.TensorType.FLOAT32
        if data is not None:
            buf = t.BufferT()
            buf.data = np.frombuffer(data.tobytes(), np.uint8)
            value.buffer = len(model.buffers)
            model.buffers.append(buf)
        graph.tensors.append(value)
        return len(graph.tensors) - 1

    def op(name, options, inputs, output):
        code = t.OperatorCodeT()
        code.builtinCode = code.deprecatedBuiltinCode = getattr(t.BuiltinOperator, name)
        code.version = 1
        result = t.OperatorT()
        result.inputs, result.outputs = inputs, [output]
        result.opcodeIndex = len(model.operatorCodes)
        result.builtinOptionsType = getattr(t.BuiltinOptions, options + 'Options')
        result.builtinOptions = getattr(t, options + 'OptionsT')()
        model.operatorCodes.append(code)
        graph.operators.append(result)
        return result.builtinOptions

    by, bx = block
    sy, sx = stride
    h, w = 6 // by, 6 // bx
    oh, ow = (h - 2) // sy + 1, (w - 2) // sx + 1
    x = tensor('x', [1, 6, 6, 1])
    b = tensor('block', [2], np.array(block, np.int32), integer=True)
    pads = tensor('pads', [2, 2], np.zeros((2, 2), np.int32), integer=True)
    split = tensor('split', [by * bx, h, w, 1])
    op('SPACE_TO_BATCH_ND', 'SpaceToBatchND', [x, b, pads], split)
    weight = tensor('weight', [1, 2, 2, 1], np.ones((1, 2, 2, 1), np.float32))
    bias = tensor('bias', [1], np.zeros(1, np.float32))
    conv = tensor('conv', [by * bx, oh, ow, 1])
    opts = op('CONV_2D', 'Conv2D', [split, weight, bias], conv)
    opts.strideH, opts.strideW, opts.padding = sy, sx, t.Padding.VALID
    merge = tensor('merge', [1, oh * by, ow * bx, 1])
    op('BATCH_TO_SPACE_ND', 'BatchToSpaceND', [conv, b, pads], merge)
    y = tensor('y', [1, oh * ow * by * bx])
    op('RESHAPE', 'Reshape', [merge], y).newShape = [1, oh * ow * by * bx]
    graph.inputs, graph.outputs = [x], [y]
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b'TFL3')
    return bytes(builder.Output())


@unittest.skipIf(t is None, 'Install ai-edge-litert and flatbuffers to create TFLite models')
class ConvDilateFuseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all((BUILD / tool).is_file() for tool in ('MNNConvert', 'MNNV2Basic.out')):
            raise unittest.SkipTest(f'Build converter and CPU runner or set MNN_CONVERTER_TEST_BUILD: {BUILD}')

    def check_model(self, block, stride, fused):
        input_data = np.arange(36, dtype=np.float32).reshape(1, 6, 6, 1)
        raw = make_model(block, stride)
        rt = Interpreter(model_content=raw, num_threads=1)
        rt.allocate_tensors()
        rt.set_tensor(rt.get_input_details()[0]['index'], input_data)
        rt.invoke()
        expected = rt.get_tensor(rt.get_output_details()[0]['index']).ravel()

        with tempfile.TemporaryDirectory(dir=BUILD) as directory:
            path = Path(directory)
            (path / 'input.tflite').write_bytes(raw)
            (path / 'input_0.txt').write_text('\n'.join(map(str, input_data.ravel())))
            (path / 'output').mkdir()
            convert = subprocess.run(
                [str(BUILD / 'MNNConvert'), '-f', 'TFLITE', '--modelFile', 'input.tflite',
                 '--MNNModel', 'output.mnn', '--bizCode', 'test', '--dumpPass'],
                cwd=path, capture_output=True, text=True)
            log = convert.stdout + convert.stderr
            self.assertEqual(convert.returncode, 0, log)
            self.assertIn('Converted Success!', log)
            runner = path / 'MNNV2Basic.out'
            runner.symlink_to(BUILD / 'MNNV2Basic.out')
            result = subprocess.run(['./MNNV2Basic.out', 'output.mnn', '1', '0', '0', '1', '1'],
                                    cwd=path, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            actual = np.loadtxt(path / 'output' / 'y.txt').ravel()
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
            self.assertEqual('Merge::ConvDilateFuse changed node:' in log, fused)

    def test_stride_on_blocked_axes(self):
        self.check_model((2, 2), (2, 2), False)

    def test_stride_on_one_blocked_axis(self):
        self.check_model((2, 2), (1, 2), False)
        self.check_model((2, 2), (2, 1), False)

    def test_unit_stride_still_fuses(self):
        self.check_model((2, 2), (1, 1), True)

    def test_stride_on_unblocked_axis_still_fuses(self):
        self.check_model((2, 1), (1, 2), True)
        self.check_model((1, 2), (2, 1), True)


if __name__ == '__main__':
    unittest.main()
