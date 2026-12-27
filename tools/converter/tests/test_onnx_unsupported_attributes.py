#
#  test_onnx_unsupported_attributes.py
#  MNN
#
#  Created by MNN on 2026/12/29.
#  Copyright © 2018, Alibaba Group Holding Limited
#

"""ONNX converter rejection of unsupported ScatterElements, GridSample and Resize attributes; all artifacts stay in the workspace."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

try:
    import onnx
    from onnx import TensorProto, helper
except ImportError:
    onnx = None


ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


def make_model(node_inputs, output_shape, nodes, initializers=(), opset=18, domain=''):
    graph = helper.make_graph(
        nodes,
        'unsupported_attributes',
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))
         for name, shape in node_inputs],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, list(output_shape))],
        initializer=list(initializers),
    )
    opsets = [helper.make_opsetid('', opset)]
    if domain and domain != 'ai.onnx':
        opsets.append(helper.make_opsetid(domain, 1))
    model = helper.make_model(graph, opset_imports=opsets, ir_version=8)
    if domain != 'ai.onnx':
        onnx.checker.check_model(model)
    return model


class OnnxUnsupportedAttributesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if onnx is None:
            raise unittest.SkipTest('Install the onnx Python package to run ONNX converter tests')
        cls.converter = BUILD / 'MNNConvert'
        if not cls.converter.is_file():
            raise unittest.SkipTest(f'Build MNNConvert or set MNN_CONVERTER_TEST_BUILD: {BUILD}')
        artifacts = ROOT / 'build' / 'onnx_attribute_converter_tests'
        artifacts.mkdir(parents=True, exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(dir=artifacts)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def convert(self, name, model):
        directory = Path(self.directory.name)
        source = directory / f'{name}.onnx'
        onnx.save(model, str(source))
        return subprocess.run(
            [str(self.converter), '-f', 'ONNX', '--modelFile', str(source),
             '--MNNModel', str(directory / f'{name}.mnn'), '--bizCode', 'onnx-attribute-test'],
            cwd=str(directory), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
        )

    def assert_rejected(self, name, model, message):
        result = self.convert(name, model)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertNotIn('Converted Success!', result.stdout)
        self.assertIn(message, result.stdout)

    def assert_converted(self, name, model):
        result = self.convert(name, model)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('Converted Success!', result.stdout)

    def scatter_elements_model(self, reduction=None, domain=None):
        indices = helper.make_tensor('indices', TensorProto.INT64, [1, 3], [0, 1, 2])
        updates = helper.make_tensor('updates', TensorProto.FLOAT, [1, 3], [1.5, 2.5, 3.5])
        attrs = {'axis': 0}
        if reduction is not None:
            attrs['reduction'] = reduction
        if domain is not None:
            attrs['domain'] = domain
        node = helper.make_node('ScatterElements', ['input', 'indices', 'updates'], ['output'], **attrs)
        return make_model([('input', [3, 3])], [3, 3], [node], initializers=[indices, updates], opset=16,
                          domain=domain or '')

    def grid_sample_model(self, mode):
        grid = helper.make_tensor('grid', TensorProto.FLOAT, [1, 1, 2, 2], [0.0, 0.0, 0.25, 0.25])
        node = helper.make_node('GridSample', ['input', 'grid'], ['output'], mode=mode, padding_mode='zeros',
                                align_corners=0)
        return make_model([('input', [1, 1, 2, 2])], [1, 1, 2, 2], [node], initializers=[grid], opset=16)

    def resize_model(self, **attrs):
        input_shape = helper.make_tensor('input_shape', TensorProto.INT64, [4], [1, 1, 4, 4])
        node = helper.make_node('Resize', ['input', '', '', 'input_shape'], ['output'], **attrs)
        return make_model([('input', [1, 1, 2, 2])], [1, 1, 4, 4], [node], initializers=[input_shape])

    def test_scatter_elements_reduction_rejected(self):
        self.assert_rejected('scatter_reduction_min', self.scatter_elements_model(reduction='min'),
                             'reduction="min" is not supported')

    def test_scatter_elements_ai_onnx_domain_validated(self):
        self.assert_rejected('scatter_reduction_max_ai_onnx', self.scatter_elements_model(reduction='max', domain='ai.onnx'),
                             'reduction="max" is not supported')

    def test_scatter_elements_supported_reduction_converted(self):
        self.assert_converted('scatter_reduction_none', self.scatter_elements_model())
        self.assert_converted('scatter_reduction_add', self.scatter_elements_model(reduction='add'))

    def test_custom_domain_not_validated(self):
        self.assert_converted('scatter_reduction_min_custom_domain',
                              self.scatter_elements_model(reduction='min', domain='com.example'))

    def test_grid_sample_mode_rejected(self):
        self.assert_rejected('grid_sample_cubic', self.grid_sample_model(mode='cubic'),
                             'GridSample mode="cubic" is not supported')

    def test_grid_sample_linear_converted(self):
        self.assert_converted('grid_sample_linear', self.grid_sample_model(mode='linear'))

    def test_resize_antialias_rejected(self):
        self.assert_rejected('resize_antialias', self.resize_model(mode='nearest', antialias=1),
                             'Resize antialias is not supported')

    def test_resize_keep_aspect_ratio_rejected(self):
        self.assert_rejected('resize_keep_aspect_ratio',
                             self.resize_model(mode='nearest', keep_aspect_ratio_policy='not_larger'),
                             'keep_aspect_ratio_policy="not_larger" is not supported')


if __name__ == '__main__':
    unittest.main()
