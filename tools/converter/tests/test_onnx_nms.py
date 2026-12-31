#
#  test_onnx_nms.py
#  MNN
#
#  Created by MNN on 2026/12/30.
#  Copyright © 2018, Alibaba Group Holding Limited
#

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(os.environ.get('MNN_CONVERTER_TEST_BUILD', ROOT / 'build')).resolve()


class OnnxNonMaxSuppressionTest(unittest.TestCase):
    def test_center_point_box(self):
        converter = BUILD / 'MNNConvert'
        if not converter.is_file():
            self.skipTest('Build MNNConvert or set MNN_CONVERTER_TEST_BUILD')
        try:
            import onnx
            from onnx import TensorProto, helper
        except ImportError:
            self.skipTest('Install onnx to generate the test model')

        with tempfile.TemporaryDirectory(dir=BUILD) as work:
            path = Path(work)
            # Boxes 0 and 1 have IoU 1/3 as centers and 1/4 as corners.
            (path / 'boxes.txt').write_text('0 0 4 4  1 1 3 3  12 12 16 16')
            (path / 'scores.txt').write_text('0.9 0.8 0.7')
            (path / 'input.json').write_text(json.dumps({
                'inputs': [{'name': 'boxes', 'shape': [1, 3, 4]}, {'name': 'scores', 'shape': [1, 1, 3]}],
                'outputs': ['selected'],
            }))
            for count, center, second in [(3, None, 1), (3, 0, 1), (3, 1, 2), (None, 1, 2)]:
                with self.subTest(count=count, center=center):
                    attrs = {} if center is None else {'center_point_box': center}
                    node = helper.make_node('NonMaxSuppression', ['boxes', 'scores', 'limit', 'iou'],
                                            ['selected'], **attrs)
                    graph = helper.make_graph([node], 'nms', [
                        helper.make_tensor_value_info('boxes', TensorProto.FLOAT, [1, count, 4]),
                        helper.make_tensor_value_info('scores', TensorProto.FLOAT, [1, 1, count]),
                    ], [helper.make_tensor_value_info('selected', TensorProto.INT64, [None, 3])], [
                        helper.make_tensor('limit', TensorProto.INT64, [], [2]),
                        helper.make_tensor('iou', TensorProto.FLOAT, [], [0.3]),
                    ])
                    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 11)])
                    onnx.checker.check_model(model)
                    onnx.save(model, path / 'nms.onnx')
                    (path / 'selected.txt').write_text(f'0 0 0  0 0 {second}')
                    result = subprocess.run([str(converter), '-f', 'ONNX', '--modelFile', 'nms.onnx',
                                             '--MNNModel', 'nms.mnn', '--testdir', '.'],
                                            cwd=work, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn('selected: (2, 3, )', result.stdout)
                    self.assertIn('TEST_SUCCESS', result.stdout)


if __name__ == '__main__':
    unittest.main()
