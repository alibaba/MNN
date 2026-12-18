#
#  test_safetensors2mnn.py
#  MNN
#
#  Created by MNN on 2026/12/18.
#  Copyright © 2018, Alibaba Group Holding Limited
#

"""Regression tests for safetensors2mnn argument parsing and convert wiring.

Run from the repository root with:
    python transformers/llm/export/tests/test_safetensors2mnn.py -v
"""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

EXPORT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPORT_DIR))

# safetensors2mnn only needs these modules at import time; the conversion
# steps that use them are mocked below, so stub them out to keep this test
# runnable without torch or a real model.
sys.modules.setdefault('safetensors', types.ModuleType('safetensors'))
torch_utils_stub = types.ModuleType('utils.torch_utils')
torch_utils_stub.quant = MagicMock()
sys.modules.setdefault('utils.torch_utils', torch_utils_stub)

import safetensors2mnn


class ParseArgsTest(unittest.TestCase):
    def test_sym_false_is_parsed_as_false(self):
        args = safetensors2mnn.parse_args(
            ['--path', 'model', '--mnn_dir', 'out', '--sym', 'False'])
        self.assertIs(args.sym, False)

    def test_sym_true_and_default(self):
        args = safetensors2mnn.parse_args(
            ['--path', 'model', '--mnn_dir', 'out', '--sym', 'true'])
        self.assertIs(args.sym, True)
        args = safetensors2mnn.parse_args(['--path', 'model', '--mnn_dir', 'out'])
        self.assertIs(args.sym, True)

    def test_sym_rejects_garbage(self):
        with self.assertRaises(SystemExit):
            safetensors2mnn.parse_args(
                ['--path', 'model', '--mnn_dir', 'out', '--sym', 'maybe'])


class ConvertWiringTest(unittest.TestCase):
    def test_convert_uses_output_norm_and_lm_head_ops(self):
        output_norm_op = {'name': 'output_norm', 'main': {}}
        lm_op = {'name': 'output', 'main': {}}
        q_proj_op = {'name': 'blk.0.attn_q', 'main': {}}
        # load_mnn returns the last Block, which has conv/layernorm lists
        # but no attn_norm attribute.
        last_block = SimpleNamespace(conv=[q_proj_op], layernorm=[])
        load_mnn_result = (
            {'oplists': []},
            {'output_norm': output_norm_op},
            [q_proj_op, lm_op],
            [],
            last_block,
        )

        fake_file = MagicMock()
        fake_file.keys.return_value = [
            'lm_head.weight', 'model.embed_tokens.weight', 'model.norm.weight']
        fake_open = MagicMock()
        fake_open.return_value.__enter__.return_value = fake_file
        fake_open.return_value.__exit__.return_value = False

        mnnconvert_stub = types.ModuleType('MNN.tools.mnnconvert')
        mnnconvert_stub.convert = MagicMock()
        tools_stub = types.ModuleType('MNN.tools')
        tools_stub.mnnconvert = mnnconvert_stub
        mnn_stub = types.ModuleType('MNN')
        mnn_stub.tools = tools_stub

        build_dir = EXPORT_DIR.parents[2] / 'build' / 'safetensors2mnn-tests'
        build_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build_dir) as tmp:
            model_dir = Path(tmp) / 'model'
            mnn_dir = Path(tmp) / 'mnn'
            model_dir.mkdir()
            mnn_dir.mkdir()
            (model_dir / 'model.safetensors').write_bytes(b'')
            (mnn_dir / 'llm_config.json').write_text(json.dumps({}))
            args = SimpleNamespace(
                path=str(model_dir), mnn_dir=str(mnn_dir), quant_bit=4,
                quant_block=128, lm_quant_bit=4, sym=True, scale_bit=16)
            with patch.object(safetensors2mnn, 'load_mnn',
                              return_value=load_mnn_result), \
                 patch.object(safetensors2mnn.safetensors, 'safe_open',
                              fake_open, create=True), \
                 patch.object(safetensors2mnn, 'load_convolution') as load_conv, \
                 patch.object(safetensors2mnn, 'load_layernorm') as load_norm, \
                 patch.object(safetensors2mnn, 'load_embedding'), \
                 patch.dict(sys.modules, {'MNN': mnn_stub,
                                          'MNN.tools': tools_stub,
                                          'MNN.tools.mnnconvert': mnnconvert_stub}):
                safetensors2mnn.convert(args)

        # lm_head.weight must be loaded into the lm op, not the last
        # block's q_proj, and model.norm.weight into the output norm op.
        self.assertIs(load_conv.call_args[0][0], lm_op)
        self.assertIs(load_norm.call_args[0][0], output_norm_op)


if __name__ == '__main__':
    unittest.main()
