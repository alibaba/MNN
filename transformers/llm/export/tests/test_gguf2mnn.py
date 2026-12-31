"""Run with python transformers/llm/export/tests/test_gguf2mnn.py."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gguf2mnn


class TestTokenizerOverride(unittest.TestCase):
    args = ['--gguf', 'input.gguf', '--mnn_dir', 'model']

    def test_default_keeps_tokenizer(self):
        self.assertFalse(gguf2mnn.parse_args(self.args).load_token)

    def test_explicit_override(self):
        for value, expected in [('False', False), ('0', False), ('true', True), ('1', True)]:
            with self.subTest(value=value):
                args = gguf2mnn.parse_args(self.args + ['--load_token', value])
                self.assertIs(args.load_token, expected)

    def test_reject_invalid_override(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            gguf2mnn.parse_args(self.args + ['--load_token', 'invalid'])


class TestTokenEmbedding(unittest.TestCase):
    def test_untied_q4_k(self):
        block = np.zeros((1, 144), dtype=np.uint8)
        block[0, :2] = np.array([1], dtype=np.float16).view(np.uint8)
        block[0, 4] = 1
        block[0, 16] = 7
        tensor = SimpleNamespace(
            name='token_embd.weight', shape=(256, 1), data=block,
            tensor_type=gguf2mnn.constants.GGMLQuantizationType.Q4_K,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'llm_config.json'
            config.write_text('{}')
            args = gguf2mnn.parse_args(['--gguf', 'input.gguf', '--mnn_dir', directory])
            with mock.patch.object(gguf2mnn.gguf_reader, 'GGUFReader') as reader, \
                 mock.patch.object(gguf2mnn, 'load_mnn', return_value=({}, {}, [], [], None)), \
                 mock.patch.dict(sys.modules, {'MNN.tools': mock.Mock()}), \
                 contextlib.redirect_stdout(io.StringIO()):
                reader.return_value.tensors = [tensor]
                gguf2mnn.convert(args)
            info = json.loads(config.read_text())['tie_embeddings']
            self.assertEqual((info['quant_bit'], info['quant_block']), (4, 32))
            data = (root / 'llm.mnn.weight').read_bytes()
            quant = data[info['weight_offset']] >> 4
            bias, scale = np.frombuffer(data, np.float16, 2, info['alpha_offset'])
            self.assertEqual((quant - 8) * scale + bias, 7)
            self.assertEqual(info['alpha_offset'] - info['weight_offset'], 128)
            self.assertEqual(info['alpha_size'], 8 * 2 * 2)


if __name__ == '__main__':
    unittest.main()
