"""Run with python transformers/llm/export/tests/test_gguf2mnn.py."""

import contextlib
import io
import sys
import unittest
from pathlib import Path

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


if __name__ == '__main__':
    unittest.main()
