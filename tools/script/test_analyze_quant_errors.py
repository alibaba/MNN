import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class QuantDumpTest(unittest.TestCase):
    def test_dequantized_values_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            normal, quant = root / 'normal', root / 'quant'
            normal.mkdir()
            quant.mkdir()
            scales = root / 'scales.json'
            scales.write_text(json.dumps([
                {'name': 'conv', 'outputs': [{'scales': [1e-8, 0.123456789]}]}
            ]))
            (normal / 'conv_0').write_text('1e-8 -1e-8\n0 0.123456789')
            (quant / 'conv_0').write_text('1 -1\n0 1')
            subprocess.run([
                sys.executable, str(Path(__file__).with_name('analyzeQuantErrors.py')),
                '-s', str(scales), '-n', str(normal), '-q', str(quant),
            ], check=True, stdout=subprocess.PIPE)

            lines = (root / 'quant-dequant' / 'conv_0').read_text().splitlines()
            self.assertEqual([list(map(float, line.split())) for line in lines],
                             [[1e-8, -1e-8], [0, 0.123456789]])


if __name__ == '__main__':
    unittest.main()
