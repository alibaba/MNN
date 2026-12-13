"""CPU regression tests for AWQ calibration and packed weights."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.awq_quantizer import AwqQuantizer
from utils.torch_utils import _quant_on_device


class AwqConstantGroupTest(unittest.TestCase):
    def setUp(self):
        self.quantizer = AwqQuantizer.__new__(AwqQuantizer)
        self.quantizer.group_size = 4
        self.quantizer.w_bit = 4
        self.weight = torch.tensor([[0., 0., 0., 0., -8., -1., 0., 7.],
                                    [1.25] * 4 + [-0.75] * 4])

    def test_calibration_preserves_constant_groups(self):
        self.quantizer.zeropoint = True
        weight, scales, _ = self.quantizer.pseudo_quantize_tensor(self.weight)
        torch.testing.assert_close(weight, self.weight)
        torch.testing.assert_close(scales, torch.tensor([[0., 1.], [0., 0.]]))

    def test_symmetric_calibration_preserves_zeros(self):
        self.quantizer.zeropoint = False
        weight = torch.tensor([[0., 0., 0., 0., -7., -1., 0., 7.]])
        result, scales, _ = self.quantizer.pseudo_quantize_tensor(weight)
        torch.testing.assert_close(result, weight)
        torch.testing.assert_close(scales, torch.tensor([[0., 1.]]))

    def test_packed_groups_round_trip(self):
        packed, alpha = _quant_on_device(self.weight, 4, 4, symmetric=False, awq=True, hqq=False)
        offset, scale = alpha.reshape(-1, 2).unbind(1)
        codes = torch.stack((packed >> 4, packed & 15), dim=1).reshape(-1, 4)
        restored = (codes.float() - 8) * scale[:, None] + offset[:, None]
        torch.testing.assert_close(restored.reshape_as(self.weight), self.weight)


if __name__ == '__main__':
    unittest.main()
