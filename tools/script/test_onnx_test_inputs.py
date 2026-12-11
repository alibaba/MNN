import unittest

import numpy as np

from testMNNFromOnnx import make_test_input


class TestOnnxInputs(unittest.TestCase):
    def test_numeric_types(self):
        for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                     "float16", "float", "double"):
            with self.subTest(name=name):
                dtype = {"float": np.float32, "double": np.float64}.get(name, name)
                values = make_test_input("tensor(" + name + ")", [2, 3])
                self.assertEqual(values.dtype, np.dtype(dtype))
                self.assertEqual(values.shape, (2, 3))

    def test_boolean_mask(self):
        state = np.random.get_state()
        try:
            np.random.seed(42)
            mask = make_test_input("tensor(bool)", [32])
        finally:
            np.random.set_state(state)
        self.assertEqual(mask.dtype, np.bool_)
        self.assertTrue(mask.any())
        self.assertFalse(mask.all())

    def test_scalar_input(self):
        self.assertEqual(make_test_input("tensor(uint8)", []).shape, ())


if __name__ == "__main__":
    unittest.main()
