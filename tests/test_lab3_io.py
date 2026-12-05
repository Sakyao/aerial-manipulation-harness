"""Regression tests for the Isaac Lab 3 Torch/Warp data boundary."""

from types import SimpleNamespace
import unittest

import torch
import warp as wp

from ambench.lab3_io import as_tensor


class Lab3IOTest(unittest.TestCase):
    def test_raw_physx_inertia_keeps_values_and_shape(self):
        wp.init()
        inertia = torch.arange(18, dtype=torch.float32).reshape(1, 2, 9)
        raw_physx = wp.from_torch(inertia)

        actual = as_tensor(raw_physx).view(1, 2, 3, 3)

        torch.testing.assert_close(actual, inertia.view(1, 2, 3, 3))

    def test_torch_and_proxy_inputs_preserve_the_tensor(self):
        expected = torch.tensor([1.0, 2.0, 3.0])

        self.assertIs(as_tensor(expected), expected)
        self.assertIs(as_tensor(SimpleNamespace(torch=expected)), expected)
