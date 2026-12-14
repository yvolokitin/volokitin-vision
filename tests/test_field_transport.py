"""Small deterministic tests for application transport precision and recipe selection."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install field extra"
)
class FieldTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from tools import pack_field32

        cls.torch = torch
        cls.app = pack_field32
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def test_signed_nibbles_odd_size_and_zero_channel(self):
        for size in (3, 4):
            w = self.torch.linspace(-2, 1, 3 * 3 * size).reshape(3, 3, size, 1)
            w[0].zero_()
            pack = self.app.quantize(w)
            restored = self.app.restore_tensor(pack)
            self.assertTrue(self.torch.equal(restored[0], w[0]))
            self.assertLess(float((restored - w).abs().max()), 1.0 / 2047 + 1.0e-6)
            self.assertEqual(restored.shape, w.shape)
            pack[2][0].fill_(255)
            with self.assertRaises(ValueError):
                self.app.restore_tensor(pack)

    def test_config_projection_changes_no_tensor(self):
        from volokitin_vision.detectors.field import DEFAULT, VIS_NAMES, net

        model = net.Field(VIS_NAMES)
        record = {
            "format": net.FORMAT,
            "step": 20,
            "names": model.names,
            "state": model.state_dict(),
        }
        params = {"fast": DEFAULT, "quality": dict(DEFAULT, views=[[1.5, 1]])}
        raw = self.app.encode(record, params, "a" * 64)
        one = self.app.extract(raw, "quality", True)
        all_classes = self.app.extract(raw, "fast", False)
        self.assertTrue(one["person"])
        self.assertFalse(all_classes["person"])
        self.assertEqual(one["recipe"]["views"], [[1.5, 1]])
        for key, t in one["state"].items():
            self.assertTrue(self.torch.equal(t, all_classes["state"][key]))
            if not key.endswith(".weight"):
                self.assertTrue(self.torch.equal(t, record["state"][key]))
        net.build(one)
