"""One-view scale transfer, source coordinates and the predeclared promotion rule."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install Field dependencies"
)
class ResolutionTest(unittest.TestCase):
    def setUp(self):
        import torch

        from benchmarks import field_resolution as experiment

        self.t, self.exp = torch, experiment

    def test_scale_and_keep_aspect(self):
        from PIL import Image

        f = self.exp.data.rgb_tensor
        for size in [(125, 100), (22, 74), (1, 8000)]:
            for n in self.exp.SIDES:
                shape, arr = f(Image.new("RGB", size), n)
                self.assertEqual(
                    shape, tuple(max(1, round(v * n / max(size))) for v in size)
                )
                self.assertEqual(arr.shape, (n, n, 3))
                self.assertEqual(int(arr[0, 0, 0]), 0)
                self.assertEqual(int(arr[-1, -1, 0]), 114)
        for side in (-32, 0, 33, 640.0, 2048):
            with self.assertRaises(ValueError):
                f(Image.new("RGB", (2, 1)), side)

    def test_map_samples_track_edges_at_new_resolutions(self):
        data, t = self.exp.data, self.t
        for n in self.exp.SIDES:
            maps = []
            for w, s in zip(data.CHANNELS, (4, 8, 16, 32), strict=True):
                x = (t.arange(n // s) + 0.5) * s / n
                maps.append(x.view(1, 1, 1, -1).expand(1, w, n // s, n // s))
            xyxy = t.tensor([[[0.25, 0.25, 0.75, 0.75]]]) * n
            values = data.sample_maps(maps, xyxy, n)
            for segment, w in zip(
                values.split([5 * c for c in data.CHANNELS], -1),
                data.CHANNELS,
                strict=True,
            ):
                t.testing.assert_close(
                    segment.reshape(5, w)[:, 0], t.tensor([0.5, 0.3, 0.5, 0.7, 0.5])
                )

    def test_gate(self):
        a, b = {"AP": 33, "AP_S": 22}, {"AP": 33.25, "AP_S": 21.75}
        self.assertEqual(self.exp.pick({1024: b, 768: b, 640: a}), 768)
        self.assertTrue(self.exp.qualifies(b, a, "dev"))
        self.assertFalse(self.exp.qualifies(b, a, "reserve"))
        self.assertTrue(self.exp.qualifies({**b, "AP_S": 22}, a, "reserve"))
        self.assertFalse(self.exp.qualifies({**b, "AP": 33.19}, a, "dev"))
