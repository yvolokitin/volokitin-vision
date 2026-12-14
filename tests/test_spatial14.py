import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from benchmarks import compare14, detail09_net as net, full14, train14
        cls.torch, cls.net, cls.train, cls.full, cls.compare = torch, net, train14, full14, compare14
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous)

    def test_paired_initial_states_and_output_shapes(self):
        for h, c, other, other_context in (("coarse", "off", "dense", "off"),
                                          ("original", "local", "original", "pyramid")):
            with self.torch.random.fork_rng(devices=[]):
                self.torch.manual_seed(9)
                one = self.train.SpatialNet(h, c)
                self.torch.manual_seed(9)
                two = self.train.SpatialNet(other, other_context)
            self.assertEqual(self.train.scale11.state_hash(one), self.train.scale11.state_hash(two))
            for model in (one, two):
                rgb = self.torch.zeros((2, 3, 160, 160), dtype=self.torch.uint8)
                raw = model(rgb)
                self.assertEqual(tuple(raw.shape), (2, 5, 160//model.stride, 160//model.stride))
                loss = self.train.loss(raw, self.torch.zeros_like(raw), model.stride)
                self.assertTrue(self.torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_refine_preserves_centers_collisions_and_offset_units(self):
        boxes = [(40, 40, 48, 56), (40, 40, 48, 56), (41, 41, 49, 57), (51, 79, 59, 95)]
        parent = self.net.encode(boxes, 160)[None]
        fine = self.train.refine(parent)
        centers = sorted((2*(i+.5)+4*float(fine[0, 1, j, i]), 2*(j+.5)+4*float(fine[0, 2, j, i]))
                         for j, i in zip(*np.where(fine[0, 0]), strict=True))
        self.assertEqual(centers, [(44., 48.), (44., 48.), (45., 49.), (55., 87.)])
        self.assertLess(float(np.max(np.abs(fine[:, 1:3]))), 1.5)

    def test_decode_odd_last_cell_and_mask_padding(self):
        raw = self.torch.zeros((1, 5, 224, 224))
        raw[0, 0, 16, 17] = 100
        raw[0, 0, 17, 16] = 100
        raw[0, 0, 16, 16] = 2.
        dets = list(self.full.decode(raw, [(384, 384, 385, 385)], [90], 385, 385, 2, (8., 16.)))
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].xyxy, (381., 377., 385, 385))
        self.assertAlmostEqual(dets[0].score, .880797, places=5)
        self.assertEqual(dets[0].tile_id, 90)

    def test_original_decoder_parity(self):
        rgb = np.random.default_rng(42).integers(0, 256, (398, 449, 3), dtype=np.uint8)
        model = self.train.SpatialNet("original").eval()
        original = self.net.predict(model, rgb)
        dense, _, _, final = self.full.infer(model, rgb, diagnostic=True)
        self.assertEqual(original, final)
        self.assertEqual(dense.shape, (100, 113, 4))
        self.assertTrue(np.isfinite(dense).all())

    def test_require_two_joint_wins_and_error_budget(self):
        def row(a, b, hits):
            return {"all": {"ap_small": (a+b)/2, "short_hits": 4, "budget_hits": hits},
                    "uav-lakeside": {"ap_small": a}, "uav-residential": {"ap_small": b}}
        ref = [row(.01, .01, 2)]*3
        win = row(.02, .02, 2)
        check = lambda values: self.compare.decide(ref, ref, values)["pass_all"]
        self.assertTrue(check([win, win, win]))
        self.assertFalse(check([win, row(0., .03, 2), row(.03, 0., 2)]))
        self.assertFalse(check([win, win, row(.02, .02, 1)]))
