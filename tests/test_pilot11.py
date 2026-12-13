"""Paired-trial guards, exact baseline and scale-conditioned geometry."""
from importlib.util import find_spec
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import compare11, pilot11
from volokitin_vision.detectors import Detection

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from benchmarks import detail09_net as net, scale11


class PairedTrialTests(unittest.TestCase):
    def cases(self):
        return [dict(method=m, group=g, seed=s, tiny_log_error=.5 - .1*(m=="scale"),
                     ap_small=.1 + .01*(m=="scale"), small_tp_at_limit=1)
                for s in (42, 17, 91) for m in ("baseline", "aux", "scale") for g in compare11.GROUPS]

    def test_require_both_sites_and_both_controls(self):
        rows = self.cases()
        self.assertTrue(compare11.decision(rows, [42, 17, 91])["advance"])
        for row in rows:
            if row["group"] == "uav-lakeside" and row["method"] == "aux" and row["seed"] != 42:
                row["tiny_log_error"] = .4
        self.assertFalse(compare11.decision(rows, [42, 17, 91])["advance"])

    def test_pooled_tie_allowed_and_strict_improvement_elsewhere(self):
        rows = self.cases()
        for row in rows:
            if row["method"] == "scale" and row["group"] == "all" and row["seed"] != 17:
                row["small_tp_at_limit"] = 0
        self.assertFalse(compare11.decision(rows, [42, 17, 91])["advance"])
        with self.assertRaises(ValueError):
            compare11.decision(rows[:-1], [42, 17, 91])
        with self.assertRaises(ValueError):
            compare11.decision(rows + rows[:1], [42, 17, 91])

    def test_bad_crop_stream_rejected(self):
        spec = dict(seed=17, steps=3, initial_sha256="same", batches_sha256="stream",
                    train_sha256="train", evaluation_sha256="valid", torch="cpu")
        compare11.validate_pairing([spec, spec, spec])
        with self.assertRaisesRegex(ValueError, "batches_sha256"):
            compare11.validate_pairing([spec, spec, dict(spec, batches_sha256="changed")])

    def test_short_hits_use_one_to_one_full_matching_before_height_filter(self):
        frame = SimpleNamespace(image_id=1, annotation_ids=(11, 12, 13), groups=(("group_id", "x"),),
                                boxes=[(1, (0, 0, 10, 12)), (1, (0, 0, 10, 11)), (1, (30, 0, 38, 7))])
        detections = [Detection(1, "person", .9, (0, 0, 10, 12), 1, (0, 0, 100, 100)),
                      Detection(1, "person", .25, (30, 0, 38, 7), 1, (0, 0, 100, 100))]
        counts = pilot11.short_hits([frame], {1: detections}, .2)
        self.assertEqual(counts["all"], dict(gt=2, fixed=0, pooled=1, hit500=1))
        self.assertEqual(counts["all"], counts["x"])


@unittest.skipUnless(HAS_TORCH, "Requires torch")
class ScaleTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))

    def test_projection_preserves_parameter_order_and_initial_predictions(self):
        pixels = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
        torch.random.default_generator.manual_seed(42)
        original = net.CenterNet09("detail").eval()
        states = []
        for method in scale11.METHODS:
            torch.random.default_generator.manual_seed(42)
            model = scale11.ScaleNet(method).eval()
            states.append(scale11.state_hash(model))
            self.assertTrue(torch.equal(original(pixels), model(pixels)))
            for ref, actual in zip(original.parameters(), model.body.parameters(), strict=True):
                self.assertTrue(torch.equal(ref, actual))
        self.assertEqual(len(set(states)), 1)

    def test_gate_extremes_mix_only_the_two_sizes(self):
        raw = torch.arange(5.).reshape(1, 5, 1, 1)
        delta = torch.tensor([.75, -.5]).reshape(1, 2, 1, 1)
        for z, sign in ((-100., -1), (0., 0), (100., 1)):
            out = scale11.mix(raw, torch.tensor([[[[z]]]]), delta)
            torch.testing.assert_close(out[:, :3], raw[:, :3])
            torch.testing.assert_close(out[:, 3:], raw[:, 3:] + sign*delta)

    def test_height_boundary_and_excluded_halo(self):
        target = torch.zeros(1, 5, 32, 32)
        target[0, 0, 10, 10:13] = 1
        target[0, 4, 10, 10:13] = torch.tensor([math.log(h/16) for h in (11, 12, 13)])
        target[0, 0, 0, 1] = 1
        z = torch.zeros(1, 1, 32, 32, requires_grad=True)
        loss = scale11.gate_loss(z, target, 16)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertEqual(torch.sign(z.grad[0, 0, 10, 10:13]).tolist(), [-1., 1., 1.])
        self.assertEqual(torch.count_nonzero(z.grad).item(), 3)
        self.assertEqual(scale11.gate_loss(z, torch.zeros_like(target), 16).item(), 0.)

    def test_gate_map_reassembles_partial_windows_without_halo(self):
        tiles = np.zeros((4, 112, 112), dtype=np.float32)
        tiles[:, 8:-8, 8:-8] = np.arange(1, 5)[:, None, None] / 5
        grid = pilot11.gate_map([tiles[:3], tiles[3:]], 385, 391)
        self.assertEqual(grid.shape, (97, 98))
        np.testing.assert_allclose(grid[95:97, 95:97], [[.2, .4], [.6, .8]])
        with self.assertRaises(ValueError):
            pilot11.gate_map([tiles[:2]], 385, 391)

    def test_saved_weights_and_split_are_checked(self):
        frame = SimpleNamespace(image_id=1, pixel_sha256="train", groups=(("group_id", "site"),),
                                annotation_ids=(9,), boxes=[(1, (32., 30., 38., 41.))])
        with tempfile.TemporaryDirectory() as work, patch.object(scale11.train09, "_pixels",
                return_value=np.full((96, 96, 3), 127, dtype=np.uint8)):
            folder = Path(work)
            scale11.train("scale", [frame], 42, 2, folder)
            loaded, report = scale11.restore(folder, [frame])
            self.assertFalse(loaded.training)
            self.assertEqual(scale11.state_hash(loaded), report["final_sha256"])
            frame.pixel_sha256 = "other"
            with self.assertRaisesRegex(ValueError, "training data"):
                scale11.restore(folder, [frame])
            (folder/"model.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "digest"):
                scale11.restore(folder, [frame])
