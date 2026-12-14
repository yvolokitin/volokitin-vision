"""Paired sampling, geometry and checkpoint controls."""
from importlib.util import find_spec
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from benchmarks import train13 as fit


@unittest.skipUnless(HAS_TORCH, "needs torch")
class PairedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(42).integers(256, size=(240, 240, 3), dtype=np.uint8)
        self.box = (77.5, 75., 85.5, 87.)

    def test_signed_translations_and_flip_keep_exact_overlap(self):
        rng = random.Random(42)
        shifts = {fit.shift(rng) for _ in range(500)}
        self.assertEqual({(x % 4, y % 4) for x, y in shifts},
                         {(x, y) for x in range(4) for y in range(4)}-{(0, 0)})
        for dx, dy in shifts:
            for flip in (False, True):
                a, boxes = fit.crop(self.rgb, [self.box], 3, 5, flip)
                b, other = fit.crop(self.rgb, [self.box], 3-dx, 5-dy, flip)
                tx = -dx if flip else dx
                np.testing.assert_array_equal(a[4:-4, 4:-4], b[4+dy:156+dy, 4+tx:156+tx])
                np.testing.assert_allclose(np.subtract(other[0], boxes[0]), (tx, dy, tx, dy))

    def test_boundaries_collisions_and_cross_cell_identity(self):
        a = [(74., 70., 82., 82.), (75., 71., 83., 83.), (85., 65., 91., 71.)]
        b = [(l+3, t-1, r+3, bottom-1) for l, t, r, bottom in a]
        self.assertEqual(fit.links(a, b, 2), [(2, 17, 22, 16, 22)])
        self.assertEqual(int(fit.net.encode(a, fit.SIDE)[0].sum()), 3)
        self.assertEqual(fit.links([a[0]], [b[0]], 4), [(4, 19, 19, 18, 20)])
        self.assertEqual(fit.links([(30, 50, 34, 60)], [(29, 50, 33, 60)], 0), [])
        self.assertEqual(fit.links([(124, 50, 132, 60)], [(123, 50, 131, 60)], 0), [])

    def test_exact_common_error_cancels_but_wrong_centers_or_scores_do_not(self):
        a = [self.box]
        b = [tuple(np.add(self.box, (-3, 2, -3, 2)))]
        paired = torch.tensor(fit.links(a, b, 0))
        target = torch.tensor(np.stack([fit.net.encode(v, fit.SIDE) for v in (a, b)]))
        raw = torch.zeros_like(target)
        _, y1, x1, y2, x2 = paired[0]
        self.assertNotEqual(int(x1), int(x2))
        bounds = torch.tensor([1.5, 1.5, 2.5, 2.5])
        for i, y, x in ((0, y1, x1), (1, y2, x2)):
            desired = target[i, 1:, y, x] + torch.tensor([.1, -.2, .3, -.1])
            raw[i, 1:, y, x] = bounds*torch.atanh(desired/bounds)
        self.assertLess(float(fit.consistency(raw, target, paired)), 1e-10)
        for channel in range(5):
            changed = raw.clone()
            changed[0, channel, y1, x1] += .5
            changed.requires_grad_()
            loss = fit.consistency(changed, target, paired)
            self.assertGreater(float(loss.detach()), 0)
            loss.backward()
            self.assertLess(float(changed.grad[0, channel, y1, x1]*changed.grad[1, channel, y2, x2]), 0)

    def test_zero_pairs_have_zero_gradient(self):
        raw = torch.ones(2, 5, 40, 40, requires_grad=True)
        loss = fit.consistency(raw, torch.zeros_like(raw), torch.empty(0, 5, dtype=torch.long))
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.)
        self.assertEqual(float(raw.grad.abs().max()), 0.)

    def test_batch_assignment_agrees_with_actual_moves(self):
        rng = random.Random(17)
        frames = [(self.rgb, [self.box, (100, 92, 112, 108)])]
        seen = set()
        for step in range(40):
            _, labels, pairs, moves = fit.batch(frames, [0], rng, step, (8., 16.))
            for slot, y1, x1, y2, x2 in pairs:
                seen.add(slot)
                before = labels[slot, :, y1, x1]
                after = labels[slot+1, :, y2, x2]
                self.assertEqual(before[0]*after[0], 1)
                np.testing.assert_allclose(after[3:], before[3:])
                delta = (after[1:3]-before[1:3]+np.array([x2-x1, y2-y1]))*4
                np.testing.assert_allclose(delta, moves[slot//2], atol=1e-5)
        self.assertEqual(seen, {0, 2, 4})

    def test_matched_controls_real_optimization_reload_and_tamper(self):
        frame = SimpleNamespace(boxes=[(1, self.box)], image_id=1, annotation_ids=[1], pixel_sha256="sha", groups=[])
        digest = fit.train09._identity([frame])
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(fit.train09, "_pixels", return_value=self.rgb), \
                patch.object(fit, "STEPS", 3), patch.object(fit.scale11, "TRAIN", digest):
            reports = []
            for method in fit.WEIGHTS:
                folder = Path(tmp)/method
                folder.mkdir()
                r = fit.train([frame], 42, method, folder, steps=3)
                model, saved = fit.restore(folder, [frame])
                self.assertFalse(model.training)
                self.assertEqual(saved["final_sha256"], r["final_sha256"])
                self.assertEqual(saved["parameters"], 46277)
                reports.append(r)
            first, second = reports
            for key in ("initial_sha256", "batches_sha256", "paired_count", "phase_counts"):
                self.assertEqual(first[key], second[key])
            self.assertNotEqual(first["final_sha256"], second["final_sha256"])
            saved["method"] = "control"
            (folder/"report.json").write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "metadata"):
                fit.restore(folder, [frame])
            (folder/"model.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                fit.restore(folder, [frame])
