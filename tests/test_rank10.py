"""Known-answer tests for the frozen-feature ablation in Pilot 10."""
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from benchmarks.pilot10 import compare, summarize
from volokitin_vision.detectors import Category, Detection

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from benchmarks import rank10 as rank


class ProtocolTests(unittest.TestCase):
    def test_group_cutoff_is_pooled_and_fixed_scores_are_exclusive(self):
        def det(x, score):
            return Detection(1, "person", score, (x, 0, x+8, 8), 0, (0, 0, 100, 100))
        frames = [SimpleNamespace(image_id=i, groups=(("group_id", name),), annotation_ids=(i,),
                                  boxes=[(1, (0, 0, 8, 8))]) for i, name in enumerate(("a", "b"))]
        data = SimpleNamespace(valid=frames, categories=[Category(1, "person", 0)])
        overall, by_group = summarize(data, {0: [det(20, .8), det(0, .7)], 1: [det(30, .3), det(0, .25)]})
        self.assertEqual(overall["fixed"]["tp"], 1)
        self.assertEqual(overall["hit"]["10"], 2)
        self.assertEqual(overall["matched"]["score_exclusive"], .3)
        self.assertEqual(by_group["a"]["pooled_threshold"]["tp"], 1)
        self.assertEqual(by_group["a"]["matched"]["tp"], 0)

    def test_equal_totals_can_hide_a_change_of_target(self):
        frames = [SimpleNamespace(image_id=i, annotation_ids=(1,), groups=(("group_id", "x"),),
                                  boxes=[(1, (0, 0, 8, 8))]) for i in [3, 5]]
        person = Detection(1, "person", .7, (0, 0, 8, 8), 0, (0, 0, 32, 32))
        results = {"baseline": {3: [person], 5: []}, "other": {3: [], 5: [person]}}
        metrics = {k: {"matched": {"score_exclusive": 0.}} for k in results}
        changes = compare(frames, results, metrics)
        self.assertEqual(changes["other"]["matched"], dict(common=0, gained=[(5, 1)], lost=[(3, 1)]))


@unittest.skipUnless(HAS_TORCH, "Requires torch")
class RankTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))

    def test_iou_broadcast_and_degenerate_boxes(self):
        a = torch.tensor([[0., 0, 2, 1], [1., 0, 1, 0]])
        b = torch.tensor([[1., 0, 3, 1], [0., 0, 2, 1]])
        torch.testing.assert_close(rank.overlaps(a[:, None], b), torch.tensor([[1/3, 1.], [0, 0]]))

    def test_shift_preserves_box_alignment_and_discards_off_frame(self):
        pixels = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
        truth = torch.tensor([[0., 0, 4, 3], [3, 3, 5, 4]])
        view, labels = rank.shift(pixels, truth, 2, 2)
        self.assertTrue(np.all(view[:2] == 128))
        np.testing.assert_array_equal(view[2:, 2:], pixels[:2, :3])
        torch.testing.assert_close(labels, torch.tensor([[2., 2, 5, 4]]))
        self.assertEqual(truth[0, 0], 0.)

    def test_flip_reverses_column_and_x_offset_only(self):
        raw = torch.arange(5*3*4, dtype=torch.float32).reshape(1, 5, 3, 4)
        aligned = rank.unmirror(raw)
        torch.testing.assert_close(aligned[0, :, 1, 0], raw[0, :, 1, -1]*torch.tensor([1,-1,1,1,1]))
        torch.testing.assert_close(rank.unmirror(aligned), raw)

    def test_identical_views_preserve_predictions(self):
        raw = torch.randn(2, 5, 11, 12) * .5
        outputs = rank.paired_views(raw, rank.unmirror(raw), (8., 16.))
        for value in outputs.values():
            torch.testing.assert_close(value, raw, atol=3e-6, rtol=2e-6)

    def test_flip_agreement_and_fusion_are_separate(self):
        a = torch.zeros(1, 5, 1, 1)
        b = a.clone()
        b[:, 1] = 1.5 * torch.atanh(torch.tensor(1/3))  # dx=0.5 cell or two pixels
        variants = rank.paired_views(a, rank.unmirror(b), (8., 16.))
        self.assertAlmostEqual(variants["mirror"][0, 0].sigmoid().item(), .5)
        self.assertAlmostEqual(variants["agreement"][0, 0].sigmoid().item(), .3)
        self.assertEqual(variants["agreement"][0, 1].item(), 0.)
        torch.testing.assert_close(variants["agreement"][:, 0], variants["fusion"][:, 0])
        self.assertAlmostEqual(rank.net.geometry(variants["fusion"][:, 1:])[0, 0].item(), .25)

    def test_training_cells_ignore_padding_and_clip_on_tiny_frame(self):
        size = (rank.net.CORE+2*rank.net.HALO)//rank.net.STRIDE
        raw = torch.zeros(1, 5, size, size)
        origins = [(0, 0, 4, 4)]
        x, q = next(rank.training_cells(raw, origins, 4, 4, (8, 16), torch.tensor([[0., 0, 4, 4]])))
        self.assertEqual(x.shape, (1, rank.INPUTS))
        self.assertEqual(q.tolist(), [1.])
        _, q = next(rank.training_cells(raw, origins, 4, 4, (8, 16), torch.empty(0, 4)))
        self.assertEqual(q.tolist(), [0.])

    def test_paired_training_is_reproducible_and_reload_checks_binding(self):
        x = torch.randn(24, rank.INPUTS)
        q = torch.linspace(0, 1, len(x))
        before = torch.random.get_rng_state()
        heads, _ = rank.fit_pair(x, q, steps=4)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        other, _ = rank.fit_pair(x, q, steps=4)
        for key in heads:
            torch.testing.assert_close(heads[key](x), other[key](x))
        self.assertFalse(torch.equal(heads["binary"](x), heads["quality"](x)))
        with tempfile.TemporaryDirectory() as work:
            detector, path = Path(work)/"detector.pt", Path(work)/"ranks.pt"
            detector.write_bytes(b"fixture")
            payload = dict(format=rank.FORMAT, train_sha256=rank._identity([]),
                           seed=rank.SEED, steps=rank.STEPS, phases=rank.PHASES,
                           heads={k: v.state_dict() for k, v in heads.items()},
                           detector_sha256=rank.sha(detector))
            for item in (dict(seed=7), dict(steps=1), dict(phases=()), dict(train_sha256="changed")):
                torch.save(payload | item, path)
                with self.assertRaises(ValueError):
                    rank.load_heads(path, detector, [])
            torch.save(payload, path)
            reloaded = rank.load_heads(path, detector, [])
            for k, v in heads.items():
                torch.testing.assert_close(v(x), reloaded[k](x))
            detector.write_bytes(b"different")
            with self.assertRaises(ValueError):
                rank.load_heads(path, detector, [])

    def test_archived_replay_rejects_an_unrelated_checkpoint(self):
        from benchmarks.pilot10 import locked_inputs
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"model.pt"
            path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "detector changed"):
                locked_inputs(path)

    def test_bad_training_data_is_rejected(self):
        for q in ([0., .1], [.5, 1.], [.7, float("nan")], [2., .1]):
            with self.assertRaises(ValueError):
                rank.fit_pair(torch.zeros(2, rank.INPUTS), torch.tensor(q), steps=1)
