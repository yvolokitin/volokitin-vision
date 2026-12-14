"""Known-answer fixtures for consensus on the four Field views."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install field extra"
)
class ConsensusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import field32_consensus

        cls.c = field32_consensus
        cls.views = [(0.75, 0), (0.75, 1), (1.9, 0), (1.9, 1)]
        cls.recipe = {
            "views": cls.views,
            "quality": 1.0,
            "iou": 0.59,
            "vote": 0.65,
            "power": 3.0,
        }

    def test_partition_cannot_split_a_prefix(self):
        frames = [
            SimpleNamespace(name=f"{i:07}_{j:05}")
            for i in range(10)
            for j in range(i + 1)
        ]
        left, right = self.c.partition(frames)
        self.assertEqual(self.c.partition(reversed(frames)), (left, right))
        self.assertEqual(set(left + right), {f.name for f in frames})
        a, b = [{name.split("_")[0] for name in part} for part in (left, right)]
        self.assertFalse(a & b)
        self.assertEqual((len(a), len(b)), (7, 3))
        self.assertEqual(len({tuple(v.items()) for v in self.c.variants()}), 36)

    def test_mirror_and_scale_are_distinct(self):
        scores = np.array([[0.7, 0.4, 0, 0], [0, 0.8, 0.1, 0.6]])
        signals = self.c._signals(scores, self.views)
        np.testing.assert_allclose(signals["mirror"], [0.4, 0.1])
        np.testing.assert_allclose(signals["scale"], [0, 0.6])
        np.testing.assert_allclose(signals["second"], [0.4, 0.6])
        order = [2, 0, 3, 1]
        other = self.c._signals(scores[:, order], [self.views[i] for i in order])
        for key in signals:
            np.testing.assert_allclose(signals[key], other[key])
        with self.assertRaises(ValueError):
            self.c._views(dict(self.recipe, views=self.views[:2] * 2))

    def test_duplicates_and_other_classes_are_not_witnesses(self):
        seed = np.array([[0, 0, 10, 10, 0, 0.9]], dtype=np.float32)
        a = np.array([0, 0, 10, 10, 0, 0.9, 1, 0])
        b = np.array([1, 0, 11, 10, 0, 0.8, 1, 1])
        car = np.array([0, 0, 10, 10, 1, 1, 1, 1])
        pool = np.array([a, a, car])
        strengths, _ = self.c._support(seed, pool, self.recipe)
        np.testing.assert_allclose(strengths, [[0.9, 0, 0, 0]])
        expected = self.c._support(seed, np.array([a, b]), self.recipe)
        repeated = self.c._support(seed, np.array([a, a, a, b]), self.recipe)
        for first, second in zip(expected, repeated):
            np.testing.assert_allclose(first, second, atol=1e-6)
        self.assertTrue(0 < repeated[1][0, 0] < 1)

    def test_control_reproduces_standard_finish(self):
        arrays = [
            np.array(
                [[i, 0, i + 10, 10, 0, 0.8, 0.9], [30, 0, 34, 20, 1, 0.6, 0.8]],
                np.float32,
            )
            for i in range(4)
        ]
        c = self.c
        original = c.decode.finish(
            np.concatenate(arrays), **c.decode.decoder(self.recipe)
        )
        features = c.evidence(arrays, self.recipe)
        control = c.rerank(features, (40, 30), 0.59, **next(c.variants()))
        np.testing.assert_array_equal(original, control)
        for settings in c.variants():
            result = c.rerank(features, (40, 30), 0.59, **settings)
            self.assertTrue(np.all(np.diff(result[:, 5]) <= 0))
            self.assertTrue(np.all(result[:, 2:4] <= [40, 30]))

    def test_empty_views_and_duplicate_suppression(self):
        empty = self.c.evidence([np.empty((0, 7), np.float32)] * 4, self.recipe)
        control = next(self.c.variants())
        self.assertEqual(self.c.rerank(empty, (8, 8), 0.59, **control).shape, (0, 6))
        boxes = np.array(
            [[0, 0, 6, 6, cls, conf] for cls, conf in [(0, 0.9), (0, 0.8), (1, 0.7)]],
            np.float32,
        )
        features = (boxes, boxes[:, :4], {})
        result = self.c.rerank(features, (8, 8), 0.59, **dict(control, again=True))
        np.testing.assert_allclose(result[:, 5], [0.9, 0.7])
        np.testing.assert_array_equal(result[:, 4], [0, 1])

    def test_fp_budget_prevents_tie_breaking(self):
        data = np.array([[0.9, 1], [0.8, 0], [0.8, 0], [0.7, 1], [0.7, 1]])
        counts = self.c._counts(data, None, 1)
        self.assertEqual((counts["tp025"], counts["fp025"]), (3, 2))
        self.assertEqual((counts["matched_fp"], counts["tp_budget"]), (2, 1))
        self.assertIsNone(self.c._counts(data, 2, 1)["matched_fp"])
        self.assertIsNone(self.c._counts(data, 4, 1)["matched_fp"])
        self.assertEqual(self.c._counts(data, 1, 1)["matched_fp"], 0)

    def test_selection_rejects_more_fp_and_retains_earliest_tie(self):
        candidates = [
            {"ap": 20, "matched_fp": 10},
            {"ap": 21, "matched_fp": 10},
            {"ap": 22, "matched_fp": 11},
            {"ap": 21, "matched_fp": 9},
            {"ap": 23, "matched_fp": None},
        ]
        self.assertIs(self.c.choose(candidates), candidates[1])

    def test_soft_decay_keeps_unique_objects_and_demotes_only_lower_rank(self):
        pool = np.array(
            [
                [0, 0, 10, 10, 0, 0.9],
                [0, 0, 10, 10, 0, 0.8],
                [0, 0, 10, 10, 1, 0.7],
                [12, 0, 19, 10, 0, 0.6],
            ],
            dtype=np.float32,
        )
        result = self.c.consensus.rank(pool, (20, 20), None, threshold=0.55)
        np.testing.assert_allclose(result[:, 5], [0.9, 0.7, 0.6, 0.04])
        np.testing.assert_array_equal(result[:, 4], [0, 1, 0, 0])
        self.assertEqual(len(list(self.c.soft_variants())), 13)

    def test_opt_in_rejects_repeated_views_and_unknown_modes(self):
        decode = self.c.decode
        self.assertEqual(decode.checked(self.recipe), self.recipe)
        recipe = dict(self.recipe, consensus="soft-v1")
        self.assertEqual(decode.checked(recipe), recipe)
        for invalid in (
            dict(recipe, consensus="soft-v2"),
            dict(recipe, consensus=None),
            dict(recipe, views=self.views[:1]),
            dict(recipe, views=self.views[:2] * 2),
        ):
            with self.assertRaises(ValueError):
                decode.checked(invalid)
            with self.assertRaises(ValueError):
                decode.infer(None, None, invalid)

    def test_deployed_inference_matches_search_and_leaves_baseline_unchanged(self):
        image = SimpleNamespace(size=(46, 37), width=46, height=37)
        arrays = [
            np.asarray(
                [[i, 0, i + 10, 10, 0, 0.8, 0.9], [30, 0, 34, 20, 1, 0.6, 0.8]],
                dtype=np.float32,
            )
            for i in range(4)
        ]
        c = self.c
        baseline = c.decode.finish(
            np.concatenate(arrays), **c.decode.decoder(self.recipe)
        )
        winner = list(c.soft_variants())[7]
        selected = c.rerank(c.evidence(arrays, self.recipe), image.size, 0.59, **winner)
        with patch.object(c.decode, "proposals", side_effect=arrays * 2) as mock:
            original = c.decode.infer(None, image, self.recipe)
            result = c.decode.infer(None, image, dict(self.recipe, consensus="soft-v1"))
        self.assertEqual(mock.call_count, 8)
        np.testing.assert_array_equal(original, baseline)
        np.testing.assert_array_equal(result, selected)
        self.assertTrue(np.any(result[:, 5] != original[:, 5]))

    def test_person_map_keeps_view_identity(self):
        decode = self.c.decode
        image = SimpleNamespace(size=(12, 12))
        recipe = dict(self.recipe, consensus="soft-v1", views=self.views[:2])
        first = np.array([[0, 0, 10, 10, 0, 0.9, 1]], dtype=np.float32)
        second = np.array(
            [[0, 0, 10, 10, 1, 0.8, 1], [0, 0, 10, 10, 2, 1, 1]], dtype=np.float32
        )
        with patch.object(decode, "proposals", side_effect=[first, second] * 2):
            separate = decode.infer(None, image, recipe)
            merged = decode.infer(None, image, recipe, person=True)
        np.testing.assert_allclose(separate[:, 5], np.array([1, 0.9, 0.8]) * 0.65)
        np.testing.assert_allclose(merged[:, 5], [0.865])
        np.testing.assert_array_equal(merged[:, 4], [0])
