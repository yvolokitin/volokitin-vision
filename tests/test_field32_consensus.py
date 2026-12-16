"""Known-answer fixtures for the multi-view decoder in the installed package."""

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
        from volokitin_vision.detectors.field import consensus, decode

        cls.consensus, cls.decode = consensus, decode
        cls.views = [(0.75, 0), (0.75, 1), (1.9, 0), (1.9, 1)]
        cls.recipe = {
            "views": cls.views,
            "quality": 1.0,
            "iou": 0.59,
            "vote": 0.65,
            "power": 3.0,
        }

    def test_second_best_support_is_invariant_to_view_order(self):
        scores = np.array([[0.7, 0.4, 0, 0], [0, 0.8, 0.1, 0.6]])
        for order in ([0, 1, 2, 3], [2, 0, 3, 1]):
            np.testing.assert_allclose(
                self.consensus.second(scores[:, order]), [0.4, 0.6]
            )

    def test_duplicates_and_other_classes_are_not_witnesses(self):
        seed = np.array([[0, 0, 10, 10, 0, 0.9]], dtype=np.float32)
        a = [0, 0, 10, 10, 0, 0.9, 1, 0]
        b = [1, 0, 11, 10, 0, 0.8, 1, 1]
        car = [0, 0, 10, 10, 1, 1, 1, 1]

        def support(rows):
            strengths = np.zeros((1, 4))
            for idx, view, strength, *_ in self.consensus.witnesses(
                seed, np.asarray(rows), 4, self.recipe["quality"]
            ):
                strengths[idx, view] = strength
            return strengths

        np.testing.assert_allclose(support([a, a, car]), [[0.9, 0, 0, 0]])
        # The second view has IoU 90/110 with the seed.
        for pool in ([a, b], [a, a, a, car, b, b]):
            np.testing.assert_allclose(support(pool), [[0.9, 0.8 * 9 / 11, 0, 0]])

    def test_empty_views_and_duplicate_suppression(self):
        empty = self.consensus.soft_v1(
            [np.empty((0, 7), np.float32)] * 4, (8, 8), self.recipe
        )
        self.assertEqual(empty.shape, (0, 6))
        boxes = np.array(
            [[0, 0, 6, 6, cls, s, 1] for cls, s in [(0, 0.9), (0, 0.8), (1, 0.7)]],
            np.float32,
        )
        result = self.consensus.soft_v1([boxes] * 4, (8, 8), self.recipe)
        np.testing.assert_allclose(result[:, 5], [0.9, 0.7], atol=1e-6)
        np.testing.assert_array_equal(result[:, 4], [0, 1])

    def test_clipping_and_ranking_exclude_boxes_outside_image(self):
        boxes = np.array(
            [
                [-2, 3, 11, 13, 0, 0.8],
                [9, 0, 10, 6, 0, 0.9],
                [0, 1, 4, 2, 1, 0.7],
            ],
            dtype=np.float32,
        )
        support = np.array([0, 0.9, 0.7])
        result = self.consensus.rank(boxes, (8, 8), support)
        np.testing.assert_allclose(
            result, [[0, 1, 4, 2, 1, 0.7], [0, 3, 8, 8, 0, 0.52]]
        )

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
        result = self.consensus.rank(pool, (20, 20), None, threshold=0.55)
        np.testing.assert_allclose(result[:, 5], [0.9, 0.7, 0.6, 0.04])
        np.testing.assert_array_equal(result[:, 4], [0, 1, 0, 0])

    def test_opt_in_rejects_repeated_views_and_unknown_modes(self):
        decode = self.decode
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

    def test_inference_matches_frozen_scores_and_leaves_baseline_unchanged(self):
        image = SimpleNamespace(size=(46, 37), width=46, height=37)
        arrays = [
            np.asarray(
                [[i, 0, i + 10, 10, 0, 0.8, 0.9], [30, 0, 34, 20, 1, 0.6, 0.8]],
                dtype=np.float32,
            )
            for i in range(4)
        ]
        baseline = self.decode.finish(
            np.concatenate(arrays), **self.decode.decoder(self.recipe)
        )
        recipe = dict(self.recipe, consensus="soft-v1")
        with patch.object(self.decode, "proposals", side_effect=arrays * 2) as mock:
            original = self.decode.infer(None, image, self.recipe)
            result = self.decode.infer(None, image, recipe)
        self.assertEqual(mock.call_count, 8)
        np.testing.assert_array_equal(original, baseline)
        # Reference output from the original four-view agreement experiment.
        np.testing.assert_allclose(
            result,
            [
                [1, 0, 11, 10, 0, 0.6741818],
                [30, 0, 34, 20, 1, 0.48],
                [2, 0, 12, 10, 0, 0.12257852],
            ],
            atol=1e-5,
        )

    def test_person_map_keeps_view_identity(self):
        decode = self.decode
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
