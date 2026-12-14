"""Paired VisDrone bootstrap checks on small native labels and ranked detections."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks import uncertainty22 as paired, vismetric17


def row(x, score=1., category=1):
    return [x, 1, 10, 10, score, category, -1, -1]


def expanded(gt, pred, sizes, groups, counts):
    labels, detections, dims = {}, {}, {}
    for stem in sorted(gt):
        for copy in range(counts[groups[stem]]):
            key = stem+"_"+str(copy)
            labels[key], detections[key], dims[key] = gt[stem], pred[stem], sizes[stem]
    result = vismetric17.score(labels, detections, image_sizes=dims)
    return [result["ap"], *(v["ap"] for v in result["per_class"].values()), result["ap50"], result["ap75"]]


class PairedTests(unittest.TestCase):
    def test_merge_duplicates_and_remove_full_group_on_any_overlap(self):
        images = {"a_1": "x", "b_1": "x", "b_2": "y", "c_1": "y",
                  "d_1": "z", "e_1": "q", "f_1": "r"}
        owner, weights, spec = paired.samples(images, ["c_other"], 4, 17)
        self.assertEqual(len(set(owner.values())), 4)
        self.assertEqual(owner["c_1"], owner["a_1"])
        self.assertEqual(spec["full"]["frames"], 7)
        other = spec["exclude_all_training_prefix"]
        self.assertEqual(other["frames"], 3)
        self.assertFalse(weights[other["start"]:, owner["b_2"]].any())
        for subset in spec.values():
            k = subset["groups"]
            start = subset["start"]
            block = weights[start:start+1+k+4]
            self.assertEqual(block[0].sum(), k)
            np.testing.assert_array_equal(block[1:k+1].sum(axis=1), k-1)
            np.testing.assert_array_equal(block[k+1:].sum(axis=1), k)

    def test_short_checks_preserve_leading_draws_of_both_subsets(self):
        images = {f"{i:04d}_1": str(i) for i in range(10)}
        _, small, left = paired.samples(images, ["0002_other"], 5, 20261214)
        _, full, right = paired.samples(images, ["0002_other"], 2000, 20261214)
        for key in left:
            n = 1+left[key]["groups"]+5
            a, b = left[key]["start"], right[key]["start"]
            np.testing.assert_array_equal(small[a:a+n], full[b:b+n])
        with self.assertRaises(ValueError):
            paired.samples(images, [], 0, 1)
        with self.assertRaises(ValueError):
            paired.samples({"a_1": "x", "b_1": "x"}, [], 1, 1)

    def test_repeat_tied_blocks_and_overlapping_classes_exactly(self):
        gt = {"a": [row(3), row(35, 1, 2)], "b": [row(3), row(22, 0), row(55, 0, 0)],
              "c": [row(5, 1, 2), row(13, 1, 3)], "d": [row(8)]}
        pred = {"a": [row(30, .8), row(3, .8), row(35, .9, 2)],
                "b": [row(55, .99), row(22, .9), row(4.5, .8), row(3, .8)],
                "c": [row(5, .8, 2), row(5, .8, 2), row(12, .7, 3)], "d": []}
        sizes = dict.fromkeys(gt, (100, 50))
        owners = {"a": 0, "b": 1, "c": 2, "d": 2}
        counts = np.vstack([np.eye(3, dtype=int), [[1, 1, 1], [3, 0, 2], [1, 4, 3]],
                            np.random.default_rng(42).multinomial(6, [1/3]*3, size=48)])
        actual = paired.rescore(gt, pred, sizes, owners, counts)
        expected = [expanded(gt, pred, sizes, owners, r) for r in counts]
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0.)
        # Repeated FP,TP blocks preserve AP 50. Pooling FPs or TPs would alter
        # the answer in the companion TP,FP case below.
        pred["a"] = [row(3, .9), row(25, .9)]
        copies = np.array([[2, 0, 0]])
        value = paired.rescore(gt, pred, sizes, owners, copies)[0, 1]
        self.assertAlmostEqual(value, 100*(1+2/3)/2)

    def test_ignore_regions_precede_global_500_cap(self):
        gt = {"a": [row(5), row(20, 0, 0)]}
        pred = {"a": [row(20, 1), *[row(50, .1)]*499, row(5, .9), row(5, 1)]}
        value = paired.rescore(gt, pred, {"a": (80, 60)}, {"a": 0}, np.array([[1]]))
        self.assertEqual(value[0, 0], 100.)
        pred["a"][500] = row(50, .9)
        value = paired.rescore(gt, pred, {"a": (80, 60)}, {"a": 0}, np.array([[1]]))
        self.assertEqual(value[0, 0], 0.)

    def test_paired_differences_before_percentiles(self):
        # Opposite contrasts cancel within every resample.
        matrix = np.zeros((3, 5, len(paired.METRICS)))
        matrix[0, :, :] = np.arange(5)[:, None]
        matrix[1] = -matrix[0]
        scores = {key: np.zeros_like(matrix[:1]) for key in paired.CONTROLS}
        scores["cross"] = matrix
        result = paired.summarize(scores, {"groups": 2})
        for control in paired.CONTROLS:
            self.assertEqual(result["cross-"+control]["ap"]["percentile95"], [0., 0.])

    def test_reject_unpaired_labels_or_invalid_multiplicities(self):
        gt = {"a": [row(5)]}
        for weights in (np.array([1]), np.array([[.2]]), np.array([[-1]]), np.array([[0]])):
            with self.assertRaises(ValueError):
                paired.rescore(gt, gt, {"a": (80, 60)}, {"a": 0}, weights)
        with self.assertRaises(ValueError):
            paired.rescore(gt, {}, {"a": (80, 60)}, {"a": 0}, np.array([[1]]))

    def test_prediction_identity_and_repeated_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            one = json.dumps(dict(name="a", size=[80, 60], rows=[]))+"\n"
            data = (one+one).encode()
            (path/"predictions.jsonl").write_bytes(data)
            report = dict(mode="cross", seed=17, predictions=hashlib.sha256(data).hexdigest(), manifest="m")
            (path/"report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "repeated"):
                paired._load(path, "cross", 17, {"a": (80, 60)}, "m")
            (path/"predictions.jsonl").write_text(one)
            with self.assertRaisesRegex(ValueError, "changed"):
                paired._load(path, "cross", 17, {"a": (80, 60)}, "m")
