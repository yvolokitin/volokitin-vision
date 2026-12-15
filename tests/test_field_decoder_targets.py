"""Verify COCO ownership and supervised corrections in native pixel coordinates."""

import unittest
from collections import Counter
from importlib.util import find_spec

import numpy as np

from benchmarks.field51_targets import targets as quality
from benchmarks.field_decoder_targets import targets


def annotation(box, category=13, crowd=False):
    return {"category_id": category, "bbox": box, "iscrowd": int(crowd)}


def reference(d, annotations, categories):
    """Extract owners from COCOeval's explicit per-threshold GT assignments."""
    from pycocotools.cocoeval import COCOeval

    ev = COCOeval(iouType="bbox")
    ev.params.maxDets = [len(d)]
    for i, a in enumerate(annotations):
        x, y, w, h = a["bbox"]
        ev._gts[1, a["category_id"]].append(
            {**a, "id": i + 1, "area": w * h, "ignore": a["iscrowd"]}
        )
    for i, (x, y, r, b, cls, score) in enumerate(d.tolist()):
        w, h = r - x, b - y
        ev._dts[1, categories[int(cls)]].append(
            {"id": i + 1, "bbox": [x, y, w, h], "area": w * h, "score": score}
        )
    result = np.zeros((len(d), 6), np.float32)
    for cid in categories:
        if not ev._dts[1, cid]:
            continue
        ev.ious[1, cid] = ev.computeIoU(1, cid)
        row = ev.evaluateImg(1, cid, [0, 1e10], len(d))
        order = {a["id"]: i for i, a in enumerate(ev._gts[1, cid])}
        for j, index in enumerate(row["dtIds"]):
            i = index - 1
            matches = row["dtMatches"][:, j][~row["dtIgnore"][:, j]]
            result[i, 0] = (matches > 0).mean() if len(matches) else -1
            votes = Counter(int(k) for k in matches if k > 0)
            if not votes:
                continue
            owner = max(
                votes, key=lambda k: (votes[k], ev.ious[1, cid][j, order[k]], k)
            )
            left, top, width, height = annotations[owner - 1]["bbox"]
            x, y, r, b = d[i, :4].tolist()
            result[i, 1] = result[i, 0]
            result[i, 2:] = np.clip(
                [
                    (left - x) / (r - x),
                    (top - y) / (b - y),
                    (left + width - r) / (r - x),
                    (top + height - b) / (b - y),
                ],
                -0.3,
                0.3,
            )
    return result


def scene(rng, index):
    categories = (90, 13, 1, 23)
    annotations = []
    for j in range(1 + index % 20):
        xy = rng.integers(10, 25, size=2).tolist()
        wh = rng.integers(13, 37, size=2).tolist()
        annotations.append(annotation(xy + wh, categories[j % 3], (j + index) % 4 == 0))
    count = int(rng.integers(8, 201))
    rows = []
    for j in range(count):
        gt = annotations[int(rng.integers(len(annotations)))]
        x, y, w, h = gt["bbox"]
        jitter = rng.uniform(-5, 5, size=4)
        if j % 3:
            jitter = np.rint(jitter)
        box = [x, y, x + w, y + h] + jitter
        cls = 3 if j % 13 == 0 else categories.index(gt["category_id"])
        rows.append([*box, cls, rng.integers(0, 8) / 8])
    d = np.asarray(rows, np.float32)
    return d[np.argsort(-d[:, 5], kind="stable")], annotations, categories


class DecoderTargetsTests(unittest.TestCase):
    def test_empty_and_background(self):
        y = targets(np.empty((0, 6), np.float32), [], [13])
        self.assertEqual(y.shape, (0, 6))
        self.assertEqual(y.dtype, np.float32)
        d = np.array([[0, 0, 30, 20, 0, 0.95]], np.float32)
        for gt in ([], [annotation([50, 50, 20, 30])]):
            np.testing.assert_array_equal(targets(d, gt, [13]), np.zeros((1, 6)))

    def test_class_mapping_stable_ties_and_no_detection_limit(self):
        d = np.tile([0, 0, 10, 10, 0, 0.95], (104, 1)).astype(np.float32)
        d[101:, 4] = 1
        d[101, 2] = 6
        gt = [annotation([0, 0, 10, 10]), annotation([0, 0, 10, 10], 90)]
        y = targets(d, gt, (90, 13))
        np.testing.assert_array_equal(y[0], [1, 1, 0, 0, 0, 0])
        self.assertFalse(y[1:101].any())
        np.testing.assert_allclose(y[101], [0.3, 0.3, 0, 0, 0.3, 0])
        np.testing.assert_allclose(y[102], [0.7, 0.7, 0, 0, 0, 0])
        self.assertFalse(y[103].any())

    def test_crowd_reusable_and_regular_match_has_priority(self):
        d = np.array([[0, 0, 10, 10, 0, 0.7]] * 3, np.float32)
        gt = [annotation([0, 0, 80, 80], crowd=True), annotation([0, 0, 6, 10])]
        y = targets(d, gt, [13])
        np.testing.assert_allclose(y[0], [1, 1, 0, 0, -0.3, 0])
        np.testing.assert_array_equal(y[1:, 0], -1)
        self.assertFalse(y[1:, 1:].any())
        gt[0] = annotation([0, 0, 8, 100], crowd=True)
        # 3 TP, 4 ignored and 3 FP on the first detection.
        y = targets(d, gt, [13])
        np.testing.assert_allclose(y[0], [0.5, 0.5, 0, 0, -0.3, 0])
        self.assertFalse(y[1:].any())

    def test_most_frequent_owner_then_iou_then_last_gt(self):
        gt = [annotation([0, 0, 100, 100]), annotation([20, 0, 80, 100])]
        for w, left in [(81, 0.2), (71, 0.0)]:
            # At lower thresholds the first row takes gt[0], leaving gt[1].
            # At higher thresholds the second row receives gt[0] instead.
            d = [[0, 0, w, 100, 0, 1], [0, 0, 100, 100, 0, 0.5]]
            y = targets(d, gt, [13])
            np.testing.assert_allclose(y[1], [1, 1, left, 0, 0, 0])
        gt = [annotation([0, 0, 10, 10]), annotation([2, 0, 10, 10])]
        d = [[1, 0, 11, 10, 0, 1], [0, 0, 10, 10, 0, 0.5]]
        y = targets(d, gt, [13])
        np.testing.assert_allclose(y[0], [0.7, 0.7, 0.1, 0, 0.1, 0])
        np.testing.assert_array_equal(y[1], [1, 1, 0, 0, 0, 0])

    def test_pixel_offsets_non_square_and_no_input_mutation(self):
        d = np.array([[10, 30, 210, 80, 0, 0.9]], np.float32)
        d.flags.writeable = False
        gt = [annotation([0, 35, 202, 50])]
        y = targets(d, gt, [13])
        np.testing.assert_allclose(y[0, 2:], [-0.05, 0.1, -0.04, 0.1])
        np.testing.assert_array_equal(y[:, 0], quality(d, gt, [13]))
        self.assertEqual(gt, [annotation([0, 35, 202, 50])])

    def test_rejects_bad_geometry_labels_and_parent_order(self):
        valid = [0, 0, 10, 10, 0, 0.8]
        for d in (
            [valid, [0, 0, 10, 10, 0, 0.9]],
            [[0, 0, 1, 1, -1, 1]],
            [[0, 0, 1, 1, 1, 1]],
            [[0, 0, 1, 1, 0.2, 1]],
            [[1, 0, 1, 1, 0, 1]],
            [[0, 1, 1, 0, 0, 1]],
            [[0, 0, np.inf, 1, 0, 1]],
            [[0, 0, 1, 1, 0, np.nan]],
            [valid[:-1]],
        ):
            with self.assertRaises(ValueError):
                targets(d, [], [13])
        for ids in ([1, 1], [13.5], [[13]]):
            with self.assertRaises(ValueError):
                targets([valid], [], ids)
        for box in ([1, 2, -1, 1], [1, 2, 3], [1, 2, 3, np.nan]):
            with self.assertRaises(ValueError):
                targets([valid], [annotation(box)], [13])

    @unittest.skipUnless(find_spec("pycocotools"), "Install pycocotools")
    def test_fuzz_all_six_columns_against_cocoeval(self):
        rng = np.random.default_rng(5151)
        for index in range(48):
            d, gt, ids = scene(rng, index)
            actual = targets(d, gt, ids)
            np.testing.assert_array_equal(actual[:, 0], quality(d, gt, ids))
            np.testing.assert_array_equal(actual, reference(d, gt, ids))
