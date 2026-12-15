"""Known assignments and independent COCOeval checks of query supervision."""

import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO

import numpy as np

from benchmarks.query_truth import supervision

IDS = [i for i in range(1, 91) if i not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)]


def annotation(category_id, xywh, crowd=False):
    return {"category_id": category_id, "bbox": xywh, "iscrowd": int(crowd)}


class QueryTruthTests(unittest.TestCase):
    def test_empty_and_absent_classes(self):
        boxes = np.empty((0, 4), np.float32)
        p, r = supervision(boxes, np.empty((0, 80)), [], (40, 50), IDS)
        self.assertEqual(p.shape, (0, 80))
        self.assertEqual(r.shape, (0, 5))
        p, r = supervision([[0.5] * 4], np.zeros((1, 80)), [], (40, 50), IDS)
        self.assertEqual(p.dtype, np.float32)
        self.assertEqual(r.dtype, np.float32)
        self.assertFalse(p.any() or r.any())

    def test_no_cap_clipping_and_stable_duplicates(self):
        boxes = np.tile([0.3, 0.2, 0.1, 0.1], (300, 1)).astype(np.float32)
        boxes[-2:] = [0.5, 0.5, 1.5, 2]
        logits = np.zeros((300, 80), np.float32)
        logits[:-2, -1] = 4
        logits[-2:, -1] = 2
        truth = [annotation(90, [0, 0, 320, 80])]
        p, r = supervision(boxes, logits, truth, (320, 80), IDS)
        self.assertEqual(p.sum(), 1)
        self.assertEqual(p[-2, -1], 1)
        np.testing.assert_array_equal(r[-2], [0, 0, 1, 1, 1])
        self.assertFalse(r[-1].any())

    def test_class_specific_order_and_top1_only(self):
        boxes = np.tile([0.5, 0.5, 1, 1], (3, 1)).astype(np.float32)
        scores = np.zeros((3, 80), np.float32)
        scores[:, [0, 2, 79]] = [[1, 5, 2], [4, 3, 6], [3, 1, 1]]
        annotations = [annotation(i, [0, 0, 160, 90]) for i in (1, 3)]
        p, r = supervision(boxes, scores, annotations, (160, 90), IDS)
        np.testing.assert_array_equal(p[:, [0, 2]], [[0, 1], [1, 0], [0, 0]])
        np.testing.assert_array_equal(r[:, 4], [1, 0, 0])
        self.assertFalse(r[1:].any())

    def test_crowd_does_not_consume_normal_matches(self):
        truth = [
            annotation(1, [0, 0, 80, 100], crowd=True),
            annotation(1, [0, 0, 70, 100]),
        ]
        boxes = np.array(
            [
                [0.5, 0.5, 1, 1],
                [0.5, 0.5, 1, 1],
                [0.1, 0.1, 0.2, 0.2],
                [0.1, 0.1, 0.2, 0.2],
                [-1, 0.5, 0.2, 1],
            ],
            np.float32,
        )
        p, r = supervision(boxes, np.zeros((5, 80)), truth, (100, 100), IDS)
        # Five TPs, two ignored thresholds, three FPs for the best query.
        np.testing.assert_array_equal(p[:, 0], [5 / 8, 0, -1, -1, 0])
        np.testing.assert_allclose(r[0], [0, 0, 0.7, 1, 5 / 8])
        self.assertFalse(p[:, 1:].any() or r[1:].any())

    def test_regression_uses_modal_owner_and_resolves_ties_by_overlap(self):
        truth = [annotation(1, [0, 0, 100, 100]), annotation(1, [20, 0, 80, 100])]
        for width, expected_left in [(0.8125, 0.2), (0.71875, 0)]:
            boxes = [[width / 2, 0.5, width, 1], [0.5, 0.5, 1, 1]]
            p, r = supervision(boxes, np.zeros((2, 80)), truth, (100, 100), IDS)
            self.assertEqual(p[1, 0], 1)
            np.testing.assert_allclose(r[1], [expected_left, 0, 1, 1, 1])

    def test_equal_ious_choose_later_annotation(self):
        truth = [annotation(1, [0, 0, 75, 100]), annotation(1, [25, 0, 75, 100])]
        _, r = supervision(
            [[0.5, 0.5, 1, 1]], np.zeros((1, 80)), truth, (100, 100), IDS
        )
        np.testing.assert_allclose(r[0], [0.25, 0, 1, 1, 0.6])

    def test_invalid_queries_fail_early(self):
        for boxes, size, ids in [
            ([[1, 2, -1, 4]], (100, 100), IDS),
            ([[1, 2, 3, 4]], (100, 0), IDS),
            ([[1, 2, 3, 4]], (100, 100), [1] * 80),
            ([[1, 2, np.nan, 4]], (100, 100), IDS),
        ]:
            with self.assertRaises(ValueError):
                supervision(boxes, np.zeros((1, 80)), [], size, ids)

    @unittest.skipUnless(find_spec("pycocotools"), "Requires optional COCO evaluator")
    def test_against_cocoeval_with_no_maxdets_cutoff(self):
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        rng = np.random.default_rng(74491)
        w, h = 640, 288
        categories = [1, 27, 44, 90]
        for n in (100, 300):
            gt = COCO()
            truth = []
            boxes = []
            for i in range(20):
                x, y = rng.integers([0, 0], [260, 100]).tolist()
                a, b = rng.integers([130, 50], [380, 188]).tolist()
                item = annotation(categories[i % 4], [x, y, a, b], i % 5 == 0)
                item.update(image_id=1, id=i + 1, area=a * b)
                truth.append(item)
                center = [(x + a / 2) / w, (y + b / 2) / h, a / w, b / h]
                boxes.extend(center * rng.uniform(0.7, 1.3, (n // 20, 4)))
            boxes = np.asarray(boxes, np.float32)
            logits = rng.integers(-3, 4, (n, 80)).astype(np.float32)
            logits[:, [IDS.index(c) for c in categories]] += 7
            prob, reg = supervision(boxes, logits, truth, (w, h), IDS)
            gt.dataset = {
                "info": {},
                "images": [{"id": 1, "width": w, "height": h}],
                "categories": [{"id": c, "name": str(c)} for c in categories],
                "annotations": truth,
            }
            rows = []
            for cid in categories:
                for i, (cx, cy, dx, dy) in enumerate(boxes.tolist()):
                    x = max(0, cx - dx / 2) * w
                    y = max(0, cy - dy / 2) * h
                    right = min(1, cx + dx / 2) * w
                    bottom = min(1, cy + dy / 2) * h
                    rows.append(
                        {
                            "image_id": 1,
                            "category_id": cid,
                            "score": float(logits[i, IDS.index(cid)]),
                            "bbox": [x, y, right - x, bottom - y],
                        }
                    )
            with redirect_stdout(StringIO()):
                gt.createIndex()
                ev = COCOeval(gt, gt.loadRes(rows), "bbox")
                ev.params.maxDets = [1, 10, n]
                ev.evaluate()
            expected = np.zeros_like(prob)
            top = logits.argmax(axis=1)
            for result in ev.evalImgs:
                if result["aRng"] != ev.params.areaRng[0]:
                    continue
                col = IDS.index(result["category_id"])
                for j, index in enumerate(result["dtIds"]):
                    i = (index - 1) % n
                    valid = ~result["dtIgnore"][:, j]
                    hits = result["dtMatches"][valid, j]
                    expected[i, col] = np.mean(hits > 0) if len(hits) else -1
                    if top[i] == col and hits.any():
                        counts = np.bincount(hits[hits > 0].astype(int))
                        choices = []
                        for k in np.flatnonzero(counts == counts.max()):
                            x, y, a, b = truth[k - 1]["bbox"]
                            choices.append([x / w, y / h, (x + a) / w, (y + b) / h])
                        self.assertTrue(
                            any(np.allclose(reg[i, :4], c) for c in choices)
                        )
            np.testing.assert_array_equal(prob, expected)
            weights = np.maximum(0, expected[np.arange(n), top])
            np.testing.assert_array_equal(reg[:, 4], weights)
            self.assertFalse(reg[weights == 0].any())
