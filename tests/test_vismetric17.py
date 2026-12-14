"""Regression cases for VisDrone DET matching and class aggregation."""
import json
import unittest

import numpy as np

from benchmarks import vismetric17 as metric


def box(x=1, category=1, confidence=1, w=10, h=10):
    return [x, 1, w, h, confidence, category, 0, 0]


def single(truth, predicted):
    return metric.score({"a": truth}, {"a": predicted}, image_sizes={"a": (80, 60)})


class VisDroneTests(unittest.TestCase):
    def test_upstream_aggregate_reference(self):
        """Seven outputs of upstream saveAnnoRes + calcAccuracy on 80x60 fixtures."""
        gt = {f"e{i}": [box(category=i+1, w=20, h=5)] for i in range(10)}
        dt = {f"e{i}": [box(category=i+1, w=10+i, h=5, confidence=.7)] for i in range(10)}
        gt["m0"] = [box(w=45, confidence=0), box(30)]
        dt["m0"] = [box(2, confidence=.88), box(30, confidence=.6)]
        gt["m1"] = [box(1, 2, w=4), box(3, 2, w=4)]
        dt["m1"] = [box(2, 2, .5, w=4), box(1, 2, .5, w=4)]
        gt["m2"] = [box(), box(20, 0, 0), box(40, 11, 0)]
        dt["m2"] = [box(20, confidence=.75)]*500 + [box(confidence=.74)]
        gt["m3"] = [box(76, 0, 0), box(category=2)]
        dt["m3"] = [box(75, 2, .99, w=10.5), box(1, 2, .96)]
        dt = {k: [r[:6]+[-1, -1] for r in rows] for k, rows in dt.items()}
        result = metric.score(gt, dt, image_sizes={k: (80, 60) for k in gt})
        labels = ("ap", "ap50", "ap75", "ar1", "ar10", "ar100", "ar500")
        expected = [54.553571428571459, 90.357142857142861, 49.464285714285715,
                    45.714285714285715, 61.785714285714285, 61.785714285714285,
                    61.785714285714285]
        np.testing.assert_allclose([result[k] for k in labels], expected, atol=1e-10, rtol=0)

    def test_separate_people_and_per_image_class_weight(self):
        gt = {"a": [box(), box(category=2)], "b": [box()]}
        result = metric.score(gt, {"a": [box()], "b": [box()]})
        self.assertAlmostEqual(result["ap"], 200/3)
        self.assertEqual(result["macro_ap"], 50)
        self.assertEqual(result["per_class"]["1"]["name"], "pedestrian")
        self.assertEqual(result["per_class"]["2"]["name"], "people")
        self.assertEqual(result["per_class"]["1"]["images"], 2)
        self.assertEqual(result["per_class"]["1"]["ap"], 100)
        self.assertEqual(result["per_class"]["2"]["ap"], 0)
        self.assertEqual(result["per_class"]["3"]["images"], 0)
        json.dumps(result, allow_nan=False)

    def test_score_tie_resolved_in_filename_order(self):
        gt = {"z": [box()], "a": []}
        result = metric.score(gt, {"z": [box()], "a": [box()]})
        self.assertEqual(result["ap"], 50)

    def test_interpolated_voc_area_and_empty_detection(self):
        result = single([box(), box(20), box(40)], [box(), box(), box(20)])
        self.assertAlmostEqual(result["ap"], 100*(1+2/3)/3)
        self.assertAlmostEqual(result["ar500"], 200/3)
        self.assertEqual(single([box()], [])["ap"], 0)

    def test_thresholds_include_equal_overlap(self):
        for i in range(10):
            # Integer geometry yields exact ratios across the entire sweep.
            result = single([box(w=20)], [box(w=10+i)])
            self.assertEqual(result["ap50"], 100)
            self.assertEqual(result["ap75"], 100 if i >= 5 else 0)
            self.assertAlmostEqual(result["ap"], (i+1)*10)

    def test_global_prefix_before_category_and_ranking(self):
        wrong = box(category=2, confidence=.1)
        result = single([box()], [wrong]*499 + [box()])
        for k in ("ar1", "ar10", "ar100"):
            self.assertEqual(result[k], 0)
        self.assertEqual(result["ar500"], 100)
        self.assertEqual(single([box()], [wrong]*500 + [box()])["ap"], 0)
        mixed = single([box()], [box(40, confidence=.2)]*10 + [box()])
        self.assertEqual(mixed["ar10"], 0)
        self.assertEqual(mixed["ar100"], 100)
        self.assertEqual(mixed["ap"], 100)

    def test_ignore_removed_before_cap_and_others_not_an_ignore_mask(self):
        gt = [box(), box(20, category=0, confidence=0), box(40, category=11)]
        self.assertEqual(single(gt, [box(20)]*500+[box()])["ar1"], 100)
        self.assertEqual(single(gt, [box(40), box()])["ap"], 50)
        self.assertEqual(single(gt, [box(category=11), box()])["ar1"], 0)

    def test_ignored_union_exactly_half_drops_detections_and_ground_truth(self):
        regions = [box(2, 0, 0, w=2), box(4, 0, 0, w=2)]
        truth = regions + [box(), box(30)]
        result = single(truth, [box(), box(30)])
        self.assertEqual(result["ap"], 100)
        self.assertEqual(result["per_class"]["1"]["gt"], 1)
        self.assertEqual(single([regions[0]]*3+[box(30)], [box(), box(30)])["ap"], 50)

    def test_region_query_border_clipping_and_rounding(self):
        region = box(76, category=0, confidence=0, w=10)
        # Input x=75 yields coverage over pixels 76..80. Width 10.5
        # rounds upward to 11. The reference keeps that original denominator.
        self.assertEqual(single([region, box()], [box(75, w=10.5), box()])["ap"], 50)
        self.assertEqual(single([region, box()], [box(75, w=10.4), box()])["ap"], 100)

    def test_ignore_flag_can_absorb_multiple_but_valid_labels_take_priority(self):
        gt = [box(1, confidence=0, w=45), box(30)]
        result = single(gt, [box(2), box(2), box(30)])
        self.assertEqual(result["ap"], 50)
        self.assertEqual(result["ar500"], 50)
        self.assertEqual(result["per_class"]["1"]["gt"], 2)

    def test_tied_ious_prefer_last_available_ground_truth(self):
        result = single([box(1, w=4), box(3, w=4)], [box(2, w=4), box(1, w=4)])
        self.assertEqual(result["ap50"], 100)
        self.assertEqual(result["ap75"], 25)
        self.assertAlmostEqual(result["ap"], 47.5)

    def test_existing_zero_height_training_label_is_unreachable(self):
        result = single([box(), box(20, h=0)], iter([box()]))
        self.assertEqual(result["ap"], 50)
        with self.assertRaisesRegex(ValueError, "extent"):
            single([box()], [box(h=0)])

    def test_bad_rows_or_names_raise(self):
        bad = [box(w=-1), box(category=12), box(category=1.5), box(confidence=2),
               box(x=np.nan), box()[:6]]
        for row in bad:
            with self.subTest(row=row), self.assertRaises(ValueError):
                single([row, box()], [box()])
        with self.assertRaisesRegex(ValueError, "image sets"):
            metric.score({"a": [box()]}, {})
        with self.assertRaisesRegex(ValueError, "image_sizes"):
            metric.score({"a": [box(20, category=0), box()]}, {"a": []})
        with self.assertRaisesRegex(ValueError, "No evaluable"):
            single([box(category=11)], [])
