"""Visual grouping and split isolation without annotations or real Songdo images."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from vv import split03 as split


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.ids = [40, 41, 42, 43, 210, 220, 500, 1400, 3900, 3901, 4300, 4350, 4400, 5300]
        self.train = {"selector-1": [500], "selector-2": [1400]}
        self.prior = {"pilot": [210]}
        self.marks = {"validation": {"road": (3900, 4300), "park": (4400,)},
                      "evaluation": {"roof": (40, 42), "field": (220,)}}

    def split(self, edges, **kwargs):
        return split.partition(self.ids, self.train, self.prior, edges, landmarks=self.marks, **kwargs)

    def test_keep_neighbours_in_one_group_and_discard_all_prior_ids(self):
        report = self.split([(40, 41, 12), (43, 42, 28), (210, 220, 50), (3900, 3901, 80)])
        self.assertEqual(report["evaluation"], [40, 41, 42, 43, 220])
        self.assertEqual(report["validation"], [3900, 3901, 4300, 4400])
        self.assertEqual(report["groups"]["41"], report["groups"]["43"])
        self.assertEqual(report["excluded"]["210"], "previously_evaluated")
        self.assertEqual(report["excluded"]["500"], "selector_training")
        self.assertEqual(report["excluded"]["1400"], "selector_training")
        self.assertEqual(report["excluded"]["4350"], "unreviewed_location")
        self.assertEqual(len(report["groups"]), len(self.ids))

    def test_indirect_training_link_and_landmark_bridge(self):
        report = self.split([(41, 500, 25), (41, 40, 45), (42, 43, 17)])
        for i in [40, 41, 42, 43]:
            self.assertEqual(report["excluded"][str(i)], "training_location")
        self.assertEqual(report["evaluation"], [220])

    def test_uncertain_crosslinks_quarantined_without_merging(self):
        report = self.split([(40, 500, 8), (1400, 220, 11), (4400, 42, 9)])
        self.assertEqual(report["excluded"]["40"], "possible_training_overlap")
        self.assertEqual(report["excluded"]["220"], "possible_training_overlap")
        self.assertEqual(report["excluded"]["42"], "validation_boundary")
        self.assertEqual(report["evaluation"], [])

    def test_ambiguous_location_is_never_reassigned(self):
        prefix = self.split([(3900, 3901, 20)])
        extended = self.split([(3900, 3901, 20), (3901, 40, 21), (5300, 220, 40),
                               (4350, 220, 28)])
        self.assertEqual(extended["excluded"]["40"], "ambiguous_location")
        self.assertEqual(extended["excluded"]["3901"], "ambiguous_location")
        for i in [5300, 4350]:
            self.assertEqual(extended["excluded"][str(i)], "outside_frozen_role_range")
        for role, other in [("evaluation", "validation"), ("validation", "evaluation")]:
            self.assertTrue(set(prefix[role]).isdisjoint(extended[other]))

    def test_gap_inclusive_and_missing_history(self):
        self.ids += [600, 601]
        report = self.split([(220, 600, 15), (220, 601, 15)])
        self.assertEqual(report["excluded"]["600"], "near_training_id")
        self.assertIn(601, report["evaluation"])
        self.ids.remove(1400)
        with self.assertRaisesRegex(ValueError, "historical"):
            self.split([])

    def test_ignore_degenerate_geometry(self):
        links = split._links([(1, 2, 20, 0, 0, 10, 30), (1, 3, 35, -179, 1., 410, 210)])
        self.assertEqual(links, [(1, 3, 35)])

    def test_index_rejects_repeated_or_unsafe_files_and_preserves_output(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "index.json"
            for names in [["00001.jpg", "00001.jpg"], ["../00001.jpg"], []]:
                data = json.dumps([{"file": name} for name in names]).encode()
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    split._index(path)
                with self.assertRaises(FileExistsError):
                    split._save(path, b"other")
                self.assertEqual(path.read_bytes(), data)

    def test_recognise_half_turn(self):
        try:
            import cv2 as cv
        except ImportError:
            self.skipTest("Optional OpenCV required for matching")
        cv.ocl.setUseOpenCL(False)
        image = np.random.default_rng(42).integers(0, 256, (270, 480), dtype=np.uint8)
        reverse = np.ascontiguousarray(image[::-1, ::-1])
        for method in ["orb", "sift"]:
            with self.subTest(method=method):
                query = split._features(image, method)
                train = split._features(reverse, method)
                inliers, angle, scale, *_ = split._match(query, train, method)
                self.assertGreaterEqual(inliers, split.MIN_INLIERS)
                self.assertAlmostEqual(abs(angle), 180, delta=1)
                self.assertAlmostEqual(scale, 1., delta=.02)

    def test_expansion_reports_roles_and_no_implicit_swaps(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("Optional OpenCV required to record the version")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            # The first 619 archive entries include one validation landmark,
            # one evaluation landmark, and every previously used image.
            ids = [44, 4340, 1000, 1100, 1200, 1300, *range(2500, 3113), 46]
            rows = {i: {"offset": n} for n, i in enumerate(ids)}
            base = dict(selectors={k: {"ids": [1000 + n*100]} for n, k in enumerate(split.RUNS)},
                        datasets={"pilot": {"frame_ids": [1300]}})
            baseline, index = root / "baseline.json", root / "index.json"
            baseline.write_text(json.dumps(base))
            index.write_text(json.dumps(rows))
            matches = {"orb": [(44, 46, 22, 180., 1., 50., 50.)], "sift": []}
            result = split._finish(rows, matches, baseline, root / "out", index)
            self.assertEqual(result["evaluation"], [44, 46])
            self.assertEqual(result["validation"], [4340])
            self.assertEqual(result["changes_since_619"]["evaluation"],
                             {"retained": 1, "removed": [], "added": [46]})


if __name__ == "__main__":
    unittest.main()
