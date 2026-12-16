"""Offline checks for the numerical claims in the Songdo abstract."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from papers.paper01 import replay, verify


class Paper01Tests(unittest.TestCase):
    def test_primary_results_and_post_hoc_comparisons(self):
        report = verify.summarize(verify.load())
        for result in (
            "175 frames, 6212 annotations",
            "m4 adaptive vs grid 2.053x, precision -5.06 pp, recall -0.37 pp",
            "rtx adaptive vs grid 1.563x, precision -5.08 pp, recall -0.37 pp",
            "5513 vs 5171 matches, recall +5.51 pp (542 gained, 200 lost)",
            "+169 matches, +178 unmatched (427 gained, 258 lost)",
            "45 vs 97 matches out of 707 per rule, 8505 common strong boxes",
        ):
            self.assertIn(result, report)
        self.assertEqual(report.count("joint target missed"), 2)

    def test_per_frame_quota_and_pairing_are_enforced(self):
        row = verify.load()[41]
        for field in ("map_gain", "wide_loss", "weak_gain", "quota", "strong_tp"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify.validate(41, {**row, field: row[field] + 1})

    def test_corrupt_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            path = folder / "primary.json"
            path.write_bytes(b"{}")
            for fn, args in ((verify.load, (path,)), (replay.rebuild, (folder,)),
                             (replay.replay, (path, folder))):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    fn(*args)

    def test_suppressed_boxes_cannot_suppress_later_boxes(self):
        boxes = np.array([[x, 0, x + 10, 10, 0.9] for x in (0, 3, 6)])
        active = np.array([[True, False], [True, True]])
        _, keep = replay._merge(boxes, np.array([0, 1, 1]), active, replay.GRID[:2], 1024)
        np.testing.assert_array_equal(keep.T, [[True, False, True], [False, True, False]])

    def test_weak_priority_keeps_count_and_original_matching_order(self):
        boxes = np.array([[x, 0, x + 8, 8, s] for x, s in
                          [(0, 0.5), (128, 0.23), (256, float(np.float32(0.225)))]])
        heat = np.zeros((68, 120), dtype=np.float32)
        heat[0, 8] = 0.1
        high, score, priority = replay._quota(boxes, np.ones(3, bool), heat)
        np.testing.assert_array_equal(high, [True, False, False])
        np.testing.assert_array_equal(score, [True, True, False])
        np.testing.assert_array_equal(priority, [True, False, True])

    def test_matching_uses_best_available_label_in_each_layout(self):
        gt = np.array([[0, 0, 10, 10], [2, 0, 12, 10]])
        boxes = np.array([[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.8]])
        keep = np.array([[True, False], [True, True]])
        np.testing.assert_array_equal(replay._match(boxes, gt, keep), [[True, True], [True, False]])

    def test_summary_needs_only_the_standard_library(self):
        run = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "papers.paper01.verify"],
            cwd=verify.FRAMES.parents[2], check=True, capture_output=True, text=True,
        )
        self.assertIn("SHA-256 verified", run.stdout)
        self.assertIn("175 frames, 6212 annotations", run.stdout)

    def test_corrupt_bundled_files_and_manifest_are_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            names = ("SHA256SUMS", verify.INPUTS, verify.SELECTOR)
            for name in names:
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes((verify.FRAMES.parent / name).read_bytes())
            for name in names:
                with self.subTest(name=name):
                    path = root / name
                    data = path.read_bytes()
                    path.write_bytes(b"corrupt")
                    with self.assertRaisesRegex(ValueError, name):
                        verify.checked_inputs(root)
                    path.write_bytes(data)

    def test_replay_matches_every_row(self):
        with redirect_stdout(StringIO()) as output:
            verify.main(["--replay"])
        self.assertIn("Numerical replay matched all 175 frame records.", output.getvalue())
