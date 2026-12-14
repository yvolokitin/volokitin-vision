"""Round-trip checks for the stride-four Pilot 12 geometry control."""
import importlib.util
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    from benchmarks import oracle12 as oracle


@unittest.skipUnless(HAS_TORCH, "Requires torch")
class OracleTests(unittest.TestCase):
    def test_round_trip_at_seams_corners_and_last_partial_cell(self):
        # 769 x 771 has one remaining column and three rows in the last tile.
        with patch.object(oracle, "HEIGHTS", (6, 32)):
            rows = list(oracle.measure(769, 771))
        self.assertEqual(len(rows), 160)
        positions = {"interior", "before_seam", "after_seam", "bottom_right", "top_left"}
        self.assertEqual({(r["region"], r["h"], r["cx"] % 4, r["cy"] % 4) for r in rows},
                         set(product(positions, (6, 32), range(4), range(4))))
        for r in rows:
            self.assertEqual((r["phase_x"], r["phase_y"]), (r["cx"] % 4, r["cy"] % 4))
            self.assertEqual(r["tile"], (r["cy"]//384)*3 + r["cx"]//384)
            self.assertGreater(r["ideal_iou"], .99999)
            self.assertLess(max(r["max_error"], r["snapped_error"]), 1e-5)
        self.assertIn(8, {r["tile"] for r in rows})

    def test_snapped_reference_counts_exact_half_overlaps(self):
        # For a 3 x 6 box, shifts (-1, 0) and (1, 0) each give intersection
        # 12 and union 24. A float32 log-size need not preserve exact equality.
        with patch.object(oracle, "HEIGHTS", (6,)):
            sample = {(r["phase_x"], r["phase_y"]): r for r in oracle.measure(416, 416)
                      if r["region"] == "interior"}
        self.assertEqual(len(sample), 16)
        self.assertEqual(sum(r["exact_snapped_iou"] >= .5 for r in sample.values()), 6)
        for phase in ((1, 2), (3, 2), (2, 0)):
            self.assertEqual(sample[phase]["exact_snapped_iou"], .5)
            self.assertAlmostEqual(sample[phase]["snapped_iou"], .5, places=6)
        self.assertEqual(sample[2, 2]["exact_snapped_iou"], 1.)
        self.assertEqual(sample[0, 0]["exact_snapped_iou"], 4/32)

    def test_invalid_frame_and_duplicate_ownership_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "seam"):
            next(oracle.measure(3840, 384))
        with self.assertRaisesRegex(ValueError, "one owner"):
            oracle._owner([(0, 0, 416, 416)]*2, 100, 100, (96, 92, 104, 108))

    def test_existing_results_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileExistsError):
                oracle.run(Path(root))
