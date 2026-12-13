"""Model-free coverage oracle and population checks for Pilot 11."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import geometry10 as geo, geometry11 as experiment


def scene():
    width, height = 3840, 32
    frame = SimpleNamespace(image_id=19, groups=[("group_id", "A")], width=width, height=height,
                            annotation_ids=[31, 32], boxes=[(1, (0., 0., 6., 8.)),
                                                           (1, (3832., 4., 3840., 16.))])
    y, x = np.indices((height//4, width//4))
    grid = np.stack((4*x+2., 4*y+2., np.full_like(x, 2.), np.full_like(y, 2.)), -1)
    # First center exactly on a vertical cell boundary. Predicted center at
    # (2, 4) and size 8x8, clipped to the correct box at the image boundary.
    grid[1, 0] = [2, 4, 8, 8]
    grid[2, -1] = [3837, 11, 4, 3]
    grid[1, 30] = [123, 4, 6, 8]
    top = np.array([[0, 0, 6, 8], [120, 0, 126, 8]])
    return frame, (grid, (10, 10), [top, top, top[:1], top[:0]], [])


def exhaustive_hit(box, boxes):
    lower, upper = box[:2], box[2:]
    a, b = boxes[:, :2], boxes[:, 2:]
    intersection = np.prod(np.maximum(0, np.minimum(b, upper)-np.maximum(a, lower)), axis=1)
    union = np.prod(b-a, axis=1)+np.prod(upper-lower)-intersection
    return int(np.any(intersection/union >= .5))


class PopulationTests(unittest.TestCase):
    def test_controls_vs_independent_full_grid_scan_and_explicit_translations(self):
        frame, inference = scene()
        checks, rows = experiment.measure(frame, inference)
        grid, _, arrays, _ = inference
        centers, radii = grid[..., :2], grid[..., 2:]/2
        dense = np.concatenate((centers-radii, centers+radii), axis=-1).reshape(-1, 4)
        dense = dense.clip(0, [frame.width, frame.height]*2)
        self.assertEqual(len(checks), 2*33)
        self.assertEqual(len(rows), 2)
        for ann, (_, box) in zip(frame.annotation_ids, frame.boxes, strict=True):
            valid = [dx for dx in range(-frame.width, frame.width+1, 4)
                     if 0 <= box[0]+dx and box[2]+dx <= frame.width]
            records = [r for r in checks if r["annotation"] == ann]
            self.assertEqual(len({r["dx"] for r in records}), 33)
            for record in records:
                dx = valid[(valid.index(0)+record["shift"]//4) % len(valid)]
                self.assertEqual(record["dx"], dx)
                shifted = np.array(box)+[dx, 0, dx, 0]
                self.assertEqual([record[k] for k in geo.STAGES],
                                 [exhaustive_hit(shifted, a) for a in (dense, *arrays)])

    def test_center_before_clipping_and_iou_after_clipping_even_on_hits(self):
        checks, (hit, miss) = experiment.measure(*scene())
        self.assertEqual(hit["dense"], 1)
        self.assertEqual(hit["center_iou"], 1.)
        self.assertAlmostEqual(hit["width_ratio"], 8/6)
        self.assertEqual((hit["dx"], hit["dy"], hit["center_error"]), (-1., 0., 1.))
        self.assertEqual(miss["dense"], 0)
        self.assertEqual((miss["width_ratio"], miss["height_ratio"]), (.5, .25))
        self.assertAlmostEqual(miss["log_size_error"], np.log(8.)/2)
        self.assertAlmostEqual(hit["log_size_error"], np.log(8/6)/2)
        self.assertEqual(miss["center_iou"], 12/96)
        self.assertAlmostEqual(miss["center_error"], 2**.5)
        self.assertEqual((hit["band"], miss["band"]), ("lt12", "12to20"))
        self.assertEqual(checks[0]["dx"], 0)
        self.assertEqual(checks[0]["above_025"], 0)

    def test_summary_separates_controls_from_true_counts_and_height_boundary(self):
        checks, rows = experiment.measure(*scene())
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/"tables"
        experiment.save(folder, checks, rows)
        with (folder/"summary.csv").open() as stream:
            summaries = {(r["group"], r["band"]): r for r in csv.DictReader(stream)}
        self.assertEqual(len(summaries), 4)
        pop, small = summaries["all", "all"], summaries["A", "lt12"]
        self.assertEqual((pop["gt"], pop["dense"], pop["misses"]), ("2", "1", "1"))
        self.assertEqual((small["gt"], small["misses"]), ("1", "0"))
        self.assertEqual(float(small["control_top100_tile"]), 1/32)
        self.assertEqual(float(small["control_top500_frame"]), 0.)
        self.assertEqual(float(pop["median_center_iou"]), (1+12/96)/2)
        self.assertAlmostEqual(float(small["median_log_size_error"]), np.log(8/6)/2)
        with self.assertRaises(FileExistsError):
            experiment.save(folder, checks, rows)
        with self.assertRaises(ValueError):
            experiment.save(folder, checks[:-1]+checks[:1], rows)

    def test_invalid_grid_and_broken_wrapping_fail_loudly(self):
        frame, (grid, reach, arrays, final) = scene()
        with self.assertRaisesRegex(ValueError, "Grid"):
            experiment.measure(frame, (grid[:-1], reach, arrays, final))
        with patch.object(geo, "offsets", return_value=(0,)*33):
            with self.assertRaisesRegex(ValueError, "control"):
                experiment.measure(frame, (grid, reach, arrays, final))
