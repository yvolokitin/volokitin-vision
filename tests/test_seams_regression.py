"""Small deterministic regressions derived from the Pilot 07 seam audit."""
from itertools import permutations
import unittest

from volokitin_vision.detectors import Detection
from volokitin_vision.tiling import nms
from volokitin_vision.tiling.seams import seam_nms


TOP = (832, 0, 1856, 1024)
BOTTOM = (832, 832, 1856, 1856)


def crowded_seam():
    # A and B see the same person. B overlaps C by 0.63 and A overlaps C
    # by 0.47. Stitching A and B first raises that last IoU to 0.51.
    return (
        Detection(1, "person", .88, (942, 753, 1164, 1022), 0, TOP),
        Detection(1, "person", .58, (942, 833, 1164, 1036), 1, BOTTOM),
        Detection(1, "person", .42, (941, 832, 1241, 1070), 1, BOTTOM),
    )


class SeamRegressionTests(unittest.TestCase):
    def test_distinct_people_despite_nested_box_touching_internal_edge(self):
        # A 20 x 40 foreground person is entirely inside a 140 x 420 box.
        # The background person's visible extent in the first tile differs.
        front = Detection(1, "person", .91, (1004, 400, 1024, 440), 0, (0, 0, 1024, 1024))
        rear = Detection(1, "person", .94, (935, 300, 1075, 720), 1, TOP)
        overview = Detection(1, "person", .92, rear.xyxy, 0, (0, 0, 1856, 1024))
        for order in permutations((front, rear)):
            self.assertEqual(seam_nms(order, .5), [rear, front])
            self.assertEqual(seam_nms(order, .5, overview=[overview]), [rear, front])

    def test_local_suppression_must_not_erase_a_global_survivor(self):
        a, b, c = crowded_seam()
        self.assertEqual(nms([b, c], .5), [b])
        self.assertEqual(nms([a, b, c], .5), [a, c])
        for order in permutations((a, b, c)):
            with self.subTest(order=[d.score for d in order]):
                joins = []
                self.assertEqual(seam_nms(iter(order), .5, joins=joins), [a, c])
                self.assertEqual(joins, [])

    def test_crowded_seam_uses_the_requested_iou_threshold(self):
        a, b, c = crowded_seam()
        # At this threshold A also suppresses C, so stitching A and B is safe.
        joined = Detection(1, "person", .88, (942, 753, 1164, 1036), -1, (832, 0, 1856, 1856))
        self.assertEqual(nms([a, b, c], .45), [a])
        self.assertEqual(seam_nms([a, b, c], .45), [joined])

    def test_rejected_view_still_explains_a_clipped_neighbor(self):
        a, b, c = crowded_seam()
        # The tile to the left of BOTTOM sees only the left part of B.
        strip = Detection(1, "person", .915, (942, 833, 1024, 1036), 2, (0, 832, 1024, 1856))
        for order in permutations((a, b, c, strip)):
            self.assertEqual(seam_nms(order, .5), [a, c])

    def test_a_rejected_view_cannot_suppress_the_winner(self):
        # B overlaps the higher-scoring A and looks more complete, but B
        # itself will be discarded when C is rescued.
        a = Detection(1, "person", .88, (900, 820, 980, 1024), 0, TOP)
        b = Detection(1, "person", .58, (900, 845, 980, 1170), 1, BOTTOM)
        for score in (.42, 1e-8):
            with self.subTest(score=score):
                c = Detection(1, "person", score, (900, 910, 980, 1250), 1, BOTTOM)
                self.assertEqual(nms([a, b, c], .5), [a, c])
                self.assertEqual(seam_nms([a, b, c], .5), [a, c])

    def test_ap_tail_does_not_change_operating_point(self):
        a, b, c = crowded_seam()
        weak = Detection(1, "person", 1e-8, c.xyxy, c.tile_id, c.window)
        reference = seam_nms([a, b], .5)
        for order in permutations((a, b, weak)):
            self.assertEqual([d for d in seam_nms(order, .5) if d.score > .25], reference)
            self.assertEqual(seam_nms(order, .5, score=.25), reference)

    def test_multiple_classes_share_geometry_without_sharing_evidence(self):
        # Sparse category IDs retain their own stitched results and provenance.
        candidates, expected = [], []
        for cid, name in ((7, "cyclist"), (42, "bicycle")):
            candidates.extend([
                Detection(cid, name, .93, (1482, 680, 1547, 1024), 0, TOP),
                Detection(cid, name, .82, (1482, 832, 1547, 1250), 1, BOTTOM),
            ])
            expected.append(Detection(cid, name, .93, (1482, 680, 1547, 1250), -1, (832, 0, 1856, 1856)))
        joins = []
        self.assertEqual(seam_nms(reversed(candidates), .5, joins=joins), expected)
        self.assertEqual(joins, [{"detection": i, "tile_ids": [0, 1]} for i in range(2)])

        # An overview box for a different category cannot confirm a fragment.
        a = Detection(7, "cyclist", .91, (978, 400, 1024, 452), 0, (0, 0, 1024, 1024))
        b = Detection(7, "cyclist", .94, (935, 300, 1075, 720), 1, TOP)
        other = Detection(42, "bicycle", .92, b.xyxy, 2, (0, 0, 1856, 1024))
        self.assertEqual(seam_nms([a, b], .5, overview=[other]), [b, a])

    def test_ambiguity_is_local_and_preserves_unrelated_stitch_provenance(self):
        a, b, c = crowded_seam()
        upper = Detection(1, "person", .93, (1482, 680, 1547, 1024), 0, TOP)
        lower = Detection(1, "person", .82, (1482, 832, 1547, 1250), 1, BOTTOM)
        stitched = Detection(1, "person", .93, (1482, 680, 1547, 1250), -1, (832, 0, 1856, 1856))
        candidates = [a, b, c, upper, lower]
        for order in (candidates, reversed(candidates)):
            joins = []
            self.assertEqual(seam_nms(order, .5, joins=joins), [stitched, a, c])
            self.assertEqual(joins, [{"detection": 0, "tile_ids": [0, 1]}])
