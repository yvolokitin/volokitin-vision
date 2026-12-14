"""One-to-one seam decisions and the full-frame evidence path."""
from itertools import permutations
from pathlib import Path
from unittest.mock import patch
import os
import tempfile
import unittest

from PIL import Image

from volokitin_vision.detectors import Category, Detection, Prediction
from volokitin_vision.inference import predict
from volokitin_vision.tiling import grid, nms
from volokitin_vision.tiling.seams import seam_nms


LEFT = (0, 0, 1024, 1024)
RIGHT = (832, 0, 1856, 1024)
FULL = (0, 0, 1856, 1024)


def observe(people):
    for i, win in enumerate(grid(3840, 2160, 1024, 192)):
        for score, box in people:
            x, y, b, c = box
            l, t, r, h = max(x, win[0]), max(y, win[1]), min(b, win[2]), min(c, win[3])
            if r > l and h > t:
                vis = ((r - l) * (h - t)) / ((b - x) * (c - y))
                yield Detection(1, "person", score * vis**.3, (l, t, r, h), i, win)


class ContextTests(unittest.TestCase):
    def test_complete_views_must_not_stitch_across_nearby_edges(self):
        for people in (
            [(.64, (1106, 808, 1236, 1152)), (.9, (1123, 781, 1218, 1022))],
            [(.48, (1178, 749, 1289, 983)), (.87, (1142, 800, 1298, 1133))],
            [(.9, (600, 300, 1020, 900)), (.8, (836, 300, 1300, 900))],
        ):
            with self.subTest(people=people):
                inputs = list(observe(people))
                output = seam_nms(inputs, .5)
                self.assertEqual(len(output), 2)
                self.assertTrue(all(d.tile_id >= 0 for d in output))
                self.assertEqual(output, seam_nms(reversed(inputs), .5))
                for _, box in people:
                    if box[3] < 1024:
                        self.assertIn(box, [d.xyxy for d in output])

    def test_child_visible_in_one_tile(self):
        adult = (.9, (860, 380, 1250, 720))
        child = (.8, (880, 390, 1022, 710))
        obs = [d for d in observe([adult, child]) if d.tile_id == 0 or d.xyxy != child[1]]
        self.assertEqual({d.xyxy for d in seam_nms(obs, .5)}, {child[1], adult[1]})

    def test_child_at_seam_survives_when_only_parent_is_stitched(self):
        parents = [Detection(1, "person", .80, (700, 300, 1024, 900), 0, LEFT),
                   Detection(1, "person", .90, (832, 300, 1300, 900), 1, RIGHT)]
        adult = Detection(1, "person", .90, (700, 300, 1300, 900), 2, FULL)
        weak = Detection(1, "person", .24, (940, 500, 1060, 800), 1, RIGHT)
        for box in ((940, 500, 1024, 800), (903, 500, 1023, 800)):
            child = Detection(1, "person", .85, box, 0, LEFT)
            for other in ([], [weak]):
                for overview in ([], [adult]):
                    with self.subTest(box=box, other=other, overview=overview):
                        inputs = [child, *parents, *other]
                        merged = seam_nms(inputs, .5, overview=overview)
                        self.assertEqual([d.xyxy for d in merged], [adult.xyxy, child.xyxy])
                        self.assertEqual(merged, seam_nms(reversed(inputs), .5, overview=overview, score=.25))
                        self.assertEqual(merged, seam_nms([child, *parents], .5, overview=overview))
                        joins = []
                        self.assertEqual(merged, seam_nms(merged, .5, joins=joins, overview=overview))
                        self.assertEqual(joins, [])

    def test_overview_group_cannot_force_a_join_of_distinct_neighbors(self):
        people = [(.84, (618.6, 216.2, 1016, 696.2)), (.71, (839.4, 196.3, 1135.4, 708.7))]
        candidates = list(observe(people))
        group = Detection(1, "person", .9, (618.6, 196.3, 1135.4, 708.7), 2, FULL)
        for order in permutations(candidates):
            joins = []
            result = seam_nms(order, .5, overview=[group], joins=joins)
            self.assertEqual([d.xyxy for d in result], [b for _, b in people])
            self.assertEqual(joins, [])

    def test_partial_view_requires_both_observed_coordinates_of_a_corner(self):
        whole = Detection(1, "person", .93, (900, 200, 1250, 700), 1, RIGHT)
        part = Detection(1, "person", .90, (900, 200, 1024, 400), 0, LEFT)
        other = Detection(1, "person", .90, (955, 200, 1024, 400), 0, LEFT)
        self.assertEqual(seam_nms([part, whole], .5), [whole])
        self.assertEqual(seam_nms([other, whole], .5), [whole, other])
        # Seeing both boxes in the same window is stronger than a
        # coincident corner, even when both detections touch the seam.
        peer = Detection(1, "person", .90, (900, 200, 1024, 700), 0, LEFT)
        for order in permutations((part, whole, peer)):
            self.assertEqual(seam_nms(order, .5), [whole, part])
            self.assertEqual(seam_nms(order, .5, overview=[whole]), [whole, part])

    def test_interior_target_suppressed_locally_by_a_departing_fragment(self):
        complete = Detection(1, "person", .9, (860, 380, 1250, 720), 1, RIGHT)
        cut = Detection(1, "person", .9, (860, 380, 1024, 720), 0, LEFT)
        child = Detection(1, "person", .8, (880, 390, 1022, 710), 0, LEFT)
        self.assertEqual(nms([cut, child], .5), [cut])
        for order in permutations((complete, cut, child)):
            self.assertEqual(seam_nms(order, .5), [complete, child])

    def test_global_confirmation_is_class_specific_and_never_adds_boxes(self):
        part = Detection(1, "person", .92, (969, 410, 1024, 500), 0, LEFT)
        full = Detection(1, "person", .89, (900, 380, 1070, 710), 1, RIGHT)
        global_person = Detection(1, "person", .86, full.xyxy, 2, FULL)
        global_bike = Detection(7, "bike", .97, full.xyxy, 2, FULL)
        self.assertEqual(seam_nms([], .5, overview=[global_bike]), [])
        for order in permutations([part, full]):
            self.assertEqual(seam_nms(order, .5, overview=[global_bike]), [part, full])
            self.assertEqual(seam_nms(order, .5, overview=[global_person]), [full])
            # Another window can see a distinct object, ending on exactly the same pixel.
            independent = Detection(1, "person", .84, part.xyxy, 1, RIGHT)
            self.assertEqual(seam_nms([*order, independent], .5, overview=[global_person]), [part, full])

    def test_two_independent_global_matches_protect_the_smaller_target(self):
        a = Detection(1, "person", .94, (404, 994, 420, 1024), 0, LEFT)
        b = Detection(1, "person", .85, (402, 994, 422, 1080), 1, (0, 832, 1024, 1856))
        views = [Detection(1, "person", .87, d.xyxy, 2, (0, 0, 1024, 1856)) for d in (a, b)]
        self.assertEqual(seam_nms([a, b], .5, overview=views), [a, b])

    def test_context_prediction_and_thresholds(self):
        class Detector:
            categories = (Category(1, "person", 1),)
            backend, version, device = "test", "1", "cpu"

            def synchronize(self):
                pass

            def predict_batch(self, images, score):
                if images[0].width == 1856:
                    self.batch = len(images)
                    return [[Prediction(1, .9, (900, 380, 1070, 710)), Prediction(1, .99, (30, 30, 60, 60))]]
                rows = [[Prediction(1, .92, (969, 410, 1024, 500)), Prediction(1, .02, (1, 2, 32, 54))],
                        [Prediction(1, .66, (68, 380, 238, 710))]]
                return [[d for d in row if d.score > score] for row in rows]

        adapter = Detector()
        image = Image.new("RGB", FULL[2:])
        for plan in ([LEFT, RIGHT], [FULL, LEFT, RIGHT], [LEFT, RIGHT, FULL, FULL]):
            def run(t):
                return predict(adapter, image, mode="context", planner=lambda _: plan, score=t)

            ap = run(0)
            self.assertEqual([d.score for d in ap.detections], [.66, .02])
            self.assertEqual(ap.stats["overview_tile_id"], 2)
            self.assertEqual(ap.stats["overview_candidates"], 2)
            self.assertEqual(ap.stats["batch_sizes"], [2, 1])
            self.assertEqual(ap.stats["windows"], [LEFT, RIGHT, FULL])
            for score in (.01, .02, .25, .6, .7, .9, 1):
                direct = run(score)
                self.assertEqual(direct.detections, [d for d in ap.detections if d.score > score])
                self.assertEqual(direct.stats["candidate_score_exclusive"], min(score, .25))
                if score > .25:
                    self.assertEqual(direct.stats["local_candidates_below_score"], int(score >= .66) + int(score >= .92))
        once = predict(adapter, image, mode="context", tile_size=2048)
        self.assertIsNone(once.stats["overview_tile_id"])
        self.assertEqual(once.stats["batch_sizes"], [1])
        self.assertEqual(len(once.detections), 2)
        with self.assertRaisesRegex(ValueError, "merger"):
            predict(adapter, image, mode="context", merger=nms)

    def test_only_optional_overview_can_fall_back_to_completed_tiles(self):
        class Limited:
            categories = (Category(1, "person", 1),)
            backend, version, device = "limited", "1", "cpu"
            failure = MemoryError()

            def synchronize(self):
                pass

            def predict_batch(self, images, score):
                if images[0].width == FULL[2]:
                    raise self.failure
                return [[Prediction(1, .9, (50, 50, 300, 350))] for _ in images]

        model = Limited()
        image = Image.new("RGB", FULL[2:])
        tiled = predict(model, image, mode="tiled")
        for failure in (MemoryError(), RuntimeError("CUDA out of memory")):
            model.failure = failure
            with self.assertWarnsRegex(RuntimeWarning, "overview"):
                result = predict(model, image, mode="context")
            self.assertEqual(result.detections, tiled.detections)
            self.assertEqual(result.stats["mode"], "tiled")
            self.assertEqual(result.stats["requested_mode"], "context")
            self.assertEqual(result.stats["fallback"], "overview_out_of_memory")
            self.assertIsNone(result.stats["overview_tile_id"])
            self.assertEqual(result.stats["overview_candidates"], 0)
            self.assertEqual(result.stats["calls"], 2)
            self.assertEqual(result.stats["windows"], [LEFT, RIGHT])
            self.assertEqual(result.stats["batch_sizes"], [2])
            with self.assertRaises(type(failure)):
                predict(model, image, mode="context", tile_size=2048)
        model.failure = RuntimeError("broken model")
        with self.assertRaisesRegex(RuntimeError, "broken model"):
            predict(model, image, mode="context")
        for option in ({"tile_size": 1024}, {"overlap": 192}):
            with self.assertRaisesRegex(ValueError, "whole mode"):
                predict(model, image, mode="whole", **option)

    def test_no_download_with_empty_offline_cache(self):
        try:
            from rfdetr import RFDETRSmall
        except ModuleNotFoundError:
            self.skipTest("requires RF-DETR")
        from volokitin_vision import load_model

        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, HF_HUB_OFFLINE="1", RF_HOME=folder), patch.object(
                    RFDETRSmall, "__init__", side_effect=AssertionError("must fail before model construction")):
                with self.assertRaisesRegex(FileNotFoundError, "Offline mode"):
                    load_model(device="cpu")
                self.assertEqual(list(Path(folder).iterdir()), [])
