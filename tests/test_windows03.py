"""Proposal and raw-candidate tests with no real detector, weights, images or GT."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from vv import capture03, dynamic, infer, metrics03, windows03
from vv.prepare import windows
from vv.selector import rank_windows


class ProposalsTests(unittest.TestCase):
    def test_budget_orientation_and_baselines(self):
        for w, h in [(3840, 2160), (2160, 3840)]:
            shape = (68, 120) if w > h else (120, 68)
            for value in (0., .02, 1.):
                heat = np.full(shape, value, dtype=np.float32)
                heat.setflags(write=False)
                other = np.zeros_like(heat)
                other[-1, -1] = 1.
                plans = capture03.plans((w, h), {"v1": other, "v2": heat})
                self.assertEqual(set(plans), set(windows03.LABELS))
                grid = windows(w, h, 1024, 832)
                self.assertEqual(plans["grid"], (1024, grid))
                self.assertEqual(plans["grid_support"], plans["grid"])
                self.assertEqual(len(grid), 15)
                self.assertEqual(plans["fixed"], (1280, windows(w, h, 1280, 1040)))
                self.assertEqual(plans["pilot01"], (1024, rank_windows(other, grid, 1024, w, h, 8)))
                reference = dynamic.choose_crops(heat, w, h)
                for key in ("dynamic", "pilot02", "strict", "peaks"):
                    self.assertEqual(plans[key], reference)
                for key, (side, origins) in plans.items():
                    self.assertEqual(len(origins), len(set(origins)))
                    self.assertTrue(all(0 <= x <= w-side and 0 <= y <= h-side for x, y in origins))
                    if windows03.selector_for(key) != "v2" or key == "grid_support":
                        continue
                    if not value:
                        self.assertEqual((side, origins), (1536, windows(w, h, 1536, 1152)))
                    else:
                        self.assertEqual(side, 1088)
                        self.assertLessEqual(len(origins), {"extra": 9, "compact": 6}.get(key, 8))
                self.assertEqual(plans["compact"], plans["compact_peaks"])
                self.assertEqual(plans["extra"][1][:len(reference[1])], reference[1])

    def test_extra_crop_only_for_new_uncertainty(self):
        original = [(0, 0)]
        heat = np.zeros((68, 120), np.float32)
        heat[:4, :4] = .0625
        self.assertEqual(windows03.with_extra(heat, 3840, 2160, 1088, original), original)
        heat[-4:, -4:] = .0625
        extra = windows03.with_extra(heat, 3840, 2160, 1088, original)
        self.assertEqual(original, [(0, 0)])
        self.assertEqual(extra, [*original, (3840-1088, 2160-1088)])
        np.testing.assert_array_equal(windows03.uncertainty(np.array([.002, .0625, 1.])), [0, 1, 0])


class CaptureTests(unittest.TestCase):
    def test_raw_pass_no_annotations_one_capture_per_unique_crop_and_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = [dict(id=12, file_name="00012.jpg")]
            Image.new("RGB", (3840, 2160)).save(root / frames[0]["file_name"])
            maps = {"v1": np.zeros((68, 120)), "v2": np.ones((68, 120))}
            views = capture03.plans((3840, 2160), maps)
            unique = {(s, x, y) for s, crops in views.values() for x, y in crops}
            with patch.object(capture03, "IMAGES", root), \
                    patch.object(capture03, "heatmap", side_effect=lambda net, image: net) as heat, \
                    patch.object(capture03, "capture", return_value=np.empty((0, 5))) as run:
                capture03.raw_pass(None, maps, frames, root)
                capture03.raw_pass(None, maps, frames, root)
            self.assertEqual(heat.call_count, 2)
            self.assertEqual(run.call_count, len(unique))
            self.assertEqual({call.args[2:] for call in run.call_args_list}, unique)
            chunks = capture03.read_npz(root / "candidates/00012.npz")
            for side, origins in views.values():
                self.assertEqual(capture03.assemble(chunks, side, origins).shape, (0, 5))

    def test_capture_filters_names_clips_frame_and_removes_invalid_boxes(self):
        det = SimpleNamespace(data={"class_name": ["car", "bus", "car", "car"]},
                              xyxy=np.array([[-10, 5, 10, 20], [3, 5, 8, 9], [10, 20, 10, 40],
                                             [88, 85, 110, 110]]),
                              confidence=np.array([.01, .95, .7, .85]))
        model = SimpleNamespace(predict=lambda im, threshold: det)
        preds = capture03.capture(model, Image.new("RGB", (120, 120)), 100, 5, 20)
        np.testing.assert_array_equal(preds, [[0, 25, 15, 40, .01], [93, 105, 115, 120, .85]])

    def test_pilot02_replay_matches_live_inference_with_duplicate_scores(self):
        # A mock float32 detector applies the requested strict floor to each crop.
        def predict(crop, threshold):
            scores = np.array([.25, .6, .6, .15, .16, .3, .9, .7], np.float32)
            classes = np.array([3, 3, 3, 3, 3, 3, 3, 4])
            boxes = np.array([[10*i, 1, 10*i+8, 9] for i in range(len(scores))], np.float32)
            boxes[5] = boxes[6]
            take = scores > np.float32(threshold)
            return SimpleNamespace(data={}, xyxy=boxes[take], class_id=classes[take],
                                   confidence=scores[take])

        model = SimpleNamespace(predict=predict)
        image = SimpleNamespace(size=(3840, 2160), crop=lambda box: box)
        for heat in [np.zeros((68, 120), np.float32), np.ones((68, 120), np.float32)]:
            with patch.object(infer, "heatmap", return_value=heat):
                live, side, origins, calls, _ = infer.detect(model, image, "net")
            view = windows03.propose("pilot02", *image.size, heat)
            self.assertEqual(view, (side, origins))
            self.assertEqual(calls, len(origins))
            chunks = {f"{side}_{x}_{y}": capture03.capture(model, image, side, x, y)
                      for x, y in origins}
            raw = capture03.assemble(chunks, side, origins)
            stages = metrics03.stages(raw, origins, side, *image.size)
            source = dict(id=1, width=image.size[0], height=image.size[1], boxes=[])
            _, result, _ = metrics03.audit("pilot02", source, {"v2": heat}, view, raw, stages, 100)
            np.testing.assert_array_equal(np.array(result["detections"])[:, :5], live)


if __name__ == "__main__":
    unittest.main()
