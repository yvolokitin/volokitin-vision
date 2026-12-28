"""Paired CPU checks using only synthetic images and scripted predictions."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from tools import ptl_compare as pairs
from volokitin_vision.detectors import Detection
from volokitin_vision.export import Result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def box(x=0, w=24, h=24, score=0.9, category=1):
    return Detection(category, str(category), score, (x, 2, x + w, 2 + h), 0, (0, 0, 65, 37))


class MatchingTests(unittest.TestCase):
    def test_inclusive_iou_and_class(self):
        # Two 24-wide boxes separated by 8 overlap by 16 out of 32.
        original = [box()]
        for candidate, matched in (
            (box(x=8), 1),
            (box(x=8.01), 0),
            (box(category=2), 0),
        ):
            with self.subTest(candidate=candidate):
                stats = pairs.stability(original, [candidate])
                self.assertEqual(stats["matched"], matched)
                self.assertEqual(stats["matched_20_30"], matched)

    def test_both_original_sides_and_exact_limits(self):
        for w, h, expected in ((20, 30, 1), (30, 20, 1), (19.9, 20, 0), (20, 30.1, 0)):
            with self.subTest(w=w, h=h):
                stats = pairs.stability([box(w=w, h=h)], [box()])
                self.assertEqual(stats["matched"], 1)
                self.assertEqual(stats["clean_20_30"], expected)
                self.assertEqual(stats["matched_20_30"], expected)

    def test_highest_clean_score_gets_only_match(self):
        clean = [box(w=31, score=0.8), box(score=0.9)]
        self.assertEqual(
            pairs.stability(clean, [box()]),
            {"clean": 2, "changed": 1, "matched": 1, "clean_20_30": 1, "matched_20_30": 1},
        )
        self.assertEqual(pairs.stability([], [box()])["matched"], 0)
        self.assertEqual(pairs.stability(clean, [])["matched"], 0)

    def test_highest_overlap_leaves_shared_candidate_for_second_box(self):
        clean = [box(), box(x=10, score=0.8)]
        changed = [box(x=5), box(score=0.5)]
        self.assertEqual(pairs.stability(clean, changed)["matched"], 2)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.photo = self.folder / "a.png"
        self.image = Image.new("RGB", (65, 37), "black")
        self.image.paste("red", (7, 5, 28, 27))
        self.image.save(self.photo)
        self.state = {"plan": {"images": [sha(self.photo)]}}
        self.calls = []
        self.drift = None
        self.model = Mock()
        self.model.predict.side_effect = self.predict

    def predict(self, photo, *, mode, batch_size, score, tile_size=None, overlap=None):
        self.assertEqual((score, batch_size), (0.25, 1))
        method, views = {
            ("whole", None, None): ("whole", 1),
            ("tiled", 640, 256): ("tile640", 3),
            ("tiled", 448, 192): ("tile448", 5),
        }[mode, tile_size, overlap]
        changed = photo.tobytes() != self.image.tobytes()
        self.calls.append((method, changed))
        # Keep coordinates and counts unchanged on drift. Only a score differs.
        detections = [box(x=views, score=0.89 if self.drift == (method, changed) else 0.9)]
        if not changed:
            detections.append(box(x=10, category=2))
        return Result(
            "fixture", "1", "cpu", *photo.size, detections,
            {"windows": [None] * views}, [], photo,
        )

    def test_reproducible_perturbations_preserve_frame(self):
        original = self.image.tobytes()
        outputs = set()
        for condition in ("contrast50", "blur2", "jpeg40"):
            altered = pairs.change(self.image, condition)
            self.assertEqual((altered.size, altered.mode), ((65, 37), "RGB"))
            self.assertEqual(altered.tobytes(), pairs.change(self.image, condition).tobytes())
            outputs.add(altered.tobytes())
        self.assertEqual(len(outputs), 3)
        self.assertNotIn(original, outputs)
        self.assertEqual(original, self.image.tobytes())
        with self.assertRaises(ValueError):
            pairs.change(self.image, "invalid")

    def test_rotation_and_reversal_preserve_clean_and_changed_roles(self):
        first = pairs.compare(self.model, self.photo, 1, self.state)
        self.assertEqual(first["size"], [65, 37])
        self.assertFalse(first["changed_first"])
        self.assertEqual(
            self.calls,
            [(m, changed) for m in ("whole", "tile640", "tile448") for changed in (False, True)],
        )
        for cycle, condition in ((2, "blur2"), (3, "jpeg40")):
            row = pairs.compare(self.model, self.photo, cycle, self.state)
            self.assertEqual(row["condition"], condition)
        self.calls.clear()
        restored = json.loads(json.dumps(self.state))
        again = pairs.compare(self.model, self.photo, 4, restored)
        self.assertTrue(again["changed_first"])
        self.assertEqual(again["repetitions"], 2)
        self.assertEqual(restored["pairs"]["0/contrast50"], again)
        self.assertEqual(len(restored["pairs"]), 3)
        self.assertEqual(
            self.calls,
            [(m, changed) for m in ("tile640", "tile448", "whole") for changed in (True, False)],
        )
        for name, views in (("whole", 1), ("tile640", 3), ("tile448", 5)):
            record = again["methods"][name]
            self.assertEqual((record["clean"], record["changed"], record["matched"]), (2, 1, 1))
            self.assertNotEqual(record["base"]["sha256"], record["trial"]["sha256"])
            for role in ("base", "trial"):
                self.assertEqual(record[role]["views"], views)
                self.assertEqual(record[role]["sha256"], first["methods"][name][role]["sha256"])

    def test_folder_order_and_changed_membership(self):
        second = self.folder / "b.PNG"
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise when opening the photo.
        self.image.save(second, exif=exif)
        self.image = self.image.transpose(Image.Transpose.ROTATE_270)
        self.state["plan"]["images"].append(sha(second))
        self.assertEqual(pairs.inputs(self.folder), [self.photo, second])
        row = pairs.compare(self.model, self.folder, 2, self.state)
        self.assertEqual(
            (row["image_index"], row["condition"], row["size"]), (1, "contrast50", [37, 65])
        )
        self.assertEqual(row["methods"]["whole"]["clean"], 2)
        second.unlink()
        self.model.predict.reset_mock()
        with self.assertRaises(ValueError):
            pairs.compare(self.model, self.folder, 3, self.state)
        self.model.predict.assert_not_called()

    def test_validate_folder_size_file_extension_and_links(self):
        empty = self.folder / "empty"
        empty.mkdir()
        wrong = self.folder / "a.bmp"
        self.image.save(wrong)
        for path in (empty, wrong, self.folder / "missing.png"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                pairs.inputs(path)
        # A Windows account may not have permission to create actual symlinks.
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaises(ValueError):
            pairs.inputs(self.photo)
        for index in range(31):
            self.image.save(self.folder / f"{index}.png")
        self.assertEqual(len(pairs.inputs(self.folder)), 32)
        self.image.save(self.folder / "extra.png")
        with self.assertRaises(ValueError):
            pairs.inputs(self.folder)

    def test_wrong_bytes_with_valid_extension(self):
        self.image.save(self.photo, format="BMP")
        self.state["plan"]["images"] = [sha(self.photo)]
        with self.assertRaises(ValueError):
            pairs.compare(self.model, self.photo, 1, self.state)
        self.model.predict.assert_not_called()

    def test_changed_input_fails_before_first_prediction(self):
        self.image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(self.photo)
        with self.assertRaises(ValueError):
            pairs.compare(self.model, self.photo, 1, self.state)
        self.model.predict.assert_not_called()
        self.assertNotIn("pairs", self.state)

    def test_sixth_prediction_failure_leaves_no_partial_row(self):
        def interrupted(*args, **kwargs):
            if self.model.predict.call_count == 6:
                raise RuntimeError("interrupted")
            return self.predict(*args, **kwargs)

        self.model.predict.side_effect = interrupted
        previous = json.loads(json.dumps(self.state))
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            pairs.compare(self.model, self.photo, 1, self.state)
        self.assertEqual(self.state, previous)

    def test_clean_drift_between_different_perturbations(self):
        pairs.compare(self.model, self.photo, 1, self.state)
        previous = json.loads(json.dumps(self.state))
        self.drift = ("whole", False)
        with self.assertRaisesRegex(ValueError, "drift"):
            pairs.compare(self.model, self.photo, 2, self.state)
        self.assertEqual(self.state, previous)

    def test_drift_in_last_method_does_not_replace_complete_pair(self):
        for cycle in range(1, 4):
            pairs.compare(self.model, self.photo, cycle, self.state)
        previous = json.loads(json.dumps(self.state))
        for changed in (True, False):
            with self.subTest(changed=changed):
                self.drift = ("whole", changed)
                with self.assertRaisesRegex(ValueError, "drift"):
                    pairs.compare(self.model, self.photo, 4, self.state)
                self.assertEqual(self.state, previous)


if __name__ == "__main__":
    unittest.main()
