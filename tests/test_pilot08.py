"""Paired resolution checks use source annotation identity, including ties and empty scenes."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from benchmarks.collect import collect
from benchmarks.pilot08 import BASE, CONFIG, PERSON, Sample, _calibrate, _labels, _replay, analyze, summarize
from benchmarks.protocol import locked
from volokitin_vision.datasets.coco import Dataset, Frame, pixel_digest
from volokitin_vision.detectors import Detection, Prediction
from volokitin_vision.inference import predict


def person(score, x, side=10):
    return Detection(1, "person", score, (x, 0, x + side, side), 0, (0, 0, 100, 100))


def sample(key, group, baseline, other, *, side=10):
    box = person(1., 0, side).xyxy
    frame = Frame(Path(f"{key}.png"), key, 100, 100, ((1, box),), (key * 10,),
                  (("group_id", group),), str(key))
    return Sample(frame, {BASE: baseline, "other": other}, {BASE: 2., "other": 5.})


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        self.rows = {1: sample(1, "a", [person(.9, 0)], [person(.8, 40)]),
                     2: sample(2, "b", [person(.2, 0)], [person(.7, 0), person(.6, 40)])}

    def test_equal_totals_can_hide_a_loss_and_a_gain(self):
        report = summarize(self.rows, {10: "supported", 20: "ambiguous"})
        fixed = report["methods"]["other"]["fixed"]
        self.assertEqual((fixed["small_tp"], fixed["fp"]), (1, 2))
        self.assertEqual(fixed["small_lost"], [(1, 10)])
        self.assertEqual(fixed["small_gained"], [(2, 20)])
        self.assertEqual(fixed["small_review"]["supported"]["lost"], 1)
        self.assertEqual(fixed["small_review"]["ambiguous"]["tp"], 1)
        self.assertFalse(report["scenes"]["a"]["other"]["fixed"]["small_gained"])
        self.assertFalse(report["scenes"]["b"]["other"]["fixed"]["small_lost"])
        self.assertAlmostEqual(report["methods"][BASE]["ap_small"], 1.)

    def test_fp_budget_is_pooled_and_scene_cutoffs_are_shared(self):
        result = summarize(self.rows)
        pooled = result["methods"]["other"]["envelope"]
        self.assertEqual((pooled["score_exclusive"], pooled["small_tp"], pooled["fp"]), (.6, 1, 1))
        self.assertEqual(result["scenes"]["a"]["other"]["envelope"]["fp"], 1)
        self.assertEqual(result["scenes"]["b"]["other"]["envelope"]["score_exclusive"], .6)

    def test_tied_false_positives_do_not_get_split(self):
        self.rows[2].predictions["other"] = [person(.8, 0), person(.8, 50)]
        stats = summarize(self.rows)["methods"]["other"]["envelope"]
        self.assertEqual((stats["fp"], stats["small_tp"], stats["score_exclusive"]), (0, 0, .8))

    def test_area_1024_is_excluded_and_ap_is_undefined(self):
        large = sample(1, "a", [], [person(.98, 0, 32)], side=32)
        row = summarize({1: large})["methods"]["other"]
        self.assertIsNone(row["ap_small"])
        self.assertEqual(row["fixed"]["tp"], 1)
        self.assertEqual(row["fixed"]["small_gained"], [])

    def test_train_thresholds_transfer_without_validation_adjustment(self):
        train = {3: sample(3, "train", [], [person(.15, 70)])}
        thresholds = _calibrate(train, self.rows)
        report = summarize(self.rows, calibration=thresholds)
        self.assertEqual(report["methods"]["other"]["from_train"]["fp_per_frame"], 1.)
        self.assertEqual(report["methods"]["other"]["from_train"]["score_exclusive"], .15)
        train[3].frame = replace(train[3].frame, pixel_sha256="1")
        with self.assertRaisesRegex(ValueError, "share"):
            _calibrate(train, self.rows)
        with self.assertRaisesRegex(ValueError, "share"):
            _calibrate({3: sample(3, "a", [], [])}, self.rows)

    def test_unpaired_method_fails(self):
        del self.rows[1].predictions["other"]
        with self.assertRaisesRegex(ValueError, "paired"):
            summarize(self.rows)

    def test_p95_requires_twenty_frames_and_uses_nearest_rank(self):
        samples = {i: sample(i, "a" if i <= 16 else "b", [], []) for i in range(1, 33)}
        for i, row in samples.items():
            row.times_ms[BASE] = float(i)
        report = summarize(samples)
        self.assertEqual(report["methods"][BASE]["p95_ms"], 31.)
        self.assertEqual(report["methods"][BASE]["median_ms"], 16.5)
        self.assertIsNone(report["scenes"]["a"][BASE]["p95_ms"])

    def test_collection_to_analysis_with_duplicate_and_tamper_checks(self):
        spec = locked()[0]["diagnostic"]

        class Adapter:
            backend, version = spec["detector"], spec["version"]
            device, categories, max_detections = "cpu", (PERSON,), 300
            weights_sha256 = spec["weights_sha256"]

            def __init__(self):
                self.adapter = self

            def predict(self, path, **kwargs):
                return predict(self, path, **kwargs)

            def predict_batch(self, images, score, *, input_size):
                return [[Prediction(1, .9, (0, 0, 10, 10))] for image in images]

            def synchronize(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.new("RGB", (1100, 100))
            image.save(root / "frame.png")
            frame = replace(self.rows[1].frame, width=1100, path=root / "frame.png",
                            pixel_sha256=pixel_digest(image))
            ds = Dataset(root, (PERSON,), (), (frame,))
            out = root / "collection"
            config = json.loads(CONFIG.read_bytes())
            collect(ds, config, out, Adapter, require_groups=True)
            report = analyze([out])
            self.assertEqual(set(report["methods"]), set(config["methods"]))
            self.assertEqual(report["methods"][BASE]["fixed"]["small_tp"], 1)
            with self.assertRaisesRegex(ValueError, "Repeated"):
                analyze([out, out])
            with (out / "frames.jsonl").open("ab") as stream:
                stream.write(b" ")
            with self.assertRaises(ValueError):
                analyze([out])

    def test_review_requires_exact_ids_and_valid_statuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"

            def parse(extra):
                path.write_text("ann_id,status\n10,supported\n" + extra)
                return _labels(path, self.rows)

            self.assertEqual(parse("20,reject")[20], "reject")
            for bad in ("", "10,reject", "30,reject", "20,other"):
                with self.assertRaises(ValueError):
                    parse(bad)

    def test_replay_checks_crop_geometry_and_merged_predictions(self):
        d = asdict(person(.75, 4))
        params = dict(mode="tiled", tile_size=1024, overlap=192, batch_size=4)
        row = dict(width=100, height=100, candidates=[d], detections=[d],
                   stats=dict(windows=[d["window"]], retries=[], batch_sizes=[1], before_frame_cap=1))
        self.assertEqual(_replay(row, params), [person(.75, 4)])
        with self.assertRaisesRegex(ValueError, "Raw replay"):
            _replay(dict(row, detections=[]), params)
        with self.assertRaisesRegex(ValueError, "candidate"):
            _replay(dict(row, candidates=[dict(d, tile_id=-1)]), params)
        with self.assertRaisesRegex(ValueError, "plan"):
            _replay(dict(row, width=101), params)
        with self.assertRaisesRegex(ValueError, "plan"):
            _replay(dict(row, stats=dict(row["stats"], batch_sizes=[1, 1])), params)
        with self.assertRaisesRegex(ValueError, "tiled or whole"):
            _replay(row, dict(params, mode="native"))
