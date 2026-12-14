"""RF Pilot 31 schedule, paired grids, assignment evidence and private resume format."""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from benchmarks import rf31 as rf
from volokitin_vision.datasets.coco import Frame, pixel_digest
from volokitin_vision.detectors import Category, Detection, Prediction


def box(x, y, width, height, score=.5, tile=0):
    return Detection(1, "person", score, (x, y, x+width, y+height), tile, (0, 0, 1024, 1024))


class Backend:
    categories = (Category(1, "person", 1), Category(2, "car", 3))

    def predict_batch(self, images, score, *, input_size):
        if score != 0. or input_size != 1024 or len(images) > 4:
            raise AssertionError("Unexpected model inputs")
        result = [Prediction(1, .7, (-3., 1., 8., 7.)), Prediction(3, .9, (0., 0., 5., 8.)),
                  Prediction(1, 0., (3., 4., 5., 6.))]
        return [result for _ in images]


class RFSchedule(unittest.TestCase):
    def test_schedule_and_paired_grids(self):
        plan = rf.jobs()
        self.assertEqual(len(plan), 9)
        self.assertEqual(plan, json.loads(json.dumps(plan)))
        for size in [(3840, 2160), (7680, 4320)]:
            for n in (1024, 512):
                self.assertEqual(rf._windows(size, plan[f"rf-native-{n}"]),
                                 rf._windows(size, plan[f"rf-down1280-{n}"]))
            for label, totals in [(1024, [15, 45]), (768, [24, 91]), (512, [45, 209]), (384, [91, 350])]:
                wins, details = rf._windows(size, plan[f"rf-native-{label}"])
                self.assertEqual(len(wins), totals[int(size[0] == 7680)])
                self.assertEqual(wins[-1][2:], size)
                self.assertFalse(details)
        for arg in [dict(spec={}, limit=None), dict(spec=plan["rf-native-1024"], limit=0)]:
            with self.assertRaises(ValueError):
                rf.run(**arg, weights=None, data=None, work=None, device="cpu")

    def test_route_and_hint_threshold(self):
        size = 3840, 2160
        coarse, detail = rf._windows(size, rf.jobs()["rf-dual-full"])
        self.assertEqual((len(coarse), len(detail)), (15, 45))
        baseline = rf._route(size, "uniform", detail, [])
        self.assertEqual(len(baseline), 12)
        self.assertEqual(rf._route(size, "full", detail, []), list(range(45)))
        self.assertEqual(rf._route(size, "focus", detail, []), baseline)
        miss = next(i for i in range(len(detail)) if i not in baseline)
        x, y = detail[miss][:2]
        weak = box(x+250, y+250, 6, 8, .05)
        strong = box(x+250, y+250, 6, 8, .5)
        self.assertEqual(rf._route(size, "focus", detail, [weak]), baseline)
        chosen = rf._route(size, "focus", detail, [strong])
        self.assertIn(miss, chosen)
        self.assertEqual(len(chosen), 12)
        self.assertEqual(sorted(set(chosen)), chosen)
        self.assertEqual(rf._route(size, "uniform", detail, [strong]), baseline)

    def test_batches_projection_and_contract(self):
        image = Image.new("RGB", (580, 512))
        windows = [(0, 0, 512, 512), (68, 0, 580, 512)]
        got = rf._detect(Backend(), image, windows, [1], 3)
        self.assertEqual(got, [Detection(1, "person", .7, (68, 1., 76., 7.), 4, windows[1])])
        for bad in [[], [[], []], [[Prediction(1, float("nan"), (0., 0., 1., 2.))]],
                    [[Prediction(3, .3, (0., 0., 1., 2.))]*301]]:
            with patch.object(Backend, "predict_batch", return_value=bad), self.assertRaises(ValueError):
                rf._detect(Backend(), image, windows, [0])

    def test_budget_protects_large_boxes(self):
        protected = box(0, 0, 32, 32, .001)
        competing = box(1, 1, 30, 30, .99)
        ignored = box(60, 60, 40, 40, .9)
        original = box(95, 55, 2, 2, .5)
        replacement = box(95, 55, 2, 2, .8)
        points = [box(i, 150, 1, 1, .7) for i in range(500)]
        merged, kept = rf._refine([original, protected], points+[competing, ignored, replacement])
        self.assertEqual((len(merged), len(kept)), (502, 500))
        self.assertEqual(kept[0], replacement)
        self.assertEqual(kept[-1], protected)
        self.assertNotIn(original, merged)
        self.assertNotIn(competing, merged)
        self.assertNotIn(ignored, merged)

    def test_proposal_geometry_rank_ties_and_no_gt(self):
        one = SimpleNamespace(boxes=[(1, (0., 0., 8., 8.)), (1, (100., 100., 110., 110.))])
        evidence = []
        rows = [box(40, 30, 9, 8, .9), box(0, 0, 8, 4, .25, 1),
                box(0, 0, 4, 8, .25, 2), box(0, 0, 8, 8, .1, 2)]
        self.assertEqual(rf._coverage(one, rows, evidence), [True, False])
        self.assertEqual(evidence, [[10000, 250000, 2, 2], [0, 0, 0, 0]])
        self.assertEqual(rf._coverage(one, []), [False, False])
        self.assertEqual(rf._mask([]), "")
        self.assertEqual(rf._mask([True, False, True]), "05")
        self.assertEqual(rf._coverage(SimpleNamespace(boxes=[]), rows), [])

    def test_cache_integrity(self):
        rows = [box(10, 10, 7, 6)]
        payload = rf._pack(b"id", rows)
        windows = [rows[0].window]
        self.assertEqual(rf._unpack(b"id", payload, windows), rows)
        for broken in [payload[:-1], payload+b"x", rf._pack(b"wrong", rows),
                       rf._pack(b"id", [box(4, 3, 5, 6, tile=1)]),
                       rf._pack(b"id", [box(10, 10, 2048, 7)])]:
            with self.assertRaises(ValueError):
                rf._unpack(b"id", broken, windows)

    def test_dual_resume_and_recompute(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            rgb = Image.new("RGB", (1152, 768))
            image = folder/"sample.png"
            rgb.save(image)
            frame = Frame(image, 1, *rgb.size, ((1, (0, 1, 8, 7)),), (11,), (), pixel_digest(rgb))
            args = (Backend(), rf.jobs()["rf-dual-focus"], [frame], folder, "uav")
            original, meta = rf._domain(*args)
            self.assertEqual(meta["coverage"]["tiny"]["raw"], 1)
            self.assertEqual(meta["masks"]["raw"], "01")
            self.assertEqual(meta["counts"][0][1:3], [2, 2])
            with patch.object(rf, "_detect", side_effect=AssertionError):
                self.assertEqual(rf._domain(*args), (original, meta))
            (folder/"uav-1.bin").write_bytes(b"interrupted")
            self.assertEqual(rf._domain(*args), (original, meta))

    def test_validate_report_against_transmitted_boxes(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            rgb = Image.new("RGB", (1024, 1024))
            image = folder/"sample.png"
            rgb.save(image)
            frame = Frame(image, 1, *rgb.size, ((1, (0, 0, 8, 8)),), (11,), (), pixel_digest(rgb))
            datasets = {"uav": SimpleNamespace(valid=(frame,))}
            backend = Backend()
            backend.device, backend.weights_sha256 = "cpu", "test"
            # At full precision the sole proposal misses. Transmission rounds
            # up to width 4, exactly IoU 0.50. Both facts must survive replay.
            backend.predict_batch = lambda images, *a, **k: [[Prediction(1, .6, (0, 0, 3.9999, 8))]]
            spec = rf.jobs()["rf-native-1024"]
            with (patch.object(rf, "_model", return_value=backend), patch.object(rf, "version", return_value="1"),
                  patch.object(rf.baselines18, "COHORTS", ["uav"]),
                  patch.object(rf.baselines18, "dataset", return_value=datasets["uav"])):
                pred, report = rf.run(spec, data=None, weights=None, device="cpu", work=folder)
            boxes = rf.evidence31.unpack(datasets, rf.evidence31.pack(datasets, pred))
            masks = report["domains"]["uav"]["masks"]
            self.assertEqual((masks["kept"], masks["returned"]), ("00", "01"))
            rf.validate_report(spec, report, datasets, boxes)
            with self.assertRaises(ValueError):
                rf.validate_report(spec, report, datasets, pred)
            for key, value in [("counts", [[1, 0, 0, 1, 1, 1]]), ("coverage", {}), ("masks", {}),
                               ("raw_evidence", [[9000, 600000, 1, 1]]), ("selected", ["0xff"])]:
                damaged = deepcopy(report)
                damaged["domains"]["uav"][key] = value
                with self.assertRaises(ValueError):
                    rf.validate_report(spec, damaged, datasets, boxes)

    @unittest.skipUnless(find_spec("torch"), "integration requires PyTorch")
    def test_paired_pixels_have_same_extent(self):
        src = Image.new("RGB", (1920, 1080), (20, 40, 80))
        src.putpixel((385, 632), (255, 255, 255))
        out = rf._reduced(src)
        self.assertEqual((out.size, out.mode), (src.size, src.mode))
        self.assertEqual(out.getpixel((0, 0)), (20, 40, 80))
        self.assertNotEqual(out.getpixel((385, 632)), (255, 255, 255))
