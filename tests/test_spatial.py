"""Source-pixel supervision, native inference and the multiclass checkpoint path."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors import Category


@unittest.skipUnless(find_spec("torch"), "Install the detail extra")
class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from volokitin_vision.detectors import spatial, spatial_net
        cls.torch, cls.vv, cls.net = torch, spatial, spatial_net
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous)

    def test_mask_and_overlapping_class_centers(self):
        target = self.net.encode([(0, (48, 48, 64, 64)), (1, (52, 52, 60, 60))],
                                 [(40, 40, 90, 90)], 192, 2, 40)
        self.assertEqual(target[-1, 0, 0], 0)
        self.assertEqual(target[-1, 11, 12], 0)
        self.assertEqual(target[-1, 25, 30], 1)
        self.assertEqual((target[:2] == 1).sum(), 2)
        for k, j, i in zip(*np.where(target[:2] == 1), strict=True):
            self.assertEqual(target[-1, j, i], 1)
            self.assertEqual((i+.5+target[2, j, i])*4, 56.)
            self.assertEqual((j+.5+target[3, j, i])*4, 56.)
        with self.assertRaises(ValueError):
            self.net.encode([(2, (0, 0, 2, 2))], [], 192, 2, 40)

    def test_padding_and_non_multiple_sizes(self):
        rgb = np.zeros((385, 769, 3), dtype=np.uint8)
        parts = list(self.vv.blocks(rgb))
        self.assertEqual(len(parts), 6)
        self.assertEqual(parts[-1][0], (768, 384, 1, 1))
        m = self.net.HALO
        self.assertEqual(int(parts[-1][1][m, m, 0]), 0)
        self.assertEqual(int(parts[-1][1][m, m+1, 0]), 128)
        n = parts[0][1].shape[0]//4
        scores = self.torch.full((1, 2, n, n), -10.)
        scores[0, 1, m//4, m//4+1] = 100
        scores[0, 0, m//4, m//4] = 4
        sizes = self.torch.zeros((1, 4, n, n))
        values = self.net.decode((scores, sizes), [(1, 1)])
        self.assertEqual(values.shape, (1, 100, 6))
        self.assertEqual(values[0, 0, 0].item(), 0)
        self.assertEqual(values[0, 0, 2:].tolist(), [2., 2., 16., 24.])
        self.assertLess(float(values[0, 1:, 1].max()), .001)

    def test_sample_extents_and_continuation_by_name(self):
        x = np.zeros((61, 93, 3), np.uint8)
        im, t = self.vv.crop(x, [(1, (3, 5, 90, 60))], [], random.Random(12), 2)
        self.assertEqual(im.shape, (192, 192, 3))
        self.assertEqual((t[1] == 1).sum(), 1)
        self.assertLess(t[-1].sum(), 1000)
        a = (Category(0, "cat", 0), Category(11, "dog", 1))
        b = (Category(1, "dog", 0), Category(12, "eel", 1))
        src = self.vv.initialize(a, 91)
        model = self.vv.initialize(b, 17, source=(src, a))
        self.assertTrue(self.torch.equal(model.classifier[1].weight[0], src.classifier[1].weight[1]))
        self.assertFalse(self.torch.equal(model.classifier[1].weight[1], src.classifier[1].weight[1]))
        self.assertNotEqual(model.appearance[0].weight.data_ptr(), src.appearance[0].weight.data_ptr())

    def test_invalid_checkpoint_and_untrained_adapter(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))/"broken.pt"
        self.torch.save({"format": self.vv.FORMAT, "categories": []}, path)
        with self.assertRaises(ValueError):
            load_model("spatial", device="cpu", checkpoint=path)
        with self.assertRaises(ValueError):
            load_model("spatial", weights=path)
        with self.assertRaises(ValueError):
            load_model("spatial", device="cpu").categories

    def test_float32_model_with_nondefault_torch_dtype(self):
        torch = self.torch
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))/"model.pt"
        categories = (Category(12, "eel", 0),)
        self.vv.save(path, self.vv.initialize(categories, 42), categories)
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        fresh = self.vv.initialize(categories, 17)
        self.assertEqual(next(fresh.parameters()).dtype, torch.float32)
        fresh(torch.zeros(1, 3, 32, 32, dtype=torch.uint8))
        restored = load_model("spatial", device="cpu", checkpoint=path)
        self.assertEqual(next(restored.adapter.model.parameters()).dtype, torch.float32)
        self.assertTrue(restored.predict(Image.new("RGB", (81, 65)), score=0.).detections)
        self.assertEqual(torch.get_default_dtype(), torch.float64)

    def test_reject_incomplete_or_silently_castable_state(self):
        torch = self.torch
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))/"model.pt"
        categories = (Category(12, "eel", 0),)
        self.vv.save(path, self.vv.initialize(categories, 42), categories)
        record = torch.load(path, weights_only=True, map_location="cpu")
        weights = record["weights"]
        key = "classifier.1.weight"
        variance = "trunk.0.1.running_var"
        counter = "trunk.0.1.num_batches_tracked"
        for field, value in ((key, weights[key].long()), (key, weights[key].flatten()),
                             (key, torch.full_like(weights[key], float("nan"))),
                             (variance, torch.full_like(weights[variance], -1.)),
                             (counter, None), (counter, torch.full_like(weights[counter], -1))):
            with self.subTest(field=field):
                changed = dict(weights)
                if value is None:
                    del changed[field]
                else:
                    changed[field] = value
                torch.save(dict(record, weights=changed), path)
                with self.assertRaises(ValueError):
                    load_model("spatial", device="cpu", checkpoint=path)
        record["categories"][0]["name"] = " eel "
        torch.save(record, path)
        with self.assertRaisesRegex(ValueError, "labels"):
            load_model("spatial", device="cpu", checkpoint=path)

    def test_truncated_checkpoint_reports_cli_error_without_traceback(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))/"truncated.pt"
        path.write_bytes(b"\x80\x02M")
        cmd = [sys.executable, "-m", "volokitin_vision.cli", "classes", "--adapter", "spatial",
               "--device", "cpu", "--checkpoint", str(path)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("checkpoint", result.stderr.lower())
        self.assertNotIn("Traceback", result.stderr)

    def test_fresh_process_and_further_training(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for split, color in (("train", "red"), ("valid", "green")):
            directory = root / split
            directory.mkdir()
            image = directory / "scene.png"
            Image.new("RGB", (81, 65), color).save(image)
            data = dict(categories=[dict(id=11, name="can"), dict(id=2, name="cup")],
                        images=[dict(id=9, file_name=image.name, width=81, height=65, group_id=split)],
                        annotations=[dict(id=i, image_id=9, category_id=c, bbox=[1, 2, 6, 14])
                                     for i, c in enumerate((2, 11), 1)])
            (directory/"_annotations.coco.json").write_text(json.dumps(data))
        train = load_model("spatial", device="cpu")
        run = train.train(root, 1, root/"fit", batch_size=3, require_groups=True)
        expected = run.model.predict(image, score=0.)
        for options in ({"batch_size": 1}, {"iou": .1}):
            with self.assertRaisesRegex(ValueError, "Native detector"):
                run.model.predict(image, **options)
        cmd = [sys.executable, "-m", "volokitin_vision.cli", "predict", str(image), "--mode", "native",
               "--adapter", "spatial", "--device", "cpu", "--checkpoint", str(run.checkpoint), "--score", "0"]
        # Match setUpClass in fresh interpreters. CPU reductions can round
        # differently when training with a different number of threads.
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        result = json.loads(subprocess.check_output(cmd, env=env))
        self.assertEqual(result["stats"]["spatial_stride"], 4)
        self.assertTrue(result["detections"])
        self.assertEqual({d["category_id"] for d in result["detections"]}, {2, 11})
        self.assertEqual(result["detections"], json.loads(json.dumps(expected.to_dict()))["detections"])
        before = self.vv.digest(run.checkpoint)
        continued = run.model.train(root, 1, root/"fit2", lr=.001, require_groups=True)
        self.assertEqual(json.loads(continued.report.read_text())["parent_sha256"], before)
        self.assertEqual(self.vv.digest(run.checkpoint), before)
        self.assertNotEqual(self.vv.digest(continued.checkpoint), before)
        self.assertEqual(run.model.predict(image, score=0.).detections, expected.detections)
        cli = [sys.executable, "-m", "volokitin_vision.cli", "train", "--dataset", str(root),
               "--adapter", "spatial", "--device", "cpu", "--checkpoint", str(run.checkpoint),
               "--output-dir", str(root/"fit3"), "--lr", ".001", "--require-groups"]
        replay = json.loads(subprocess.check_output(cli, env=env))
        self.assertEqual(json.loads(Path(replay["report"]).read_bytes())["parent_sha256"], before)
        reloaded = load_model("spatial", device="cpu", checkpoint=replay["checkpoint"])
        self.assertEqual(reloaded.predict(image, score=0.).detections,
                         continued.model.predict(image, score=0.).detections)
