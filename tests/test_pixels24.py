from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Requires PyTorch and torchvision")
class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from benchmarks import pixels24, transfer25, vote_adapter, votes22
        cls.p, cls.t, cls.adapter, cls.votes = pixels24, transfer25, vote_adapter, votes22
        cls.pt = torch
        cls.old = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.pt.set_num_threads(cls.old)

    def test_patch_centres_and_border_replication(self):
        im = np.arange(32*32*3, dtype=np.uint8).reshape((32, 32, 3))
        rows = np.array([[4, 4, 20, 20, .5], [0, 0, 16, 16, .6]], dtype=float)
        x, attrs = self.p.patches(im, rows)
        np.testing.assert_equal(x[0].numpy(), im[:24, :24])
        np.testing.assert_equal(x[1, 0, 0].numpy(), im[0, 0])
        np.testing.assert_equal(x[1, 4, 4].numpy(), im[0, 0])
        self.assertAlmostEqual(attrs[0, 0].item(), 0.)
        rows[0, 2] = 4
        with self.assertRaises(ValueError):
            self.p.patches(im, rows)

    def test_identical_draw_and_restoration(self):
        rows = np.array([[4., 4, 20, 20, .5], [0, 0, 16, 16, .6]])
        image = np.full((32, 32, 3), 80, np.uint8)
        x, attrs = self.p.patches(image, rows)
        truth = self.pt.ones((2, 6))
        control, a = self.p.fit((x, attrs, truth), "low", 1, 2)
        model, b = self.p.fit((x, attrs, truth), "detail", 1, 2)
        self.assertEqual(a["parameters"], b["parameters"])
        self.assertEqual(a["batches_sha256"], b["batches_sha256"])
        with self.assertRaises(ValueError):
            self.p.refine(rows, (x, attrs), (32, 32), control)
        forecast, indices = self.p.refine(rows, (x, attrs), (32, 32), model.eval())
        self.assertTrue(np.all(forecast[:-1, 4] >= forecast[1:, 4]))
        self.assertEqual(sorted(indices), [0, 1])

    def test_empty_frame_and_coordinate_projection(self):
        empty = self.t.resolve([np.empty((0, 7))], [(0, 0, 65, 77)], {})
        self.assertEqual(empty, dict(whole=[], nms=[], weighted=[]))
        rows = np.array([[1., 2, 12, 14, .9, 0, 0]])
        out = self.t.resolve([rows], [(31, 40, 100, 53)], {})
        self.assertEqual(out["whole"][0].xyxy, (32., 42., 43., 53.))
        rows[0, 1] = np.nan
        with self.assertRaises(ValueError):
            self.t.resolve([rows], [(31, 40, 100, 53)], {})

    def test_experimental_adapter_uses_head_and_preserves_input(self):
        from volokitin_vision import Model
        from volokitin_vision.detectors import Prediction
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root/"cross-42.pt"
        model = self.votes.VoteNet(True)
        self.pt.save(model.state_dict(), path)
        meta = dict(seed=42, steps=3000, cross=True, checkpoint=self.votes.sha(path), manifest="input")
        path.with_suffix(".json").write_text(json.dumps(meta))
        active = self.adapter.load_head(path)
        dummy = SimpleNamespace(device="cpu", synchronize=lambda: None,
                                weights_sha256=self.t.baselines18.WEIGHTS["rf"])
        seen = []

        def predict(images, score, *, input_size):
            seen.append((len(images), input_size))
            return [[Prediction(1, .9, (3, 5, 11, 12)), Prediction(2, .95, (1, 2, 5, 6))] for im in images]
        dummy.predict_batch = predict
        detector = Model(self.adapter.VoteDetector(dummy, active))
        pixels = Image.new("RGB", (81, 60), "white")
        detections = detector.predict(pixels)
        self.assertEqual(seen, [(5, 640)])
        self.assertTrue(detections.detections)
        self.assertTrue(all(d.name == "person" for d in detections.detections))
        self.assertEqual(detections.stats["vote_weights"], meta["checkpoint"])
        self.assertEqual(detector.predict(pixels, score=1.).detections, [])
        self.assertEqual(pixels.getpixel((0, 0)), (255, 255, 255))
        output = root/"head.vvpt"
        self.adapter.pack(path, output)
        with self.assertRaises(FileExistsError):
            self.adapter.pack(path, output)
        path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.adapter.load_head(path)
        head = self.adapter.load_head(output)
        adaptive = Model(self.adapter.VoteDetector(dummy, head, adaptive=True)).predict(pixels)
        self.assertEqual(seen[-2:], [(1, 640), (4, 640)])
        self.assertEqual(adaptive.detections, detections.detections)
        self.assertEqual(adaptive.stats["rf_inputs"], 5)

    def test_vote_weights_are_strict_and_self_contained(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))/"head.vvpt"
        original = self.votes.VoteNet(True).state_dict()
        payload = dict(format=self.adapter.FORMAT, seed=42, base=self.t.baselines18.WEIGHTS["rf"], state=original)
        self.pt.save(payload, path)
        previous = self.pt.get_default_dtype()
        try:
            self.pt.set_default_dtype(self.pt.float64)
            head, _ = self.adapter.load_head(path)
            a = np.array([[1., 1, 10, 10, .8, 0, 0]])
            result = self.votes.refine(self.votes.features(a, (100, 100)), (100, 100), head)
            self.assertEqual(len(result), 1)
        finally:
            self.pt.set_default_dtype(previous)
        key = next(iter(original))
        for invalid in [original[key].long(), original[key][0], original[key]*float("nan")]:
            payload["state"] = {**original, key: invalid}
            self.pt.save(payload, path)
            with self.assertRaises(ValueError):
                self.adapter.load_head(path)
        path.write_bytes(bytes.fromhex("80024d"))
        with self.assertRaises(ValueError):
            self.adapter.load_head(path)

    def test_visdrone_inference_keeps_human_categories_distinct(self):
        from volokitin_vision import Model
        model = self.votes.VoteNet(True).eval()
        head = (model, {"seed": 42, "cross": True, "checkpoint": "test"})
        scores = [.95, .75] + [0.]*298

        def raw(crops):
            self.assertEqual(len(crops), 5)
            yield [0, 1]+[0]*298, [[2, 1, 9, 8]]*300, scores
            for _ in range(4):
                yield [0]*300, [[2, 1, 9, 8]]*300, [0.]*300

        base = SimpleNamespace(weights_sha256=self.adapter.VIS_WEIGHTS, device="cpu",
                               version="test", synchronize=lambda: None, raw=raw)
        detector = Model(self.adapter.VisDroneVotes(base, head))
        im = Image.new("RGB", (81, 60))
        result = detector.predict(im)
        self.assertEqual([(v.category_id, v.name) for v in result.detections],
                         [(1, "pedestrian"), (2, "people")])
        self.assertEqual(len(detector.predict(im, classes=["people"]).detections), 1)
        self.assertEqual(result.stats["h2_inputs"], 5)
        scores[:2] = [0., 0.]
        self.assertEqual(detector.predict(im).detections, [])
        base.weights_sha256 = "wrong"
        with self.assertRaises(ValueError):
            self.adapter.VisDroneVotes(base, head)
