"""Pilot 30 selector fixtures and the one-result-per-window contract."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from PIL import Image

from benchmarks import routes30 as r
from volokitin_vision.detectors import Category, Detection, Prediction


def signal(n=15, proposals=()):
    return dict(proposals=list(proposals), texture=[0]*n)


class Policies(unittest.TestCase):
    def test_budget_and_order_even_without_hints(self):
        for size, n, k in [((7680, 4320), 45, 12), ((3840, 2160), 15, 4), ((64, 32), 1, 1)]:
            for method in r.ROUTES:
                chosen = r.choose(method, *size, 17, signal(n))
                self.assertEqual(len(chosen), {"dense": n, "sparse": 0}.get(method, k))
                self.assertEqual(chosen, sorted(set(chosen)))
                self.assertTrue(set(chosen) <= set(range(n)))
                self.assertEqual(chosen, r.choose(method, *size, 17, signal(n)))

    def test_spatial_exploration_and_texture(self):
        data = signal()
        data["texture"][7] = 100
        def select(method):
            return r.choose(method, 3840, 2160, 7, data)
        self.assertEqual(select("focus"), [0, 2, 11, 14])
        self.assertEqual(select("uniform"), select("focus"))
        self.assertEqual(select("reserve"), [0, 2, 7, 14])
        self.assertIn(7, select("scout"))
        data["proposals"] = [[3, .5, 3410, 1720, 3415, 1728]]
        self.assertEqual(select("evidence"), [8, 9, 13, 14])
        self.assertEqual(select("person"), [0, 2, 4, 10])
        self.assertEqual(select("random"), [2, 4, 8, 11])

    def test_sparse_quantization_and_strict_threshold(self):
        def mask(score, right):
            return r.choose("sparse", 3840, 2160, 1, signal(proposals=[[1, score, 920, 920, right, 940]]))
        self.assertEqual(mask(.25, 940), [])
        self.assertEqual(mask(.26, 927), [])
        self.assertEqual(mask(.26, 928), [0, 1, 5, 6])

    def test_texture_normalization(self):
        image = Image.new("L", (2, 2))
        image.putdata([0, 255, 255, 0])
        self.assertEqual(r.texture(image), [1_000_000])
        image.putdata([0, 255, 0, 255])
        self.assertEqual(r.texture(image), [500_000])
        self.assertEqual(r.texture(Image.new("RGB", (1, 1))), [0])

    def test_reject_invalid_signal(self):
        for data in [signal(14), signal(proposals=[[1, .05, 0, 0, 1, 1]]),
                     signal(proposals=[[1, float("nan"), 0, 0, 1, 1]]),
                     signal(proposals=[[1, .4, 0, 0, 1, 2161]]),
                     signal(proposals=[[0, .4, 0, 0, 1, 1]]),
                     dict(signal(), labels=[])]:
            with self.assertRaises(ValueError):
                r.choose("reserve", 3840, 2160, 1, data)


class Detector:
    device = "cpu"
    weights_sha256 = "synthetic"
    categories = [Category(1, "person", 0), Category(3, "car", 1)]

    def __init__(self, last, drop=False):
        self.counter = 0
        self.last = last
        self.drop = drop

    def synchronize(self):
        pass

    def predict_batch(self, images, score, *, input_size):
        result = []
        for image in images:
            boxes = []
            if self.counter == self.last:
                boxes = [Prediction(index, .9, (970, 970, 1026, 1026)) for index in (0, 1)]
            result.append(boxes)
            self.counter += 1
        return result[:-1] if self.drop and self.counter > 1 else result


@unittest.skipUnless(find_spec("torch"), "Needs torch for the live benchmark")
class Routing(unittest.TestCase):
    def test_last_window_and_empty_preview(self):
        from benchmarks.pilot30 import routed
        image = Image.new("RGB", (3840, 2160))
        result = routed(image, Detector(15), "dense", 1)
        self.assertEqual(result["stats"]["batch_sizes"], [1, 4, 4, 4, 3])
        det, = result["detections"]
        self.assertEqual(det["xyxy"], (3786, 2106, 3840, 2160))
        self.assertEqual((det["tile_id"], det["category_id"]), (15, 1))
        empty = routed(image, Detector(15), "sparse", 1)
        self.assertEqual(empty["stats"]["batch_sizes"], [1])
        self.assertEqual(empty["detections"], [])
        with self.assertRaises(ValueError):
            routed(image, Detector(15, drop=True), "dense", 1)

    def test_shared_proposal_is_not_unique_matching(self):
        from benchmarks.replay30 import diagnostic
        truth = SimpleNamespace(boxes=[(1, (0, 0, 20, 20)), (1, (1, 0, 21, 20)), (1, (0, 0, 32, 32))])
        det = Detection(1, "person", .1, (0, 0, 20, 20), 1, (0, 0, 21, 20))
        counts = diagnostic(truth, [(0, 0, 10.5, 20)], [], [det], [])
        self.assertEqual((counts["small"], counts["centers"], counts["before"], counts["lost"]), (2, 1, 2, 2))

    def test_decisions_are_separate_and_require_a_strict_gain(self):
        from benchmarks.pilot30 import METHODS, decision, memory_limit
        quality = {m: dict(ap=.2, ap_small=.1, matched=dict(small_tp=7)) for m in METHODS}
        timing = {m: dict(p95=4) for m in METHODS}
        peaks = memory_limit({m: [3, 5] for m in METHODS})
        quality["reserve"]["ap_small"] = .15
        quality["whole2048"]["ap_small"] = .15
        verdict = decision(quality, timing, peaks)
        self.assertTrue(verdict["cuda_gate"])
        self.assertFalse(verdict["deployment_gate"])
        quality["random"]["ap_small"] = .15
        self.assertFalse(decision(quality, timing, peaks)["cuda_gate"])
        self.assertIsNone(decision(quality, timing, dict.fromkeys(METHODS))["cuda_gate"])
        with self.assertRaises(ValueError):
            memory_limit({"a": [1], "b": [None]})
