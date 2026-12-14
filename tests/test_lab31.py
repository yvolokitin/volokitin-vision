"""Known-answer geometry, paired inputs and interrupted learning for VV Lab."""
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from benchmarks import data17, lab31 as lab


class ScheduleTests(unittest.TestCase):
    def test_four_paired_variants_per_seed(self):
        jobs = lab.jobs()
        self.assertEqual(len(jobs), 12)
        for seed in (42, 17, 91):
            pairs = {(s["source"], s["stride"]) for s in jobs.values() if s["seed"] == seed}
            self.assertEqual(pairs, {("native", 4), ("native", 8), ("low", 4), ("low", 8)})
        visits = [f for batch in lab._schedule(range(7), 42, 14) for f, _ in batch]
        for i in range(0, 28, 7):
            self.assertEqual(sorted(visits[i:i+7]), list(range(7)))
        self.assertEqual(lab.STEPS*2, 6471*4)


@unittest.skipUnless(find_spec("torch"), "Install the detail extra")
class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def test_stride_changes_assignments_and_keeps_extent_in_source_pixels(self):
        # Centers (60, 60), (57, 57) coincide only at stride eight.
        labels = [(56, 55, 64, 65), (55, 54, 59, 60)]
        for stride, total in ((4, 2), (8, 1)):
            counts = Counter()
            output = lab._encode(labels, [(80, 80, 100, 100)], (7, 0, 190, 240), stride, counts)
            self.assertEqual(counts, {"visible": 2, "visible_tiny": 2,
                                      "assigned": total, "assigned_tiny": total})
            self.assertEqual((output[0] == 1.).sum(), total)
            self.assertEqual(output[-1, 84//stride, 84//stride], 0.)
            self.assertEqual(output[-1, 192//stride, 192//stride], 0.)
            self.assertEqual(output[-1, 40//stride, 40//stride], 1.)
            cell = 60//stride
            extent = np.exp(output[3:5, cell, cell])*[16., 24.]
            np.testing.assert_allclose(extent, [8, 10], atol=1e-5)
            np.testing.assert_allclose((output[1:3, cell, cell] + cell + .5)*stride, [60, 60])
            np.testing.assert_array_equal(output, lab._encode(reversed(labels), [(80, 80, 100, 100)],
                                                            (7, 0, 190, 240), stride, Counter()))

    def test_decode_ignores_padding_and_halo(self):
        t = self.torch
        for stride in (4, 8):
            n, m = 464//stride, 40//stride
            conf = t.full((1, 1, n, n), -10.)
            conf[0, 0, m, m] = 4
            conf[0, 0, m, m+1] = 6
            conf[0, 0, m-1, m] = 8
            geom = t.zeros((1, 4, n, n))
            geom[0, 0:2, m, m] = .5/stride - .5
            top = lab._decode((conf, geom), [(1, 1)], stride)[0]
            self.assertAlmostEqual(top[0, 0].item(), .98201379, places=6)
            self.assertEqual(top[0, 1:].tolist(), [.5, .5, 16., 24.])
            self.assertEqual(top[1:, 0].sum().item(), 0.)
            geom[0, 2, m, m] = float("nan")
            with self.assertRaises(ValueError):
                lab._decode((conf, geom), [(1, 1)], stride)

    def test_resolution_control_removes_high_frequency_signal(self):
        pattern = (self.torch.arange(8).repeat(8, 1) % 2).float()[None, None]
        native = lab._forward(lambda x: x, pattern, {"source": "native"})
        low = lab._forward(lambda x: x, pattern, {"source": "low"})
        self.assertTrue(self.torch.equal(pattern, native))
        self.assertTrue((low == .5).all())
        models = [lab._model(spec) for spec in list(lab.jobs().values())[:4]]
        self.assertEqual(len({lab._tensor_hash(m) for m in models}), 1)

    def test_tensor_only_round_trip_and_rejection(self):
        torch = self.torch
        spec = lab.jobs()["lab-native-4-42"]
        model = lab._model(spec)
        model.appearance[1].num_batches_tracked.fill_(lab.STEPS)
        digest = lab._tensor_hash(model)
        raw = lab.encode_weights(model)
        self.assertEqual(len(raw), 261_560)
        with patch.object(torch, "load", side_effect=AssertionError):
            restored = lab.decode_weights(raw, spec, digest)
        self.assertFalse(restored.training)
        self.assertEqual(raw, lab.encode_weights(restored))
        with self.assertRaisesRegex(ValueError, "length"):
            lab.decode_weights(raw[:-4], spec, digest)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            lab.decode_weights(raw, spec, "0"*64)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            lab.decode_weights(np.array([np.inf], dtype="<f4").tobytes()+raw[4:], spec, digest)
        offset = 0
        for key, tensor in model.state_dict().items():
            if key.endswith("num_batches_tracked"):
                break
            offset += tensor.numel()
        arr = np.frombuffer(raw, dtype="<f4").copy()
        for invalid in (-1, 0.125, lab.STEPS+1):
            arr[offset] = invalid
            with self.assertRaisesRegex(ValueError, "batch count"):
                lab.decode_weights(arr.tobytes(), spec, digest)

    @staticmethod
    def _frames(folder):
        source = folder/"VisDrone2019-DET-train"
        for name in ("images", "annotations"):
            (source/name).mkdir(parents=True)
        for i in range(2):
            x = np.random.default_rng(i).integers(0, 256, (250, 241, 3), np.uint8)
            Image.fromarray(x).save(source/"images"/f"{i}.jpg")
            (source/"annotations"/f"{i}.txt").write_text(
                "48,73,4,8,1,1,0,0\n59,95,13,28,1,2,0,0\n48,21,15,12,1,4,0,0\n"
                "120,140,21,23,0,0,0,0\n")
        return data17.read_split(folder, "train")

    def test_paired_crops_and_targets(self):
        with tempfile.TemporaryDirectory() as name:
            frames = self._frames(Path(name))
            _, hashes = lab._identity(frames)
            views = [next(lab._batches(frames, hashes, spec, 0, 1))
                     for spec in list(lab.jobs().values())[:4]]
            self.assertEqual(len({v[3] for v in views}), 1)
            self.assertEqual(views[0][4], views[1][4])
            self.assertEqual(views[2][4], views[3][4])
            self.assertNotEqual(views[0][4], views[2][4])
            self.assertGreaterEqual(views[0][2]["assigned_tiny"], 8)
            frames[0].path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "image changed"):
                next(lab._views(frames[0], hashes[frames[0].name], 1, 4, Counter()))

    def test_resume_and_strict_load(self):
        spec = lab.jobs()["lab-low-8-42"]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            frames = self._frames(root)
            a, b = root/"a", root/"b"
            a.mkdir()
            b.mkdir()
            save = lab._save

            def interrupt(path, state):
                save(path, state)
                raise InterruptedError

            with patch.object(lab, "_save", interrupt), self.assertRaises(InterruptedError):
                lab._train(spec, frames, a, "cpu", 2, True)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                lab.load(a/"resume.pt")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                lab._train(dict(spec, seed=17), frames, a, "cpu", 2, True)
            resumed = lab._train(spec, frames, a, "cpu", 2, True)
            continuous = lab._train(spec, frames, b, "cpu", 2, True)
            for k in ("init_sha256", "crops_sha256", "targets_sha256", "model_sha256", "history"):
                self.assertEqual(resumed[k], continuous[k])
            model, variant = lab.load(a/"model.pt")
            self.assertEqual(variant, spec)
            pixels = np.zeros((193, 401, 3), np.uint8)
            boxes = lab.predict(model, variant, pixels)
            copied = lab.decode_weights(lab.encode_weights(model), variant, resumed["model_sha256"])
            self.assertEqual(boxes, lab.predict(copied, variant, pixels))
            self.assertTrue(0 < len(boxes) <= 500)
            self.assertTrue(all(0 <= d.xyxy[0] < d.xyxy[2] <= 401 and 0 <= d.xyxy[1] < d.xyxy[3] <= 193
                                and d.category_id == 1 and 0 < d.score <= 1 for d in boxes))
            state = self.torch.load(a/"model.pt", weights_only=True)
            next(iter(state["weights"].values())).zero_()
            lab._save(a/"model.pt", state)
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                lab.load(a/"model.pt")
