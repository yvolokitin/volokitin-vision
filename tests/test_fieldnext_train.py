"""Small CPU checks for the Field Next assignment and augmentation experiments."""

import json
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from tools import fieldnext_kit as kit
from tools import fieldnext_split as split


class Protocol(unittest.TestCase):
    def test_schedule(self):
        for stage, length in (("screen", 18000), ("final", 120000)):
            for name in kit.VARIANTS:
                plan = split.schedule(stage, name)
                self.assertEqual(plan["steps"], length)
                self.assertEqual(plan["finish"], length // 10)
                self.assertNotEqual(plan["seed"], 91)
                self.assertEqual(plan["steps"] % plan["save"], 0)
                self.assertEqual(plan["side"], 640)
                self.assertEqual(plan["variant"], name)
        with self.assertRaises(ValueError):
            split.schedule("invalid", "base")
        with self.assertRaises(ValueError):
            split.holdout_ids({"images": []})


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install field extra"
)
class FieldNextLoss(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import field32_person, fieldnext_loss
        from volokitin_vision.detectors.field import multi

        cls.loss = fieldnext_loss
        cls.multi = multi
        cls.torch = torch
        cls.demos = field32_person.DEMO_IDS
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def test_expanded_preserves_prior_cells_and_adds_level(self):
        self.assertEqual(split.DEMO_IDS, self.demos)
        boxes = np.array(
            [[0, 15, 19, 45, 49], [79, 70, 53, 112, 100], [4, 72, 48, 100, 98]],
            np.float32,
        )
        args = (boxes, [(0, 0, 10, 10)], 128, 80, (0, 0, 116, 112))
        old = self.multi.targets(
            *args,
            steps=self.multi.Wide.steps,
            bands=self.multi.Wide.bands,
            compact=True,
        )
        new = self.loss.expanded(*args)
        preserve = (old[6] > 0) | (old[7] == 0)
        np.testing.assert_array_equal(new[:, preserve], old[:, preserve])
        self.assertGreater((new[6] > 0).sum(), (old[6] > 0).sum())
        self.assertFalse((old[1, 1024:] == 1).any())
        self.assertTrue((new[1, 1024:] == 1).any())
        self.assertEqual(set(new[1]), {0, 1, 2, 3})
        self.assertTrue(np.all(np.abs(new[2:4]) <= 2.5))

    def test_relative_assignment_per_instance_and_image(self):
        t = self.torch
        mass = t.tensor([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
        ids = t.tensor([[1, 1, 0, 2], [1, 1, 0, 2]])
        quality = t.tensor(
            [[0.5, 1.0, 1.0, 0.0], [1.0, 0.5, 1.0, 0.0]], requires_grad=True
        )
        result = self.loss.assign(mass, ids, quality, t.ones_like(mass), "dynamic")
        self.assertFalse(result.requires_grad)
        t.testing.assert_close(
            result, t.tensor([[0.0, 4.0, 0.0, 4.0], [4.0, 0.0, 0.0, 4.0]])
        )
        size = t.tensor([[32.0, 32.0, 0.0, 64.0], [32.0, 32.0, 0.0, 64.0]])
        result = self.loss.assign(mass, ids, quality, t.ones_like(mass), "tiny", size)
        t.testing.assert_close(result[:, :2].sum(1), t.tensor([5.0, 5.0]))
        t.testing.assert_close(result[:, 3], t.tensor([4.0, 4.0]))

    def test_all_variants_finite_gradients_and_control(self):
        t = self.torch
        t.manual_seed(5107)
        data = np.array([[0, 0, 0, 12, 16], [79, 4, 0, 64, 60]], np.float32)
        target = t.from_numpy(
            np.stack(
                [
                    self.loss.expanded(a, [], 64, 80, (0, 0, 64, 64))
                    for a in (data, data[:0])
                ]
            )
        )
        outputs = [
            tuple(t.randn(2, c, m, m, requires_grad=True) for c in (80, 5))
            for m in (16, 8, 4, 2)
        ]
        leaves = [x for pair in outputs for x in pair]
        for variant in kit.VARIANTS:
            value = self.loss.loss(outputs, target, variant)
            self.assertTrue(t.isfinite(value))
            grads = t.autograd.grad(value, leaves)
            self.assertTrue(all(t.isfinite(g).all() for g in grads))
            if variant in ("base", "support", "scale"):
                ref = self.multi.loss(outputs, target, 1.0, compact=True, rank_mix=0.65)
                t.testing.assert_close(value, ref)
                for x, y in zip(grads, t.autograd.grad(ref, leaves), strict=True):
                    t.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)

    def frame(self, num):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "sample.png"
        Image.new("RGB", (64, 64), (num, 0, 0)).save(path)
        return SimpleNamespace(
            path=path, boxes=((num, (0.0, 0.0, 64.0, 64.0)),), ignored=()
        )

    def test_mosaic_clipping_unique_ids_and_pixels(self):
        src = [self.frame(n) for n in range(1, 5)]

        def direct(boxes, ignored, side, classes, valid):
            return boxes

        image, labels = self.loss.mosaic(src, 128, random.Random(13), direct)
        self.assertEqual([int(row[0]) for row in labels], [0, 1, 2, 3])
        for c, l, t, r, b in labels.astype(int):
            self.assertTrue((image[t:b, l:r, 0] == c + 1).all())
        _, y = self.loss.mosaic(src, 128, random.Random(13), self.loss.expanded)
        self.assertEqual(set(y[1]), {0, 1, 2, 3, 4})

    def test_mosaic_resume_and_finish(self):
        frames = [self.frame(n) for n in range(1, 5)]
        args = SimpleNamespace(
            seed=5107, workers=2, side=128, steps=4, finish=1, variant="fusion"
        )

        def batches(start):
            return list(
                self.loss.batches(args, {"coco80": frames}, self.loss.expanded, start)
            )

        whole = batches(0)
        for a, b in zip(whole[1:], batches(1), strict=True):
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x[0], y[0])
                np.testing.assert_array_equal(x[1], y[1])
        with patch.object(self.loss, "mosaic", side_effect=AssertionError):
            self.assertEqual(len(batches(3)), 1)

    def test_dynamic_rejected_cells_do_not_penalize_their_class(self):
        t = self.torch
        outputs = [
            (t.zeros(1, 2, 1, 1, requires_grad=True), t.zeros(1, 5, 1, 1))
            for _ in range(4)
        ]
        targets = t.zeros(1, 8, 4)
        targets[:, 7] = 1
        targets[:, [0, 1, 6], :2] = 1
        # The first cell predicts an exact fit, the second has near-zero IoU.
        outputs[1][1][:, 0] = 10
        for variant in ("dynamic", "fusion"):
            value = self.loss.loss(outputs, targets, variant)
            good, rejected = t.autograd.grad(value, [outputs[0][0], outputs[1][0]])
            self.assertLess(float(good[0, 1]), 0)
            self.assertEqual(float(rejected[0, 1]), 0)
            self.assertGreater(float(rejected[0, 0]), 0)

    def test_mosaic_flip_ignores_and_clipped_fragments_stay_in_slot(self):
        class Fixed:
            def randint(self, a, b):
                return 64 if a else 0

            def uniform(self, _a, _b):
                return 1.0

            def random(self):
                return 0.0

        src = [self.frame(n) for n in range(1, 5)]
        for i, frame in enumerate(src):
            frame.boxes = ((i + 1, (4, 8, 17, 24)), (i + 1, (10, 30, 11, 45)))
            frame.ignored = ((0, 0, 9, 10),)
        _, (boxes, ignored) = self.loss.mosaic(
            src, 128, Fixed(), lambda b, i, *_: (b, i)
        )
        self.assertEqual(boxes.shape, (4, 5))
        self.assertEqual(ignored.shape, (8, 4))
        for i, (l, t) in enumerate(((0, 0), (64, 0), (0, 64), (64, 64))):
            offset = np.array([l, t, l, t])
            np.testing.assert_array_equal(boxes[i, 1:], offset + [47, 8, 60, 24])
            np.testing.assert_array_equal(ignored[i * 2], offset + [55, 0, 64, 10])
            np.testing.assert_array_equal(ignored[i * 2 + 1], offset + [53, 30, 54, 45])

    @unittest.skipUnless(
        find_spec("fcntl") and find_spec("pycocotools"), "Requires POSIX and COCO"
    )
    def test_accelerator_probe_exports_on_cpu_and_reloads_on_selected_device(self):
        from benchmarks import fieldnext_train as train

        # A meta tensor stands in for an accelerator buffer on a CPU worker.
        t = self.torch
        net = t.nn.Sequential()
        net.stem = t.nn.Linear(1, 1)
        net.head = t.nn.Linear(1, 1)
        off_cpu = {"mean": t.ones(1, device="meta")}

        def pack(app, record, source, output):
            self.assertEqual(record["state"]["mean"].device.type, "cpu")
            output.write_bytes(b"fixture")
            return record

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with (
            patch.object(kit, "parent", return_value={"step": 226000}),
            patch.object(kit, "portable", side_effect=pack),
            patch.object(train.net, "build", return_value=net),
            patch.object(net, "to", return_value=net),
            patch.object(net, "cpu") as cpu,
            patch.object(net, "state_dict", return_value=off_cpu),
            patch.object(train, "update", return_value=1.0),
            patch.object(train.objective, "encoder"),
            patch.object(train, "load_model") as load,
        ):
            cpu.return_value.state_dict.return_value = {"mean": t.ones(1)}
            load.return_value.adapter.predict_frame.return_value = [1]
            result = train.probe(None, "meta", folder)
            self.assertEqual(result["detections"], 1)
            self.assertEqual(load.call_args.kwargs["device"], "meta")

    @unittest.skipUnless(find_spec("fcntl"), "Requires POSIX worker")
    def test_interrupted_optimizer_and_ema_restore_exactly(self):
        from benchmarks import fieldnext_train as train

        t = self.torch

        class Tiny(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = t.nn.Identity()
                self.mid = t.nn.Conv2d(3, 3, 1)
                self.head = t.nn.Conv2d(3, 7, 1)

            def forward(self, image):
                z = self.head(self.mid(image.float() / 255))
                return [(z[:, :2], z[:, 2:])] * 4

        def batches(args, _groups, _encode, start):
            for i in range(start, args.steps):
                target = np.zeros((8, 4), np.float32)
                target[7] = 1
                target[[0, 1, 6], 0] = 1
                yield [(np.full((1, 1, 3), i * 30, np.uint8), target)]

        self.enterContext(patch.object(self.loss, "encoder", return_value=None))
        self.enterContext(patch.object(self.loss, "batches", batches))
        self.enterContext(redirect_stdout(StringIO()))
        opts = split.schedule("screen", "base", smoke=True)
        opts.update(steps=6, save=4, device="cpu")
        args = SimpleNamespace(**opts)
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        restart = work / "restart"
        restart.mkdir()
        t.manual_seed(17)
        reference = train._fit(Tiny(), {}, opts, args, work, False)
        original = train.dump

        def stop(path, row):
            original(path, row)
            raise InterruptedError

        t.manual_seed(17)
        with patch.object(train, "dump", stop), self.assertRaises(InterruptedError):
            train._fit(Tiny(), {}, opts, args, restart, False)
        log = restart / "loss.jsonl"
        with log.open("a") as out:
            out.write('{"step":5,"seconds":42}\n{"ste')
        with self.assertRaisesRegex(ValueError, "configuration"):
            train._fit(Tiny(), {}, {**opts, "variant": "dynamic"}, args, restart, True)
        actual = train._fit(Tiny(), {}, opts, args, restart, True)
        self.assertEqual(
            [json.loads(s)["step"] for s in log.read_text().splitlines()], [1, 4, 5, 6]
        )
        for k, v in reference.items():
            t.testing.assert_close(actual[k], v, rtol=0, atol=0)
