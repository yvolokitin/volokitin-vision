"""CPU checks for feature supervision, matched sampling and standalone export."""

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


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision") and find_spec("fcntl"),
    "Install field extra on a POSIX host",
)
class FieldDistillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import field_distill

        cls.d = field_distill
        cls.t = torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.t.set_num_threads(cls.threads)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_patch_geometry_excludes_cls_and_teacher_gradients(self):
        t = self.t
        model = SimpleNamespace(mean=0.0, std=1.0)
        batch = t.ones((2, 3, 32, 48), requires_grad=True)

        def spy(pixel_values):
            self.assertEqual(pixel_values.shape, (2, 3, 28, 42))
            self.assertFalse(t.is_grad_enabled())
            return SimpleNamespace(
                last_hidden_state=t.arange(7.0).view(1, 7, 1).expand(2, 7, 384)
            )

        result = self.d.teacher_map(spy, model, batch)
        self.assertEqual(result.shape, (2, 384, 2, 3))
        self.assertFalse(result.requires_grad)
        t.testing.assert_close(result[0, 55], t.arange(1.0, 7.0).view(2, 3))
        with self.assertRaises(ValueError):
            self.d.teacher_map(spy, model, batch[:, :, :31])
        with self.assertRaisesRegex(ValueError, "CLS"):
            self.d.teacher_map(
                lambda **_: SimpleNamespace(last_hidden_state=t.ones(2, 6, 384)),
                model,
                batch,
            )

    def test_real_coverage_ignores_padding_and_crowds_but_keeps_tiny_boxes(self):
        boxes = np.array([[0, 20, 7, 22, 10]], dtype=np.float32)
        _, (real, fg) = self.d.encode(boxes, [(16, 16, 32, 32)], 64, 1, (2, 0, 45, 48))
        self.assertEqual(real.shape, (4, 4))
        self.assertEqual(real[0, 0], 14 / 16)
        self.assertEqual(real[0, 2], 13 / 16)
        self.assertEqual(real[1, 1], 0)
        self.assertEqual(real[3].sum() + real[:, 3].sum(), 0)
        self.assertEqual(fg[0, 1], 1)
        self.assertEqual(fg.sum(), 1)

    def test_balanced_reduction_and_empty_masks(self):
        t = self.t
        values = t.tensor([[[2.0, 4.0, 8.0, 12.0]]])
        valid = t.ones_like(values)
        fg = t.tensor([[[1.0, 0.0, 0.0, 0.0]]])
        self.assertEqual(float(self.d.balanced(values, valid, fg)), 5.0)
        self.assertEqual(float(self.d.balanced(values, valid, valid)), 6.5)
        self.assertEqual(float(self.d.balanced(values, 0 * valid, fg)), 0)

    def test_masked_neighbor_gradient_and_frozen_target(self):
        t = self.t
        t.manual_seed(77)
        source = t.randn(2, 8, 2, 3, requires_grad=True)
        dest = t.randn_like(source, requires_grad=True)
        mask = t.ones((2, 2, 2, 3))
        mask[:, 0, :, 2] = 0
        mask[1, 0] = 0
        value = self.d.alignment(source, dest, mask)
        value.backward()
        self.assertGreater(float(source.grad.norm()), 0.0)
        self.assertEqual(float(source.grad[1].norm()), 0.0)
        self.assertEqual(float(source.grad[:, :, :, 2].norm()), 0.0)
        self.assertIsNone(dest.grad)
        self.assertAlmostEqual(
            float(self.d.alignment(source.detach(), source.detach(), mask)),
            0.0,
            places=6,
        )
        with self.assertRaises(ValueError):
            self.d.alignment(source, dest[:1], mask)

    def test_shape_and_resume_are_independent_of_thread_count(self):
        frames = []
        for i in range(5):
            path = self.root / f"{i}.png"
            Image.new("RGB", (86, 128), (i * 25, 1, 1)).save(path)
            frames.append(
                SimpleNamespace(path=path, boxes=[(1, (8, 6, 21, 28))], ignored=[])
            )
        args = SimpleNamespace(seed=42, workers=2, side=128, batch=3, steps=6)
        full = list(self.d.batches(frames, args, 0))
        self.assertEqual(full[0][0].shape, (3, 128, 128, 3))
        args.workers = 1
        for batch, other in zip(full[3:], self.d.batches(frames, args, 3), strict=True):
            for a, b in zip(batch, other, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_no_download_on_invalid_teacher(self):
        (self.root / "model.safetensors").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "DINOv2"):
            self.d.load_teacher(self.root, "cpu")

    def test_schedule_and_strength(self):
        rate, start = self.d.schedule(1, 1000, 0.001, 0.3)
        peak, end = self.d.schedule(200, 1000, 0.001, 0.3)
        self.assertLess(rate, peak)
        self.assertLess(start, end)
        self.assertEqual(end, 0.3)
        self.assertEqual(self.d.schedule(1, 1000, 0.001, 0.0)[1], 0.0)
        with self.assertRaises(ValueError):
            self.d.schedule(0, 1000, 0.001, 0.3)

    def test_paired_arms_export_student_only_and_resume_projection(self):
        t = self.t

        class Student(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.mean = 0.0
                self.std = 255.0
                self.stem = t.nn.Identity()
                self.mid = t.nn.Conv2d(3, 96, 16, 16)
                self.heads = t.nn.ModuleList(t.nn.Conv2d(96, 7, 1) for _ in range(3))

            def features(self, pixels):
                return [self.mid(pixels.float() / 255)] * 3

        class Teacher(t.nn.Module):
            def forward(self, pixel_values):
                return SimpleNamespace(
                    last_hidden_state=t.ones(len(pixel_values), 5, 384)
                )

        def build(_record):
            model = Student()
            for h in model.heads:
                h.register_forward_hook(
                    lambda _layer, _inputs, output: (output[:, :2], output[:, 2:])
                )
            return model

        def batches(_frames, args, start):
            for index in range(start, args.steps):
                targets = np.zeros((2, 8, 12), np.float32)
                targets[:, 7] = 1
                targets[:, [0, 1, 6], 0] = 1
                yield (
                    np.full((2, 32, 32, 3), index * 40, np.uint8),
                    targets,
                    np.ones((2, 2, 2, 2), np.float32),
                )

        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(self.d, "batches", batches))
        self.enterContext(patch.object(self.d.net, "build", build))
        loader = self.enterContext(
            patch.object(self.d, "load_teacher", return_value=Teacher())
        )
        args = SimpleNamespace(
            steps=5,
            save=2,
            seed=30,
            device="cpu",
            teacher="teacher",
            output=self.root,
            resume=False,
            lr=0.0001,
            strength=0.3,
        )
        record = {
            "format": self.d.multi.WIDE_FORMAT,
            "names": ("a", "b"),
            "step": 9,
            "person": False,
            "category_ids": [1, 2],
            "recipe": {},
        }
        base = self.d.fit(args, record, [], {}, "base")
        loader.assert_not_called()
        kd = self.d.fit(args, record, [], {}, "teacher")
        self.assertEqual(base["samples_sha256"], kd["samples_sha256"])
        self.assertEqual(base["parameters"], kd["parameters"])
        self.assertEqual(kd["training_projection"], 37248)
        row = self.d.net.load_record(self.root / "teacher/model.pt")
        self.assertEqual(row["step"], 14)
        self.assertEqual(set(row["state"]), set(Student().state_dict()))
        self.assertNotEqual(base["sha256"], kd["sha256"])

        args.output = self.root / "interrupted"
        args.output.mkdir()
        original = self.d.dump

        def stop(path, checkpoint):
            original(path, checkpoint)
            raise InterruptedError

        with patch.object(self.d, "dump", stop), self.assertRaises(InterruptedError):
            self.d.fit(args, record, [], {}, "teacher")
        args.resume = True
        new = self.d.fit(args, record, [], {}, "teacher")
        self.assertEqual(new["samples_sha256"], kd["samples_sha256"])
        after = self.d.net.load_record(args.output / "teacher/model.pt")
        for k, v in row["state"].items():
            t.testing.assert_close(v, after["state"][k], atol=0, rtol=0)
