"""Known-answer CPU fixtures for VV Pyramid. Optional neural dependencies stay lazy."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from tools import bundle32 as b
from tools import verify32
from volokitin_vision.detectors import Category, Detection


@unittest.skipUnless(find_spec("torch"), "Install PyTorch for VV Pyramid")
class PyramidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import search32, search32_adapter, search32_data, search32_net

        cls.t = torch
        cls.runner = search32
        cls.data = search32_data
        cls.net = search32_net
        cls.adapter = search32_adapter
        cls.spec = b.plan()["models"]
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.random = torch.random.fork_rng(devices=[])
        cls.random.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.random.__exit__(None, None, None)
        cls.t.set_num_threads(cls.threads)

    def test_strides_and_geometry(self):
        net = self.net
        boxes = [(1, 5, 5, 15, 15), (10, 10, 15, 70, 55), (3, 80, 90, 210, 220)]
        target = net.targets(
            boxes, [(220, 220, 242, 242)], (4, 4, 240, 240), self.spec["p000"], 256
        )
        grid = net.cells(256)
        indices = np.flatnonzero(target[:, 0] > 0)
        np.testing.assert_array_equal(grid[indices, 2], [4, 8, 16])
        np.testing.assert_array_equal(target[indices, 0], [1, 10, 3])
        self.assertEqual(target[0, 0], -1)
        self.assertEqual(target[56 * 64 + 56, 0], -1)
        for i, expected in zip(indices, boxes, strict=True):
            c = grid[i, :2] + target[i, 1:3] * grid[i, 2]
            half = np.exp(target[i, 3:5]) * net.PRIOR * grid[i, 2] / 2
            np.testing.assert_allclose(
                np.r_[c - half, c + half], expected[1:], atol=0.0001
            )
        multi = net.targets(boxes, (), (4, 4, 240, 240), self.spec["p063"], 256)
        self.assertGreater((multi[:, 0] > 0).sum(), 3)
        for bad in ((11, 0, 0, 2, 2), (1, 10, 0, 10, 2), (1, 0, 0, np.nan, 2)):
            with self.assertRaises(ValueError):
                net.targets([bad], (), (0, 0, 64, 64), self.spec["p000"], 64)

    def test_objective_handles_empty_ignored_and_multiple_assignments(self):
        t, net = self.t, self.net
        labels = [(1, 8, 10, 16, 20), (10, 9, 10, 16, 20)]
        for spec in (self.spec["p000"], self.spec["p127"]):
            model = net.Pyramid(spec)
            truth = t.from_numpy(
                np.stack(
                    [
                        net.targets(objects, (), (0, 0, 64, 64), spec, 64)
                        for objects in ([], labels)
                    ]
                )
            )
            rgb = t.randint(256, (2, 3, 64, 64), dtype=t.uint8)
            result = model(rgb)
            self.assertEqual(result.shape, (2, len(net.cells(64)), 15))
            loss = net.objective(result, truth, spec)
            self.assertGreater(loss.item(), 0)
            loss.backward()
            self.assertTrue(
                all(
                    p.grad is not None and t.isfinite(p.grad).all()
                    for p in model.parameters()
                )
            )
            self.assertGreater(float(model.entry[1][0].weight.grad.abs().max()), 0)
            truth[..., 0] = -1
            self.assertEqual(net.objective(result.detach(), truth, spec).item(), 0)

    def test_manifest_and_sample_stream_resume(self):
        frames = list(range(17))
        draws = list(self.data.draws(frames, 17, 0, 23))
        self.assertEqual(draws[7:], list(self.data.draws(frames, 17, 7, 23)))
        self.assertEqual(sorted([i for group in draws for i, _ in group][:17]), frames)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train-index.json").write_text("{}")
            with self.assertRaises(ValueError):
                self.data.read_index(root, "train", b.INDEX["train"])
            frame = SimpleNamespace(
                name="a", path=root / "a.png", boxes=[(1, (42, 44, 60, 62))], ignored=[]
            )
            Image.new("RGB", (192, 192), "green").save(frame.path)
            group, hashes = [(frame, 1), (frame, 2)], {"a": b.sha(frame.path)}
            a, x = self.data.prepare(group, hashes, self.spec["p000"])
            c, y = self.data.prepare(group, hashes, self.spec["p063"])
            self.assertEqual(a.shape, (12, 320, 320, 3))
            self.assertEqual(x.shape[:2], (12, len(self.net.cells(320))))
            self.assertFalse(np.array_equal(a, c))
            self.assertFalse(np.array_equal(x, y))
            frame.path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                self.data.prepare(group, hashes, self.spec["p000"])

    def test_wire_quantization_caps_and_exact_det(self):
        d = self.data

        def pred(box, score=0.9, label=1):
            return Detection(label, "example", score, box, 0, (0, 0, 64, 64))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.png"
            Image.new("RGB", (64, 64)).save(path)
            frame = SimpleNamespace(
                name="f", path=path, rows=[(10, 12, 5, 9, 1, 10, 0, 0)]
            )
            raw = d.pack_boxes(
                [pred((10, 12, 15, 21), label=10), pred((63.999, 1, 64, 1.001), 0.4)],
                64,
                64,
            )
            self.assertEqual(d.score_wire([frame], raw)["ap"], 100.0)
            self.assertEqual(d.score_wire([frame], bytes(2))["ap"], 0.0)
            for bad in (
                b"",
                raw[:-1],
                raw + b"x",
                raw[:-1] + b"\x00",
                raw[:2] + raw[15:] + raw[2:15],
            ):
                with self.assertRaises(ValueError):
                    d.score_wire([frame], bad)
            with self.assertRaises(ValueError):
                d.pack_boxes([pred((1, 2, 10, 11))] * 501, 64, 64)

    @unittest.skipUnless(find_spec("torchvision"), "Install torchvision for NMS")
    def test_decode_odd_right_edge_and_person_mapping(self):
        t, net = self.t, self.net
        option = self.spec["p000"]

        class Peaks(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = t.nn.Parameter(t.zeros(1))
                self.classes = net.CLASSES
                self.class_ids = tuple(range(1, 11))
                self.spec = option

            def forward(self, rgb):
                side = net.CORE + net.HALO * 2
                n, start = side // 4, net.HALO // 4
                raw = t.zeros(len(rgb), len(net.cells(side)), 15)
                raw[..., :10] = -1000
                raw[:, (start + 4) * n + start - 1, 0] = (
                    15  # Left context is never eligible.
                )
                raw[:, (start + 4) * n + start, 1] = 5
                raw[:, (start + 4) * n + start, 9] = 7
                return raw

        rgb = np.zeros((29, 513, 3), dtype=np.uint8)
        out = net.predict(Peaks().eval(), rgb)
        self.assertEqual(
            sorted(d.xyxy for d in out), [(0, 8, 12, 28), (504, 8, 513, 28)]
        )
        self.assertEqual([d.category_id for d in out], [10, 10])
        people = net.predict(Peaks().eval(), rgb, people=True, batch=1)
        self.assertEqual([d.name for d in people], ["person", "person"])

    def test_portable_and_invalid_tensor_rejection(self):
        t, net = self.t, self.net
        for spec in (self.spec["p000"], self.spec["p127"]):
            model = net.Pyramid(spec).eval()
            self.assertEqual(
                sum(p.numel() for p in model.parameters()), b.PARAMETERS[spec["width"]]
            )
            blob = net.portable(model)
            self.assertEqual(len(blob), b.WEIGHTS_BYTES[spec["width"]])
            original = net.portable(net.restore(blob, spec, b.digest(blob)))
            self.assertEqual(original, blob)
            for bad in (
                blob + b"a",
                blob[:-1],
                np.asarray(np.nan, "<f4").tobytes() + blob[4:],
            ):
                with self.assertRaises(ValueError):
                    net.restore(bad, spec, b.digest(bad))
            with self.assertRaises(ValueError):
                net.restore(blob, spec, "bad")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pt"
            state = model.state_dict()
            state[next(iter(state))] = t.ones(4)
            net.write_state(
                path,
                {
                    "format": "vv-pyramid/1",
                    "weights": state,
                    "classes": list(net.CLASSES),
                    "spec": spec,
                },
            )
            with self.assertRaises(ValueError):
                net.load(path)

    def test_export_and_new_label_head_initialization(self):
        net = self.net
        model = net.Pyramid(self.spec["p000"]).eval()
        original = net.portable(model)
        jobs = {
            "final-p000-42": {
                "job": {"seed": 42},
                "report": {"weights_sha256": b.digest(original)},
            }
        }
        cats = (Category(47, "motor", 0), Category(0, "new", 1))
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "export"
            verify32._export(target, {"final-p000-42": model}, jobs)
            restored = net.load(target / "final-p000-42.pt")
            with self.assertRaises(FileExistsError):
                verify32._export(target, {"final-p000-42": model}, jobs)
            new = self.adapter.initialize(cats, 17, restored)
            self.assertEqual(new.class_ids, (47, 0))
            for old, adapted in zip(model.heads, new.heads, strict=True):
                self.t.testing.assert_close(old[2].weight[-5:], adapted[2].weight[-5:])
                self.t.testing.assert_close(old[2].weight[9], adapted[2].weight[0])
            self.assertEqual(net.portable(restored), original)

    def test_training_restart_keeps_optimizer_and_ema(self):
        runner, net = self.runner, self.net
        identity = {
            "job": {"config": self.spec["p000"], "steps": 8, "stage": 0, "seed": 13}
        }

        def batches(frames, hashes, spec, seed, start, steps):
            target = net.targets(
                [(1, 10, 4, 30, 20)], (), (0, 0, 64, 64), spec, side=64
            )
            for step in range(start, steps):
                gen = np.random.default_rng(seed + step)
                yield (
                    gen.integers(0, 256, (2, 64, 64, 3), dtype=np.uint8),
                    np.stack([target, target]),
                )

        real = runner._persist

        def interrupt(*args):
            real(*args)
            raise InterruptedError("worker lost after an atomic save")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "_batches", side_effect=batches),
        ):
            fresh, resumed = Path(tmp) / "first", Path(tmp) / "retry"
            for work in (fresh, resumed):
                work.mkdir()
            expected = runner.train(fresh, identity, [], {}, "cpu", interval=4)
            with (
                patch.object(runner, "_persist", side_effect=interrupt),
                self.assertRaises(InterruptedError),
            ):
                runner.train(resumed, identity, [], {}, "cpu", interval=4)
            actual = runner.train(resumed, identity, [], {}, "cpu", interval=4)
            self.assertEqual(expected["history"], actual["history"])
            self.assertEqual(expected["weights_sha256"], actual["weights_sha256"])
            name = resumed / "training.pt"
            with self.assertRaises(ValueError):
                runner._resume(name, dict(identity, tag="changed"))
            name.write_bytes(name.read_bytes()[1:])
            with self.assertRaises(ValueError):
                runner._resume(name, identity)
