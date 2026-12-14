"""Numerical checks of Field Lab reparameterization, keyed crops and the score objective."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image

from tools import fieldlab_bundle as b


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install torch and torchvision"
)
class FieldLabNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import fieldlab_data as inputs
        from benchmarks import fieldlab_train as trainer
        from volokitin_vision.detectors.field.net import build

        cls.t = torch
        cls.inputs = inputs
        cls.trainer = trainer
        cls.build = staticmethod(build)
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.random = torch.random.fork_rng(devices=[])
        cls.random.__enter__()
        torch.random.default_generator.manual_seed(101)

    @classmethod
    def tearDownClass(cls):
        cls.random.__exit__(None, None, None)
        cls.t.set_num_threads(cls.threads)

    def test_parallel_branches_preserve_initial_network_and_fold_strictly(self):
        net, t = self.trainer, self.t
        rgb = t.randint(256, (2, 3, 64, 64), dtype=t.uint8)
        warm = net.multi.Multi(net.VIS_NAMES).eval()
        original = warm(rgb)
        for option in ("plain", "center", "axial"):
            current = net.expand(self.build(net.folded(warm, 32000)).eval(), option)
            self.assertEqual(
                sum(p.numel() for p in current.parameters()), b.PARAMS[option]
            )
            t.testing.assert_close(original, current(rgb), rtol=0.0, atol=0.0)
            for m in current.modules():
                if isinstance(m, net.Parallel):
                    for layer in m.extra:
                        t.nn.init.normal_(layer.weight, std=0.02)
            record = net.folded(current, 32100)
            self.assertEqual(record["step"], 32100)
            merged = self.build(record).eval()
            self.assertEqual(
                sum(p.numel() for p in merged.parameters()), b.PARAMS["plain"]
            )
            t.testing.assert_close(merged(rgb), current(rgb), rtol=1.0e-4, atol=1.0e-5)
        with self.assertRaises(ValueError):
            net.Parallel(t.nn.Conv2d(3, 5, 1), "center")

    def test_optimizer_schedule_and_dynamic_stream(self):
        from benchmarks.data17 import Frame

        x, net = self.inputs, self.trainer
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.png"
            Image.new("RGB", (192, 192), "green").save(path)
            frame = Frame(
                "a", path, (), ((10, (57, 48, 65, 60)), (1, (80, 80, 87, 100))), (), ()
            )
            files = [frame]
            hashes = {"a": b.sha(path)}
            pools = x.pools(files)
            for option in ("f000", "f040", "f143"):
                spec = dict(b.plan()["models"][option], side=128)
                job = {"config": spec, "steps": 4, "seed": 17}
                images, targets = x.batch(files, hashes, pools, spec, 17, 3)
                resumed = list(x.batches(files, hashes, job, 3, workers=1))
                self.assertEqual(len(resumed), 1)
                np.testing.assert_array_equal(images, resumed[0][0])
                np.testing.assert_array_equal(targets, resumed[0][1])
                self.assertEqual(images.shape, (4, 128, 128, 3))
                self.assertEqual(targets.shape, (4, 16, 1344))
                self.assertTrue(np.all(np.isfinite(targets)))
                self.assertGreater(net.rate(1, job), net.rate(4, job))
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                x.batch(files, hashes, pools, spec, 17, 3)

    def test_loss_agrees_with_warm_training_and_gradients(self):
        t, net = self.t, self.trainer
        model = net.expand(net.multi.Multi(net.VIS_NAMES), "axial").train()
        rgb = t.randint(256, (2, 3, 64, 64), dtype=t.uint8)
        labels = np.asarray([[0, 5, 9, 15, 23], [9, 10, 10, 54, 60]], dtype=np.float32)
        ref = net.multi.targets(labels, [], 64, 10, (0, 0, 64, 64))
        y = t.from_numpy(np.stack([ref, ref]))
        out = model(rgb)
        t.testing.assert_close(
            net.objective(out, y, False), net.multi.loss(out, y, 1.0)
        )
        loss = net.objective(out, y, True)
        loss.backward()
        self.assertTrue(
            all(
                p.grad is not None and t.isfinite(p.grad).all()
                for p in model.parameters()
            )
        )
        self.assertGreater(
            float(model.heads[0].geom[0][0].extra[0].weight.grad.abs().max()), 0
        )
