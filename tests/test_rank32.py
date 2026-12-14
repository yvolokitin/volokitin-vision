"""Numerical and split checks for the optional CPU Rank 32 experiment."""

from __future__ import annotations

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from benchmarks import rank32_cache as cache
from benchmarks import rank32_patches as crops


class PatchTests(unittest.TestCase):
    def test_duplicates_and_prefixes_stay_separate(self):
        frames = [
            SimpleNamespace(name=f"{i:07d}_{j}") for i in range(500) for j in (0, 1)
        ]
        hashes = {f.name: f.name for f in frames}
        hashes[frames[-1].name] = hashes[frames[0].name]
        rows = list(cache.partition(frames, hashes))
        self.assertEqual(len(rows), len(frames) - 1)
        self.assertEqual(rows, list(cache.partition(frames[::-1], hashes)))
        split = {
            kind: {f.name.split("_")[0] for f, _, subset in rows if subset == kind}
            for kind in ("fit", "select")
        }
        self.assertTrue(split["fit"] and split["select"])
        self.assertFalse(split["fit"] & split["select"])
        self.assertEqual({name for _, name, _ in rows}, set(cache.NAMES))

    def test_crop_and_fractional_border(self):
        rgb = np.arange(2 * 2 * 3).astype(np.uint8).reshape(2, 2, 3)
        xy = np.array([[-1.0, 0.5], [0.0, 0.0], [1.0, 1.0], [0.5, 0.5]], np.float32)
        result = crops._sample(rgb, xy)
        self.assertEqual(
            result.tolist(), [[128] * 3, [0, 1, 2], [9, 10, 11], [4, 6, 6]]
        )
        proposals = np.array([[0, 0, 1, 2, 0.4]], np.float32)
        with patch.object(crops, "fast_cv2", return_value=None):
            self.assertEqual(crops.patches(rgb, proposals).shape, (1, 32, 24, 6))
            self.assertEqual(crops.patches(rgb, proposals[:0]).shape, (0, 32, 24, 6))
            with self.assertRaises(ValueError):
                crops.patches(rgb, proposals * 0)

    @unittest.skipUnless(find_spec("cv2"), "OpenCV remap acceleration is optional")
    def test_sample_equivalence(self):
        rng = np.random.default_rng(128)
        rgb = rng.integers(0, 256, (192, 256, 3), np.uint8)
        x = rng.uniform((-10, -5), (256, 192), (67, 2))
        proposals = np.column_stack(
            (x, x + rng.uniform(1, 100, x.shape), np.ones(len(x)))
        )
        accelerated = crops.patches(rgb, proposals)
        with patch.object(crops, "fast_cv2", return_value=None):
            ref = crops.patches(rgb, proposals)
        # Different float32 multiply-add ordering can move a channel across a rounding tie.
        np.testing.assert_allclose(ref, accelerated, rtol=0, atol=1)

    def test_labeled_and_void_regions(self):
        f = SimpleNamespace(
            boxes=[(1, (0, 0, 16, 20)), (3, (20, 0, 30, 20))], ignored=[(0, 0, 36, 24)]
        )
        p = np.array(
            [[0, 0, 16, 20, 0.8], [20, 0, 30, 20, 0.3], [40, 0, 50, 20, 0.6]],
            np.float32,
        )
        gt, active, target = crops.labels(f, p)
        self.assertEqual(gt.tolist(), [[0, 0, 16, 20]])
        self.assertEqual(active.tolist(), [True, False, True])
        self.assertEqual(target[0].tolist(), [1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(crops.subset("test", target, active, True).tolist(), [0, 2])


@unittest.skipUnless(find_spec("torch"), "Rank 32 requires PyTorch")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import rank32

        cls.torch, cls.rank = torch, rank32
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def test_loss_residual_and_round_trip(self):
        torch, rank = self.torch, self.rank
        x = torch.randint(0, 256, (5, 32, 24, 6), dtype=torch.uint8)
        p = torch.tensor([[2.0, 1.0, 12.0, 21.0, 0.75]] * 5)
        y = torch.tensor([[0.8, 0.1, 0.0, 0.1, 0.0]] * 5)
        xx, yy = rank.augment(x, y, torch.Generator().manual_seed(7))
        local_x, local_y = rank.augment(
            x[..., :3].contiguous(), y, torch.Generator().manual_seed(7)
        )
        self.assertTrue(torch.equal(local_x, xx[..., :3]) and torch.equal(local_y, yy))
        torch.testing.assert_close(rank.overlap(y[:, 1:], y[:, 1:]), torch.ones(5))
        with tempfile.TemporaryDirectory() as work:
            for mode in rank.MODES:
                model = rank.Refiner(mode)
                loss = rank.objective(model(xx, rank.attrs(p)), yy)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(
                    all(torch.isfinite(v.grad).all() for v in model.parameters())
                )
                path = Path(work) / (mode + ".npz")
                rank.save(path, model.eval())
                z = rank.infer(model, p, x)
                np.testing.assert_array_equal(rank.infer(rank.load(path), p, x), z)
                if mode == "local":
                    np.testing.assert_array_equal(
                        rank.infer(model, p, x[..., :3].contiguous()), z
                    )
                result = rank.adjust(p.numpy(), z, (24, 16))
                self.assertTrue((result[:, 2:4] > result[:, :2]).all())
                self.assertTrue((np.diff(result[:, 4]) <= 0).all())
                with self.assertRaises(ValueError):
                    rank.adjust(p.numpy(), z, (24, 16), gain=1.1)

    def test_select_scores_against_public_evaluator(self):
        from benchmarks.rank32_select import metrics
        from volokitin_vision.detectors import Category, Detection
        from volokitin_vision.evaluation.ap import average_precision

        rng = np.random.default_rng(128)
        for _ in range(6):
            frames, gt, dets = [], {}, {}
            for j in range(3):
                boxes = np.column_stack(
                    (rng.uniform(0, 24, (12, 2)), rng.uniform(5, 48, (12, 2)))
                )
                boxes[:, 2:] += boxes[:, :2]
                boxes[0] = (1, 1, 10, 15)
                boxes[1] = (1, 1, 33, 33)
                boxes[2] = boxes[1]
                proposals = np.column_stack(
                    (boxes[rng.integers(12, size=48)], np.round(rng.random(48), 1))
                )
                proposals[:, :4] += np.tile(rng.uniform(-6, 6, (48, 2)), (1, 2))
                proposals = proposals[np.argsort(-proposals[:, 4], kind="stable")]
                gt[j] = [(1, tuple(b)) for b in boxes]
                dets[j] = [
                    Detection(1, "person", p, (l, t, r, b), 0, (0, 0, 100, 100))
                    for l, t, r, b, p in proposals
                ]
                frames.append((boxes, proposals))
            got = metrics(frames)
            ref = average_precision(gt, dets, [Category(1, "person", 0)])
            for key, other in [
                ("ap", "ap"),
                ("ap_small", "ap_small"),
                ("ap50", "ap50"),
                ("ap_small50", "ap50_small"),
            ]:
                self.assertAlmostEqual(got[key], ref[other], places=13)

    def test_locked_operating_point(self):
        from benchmarks.rank32_holdout import paired
        from benchmarks.rank32_select import metrics

        gt = np.array([[0, 0, 8, 8]])
        p = np.array([[0, 0, 8, 8, 0.25]])
        data = [(gt, p), (gt, p[:0])]
        self.assertAlmostEqual(metrics(data)["f1"], 2 / 3)
        locked = metrics(data, operating_point=0.25)
        self.assertEqual(locked["gt_dets_tp"], [(1, 0, 0)] * 2)
        self.assertEqual(locked["f1"], 0.0)
        self.assertEqual(locked["fn"], 2)
        got = paired(["A", "B"], locked["gt_dets_tp"], [(1, 1, 1)] * 2)
        self.assertEqual(got["delta_f1_p025_p975"], [1.0, 1.0])
        with self.assertRaises(ValueError):
            paired(["A", "B"], locked["gt_dets_tp"], [(2, 1, 1)] * 2)

    def test_freeze_validates_full_grid_and_selects_best_checkpoint(self):
        from benchmarks import rank32_adapter as adapter
        from benchmarks.rank32_select import blends

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            cps = []
            for step, ap in zip((6000, 12000, 18000), (0.1, 0.2, 0.15), strict=True):
                path = root / f"step-{step}.npz"
                path.write_bytes(str(step).encode())
                cps.append(
                    {"step": step, "filename": path.name, "digest": cache.digest(path)}
                )
                trials = [
                    {"blend": x, "metrics": {"ap": ap, "ap_small": ap, "ap50": 0.3}}
                    for x in blends()
                ]
                sel = {
                    "chosen": trials[0],
                    "tried": trials,
                    "file": path.name,
                    "sha256": cache.digest(path),
                    "groups": 25,
                    "frames": 337,
                    "mode": "dual",
                    "select_inputs": "test",
                }
                (root / f"select-{step}.json").write_text(json.dumps(sel))
            fit = {
                "mode": "dual",
                "seed": 42,
                "frames": 6132,
                "steps": 18000,
                "batch": 128,
                "input_sha256": "test",
                "checkpoints": cps,
                "history": [{"draws": "paired"}],
            }
            (root / "fit.json").write_text(json.dumps(fit))
            self.assertEqual(
                adapter._candidate(root, "dual")[0][1].name, "step-12000.npz"
            )
            sel["tried"].pop()
            (root / "select-18000.json").write_text(json.dumps(sel))
            with self.assertRaises(ValueError):
                adapter._candidate(root, "dual")

    def test_single_checkpoint_adapter(self):
        from benchmarks import lab31
        from benchmarks import rank32_adapter as adapter
        from volokitin_vision import Model

        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            pilot, checkpoint, report, out = [
                folder / k for k in ("lab.zip", "ref.npz", "select.json", "out.vvpt")
            ]
            name = self.rank.PRIMARY
            base = lab31._model(lab31.jobs()[name])
            with ZipFile(pilot, "x") as z:
                z.writestr(name + "/model.f32", lab31.encode_weights(base))
                z.writestr(
                    name + "/job.json",
                    json.dumps({"report": {"model_sha256": lab31._tensor_hash(base)}}),
                )
            self.rank.save(checkpoint, self.rank.Refiner())
            report.write_text(
                json.dumps(
                    {
                        "sha256": cache.digest(checkpoint),
                        "chosen": {
                            "blend": {
                                "gain": 1.0,
                                "object_weight": 0.5,
                                "base_weight": 0.0,
                            }
                        },
                    }
                )
            )
            with patch.object(adapter, "ARCHIVE", cache.digest(pilot)):
                adapter.pack(pilot, checkpoint, report, out)
            model = Model(adapter.create(checkpoint=out, device="cpu", weights=None))
            result = model.predict(Image.new("RGB", (110, 93), "blue"), score=0.0)
            self.assertEqual(result.stats["rank32_base"], name)
            self.assertTrue(result.detections)
            self.assertTrue(all(d.category_id == 1 for d in result.detections))
            out.write_bytes(out.read_bytes()[:127])
            with self.assertRaises(ValueError):
                adapter.Detector(out)
