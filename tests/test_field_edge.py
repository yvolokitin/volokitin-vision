"""CPU checks for signed edge geometry, the selection gate and offline reload."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field dependencies"
)
class EdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import (
            field_decoder_fit,
            field_decoder_live,
            field_edge,
            field_edge_export,
            field_edge_study,
        )

        cls.t = torch
        cls.arch = field_edge
        cls.run_edge = field_edge_study
        cls.pack = field_edge_export
        cls.fit = field_decoder_fit
        cls.live = field_decoder_live
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        t = self.t
        self.enterContext(t.random.fork_rng(devices=[]))
        t.default_generator.manual_seed(337)
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.work / "edges"
        self.rows = t.randn(2, 7, 42)
        self.rows[..., :4] = t.tensor([5, 10, 25, 30])
        self.rows[..., 4] = t.arange(7)
        self.rows[..., 5] = t.linspace(0.9, 0.1, 7)
        self.visual = t.randn(2, 7, 1600)
        self.frames = [(3, 32, 34), (9, 36, 40)]
        self.sizes = [(w, h) for _, w, h in self.frames]
        self.recipe = {"views": [[1.0, 0]], "quality": 1.0}
        self.parent = "1" * 64

    def test_signed_descriptors_and_geometry_dimensions(self):
        t, edge = self.t, self.arch
        x = t.tensor([[[7.0], [1.0], [3.0], [5.0], [13.0]]])
        signed = edge.EdgeHead.signed
        t.testing.assert_close(signed(x), t.tensor([[7.0, 4.0, 10.0, -4.0, 1.0]]))
        t.testing.assert_close(
            signed(x[:, [0, 3, 4, 1, 2]]), t.tensor([[7.0, -4.0, -10.0, -4.0, 1.0]])
        )
        head = edge.EdgeHead().eval()
        r, v = self.rows[0], self.visual[0]
        self.assertEqual(head(r, v.half()).shape, (7, 4, 33))
        for q, maps in ((self.rows, v), (r[:, :-1], v), (r, v[:-1]), (r, v[:, :-1])):
            with self.assertRaises(ValueError):
                head(q, maps)
        for obj in (head, edge.EdgeDecoder("mean")):
            self.assertLess(self.run_edge.model.count(obj) + 9_838_084, 10_000_000)
        self.assertEqual(self.run_edge.model.count(head), 90_996)
        self.assertEqual(self.run_edge.model.count(edge.EdgeDecoder("mean")), 148_997)

    def test_interpolation_clipping_and_two_posterior_rules(self):
        t, edge = self.t, self.arch
        lo, hi, alpha = edge.interpolate(t.tensor([-1.0, -0.00375, 0, 0.0075, 1.0]))
        self.assertEqual(lo.tolist(), [0, 15, 16, 16, 32])
        self.assertEqual(hi.tolist(), [1, 16, 17, 17, 32])
        t.testing.assert_close(alpha, t.tensor([0.0, 0.75, 0, 0.5, 0.0]))
        # 25% at bin 8, 75% at bin 20. The median is one third
        # of a bin above the left edge of the second occupied interval.
        logits = t.full((2, 4, 33), -100.0)
        logits[0, :, 8] = 0
        logits[0, :, 20] = math.log(3)
        logits[1] = 0
        for rule, value in (("mean", 0.015), ("median", (19.5 + 1 / 3 - 16) * 0.015)):
            expected = t.tensor([value, 0.0])[:, None].expand(-1, 4)
            t.testing.assert_close(edge.offsets(logits, rule), expected)
        with self.assertRaises(ValueError):
            edge.offsets(logits, "max")
        with self.assertRaises(ValueError):
            edge.EdgeDecoder("max")

    def test_weighted_loss_and_sign_of_each_gradient(self):
        t, edge = self.t, self.arch
        target = t.tensor(
            [[1.0, 1.0, 0.03, -0.03, 0.03, -0.03], [0.1, 0.1, 0.0, 0.0, 0.0, 0.0]]
        )
        logits = t.zeros(2, 4, 33, requires_grad=True)
        loss = edge.criterion(logits, target)
        self.assertAlmostEqual(loss.item(), math.log(33) + 12 * 0.02 / 1.55, places=5)
        loss.backward()
        self.assertTrue(t.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[0].argmin(-1).tolist(), [18, 14, 18, 14])

    def test_permutation_and_padding_keep_scores_and_offsets_aligned(self):
        t = self.t
        self.rows[0, -1] = 0
        order = t.tensor([3, 5, 0, 4, 6, 2, 1])
        for rule in self.arch.MODES:
            net = self.arch.EdgeDecoder(rule).eval()
            t.nn.init.normal_(net.prediction[-1].weight, std=0.1)
            with t.inference_mode():
                z, delta = net(self.rows, self.visual)
                expected = super(self.arch.EdgeDecoder, net).forward(
                    self.rows, self.visual
                )
                t.testing.assert_close(z, expected[0], rtol=0, atol=0)
                self.assertGreater(float(delta.std()), 0)
                complete = net(self.rows[1:, order], self.visual[1:, order])
                short = net(self.rows[:1, :-1], self.visual[:1, :-1])
                for i, out in enumerate((z, delta)):
                    t.testing.assert_close(out[1:, order], complete[i])
                    t.testing.assert_close(out[:1, :-1], short[i])
                boxes = self.run_edge.model.results(
                    self.rows, (z, delta), self.sizes, "joint"
                )
                self.assertEqual(list(map(len, boxes)), [6, 7])
                for frame, (_, w, h) in zip(boxes, self.frames, strict=True):
                    self.assertTrue(np.all(frame[:, :2] >= 0))
                    self.assertTrue(np.all(frame[:, 2:4] <= (w, h)))

    def test_seeded_shuffle_keeps_features_and_targets_aligned(self):
        t, study = self.t, self.run_edge
        # 9 examples with a batch limit of 4 must not leave one isolated
        # training sample in the final BatchNorm layer.
        rows = self.rows.flatten(0, 1)[:9]
        visual = self.visual.flatten(0, 1)[:9]
        target = t.zeros(9, 6)
        target[:, 1] = 1
        rows[:, 0] = visual[:, 0] = target[:, 0] = t.arange(9)
        seen = []
        forward = self.arch.EdgeHead.forward
        criterion = self.arch.criterion

        def check_forward(head, q, v):
            self.assertTrue(t.equal(q[:, 0], v[:, 0]))
            seen.append(q[:, 0].tolist())
            return forward(head, q, v)

        def check_loss(pred, y):
            self.assertEqual(seen[-1], y[:, 0].tolist())
            return criterion(pred, y)

        with (
            patch.object(study, "BATCH", 4),
            patch.object(study, "EPOCHS", 2),
            patch.object(self.arch.EdgeHead, "forward", check_forward),
            patch.object(self.arch, "criterion", check_loss),
            redirect_stdout(io.StringIO()),
        ):
            first, a = study.train(rows, visual, target)
            second, b = study.train(rows, visual, target)
        self.assertEqual(seen[:6], seen[6:])
        self.assertNotEqual(seen[:3], seen[3:6])
        self.assertEqual([len(x) for x in seen], [3] * 12)
        for i in range(0, 12, 3):
            ids = [idx for batch in seen[i : i + 3] for idx in batch]
            self.assertEqual(sorted(ids), list(range(9)))
        self.assertEqual(a, b)
        self.assertTrue(all(math.isfinite(x) for x in a))
        self.assertFalse(first.training)
        for key, x in first.state_dict().items():
            self.assertTrue(t.equal(x, second.state_dict()[key]))

    def record(self):
        return {
            "format": self.fit.EDGE_FORMAT,
            "parent_sha256": self.parent,
            "context_sha256": "a" * 64,
            "edge_sha256": "b" * 64,
            "plan_sha256": self.run_edge.PLAN,
            "kind": "context",
            "edge_mode": "mean",
            "recipe": self.recipe,
            "state": self.arch.EdgeDecoder("mean").state_dict(),
        }

    def restore(self, record):
        file = self.work / "packed.pt"
        self.t.save(record, file)
        return self.fit.restore(file, self.parent, self.recipe)

    def test_restore_rejects_bad_metadata(self):
        record = self.record()
        for key, value in (
            ("format", self.fit.FORMAT),
            ("parent_sha256", "x" * 64),
            ("context_sha256", "bad"),
            ("edge_sha256", "x" * 64),
            ("plan_sha256", "0" * 64),
            ("kind", "local"),
            ("edge_mode", "unknown"),
            ("recipe", {}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.restore({**record, key: value})

    def test_bundle_rejects_scores_only_mode_for_a_valid_edge_head(self):
        base = self.work / "base.pt"
        base.write_bytes(b"fixture")
        self.parent = self.pack.sha(base)
        head = self.work / "edge.pt"
        self.t.save(self.record(), head)
        adapter = SimpleNamespace(
            recipe=self.recipe,
            weights_sha256=self.parent,
            categories=[],
            net=self.t.nn.Identity().eval(),
        )
        bundle = self.pack.bundle
        out = self.work / "scores.zip"
        with patch.object(bundle.data, "adapter_for", return_value=adapter):
            with self.assertRaises(ValueError):
                bundle.export(base, head, "scores", out)
            self.assertFalse(out.exists())
            self.assertEqual(
                bundle.export(base, head, "joint", out), self.pack.sha(out)
            )

    def test_restore_rejects_wrong_keys_shapes_types_or_invalid_buffers(self):
        record = self.record()
        state = record["state"]
        key = "edge.encode.0.weight"
        bad = [
            {k: v for k, v in state.items() if k != key},
            {**state, "untrained": state[key]},
            {**state, key: state[key][:-1]},
            {**state, key: state[key].double()},
            {**state, key: state[key] * self.t.nan},
            {**state, key: state[key].to_sparse()},
            {**state, "edge.net.0.running_var": -state["edge.net.0.running_var"]},
            {**state, "edge.net.0.num_batches_tracked": self.t.tensor(-1)},
            self.run_edge.model.Decoder("context").state_dict(),
        ]
        for idx, wrong in enumerate(bad):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                self.restore({**record, "state": wrong})

    def test_batch_boundary_and_original_frame_order(self):
        study = self.run_edge
        decoder = self.restore(self.record())
        q = self.rows.repeat(9, 1, 1)[:17]
        v = self.visual.repeat(9, 1, 1)[:17]
        frames = [(100 + i, 34, 41) for i in range(len(q))]
        context = study.model.Decoder("context").eval()
        context.load_state_dict(
            {k: x for k, x in decoder.state_dict().items() if not k.startswith("edge.")}
        )
        observed = list(
            study.outputs(decoder.edge, decoder.rule, context, frames, q, v)
        )
        with self.t.inference_mode():
            expected = study.model.results(q, decoder(q, v), [(34, 41)] * 17, "joint")
        self.assertEqual([x for x, _ in observed], list(range(100, 117)))
        for (_, det), truth in zip(observed, expected, strict=True):
            np.testing.assert_allclose(det, truth, atol=2e-6)

    def test_dev_gate_ties_and_no_reserve_after_failure(self):
        study = self.run_edge
        ref = {"AP": 41, "AP75": 43}
        for a, b, want in ((41, 44, False), (42, 43, False), (42, 44, True)):
            self.assertEqual(study.better({"AP": a, "AP75": b}, ref), want)
        for eligible in (False, True):
            result = {"winner": "median", "eligible": eligible}
            with (
                patch.object(study, "compare", return_value=result) as fake,
                redirect_stdout(io.StringIO()),
            ):
                study.screen(self.work, self.work)
            self.assertEqual(fake.call_count, 1 + int(eligible))
            self.assertEqual(
                fake.call_args_list[0].args[2:], ("dev", ("mean", "median"))
            )
            if eligible:
                self.assertEqual(
                    fake.call_args_list[1].args[2:], ("reserve", ("median",))
                )

    def prepare_fit(self):
        """Train on four genuine matches in memory, replacing only the COCO readers."""
        study = self.run_edge
        self.folder.mkdir()
        (self.work / "fit").mkdir()
        for folder, src in (
            (self.folder, "field-edge-plan.txt"),
            (self.work, "field-decoder-plan.txt"),
        ):
            (folder / "plan.txt").write_bytes(
                Path(study.__file__).with_name(src).read_bytes()
            )
        self.base = self.work / "base.pt"
        self.base.write_bytes(b"fixture")
        self.parent = study.sha(self.base)
        self.enterContext(patch.object(study.study, "PARENT", self.parent))
        save(self.work / "cache/train/manifest.json", {"train": True})
        self.context = study.model.Decoder("context").eval()
        self.t.nn.init.normal_(self.context.prediction[-1].weight, std=0.1)
        file = self.work / "fit/context.pt"
        record = {
            "format": self.fit.FORMAT,
            "kind": "context",
            "parent_sha256": self.parent,
            "recipe": self.recipe,
            "plan_sha256": study.study.PLAN,
            "train_manifest_sha256": study.study.identity(self.work),
        }
        self.t.save({**record, "state": self.context.state_dict()}, file)
        save(file.with_suffix(".json"), {**record, "sha256": study.sha(file)})
        labels = {
            k: [{"bbox": [4, 11, 20, 19], "category_id": c} for c in (1, 2)]
            for k, _, _ in self.frames
        }
        self.enterContext(
            patch.object(
                study.data,
                "cached",
                return_value=(
                    {"parent": self.parent, "recipe": self.recipe},
                    self.rows,
                    self.visual,
                ),
            )
        )
        with (
            patch.object(study.data, "records", return_value=(self.frames, labels)),
            redirect_stdout(io.StringIO()),
        ):
            study.fit(self.work, self.work)
        self.trained, self.info = study.load(self.work)
        self.assertEqual(self.info["positive"], 4)
        self.assertEqual(self.info["parameters"], 90996)
        self.assertEqual(len(self.info["history"]), 12)
        self.assertFalse(self.trained.training)

    def test_reject_replaced_training_state_even_with_updated_digest(self):
        self.prepare_fit()
        study = self.run_edge
        file = self.folder / "edge.pt"
        record = self.t.load(file, weights_only=True, map_location="cpu")
        state = record["state"]
        for key, bad in (
            ("net.0.running_var", -state["net.0.running_var"]),
            ("net.0.num_batches_tracked", self.t.tensor(-1)),
            ("net.0.running_mean", state["net.0.running_mean"] + self.t.nan),
            ("encode.0.weight", state["encode.0.weight"].double()),
        ):
            self.t.save({**record, "state": {**state, key: bad}}, file)
            save(
                self.folder / "settings.json", {**self.info, "sha256": study.sha(file)}
            )
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.load(self.work)
        self.t.save(record, file)
        save(self.folder / "settings.json", {**self.info, "sha256": study.sha(file)})
        (self.work / "fit/context.pt").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            study.load(self.work)

    def prepare_screen(self):
        self.prepare_fit()
        study = self.run_edge
        live = self.live

        def protocol(part):
            return {
                "split": part,
                "frames": 512 if part == "dev" else 1654,
                "evaluated_classes": 79 if part == "dev" else 80,
                "category": "COCO-80",
                "maxDets": 100,
                "labels_sha256": live.TRAIN_SHA256,
                "holdout_sha256": live.SELECTION_SHA256,
                "selection_sha256": live.SPLITS[part],
            }

        for part in ("dev", "reserve"):
            manifest = self.work / "cache" / part / "manifest.json"
            save(manifest, {"split": part})
            folder = self.work / part / "context-scores"
            save(folder / "predictions.jsonl", {"fixture": part})
            save(
                folder / "report.json",
                {
                    **protocol(part),
                    "parent_sha256": self.parent,
                    "arm": "context-scores",
                    "cache_sha256": study.sha(manifest),
                    "checkpoint_sha256": self.info["context"],
                    "predictions_sha256": study.sha(folder / "predictions.jsonl"),
                    "metrics": {"AP": 41.0, "AP75": 42.0},
                },
            )

        def evaluate(root, part, stream, path, meta):
            frames = list(stream)
            self.assertEqual([k for k, _ in frames], [3, 9])
            self.assertEqual(meta["parameters"], 9_987_081)
            save(path / "predictions.jsonl", [(k, v.tolist()) for k, v in frames])
            # Tie in AP. The registered tie break is lexical, not AP75.
            metrics = {"AP": 41.3, "AP75": 42.6 if meta["mode"] == "median" else 42.3}
            report = {
                **protocol(part),
                **meta,
                "metrics": metrics,
                "predictions_sha256": study.sha(path / "predictions.jsonl"),
            }
            save(path / "report.json", report)
            return report

        with (
            patch.object(study.data, "records", return_value=self.frames),
            patch.object(study.score, "evaluate", side_effect=evaluate),
            redirect_stdout(io.StringIO()),
        ):
            study.screen(self.work, self.work)
        self.assertEqual(self.pack.approved(self.work, self.info), "mean")

    def test_approval_checks_protocol_and_predictions_before_packaging(self):
        self.prepare_screen()
        path = self.folder / "reserve/mean/report.json"
        report = json.loads(path.read_bytes())
        for key, value in (
            ("maxDets", 500),
            ("parent_sha256", "other"),
            ("selection_sha256", "other"),
            ("split", "dev"),
            ("checkpoint_sha256", "other"),
            ("context_sha256", "other"),
            ("mode", "median"),
            ("plan_sha256", "other"),
            ("metrics", {"AP": 0, "AP75": 0}),
        ):
            save(path, {**report, key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.pack.approved(self.work, self.info)
        save(path, report)
        reserve = self.folder / "reserve.json"
        lock = json.loads(reserve.read_bytes())
        for key, value in (
            ("dev_lock", "other"),
            ("winner", "median"),
            ("eligible", False),
        ):
            save(reserve, {**lock, key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.pack.approved(self.work, self.info)
        for metrics in (
            {"AP": 112, "AP75": 43},
            {"AP": 42, "AP75": 112},
            {"AP": 42, "AP75": 42},
        ):
            save(reserve, {**lock, "arm_metrics": {"mean": metrics}})
            save(path, {**report, "metrics": metrics})
            with self.assertRaises(ValueError):
                self.pack.approved(self.work, self.info)
        save(path, report)
        save(reserve, lock)
        (self.folder / "dev/median/predictions.jsonl").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.pack.approved(self.work, self.info)

    def test_export_and_reload_preserve_frozen_context_and_selected_geometry(self):
        self.prepare_screen()
        out = self.work / "edge.zip"
        adapter = SimpleNamespace(
            recipe=self.recipe,
            weights_sha256=self.parent,
            categories=[],
            net=self.t.nn.Identity().eval(),
        )
        with (
            patch.object(
                self.pack,
                "_confirmed",
                return_value=("context", "scores", self.info["context"]),
            ),
            patch.object(self.pack.bundle.data, "adapter_for", return_value=adapter),
        ):
            digest = self.pack.export(self.work, self.base, out)
            self.assertEqual(digest, self.pack.sha(out))
            with self.assertRaises(FileExistsError):
                self.pack.export(self.work, self.base, out)
            for path in (
                self.base,
                self.folder / "edge.pt",
                self.work / "fit/context.pt",
            ):
                path.unlink()
            model = self.pack.bundle.load(out)
        with ZipFile(out) as z:
            self.assertEqual(json.loads(z.read("config.json"))["mode"], "joint")
            head = self.fit.restore(
                io.BytesIO(z.read("head.pt")), self.parent, self.recipe
            )
        self.assertIsInstance(head, self.arch.EdgeDecoder)
        self.assertEqual(
            (model.mode, head.kind, head.rule), ("joint", "context", "mean")
        )
        self.assertFalse(head.training or head.edge.training)
        for key, value in head.state_dict().items():
            source = self.trained if key.startswith("edge.") else self.context
            self.assertTrue(
                self.t.equal(value, source.state_dict()[key.removeprefix("edge.")])
            )
        with self.t.inference_mode():
            expected = self.run_edge.adjusted(
                self.trained, "mean", self.context, self.rows, self.visual, self.sizes
            )
            preds = model.head(self.rows, self.visual)
            actual = self.run_edge.model.results(
                self.rows, preds, self.sizes, model.mode
            )
        for a, b in zip(actual, expected, strict=True):
            # The tensor values above must round-trip exactly. Different CPU
            # allocations may change the last FP32 digits of the matrix products.
            np.testing.assert_array_equal(a[:, 4], b[:, 4])
            np.testing.assert_allclose(a, b, atol=5e-6, rtol=2e-6)
