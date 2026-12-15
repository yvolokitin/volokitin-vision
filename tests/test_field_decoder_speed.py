"""Known-answer checks for the three-way Field timing protocol."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field extra"
)
class DecoderSpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import field_decoder_speed

        cls.speed = field_decoder_speed

    def setUp(self):
        speed = self.speed
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.paths = [self.work / f"{k:012d}.jpg" for k in range(6)]
        for p in self.paths:
            Image.new("RGB", (32, 32)).save(p)
        self.context_file = self.work / "context.zip"
        self.context_file.write_bytes(b"context")
        self.compact_file = self.work / "compact.zip"
        self.compact_file.write_bytes(b"compact")
        self.edge_file = self.work / "edge.zip"
        self.edge_file.write_bytes(b"edge")
        self.enterContext(
            patch.multiple(
                speed,
                ZIP_HEADS={
                    speed.sha(self.context_file): speed.CONTEXT,
                    speed.sha(self.edge_file): speed.EDGE,
                },
                COMPACT_ZIP=speed.sha(self.compact_file),
            )
        )
        parent = SimpleNamespace(
            weights_sha256=speed.PARENT,
            net=SimpleNamespace(training=False, parameters=list),
            recipe={"views": [[1.0, 0]]},
            synchronize=Mock(),
            device="cpu",
        )
        self.boxes = np.array(
            [[0, 0, 4, 4, 1, 0.6], [8, 8, 10, 10, 2, 0.25]], np.float32
        )
        self.context = SimpleNamespace(
            kind="context",
            mode="scores",
            params=100,
            meta={"mode": "scores", "head": speed.CONTEXT, "parent": speed.PARENT},
            parent=parent,
            head=SimpleNamespace(training=False),
            predict_frame=Mock(return_value=self.boxes),
        )
        self.compact = SimpleNamespace(
            params=80,
            meta={"mode": "compact100", "head": speed.COMPACT, "parent": speed.PARENT},
            parent=parent,
            head=SimpleNamespace(training=False),
            predict_frame=Mock(return_value=[]),
        )
        self.decoder_loader = self.enterContext(
            patch.object(speed.field_decoder_bundle, "load", return_value=self.context)
        )
        self.compact_loader = self.enterContext(
            patch.object(speed.field_candidate, "load", return_value=self.compact)
        )
        self.baseline = self.enterContext(
            patch.object(speed.field_candidate.decode, "infer", return_value=self.boxes)
        )

    def test_exact_schedule_and_cutoff(self):
        speed = self.speed
        total = (4 + len(self.paths)) * 2
        # The clock advances only around prediction, after JPEG decoding.
        clock = iter(i / 8 for i in range(total * 3 * 2))
        ticks = SimpleNamespace(perf_counter=lambda: next(clock))
        with patch.object(speed.field_candidate, "time", ticks):
            data = speed.measure(
                self.context_file, self.compact_file, self.paths, "cpu", smoke=True
            )
        self.decoder_loader.assert_called_once_with(self.context_file, "cpu")
        self.compact_loader.assert_called_once_with(self.compact_file, "cpu")
        self.assertEqual(self.context.parent.synchronize.call_count, total * 3 * 2)
        self.assertEqual(self.context.predict_frame.call_count, total)
        self.assertEqual(self.compact.predict_frame.call_count, total)
        self.assertEqual(self.baseline.call_count, total)
        self.assertTrue(data["smoke"])
        self.assertEqual(data["score"], 0.25)
        self.assertEqual(len(data["rows"]), len(self.paths) * 6)
        for info in data["summary"].values():
            self.assertEqual(info["frames"], len(self.paths) * 2)
            self.assertEqual(info["p95_ms"], 125)
            self.assertEqual(info["fps"], 8)
        labels = {"parent": 1, "context-scores": 2, "compact100": 0}
        seen = set()
        for path in self.paths:
            rows = [r for r in data["rows"] if r["image"] == path.name]
            self.assertEqual([r["repeat"] for r in rows], [0] * 3 + [1] * 3)
            order = [r["model"] for r in rows[:3]]
            self.assertEqual(set(order), set(labels))
            self.assertEqual(order, [r["model"] for r in rows[3:][::-1]])
            seen.add(tuple(order))
            for r in rows:
                self.assertEqual(r["count"], labels[r["model"]])
        self.assertEqual(len(seen), 6)

    def test_wrong_kind_mode_or_device_cannot_be_timed(self):
        for source, name, value in (
            (self.context, "kind", "local"),
            (self.compact.parent, "device", "mps"),
            (self.context.head, "training", True),
            (self.compact.parent, "weights_sha256", "other"),
            (self.context, "mode", "joint"),
        ):
            with (
                self.subTest(name=name),
                patch.object(source, name, value),
                self.assertRaises(ValueError),
            ):
                self.speed.compare(self.context, self.compact, self.paths, "cpu")
        self.baseline.assert_not_called()

    def _select_edge(self):
        self.context.head = Mock(
            spec=self.speed.EdgeDecoder, training=False, rule="mean"
        )
        self.context.params = 9_987_081
        self.context.mode = "joint"
        self.context.meta.update(mode="joint", head=self.speed.EDGE)

    def test_edge_preserves_slot_schedule_and_raw_bundle_metadata(self):
        def run(path):
            return self.speed.measure(
                path, self.compact_file, self.paths, "cpu", smoke=True
            )

        old = run(self.context_file)
        self._select_edge()
        data = run(self.edge_file)
        self.assertEqual(data["parameters"]["edge-mean"], 9_987_081)
        self.assertEqual(data["summary"]["edge-mean"]["frames"], len(self.paths) * 2)
        self.assertEqual(data["sha256"], self.speed.sha(self.edge_file))
        self.assertEqual(data["candidates"][0]["mode"], "joint")
        self.assertEqual(
            [(r["image"], r["repeat"], r["model"]) for r in data["rows"]],
            [
                (
                    r["image"],
                    r["repeat"],
                    r["model"].replace("context-scores", "edge-mean"),
                )
                for r in old["rows"]
            ],
        )

    def test_edge_requires_exact_rule_size_and_head(self):
        self._select_edge()
        for source, name, value in (
            (self.context.head, "rule", "median"),
            (self.context, "params", 9_896_085),
            (self.context, "mode", "scores"),
            (self.context, "head", SimpleNamespace(training=False, rule="mean")),
        ):
            with (
                self.subTest(name=name),
                patch.object(source, name, value),
                self.assertRaises(ValueError),
            ):
                self.speed.compare(self.context, self.compact, self.paths, "cpu")
        with (
            patch.dict(self.context.meta, head=self.speed.CONTEXT),
            self.assertRaises(ValueError),
        ):
            self.speed.compare(self.context, self.compact, self.paths, "cpu")
        with self.assertRaisesRegex(ValueError, "match timing archive"):
            self.speed.measure(
                self.context_file, self.compact_file, self.paths, "cpu", smoke=True
            )
        self.baseline.assert_not_called()

    def test_changed_archive_fails_before_load(self):
        for path in (self.compact_file, self.context_file, self.edge_file):
            checkpoint = self.edge_file if path == self.edge_file else self.context_file
            expected = path.read_bytes()
            path.write_bytes(expected + b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.speed.measure(
                    checkpoint, self.compact_file, self.paths, "cpu", smoke=True
                )
            path.write_bytes(expected)
        self.decoder_loader.assert_not_called()
        self.compact_loader.assert_not_called()

    def test_smoke_is_cpu_only_and_never_accepted_as_fixed_cohort(self):
        for smoke, device in ((True, "mps"), (False, "cpu")):
            with self.assertRaises(ValueError):
                self.speed.measure(
                    self.context_file,
                    self.compact_file,
                    self.paths,
                    device,
                    smoke=smoke,
                )
        self.decoder_loader.assert_not_called()
        for paths in (self.paths[:3], self.paths + [self.paths[0]]):
            with self.assertRaises(ValueError):
                self.speed.compare(self.context, self.compact, paths, "cpu")

    def test_content_change_between_measurements_fails(self):
        def replace(*_args):
            self.paths[-1].write_bytes(self.paths[0].read_bytes() + b"changed")
            return self.boxes

        self.context.predict_frame.side_effect = replace
        with self.assertRaisesRegex(ValueError, "changed"):
            self.speed.measure(
                self.context_file, self.compact_file, self.paths, "cpu", smoke=True
            )

    def test_sorted_first_128_filenames_are_pinned(self):
        folder = self.work / "val2017"
        folder.mkdir()
        images = [folder / f"{k:012d}.jpg" for k in range(129)]
        for path in reversed(images):
            path.touch()
        digest = self.speed._selection(images[:128])
        with patch.object(self.speed, "NAMES_SHA", digest):
            self.assertEqual(self.speed.cohort(self.work), images[:128])
            images[1].unlink()
            with self.assertRaises(ValueError):
                self.speed.cohort(self.work)
