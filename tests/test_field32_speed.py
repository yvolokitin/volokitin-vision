"""Verify throughput and synchronization without a model, accelerator or real timer."""

import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from benchmarks import field32_speed as speed


class SpeedTests(unittest.TestCase):
    def test_throughput_is_frames_per_total_time(self):
        stats = speed.summarize(iter([0.75, 0.25]))
        self.assertEqual(stats["frames"], 2)
        self.assertEqual(stats["fps"], 2.0)
        self.assertEqual(stats["mean_ms"], 500.0)
        self.assertEqual(stats["p50_ms"], 500.0)
        self.assertEqual(stats["p95_ms"], 750.0)

    def test_nearest_rank_p95_and_median(self):
        for n, median, p95 in [(1, 1, 1), (20, 10.5, 19), (21, 11, 20)]:
            with self.subTest(n=n):
                stats = speed.summarize(reversed(range(1, n + 1)))
                self.assertEqual(stats["p50_ms"], median * 1000)
                self.assertEqual(stats["p95_ms"], p95 * 1000)

    def test_reject_invalid_durations(self):
        for values in ([], [0], [1, -1], [1, float("nan")], [float("inf")]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                speed.summarize(values)

    def test_delayed_work_is_timed_and_decoding_and_warmup_are_excluded(self):
        sizes = {"a.png": (8, 4), "b.png": (16, 9)}
        calls = []

        class Clock:
            now = 0.0
            pending = 0.0

            def open(self, path):
                self.now += 10  # Disk and decoding are outside the measured window.
                self.pending = 1  # Unrelated work before the request.
                return Image.new("L", sizes[path.name])

            def perf_counter(self):
                return self.now

            def predict_frame(self, image, score):
                calls.append((image.mode, image.size, score))
                self.now += 0.125
                latency = 0.25 if image.width == 8 else 0.75
                self.pending += 5 if len(calls) <= 3 else latency - 0.125
                return [object()] * (image.width // 8)

            def synchronize(self):
                self.now += self.pending
                self.pending = 0.0

        clock = Clock()
        with (
            patch.object(speed, "time", clock),
            patch.object(speed.Image, "open", clock.open),
        ):
            result = speed.measure(
                clock, map(Path, sizes), warmup=3, repeats=2, score=0.4
            )
        self.assertEqual(
            (result["warmup"], result["repeats"], result["score"]), (3, 2, 0.4)
        )
        order = ["a.png", "b.png"]
        expected = [("RGB", sizes[name], 0.4) for name in order]
        self.assertEqual(calls, expected + expected[:1] + expected * 2)
        self.assertEqual(clock.pending, 0.0)
        self.assertEqual(result["summary"], speed.summarize([0.25, 0.75] * 2))
        self.assertEqual(
            [
                (
                    r["file"],
                    r["repeat"],
                    r["width"],
                    r["height"],
                    r["count"],
                    r["seconds"],
                )
                for r in result["rows"]
            ],
            [
                ("a.png", 0, 8, 4, 1, 0.25),
                ("b.png", 0, 16, 9, 2, 0.75),
                ("a.png", 1, 8, 4, 1, 0.25),
                ("b.png", 1, 16, 9, 2, 0.75),
            ],
        )

    def test_invalid_runs_fail_before_inference(self):
        for paths, warmup, repeats, score in (
            ([], 1, 1, 0.5),
            (["a.png"], 0, 1, 0.5),
            (["a.png"], 1, 0, 0.5),
            (["a.png"], 1, 1, -0.01),
            (["a.png"], 1, 1, 1.01),
            (["a.png"], 1, 1, float("nan")),
        ):
            with (
                self.subTest(run=(paths, warmup, repeats, score)),
                self.assertRaises(ValueError),
            ):
                speed.measure(None, paths, warmup, repeats, score)
