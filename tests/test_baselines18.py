import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks import baselines18 as controls


def sample():
    box = dict(category_id=1, name="person", score=.25, xyxy=[1, 1, 12, 31],
               tile_id=0, window=[0, 0, 40, 40])
    stats = dict(windows=[box["window"]], batch_sizes=[1], retries=[],
                 candidate_score_exclusive=0., seam_score_exclusive=.25,
                 weights_sha256="digest", before_frame_cap=1)
    return dict(width=40, height=40, stats=stats, weights_sha256="digest",
                candidates=[box], detections=[box.copy()])


class FrozenControls(unittest.TestCase):
    def test_scales_and_caps(self):
        self.assertEqual(list(controls.config("rf")["methods"]), ["grid-512", "grid-768", "grid-1024"])
        for name in ("rf640", "ec", "h2"):
            self.assertEqual(controls.config(name), controls.config("rf640"))
        with self.assertRaises(ValueError):
            controls.config("unverified")

    def test_factory_rejects_mismatched_caps_and_weights(self):
        for name, digest in controls.WEIGHTS.items():
            adapter = SimpleNamespace(max_detections=300, weights_sha256=digest)
            expected = SimpleNamespace(adapter=adapter)
            with self.subTest(name=name), patch.object(controls.collect, "collect") as run:
                controls.record(None, None, name, lambda: expected)
                self.assertTrue(run.call_args.kwargs["require_groups"])
                checked = run.call_args.args[3]
                self.assertIs(checked(), expected)
                for field, value in (("max_detections", 100), ("weights_sha256", "wrong")):
                    with patch.object(adapter, field, value), self.assertRaisesRegex(ValueError, "weights"):
                        checked()

    def test_merge_and_score_tail(self):
        row = sample()
        predicted = controls.replay(row)
        self.assertEqual([d.score for d in predicted], [.25])
        row["detections"][0]["score"] = .9
        with self.assertRaisesRegex(ValueError, "Merged"):
            controls.replay(row)

    def test_empty_and_retry(self):
        row = sample()
        row.update(candidates=[], detections=[])
        row["stats"]["before_frame_cap"] = 0
        self.assertEqual(controls.replay(row), [])
        for field, value in (("retries", ["retry"]), ("batch_sizes", [1, 1]),
                             ("candidate_score_exclusive", .1), ("seam_score_exclusive", 0.),
                             ("weights_sha256", "wrong")):
            bad = dict(row, stats=dict(row["stats"], **{field: value}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Unexpected window"):
                controls.replay(bad)

    def test_window_class_and_score_provenance(self):
        for field, value in (("window", [1, 0, 40, 40]), ("tile_id", -1), ("category_id", 2),
                             ("xyxy", [1, 1, 41, 22]), ("score", float("nan"))):
            row = sample()
            row["candidates"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Invalid source"):
                controls.replay(row)
        row = sample()
        row["candidates"] *= 301
        with self.assertRaisesRegex(ValueError, "input cap"):
            controls.replay(row)
