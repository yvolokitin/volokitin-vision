"""Common Pilot 31 protocol for the released native and tiled decoders."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from volokitin_vision.detectors import Category, Detection


def box(score, person=True):
    return Detection(
        1 if person else 2,
        "person" if person else "bicycle",
        score,
        (1.0, 1.0, 11.0, 11.0),
        0,
        (0, 0, 20, 20),
    )


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field extra"
)
class NativeDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import field_decoder_native

        cls.native = field_decoder_native

    def setUp(self):
        self.frame = SimpleNamespace(
            path=Path("fixture.png"),
            image_id=1,
            width=20,
            height=20,
            pixel_sha256="verified",
            annotation_ids=[3],
            groups={"group_id": 1},
            boxes=[(1, (1.0, 1.0, 11.0, 11.0))],
        )
        self.data = {
            "native8": SimpleNamespace(
                valid=[self.frame], categories=[Category(1, "person", 0)]
            )
        }

    def test_limit_is_global_before_category_selection(self):
        # A person in position 501 is outside the budget, even in a bicycle crowd.
        bicycles = [box(0.8, False)] * 499
        candidate = box(0.65)
        self.assertEqual(
            self.native.people([box(0.51), candidate, *bicycles]), [candidate]
        )
        self.assertEqual(
            self.native.people([box(0.51), *bicycles, box(0.6, False)]), []
        )

    def test_exclusive_fixed_score_preserves_low_score_ap(self):
        native = self.native
        with patch.object(native, "COUNTS", {"native8": (1, 1), "all": (1, 1)}):
            for value, expected in ((0.25, 0), (0.2501, 1)):
                raw = native.evidence31.pack(self.data, {"native8": {1: [box(value)]}})
                result = native.scores(self.data, raw)
                for key in ("native8", "all"):
                    self.assertEqual(result[key]["fixed"]["tp"], expected)
                    self.assertEqual(result[key]["ap"], 100.0)
        with self.assertRaises(ValueError):
            native.scores(self.data, raw)

    def test_inference_requires_complete_batches_and_all_classes(self):
        native = self.native
        stats = {
            "score": 0.0,
            "windows": [None] * 17,
            "batch_sizes": [8, 8, 1],
            "calls": 3,
            "weights_sha256": native.CHECKPOINT,
            "retries": [],
            "dropped": {"unknown_head": 0},
            "timings_ms": {},
        }
        result = SimpleNamespace(
            stats=stats,
            width=20,
            height=20,
            detections=[box(0.6, False), box(0.25), box(0.5)],
        )
        model = object()
        with patch.object(native.tiled, "predict", return_value=result) as spy:
            selected, info = native.infer(model, self.frame)
            spy.assert_called_once_with(
                model,
                self.frame.path,
                score=0.0,
                checkpoint_sha256=native.CHECKPOINT,
                batch_size=8,
                detail_size=640,
            )
            native.infer(model, self.frame, detail_size=448)
            self.assertEqual(spy.call_args.kwargs["detail_size"], 448)
            self.assertEqual(spy.call_args.kwargs["score"], 0.0)
            self.assertEqual(selected, [box(0.5), box(0.25)])
            self.assertEqual(info["people_above_threshold"], 1)
            self.assertEqual(info["all_above_threshold"], 2)
            for key, wrong in (
                ("score", 0.25),
                ("weights_sha256", "other"),
                ("batch_sizes", [8, 7, 2]),
                ("calls", 4),
                ("retries", [1]),
                ("dropped", {"excluded_class": 1}),
            ):
                with (
                    self.subTest(key=key),
                    patch.dict(stats, {key: wrong}),
                    self.assertRaises(ValueError),
                ):
                    native.infer(model, self.frame)

    def test_paired_group_bootstrap_preserves_domain_and_image_identity(self):
        native = self.native
        # Reuse image IDs across domains. The domain is part of the key.
        data, base, candidate = {}, {}, {}
        for key, n in (("native8", 2), ("uav", 2), ("sea", 15)):
            data[key] = SimpleNamespace(valid=[])
            base[key], candidate[key] = {}, {}
            for idx in range(n):
                frame = SimpleNamespace(**vars(self.frame))
                frame.groups = {"group_id": idx}
                frame.image_id = idx
                data[key].valid.append(frame)
                base[key][idx] = []
                candidate[key][idx] = [box(0.7)]
        raw_a = native.evidence31.pack(data, base)
        raw_b = native.evidence31.pack(data, candidate)
        with patch.object(native.pool, "DRAWS", 10):
            report = native.paired(data, raw_a, raw_b)
        self.assertEqual(report["delta_ap"], 100)
        self.assertEqual(report["interval95"], [100, 100])
        self.assertEqual(report["leave_one_group_out"], [100] * 19)
        data["sea"].valid[1].groups = {"group_id": 0}
        with self.assertRaises(ValueError):
            native.paired(data, raw_a, raw_b)

    def test_tampered_weights_or_reference_stop_before_loading_model(self):
        native = self.native
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        weights = root / "weights.zip"
        ref = root / "predictions.bin"
        out = root / "run"
        weights.write_bytes(b"fixture")
        ref.write_bytes(b"changed")
        with patch.object(native.field_decoder_bundle, "load") as spy:
            for digest in (native.CHECKPOINT, native.sha(weights)):
                with (
                    patch.object(native, "CHECKPOINT", digest),
                    self.assertRaises(ValueError),
                ):
                    native.measure(root, weights, ref, out, "cpu")
            self.assertFalse(out.exists())
            spy.assert_not_called()
