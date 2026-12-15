"""VV Query offline checkpoint tests.

Set VV_QUERY_ORIGIN and VV_QUERY_IMAGE to include CPU parity with the local
pretrained model and a real image. The test never fetches weights.
"""

import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class QueryBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import query_bundle

        cls.t = torch
        cls.b = query_bundle
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        cls.t.set_num_threads(cls.threads)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "query.pt"
        self.enterContext(self.t.random.fork_rng(devices=[]))
        self.t.random.default_generator.manual_seed(5201)

    def test_corrupt_config_fails_before_initialization(self):
        (self.root / "config.json").write_bytes(b"{}")
        with patch.object(self.b.source, "load_source") as source:
            with self.assertRaisesRegex(ValueError, "configuration"):
                self.b.export(self.root, self.b.QueryHead("motion"), 640, self.path)
            source.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_rejects_bad_metadata_before_building_or_loading_weights(self):
        record = {
            "format": self.b.FORMAT,
            "origin_sha256": self.b.source.WEIGHTS,
            "category_ids": self.b.source.IDS,
            "config": b"{}",
            "side": 640,
            "kind": "margins",
            "state": {},
        }
        for field, value in [
            ("format", "unknown"),
            ("origin_sha256", "unverified"),
            ("category_ids", list(reversed(self.b.source.IDS))),
            ("config", b'{"model_type": "foreign"}'),
        ]:
            with self.subTest(field=field):
                self.t.save({**record, field: value}, self.path)
                with self.assertRaises(ValueError):
                    self.b.load(self.path, "cpu")

    def test_detector_has_only_the_new_final_head_and_passes_five_features(self):
        t = self.t

        class FakeCore(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(num_denoising=100)
                self.denoising_class_embed = t.nn.Embedding(2, 1)
                self.decoder = t.nn.Module()
                self.decoder.layers = t.nn.ModuleList(t.nn.Identity() for _ in range(3))
                self.decoder.class_embed = t.nn.Linear(8, 1)
                self.decoder.lqe_layers = t.nn.Linear(8, 1)
                # Count the expected core parameters without allocating their storage.
                self.frozen = t.nn.Parameter(t.empty(10_222_962, device="meta"))

            def forward(self, rgb):
                return output

        states = t.randn(3, 3, 300, 256)
        output = SimpleNamespace(
            intermediate_hidden_states=states,
            last_hidden_state=states[-1].clone(),
            intermediate_predicted_corners=t.randn(3, 1, 300, 132),
            initial_reference_points=t.rand(3, 1, 300, 4),
            intermediate_reference_points=t.rand(3, 1, 300, 4),
        )
        head = self.b.QueryHead("joint").eval()
        model = self.b.QueryDetector(FakeCore(), head, 320)
        self.assertFalse(hasattr(model.core, "denoising_class_embed"))
        decoder = model.core.decoder
        for i in range(3):
            z = t.rand(2, 7, 256)
            self.assertIs(decoder.class_embed[i](z), z)
            self.assertIs(decoder.lqe_layers[i](z, None), z)
        with patch.object(head, "forward", wraps=head.forward) as call:
            scores, boxes = model(t.rand(3, 3, 320, 320))
        self.assertEqual(scores.shape, (3, 300, 80))
        self.assertEqual(boxes.shape, (3, 300, 4))
        self.assertEqual(call.call_count, 1)
        expected = (
            output.intermediate_hidden_states[2],
            output.intermediate_hidden_states[1],
            output.intermediate_predicted_corners[:, 0],
            output.initial_reference_points[:, 0],
            output.intermediate_reference_points[:, 0],
        )
        for item, ref in zip(call.call_args.args, expected, strict=True):
            self.assertTrue(t.equal(item, ref))
        for rgb in (t.empty(2, 3, 384, 384), t.empty(2, 3, 320, 320, dtype=t.uint8)):
            with self.assertRaisesRegex(ValueError, "float32 RGB"):
                model(rgb)
        # With three decoder layers and B=3, a layout swap preserves all shapes.
        output.intermediate_hidden_states = states.transpose(0, 1)
        with self.assertRaisesRegex(ValueError, "decoder states"):
            model(t.rand(3, 3, 320, 320))

    @unittest.skipUnless(
        os.environ.get("VV_QUERY_ORIGIN") and os.environ.get("VV_QUERY_IMAGE"),
        "Set VV_QUERY_ORIGIN and VV_QUERY_IMAGE to test pretrained CPU parity",
    )
    def test_real_detector_reload_without_origin_or_network(self):
        t, b = self.t, self.b
        origin = Path(os.environ["VV_QUERY_ORIGIN"])
        image = Path(os.environ["VV_QUERY_IMAGE"])
        _, pixels = b.source.read_image(image, 640)
        rgb = b.source.pixel_values([pixels, pixels[::-1], pixels[:, ::-1]], "cpu")
        donor = b.source.load_source(origin, "cpu")
        with t.no_grad():
            out = donor(rgb)
            features = (
                out.intermediate_hidden_states[-1],
                out.intermediate_hidden_states[-2],
                out.intermediate_predicted_corners[:, -1],
                out.initial_reference_points[:, -1],
                out.intermediate_reference_points[:, -1],
            )
        counts = {"margins": 10_256_292, "motion": 10_285_620, "joint": 10_291_000}
        for kind in b.KINDS:
            path = self.root / f"{kind}.pt"
            head = b.QueryHead(kind)
            with t.no_grad():
                head.semantic.load_state_dict(
                    donor.decoder.class_embed[-1].state_dict()
                )
                # Exercise the learned corrections instead of comparing zero outputs.
                for p in head.parameters():
                    if p.requires_grad:
                        p.add_(t.randn_like(p) * 0.003)
                expected = head.eval()(*features)
                cached = head(*b.source.parts(b.source.pack(out))[:-1])
            head.train()
            b.export(origin, head, 640, path)
            self.assertTrue(head.training)
            self.assertTrue(head.confidence.weight.requires_grad)
            record = t.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(record["config"], (origin / "config.json").read_bytes())
            self.assertFalse(
                any(
                    "class_embed" in key or "lqe_layers" in key
                    for key in record["state"]
                )
            )
            with (
                patch.object(b.source, "load_source", side_effect=AssertionError),
                patch("socket.socket.connect", side_effect=AssertionError),
                patch("socket.getaddrinfo", side_effect=AssertionError),
            ):
                model = b.load(path, "cpu")
                self.assertEqual((model.side, model.kind), (640, kind))
                self.assertFalse(model.training)
                self.assertEqual(
                    sum(p.numel() for p in model.parameters()), counts[kind]
                )
                with t.inference_mode():
                    actual = model(rgb)
            for prediction, reference, packed in zip(
                actual, expected, cached, strict=True
            ):
                t.testing.assert_close(prediction, reference, rtol=0, atol=0)
                # The wider row stride in the training cache can change GEMM rounding.
                t.testing.assert_close(prediction, packed, rtol=1e-5, atol=5e-5)

        record["state"]["head.semantic.bias"][0] += 1
        t.save(record, self.path)
        with self.assertRaisesRegex(ValueError, "Changed VV Query"):
            b.load(self.path, "cpu")
