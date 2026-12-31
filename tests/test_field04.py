"""Contract tests for the portable VV Field detector. No downloads or CUDA required."""

import hashlib
import json
import unittest
import warnings
from importlib.metadata import version as installed
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors import Detection


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install field extra")
class Field04Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from volokitin_vision.detectors.field import v04

        cls.torch, cls.v04 = torch, v04
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.path = cls.root / "source.pt"
        with torch.random.fork_rng(devices=[]):
            net = v04.FieldNet(2)
        cls.record = dict(
            format="vv-field-0.4.0",
            version="0.4.0",
            categories=[(42, "crate"), (3, "person")],
            state=net.state_dict(),
        )
        torch.save(cls.record, cls.path)
        cls.model = load_model("field", device="cpu", checkpoint=cls.path)

    def test_strict_checkpoint_and_local_weights_alias(self):
        t = self.torch
        rng = t.get_rng_state()
        model = load_model("field", weights=self.path, device="cpu")
        self.assertTrue(t.equal(rng, t.get_rng_state()))
        self.assertEqual(
            [(c.head_index, c.category_id) for c in model.categories], [(0, 42), (1, 3)]
        )
        self.assertEqual(
            model.adapter.weights_sha256, hashlib.sha256(self.path.read_bytes()).hexdigest()
        )
        state = self.record["state"]
        for change in (
            dict(version="0.3.0"),
            dict(unknown=True),
            dict(categories=[(1, "person"), (1, "car")]),
            dict(categories=[(1, "person"), (2, "person")]),
            dict(categories=[(False, "x")]),
            dict(categories=["xy"]),
            dict(state=dict(state, std=t.zeros_like(state["std"]))),
            dict(state=dict(state, mean=state["mean"].double())),
            dict(state=dict(state, mean=t.full_like(state["mean"], float("nan")))),
            dict(state={}),
        ):
            with self.assertRaises(ValueError):
                self.v04.FieldDetector({**self.record, **change}, "unused", "cpu")

    def test_release_name_with_other_bytes_warns(self):
        import warnings

        v04 = self.v04
        blob = self.path.read_bytes()
        own = hashlib.sha256(blob).hexdigest()
        cases = (
            # file name, pinned releases, expected version, expected warning text
            ("VV-Field-v0.5.0.pt", {}, "custom", "is not a published file, not VV Field v0.5.0"),
            ("vv-field-v0.4.0.PT", {}, "custom", "is not a published file, not VV Field v0.4.0"),
            ("VV-Field-v0.5.0.pt", {own: "0.4.0"}, "0.4.0", "is the published v0.4.0 file, not VV Field v0.5.0"),
            ("VV-Field-v0.4.0.pt", {own: "0.4.0"}, "0.4.0", None),
            ("field.pt", {}, "custom", None),
            ("model.pt", {own: "0.5.0"}, "0.5.0", None),
        )
        for name, pins, version, text in cases:
            path = self.root / "named" / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(blob)
            with (
                self.subTest(name=name, pins=bool(pins)),
                patch.dict(v04.RELEASES, {**pins, "f" * 64: "0.5.0", "e" * 64: "0.4.0"}, clear=True),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                model = load_model("field", device="cpu", checkpoint=path)
                self.assertEqual(model.adapter.version, version)
                messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
                if text is None:
                    self.assertEqual(messages, [])
                else:
                    self.assertEqual(len(messages), 1)
                    self.assertIn(text, messages[0])
                    self.assertIn(own, messages[0])
                    ours = [w for w in caught if issubclass(w.category, UserWarning)]
                    self.assertEqual(ours[0].filename, __file__)
            path.unlink()

    def test_unreadable_file_gives_no_unsafe_advice(self):
        import io
        import pickle
        import random

        t = self.torch
        cases = [
            ("zeros", b"\0" * 4096, "read safely"),
            ("text", b"this is not a checkpoint", "read safely"),
            ("jpeg", b"\xff\xd8\xff\xe0" + b"\0" * 64, "read safely"),
            ("object", pickle.dumps(Path("other")), "read safely"),  # a class outside the allowed set
            ("empty", b"", "the file is empty"),
        ]
        record = {"format": "vv-field-0.4.0", "state": {"w": t.zeros(8)}}
        kinds = {}
        for kind, options in (("zip", {}), ("old", {"_use_new_zipfile_serialization": False})):
            stream = io.BytesIO()
            t.save(record, stream, **options)
            kinds[kind] = stream.getvalue()
        # A cut download, in both layouts PyTorch has written. Some cuts once ended in struct.error.
        cases += [(f"old-cut-{cut}", kinds["old"][:cut], "") for cut in (18, 19, 28, 29, 40, 120)]
        cases += [(f"zip-cut-{cut}", kinds["zip"][:cut], "") for cut in (1, 30, 200, len(kinds["zip"]) - 1)]
        chance = random.Random(4)
        for n in range(40):
            blob = bytearray(kinds["old" if n % 2 else "zip"])
            blob[chance.randrange(len(blob))] = chance.randrange(256)
            cases.append((f"flip-{n}", bytes(blob), ""))
        try:
            stream = io.BytesIO()
            t.jit.save(t.jit.trace(t.nn.Identity(), t.zeros(1)), stream)
            # PyTorch answers a TorchScript archive with the advice to load it another way.
            cases.append(("torchscript", stream.getvalue(), "read safely"))
        except Exception:
            pass  # this build has no TorchScript
        for name, blob, text in cases:
            path = self.root / f"{name}.pt"
            path.write_bytes(blob)
            with (
                self.subTest(name=name),
                warnings.catch_warnings(record=True) as told,
                self.assertRaises(ValueError) as caught,
            ):
                warnings.simplefilter("always")
                load_model("field", device="cpu", checkpoint=path)
            error, chain = caught.exception, []
            while error is not None:
                chain.append(str(error))
                error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
            self.assertIn("Cannot restore VV Field from", chain[0])
            self.assertIn(text, chain[0])
            # PyTorch advises weights_only=False or torch.jit.load, which would run code from the file.
            for word in ("weights_only", "torch.jit", "TorchScript"):
                self.assertNotIn(word, " ".join(chain), name)
            warned = " ".join(str(item.message) for item in told)
            for word in ("weights_only=False", "torch.jit", "TorchScript"):
                self.assertNotIn(word, warned, name)

    @contextmanager
    def reduced_precision(self):
        """Ask for TF32 and mixed precision as a caller's own code might, in a way that undoes exactly."""
        t = self.torch
        backends = t.backends
        if hasattr(backends.cuda.matmul, "fp32_precision"):
            kept = backends.fp32_precision  # the top level reports only its own value
            backends.fp32_precision = "tf32"
        else:
            kept = (backends.cudnn.allow_tf32, t.get_float32_matmul_precision())
            backends.cudnn.allow_tf32 = True
            t.set_float32_matmul_precision("high")
        try:
            with t.autocast("cpu", dtype=t.bfloat16):
                yield
        finally:
            if isinstance(kept, str):
                backends.fp32_precision = kept
            else:
                backends.cudnn.allow_tf32 = kept[0]
                t.set_float32_matmul_precision(kept[1])

    def test_whole_defaults_and_class_aware_suppression(self):
        image = Image.new("RGB", (1280, 640))
        image.putpixel((0, 0), (1, 2, 3))
        # Two same-class boxes at IoU 0.538 must pass the per-view 0.55 NMS intact.
        data = self.torch.tensor(
            [
                [
                    [0, 0, 100, 100, 0, 0.95],
                    [30, 0, 130, 100, 0, 0.9],
                    [0, 0, 100, 100, 1, 0.8],
                    [0, 0, 100, 100, 0, 0.7],
                    [300, 70, 400, 180, 1, 0.25],
                ]
            ]
        )
        with patch.object(self.v04, "decode", return_value=data):
            result = self.model.predict(image)
        self.assertEqual(result.stats["mode"], "whole")
        self.assertEqual(result.stats["iou"], 0.55)
        self.assertEqual(result.stats["input_size"], 640)
        self.assertEqual(result.stats["windows"], [(0, 0, 1280, 640)])
        self.assertEqual([d.category_id for d in result.detections], [42, 42, 3])
        self.assertEqual(result.detections[1].xyxy, (60, 0, 260, 200))
        # Weights in the v0.4.0 format that match no published file are custom.
        self.assertEqual(result.version, "custom")
        self.assertIs(result.stats["verified_release"], False)
        self.assertIs(result.stats["uniform_rgb_guard"], True)

    def test_uniform_view_returns_nothing_and_keeps_the_batch(self):
        flat = Image.new("RGB", (1920, 1080), (114, 114, 114))
        near = flat.copy()
        near.putpixel((1919, 1079), (114, 114, 115))
        adapter = self.model.adapter
        row = [0, 0, 100, 100, 0, 0.95]
        with patch.object(self.v04, "decode") as decode:
            self.assertEqual(self.model.predict(flat).detections, [])
            self.assertEqual(adapter.coco_batch([flat, flat], [4, 9]), [[], []])
            decode.assert_not_called()
            # A mixed batch still runs whole, so the other view is unchanged.
            decode.return_value = self.torch.tensor([[row], [row], [row]])
            found = adapter.predict_batch([flat, near, flat], 0.25)
            self.assertEqual(len(decode.call_args.args[1]), 3)
        self.assertEqual([len(rows) for rows in found], [0, 1, 0])
        self.assertEqual(found[1][0].xyxy, (0, 0, 300, 300))

    def test_memory_layout_follows_the_platform(self):
        t, v04 = self.torch, self.v04
        cases = (
            ("darwin", "arm64", "cpu", t.contiguous_format),
            ("darwin", "arm64", "mps", t.channels_last),
            ("darwin", "x86_64", "cpu", t.channels_last),
            ("linux", "x86_64", "cpu", t.channels_last),
            ("linux", "aarch64", "cpu", t.channels_last),
            ("linux", "x86_64", "cuda", t.channels_last),
            ("win32", "AMD64", "cpu", t.channels_last),
            ("linux", "arm64", "cpu", t.channels_last),
        )
        for system, machine, device, expected in cases:
            with (
                self.subTest(system=system, machine=machine, device=device),
                patch.object(v04, "sys", SimpleNamespace(platform=system)),
                patch.object(v04.platform, "machine", return_value=machine),
            ):
                self.assertIs(v04.memory_format(device), expected)
                self.assertIs(v04.memory_format(t.device(device)), expected)
        for system, machine, expected in (("darwin", "arm64", t.contiguous_format),
                                          ("linux", "x86_64", t.channels_last)):
            with (
                self.subTest(weights=system),
                patch.object(v04, "sys", SimpleNamespace(platform=system)),
                patch.object(v04.platform, "machine", return_value=machine),
            ):
                built = load_model("field", device="cpu", checkpoint=self.path).adapter
            weights = [p for p in built.net.parameters() if p.ndim == 4 and min(p.shape) > 1]
            self.assertTrue(weights)
            self.assertTrue(all(p.is_contiguous(memory_format=expected) for p in weights))
            self.assertIs(built._memory_format, expected)
        adapter = self.model.adapter
        image = Image.new("RGB", (64, 48))
        image.putpixel((1, 1), (9, 9, 9))
        data = t.tensor([[[0, 0, 10, 10, 0, 0.9]]])
        for layout in (t.contiguous_format, t.channels_last):
            with (
                self.subTest(layout=layout),
                patch.object(adapter, "_memory_format", layout),
                patch.object(adapter, "net") as net,
                patch.object(v04, "decode", return_value=data),
            ):
                adapter.predict_batch([image], 0.25)
            batch = net.call_args.args[0]
            self.assertEqual(tuple(batch.shape), (1, 3, 640, 640))
            self.assertTrue(batch.is_contiguous(memory_format=layout))

    def test_batch_and_mode_limits(self):
        image = Image.new("RGB", (64, 32))
        for opts in (
            dict(mode="context"),
            dict(mode="native"),
            dict(tile_size=640),
            dict(mode="tiled", tile_size=512),
            dict(mode="tiled", overlap=192),
            dict(input_size=320),
            dict(batch_size=9),
            dict(iou=0.1),
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.model.predict(image, **opts)

    def test_tile_policy_with_custom_merger_or_planner(self):
        image = Image.new("RGB", (727, 650))
        adapter = self.model.adapter
        with patch.object(
            adapter, "predict_batch", side_effect=lambda images, score: [[] for _ in images]
        ):
            a = self.model.predict(image, mode="tiled", merger=lambda rows, iou: list(rows))
            b = self.model.predict(image, mode="tiled", planner=lambda im: [(0, 0, 300, 300)])
            c = self.model.predict(image, mode="tiled", tile_size=448)
        self.assertEqual(a.stats["batch_sizes"], [4, 1])
        self.assertEqual(a.stats["windows"][0], (0, 0, 727, 650))
        self.assertIsNone(b.stats.get("overview_tile_id"))
        self.assertEqual(c.stats["overlap"], 192)
        self.assertEqual(c.stats["detail_size"], 448)

    def test_geometry_and_edge_filter(self):
        views = self.v04.Views(640, 256)
        self.assertEqual(len(views(Image.new("RGB", (7680, 4320)))), 221)

        def detection(x, right):
            return Detection(42, "crate", 0.9, (x, 1, right, 50), 1, (0, 0, 640, 640))

        self.assertTrue(views.eligible(detection(0, 248)))
        self.assertFalse(views.eligible(detection(0, 249)))
        self.assertFalse(views.eligible(detection(600, 637)))
        self.assertTrue(views.eligible(detection(600, 636)))
        self.assertEqual(views(Image.new("RGB", (640, 335))), [(0, 0, 640, 335)])
        canvas, size = self.v04.prepare(Image.new("RGB", (4, 8), "white"))
        self.assertEqual(size, (320, 640))
        self.assertEqual(canvas[0, 319, 0], 255)
        self.assertEqual(canvas[0, 320, 0], 114)

    def test_raw_coco_export_uses_dataset_ids_and_unrounded_width(self):
        adapter = self.model.adapter
        output = [(1.2, 1.7, [[1.1, 2.2, 3.3, 5.5, 1, 0.6]])]
        with patch.object(adapter, "_decoded", return_value=output):
            box = adapter.coco_batch([None], [415])[0][0]
        self.assertEqual((box["image_id"], box["category_id"]), (415, 3))
        self.assertEqual(box["bbox"], [1.2 * 1.1, 1.7 * 2.2, 1.2 * (3.3 - 1.1), 1.7 * (5.5 - 2.2)])

    @unittest.skipUnless(find_spec("pycocotools"), "Install coco extra")
    def test_coco_report_uses_original_references_and_stages_failures(self):
        from volokitin_vision.detectors.field.v04 import coco

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "report"
            (root / "annotations").mkdir()
            (root / "val2017").mkdir()
            labels = root / "annotations/instances_val2017.json"
            labels.write_text(
                json.dumps(
                    {
                        "categories": [{"id": 3, "name": "person"}, {"id": 42, "name": "crate"}],
                        "images": [{"id": 13, "width": 100, "height": 50, "file_name": "a.jpg"}],
                        "annotations": [
                            {
                                "id": i,
                                "category_id": cid,
                                "image_id": 13,
                                "bbox": [0, 0, 10, 10],
                                "area": 100,
                                "iscrowd": 0,
                            }
                            for i, cid in enumerate([3, 42], 1)
                        ],
                    }
                )
            )
            adapter = self.model.adapter
            with self.assertRaisesRegex(ValueError, "original"):
                coco.evaluate(adapter, root, out)
            pin = hashlib.sha256(labels.read_bytes()).hexdigest()
            with patch.object(coco, "LABELS", pin):
                with self.assertRaisesRegex(ValueError, "COCO-80"):
                    coco.evaluate(adapter, root, out)
                with patch.object(adapter, "categories", self.model.categories[::-1]):
                    with self.assertRaises(FileNotFoundError):
                        coco.evaluate(adapter, root, out)
                    self.assertFalse(out.exists())
                    Image.new("RGB", (100, 50)).save(root / "val2017/a.jpg")
                    def levels():
                        return [getattr(owner, name) for owner, name in coco._tf32_switches()[0]]

                    before, during = levels(), []

                    def decoded(*args, **kwargs):
                        during.append((coco.tf32_disabled(), coco.autocast_active("cpu")))
                        return [(1.0, 1.0, [[0, 0, 10, 10, i, 0.8] for i in [0, 1]])]

                    # Start from the opposite of the protocol: TF32 and mixed precision asked for.
                    with self.reduced_precision():
                        asked = levels()
                        self.assertEqual((coco.tf32_disabled(), coco.autocast_active("cpu")), (False, True))
                        with patch.object(adapter, "_decoded", side_effect=decoded):
                            metrics = coco.evaluate(adapter, root, out)
                        self.assertEqual(during, [(True, False)])
                        self.assertEqual((levels(), coco.autocast_active("cpu")), (asked, True))
                        # Without the guard the report has to say what was in force.
                        loose = root / "loose"
                        with (
                            patch.object(coco, "full_precision", nullcontext),
                            patch.object(adapter, "_decoded", side_effect=decoded),
                        ):
                            coco.evaluate(adapter, root, loose)
                        self.assertEqual(during[1], (False, True))
                        told = json.loads((loose / "report.json").read_text())
                        self.assertEqual((told["precision"], told["tf32"]), ("mixed", True))
                    # The caller's settings follow their parent again once it lets go.
                    self.assertEqual(levels(), before)
                    self.assertAlmostEqual(metrics["AP"], 100)
                    report = json.loads((out / "report.json").read_text())
                    self.assertEqual(
                        report["predictions_sha256"],
                        hashlib.sha256((out / "predictions.jsonl").read_bytes()).hexdigest(),
                    )
                    # The report states the precision it ran at and the software behind it.
                    self.assertEqual((report["precision"], report["tf32"]), ("FP32", False))
                    self.assertEqual(report["environment"]["packages"]["torch"], installed("torch"))
                    self.assertIn("pycocotools", report["environment"]["packages"])
                    self.assertEqual((report["version"], report["verified_release"]), ("custom", False))
                    with self.assertRaises(FileExistsError):
                        coco.evaluate(adapter, root, out)
