"""Tiny artificial receipts test the verification path without running any models."""
from __future__ import annotations

import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from tools import verify29 as v
from volokitin_vision.datasets.coco import Dataset, Frame
from volokitin_vision.detectors import Category


def encode(value):
    return json.dumps(value).encode()


def observation(rep, key):
    window = [0, 0, 40, 40]
    native = key == "priority-4"
    stats = dict(mode=v.METHODS[key]["mode"], windows=[window], batch_sizes=[1], calls=1, score=0.,
                 iou=None if native else .5, retries=[], input_size=v.METHODS[key].get("input_size"),
                 weights_sha256=v.COMBINED if native else v.RF, joins=[],
                 dropped=dict(unknown_head=0, invalid_box=0, invalid_score=0, below_score=0, excluded_class=0),
                 timings_ms=dict(decode=1., plan=.1, crop=.1, detector=2., project=.1, merge=.1, total=3.))
    if native:
        stats.update(rf_weights=v.RF, vote_weights=v.HEAD, vote_seed=42, vote_device="cpu",
                     vote_windows=1, rf_inputs=5, rf_max_batch=4, rf_input_size=640, vote_iou=.5, extra_windows=[0])
    if key == "grid1024":
        stats.update(candidate_score_exclusive=0., seam_score_exclusive=.25, overview_tile_id=None)
    d = dict(category_id=1, name="person", score=.9, xyxy=[1., 1., 10., 10.], tile_id=0, window=window)
    return dict(ms=5., memory=dict(peak=1024, reserved_peak=2048), stats=stats, method=key, rep=rep, image_id=1,
                pixel_sha256="a"*64, decode_ms=3., detections=[d])


class FormatTests(unittest.TestCase):
    def test_strict_json(self):
        for text in ('{"x":0,"x":1}', 'NaN', 'Infinity', '1e500'):
            with self.assertRaises(ValueError):
                v.decode(text)
        self.assertFalse(v.same({"x": [True]}, {"x": [1]}))

    def test_trusted_hash(self):
        with TemporaryDirectory() as tmp:
            kit = Path(tmp)/"kit.zip"
            kit.write_bytes(b"Unknown kit")
            with self.assertRaisesRegex(ValueError, "trusted kit"):
                v.kit_identity(kit, "0"*64)


@unittest.skipUnless(find_spec("torch"), "needs the benchmark extra")
class ReturnTests(unittest.TestCase):
    def setUp(self):
        from benchmarks import limits28

        root = Path(self.enterContext(TemporaryDirectory()))
        frame = Frame(root/"unused", 1, 40, 40, ((1, (1., 1., 10., 10.)),), (1,), (("group_id", "g"),), "a"*64)
        self.data = Dataset(root, (Category(1, "person", 0),), (), (frame,))
        self.enterContext(patch.object(v, "DOMAINS", dict.fromkeys(v.DOMAINS, 1)))
        self.enterContext(patch.object(v.baselines18, "dataset", return_value=self.data))
        self.enterContext(patch.object(v, "kit_identity", return_value="b"*64))
        self.receipt = dict(format="vv-pilot29-results/1", kit_sha256="b"*64,
                            gpu=dict(index=0, name="NVIDIA GeForce RTX 3090", driver="550.12.1",
                                     uuid="GPU-11111111-2222-3333-4444-555555555555"),
                            versions=dict(python="3.12.8", torch="2.15.0+cu130", cuda="13.0",
                                          torchvision="0.30.0", numpy="2.3.0", pillow="12.0.0", rfdetr="1.13.2"),
                            started="2026-12-14T01:00:00+00:00", finished="2026-12-14T01:01:00+00:00")
        self.config = dict(device="cuda", torch="2.15.0+cu130", version="1.13.2", rf=v.RF, checkpoint=v.HEAD,
                           seed=v.SEED, repeats=3, warmup=2, methods=v.METHODS)
        self.files = {"config.json": encode(self.config)}
        rng = random.Random(v.SEED)
        for domain in v.DOMAINS:
            path = root/f"{domain}.jsonl"
            rows = [observation(rep, k) for rep, _, order in limits28.schedule(self.data.valid, rng) for k in order]
            path.write_bytes(b"".join(encode(r)+b"\n" for r in rows))
            self.files[path.name] = path.read_bytes()
            self.files[domain+".json"] = encode(limits28.audit(self.data, path, None))

    def verify(self, files=None, receipt=None):
        members = self.files if files is None else files
        receipt = self.receipt if receipt is None else receipt
        hashes = {k: hashlib.sha256(b).hexdigest() for k, b in members.items()}
        result = self.data.root/"results.zip"
        with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as z:
            for k, b in members.items():
                z.writestr(k, b)
            z.writestr("receipt.json", encode(dict(receipt, files=hashes)))
        return v.verify("kit.zip", result, self.data.root)

    def test_valid_return_can_fail_gate(self):
        output = self.verify()
        self.assertTrue(output["verified"])
        self.assertFalse(output["all_cuda_gates"])
        self.assertEqual(output["domains"]["uav"]["peak_allocated"]["grid1024"], 1024)

    def test_receipt_and_protocol(self):
        for edit in (dict(kit_sha256="e"*64), dict(gpu=dict(self.receipt["gpu"], index=True)),
                     dict(finished="2026-12-14T00:00:00+00:00")):
            with self.assertRaises(ValueError):
                self.verify(receipt=dict(self.receipt, **edit))
        for edit in ({"../extra": b"x"}, {"config.json": encode(dict(self.config, rf="0"*64))}):
            with self.assertRaises(ValueError):
                self.verify({**self.files, **edit})

    def test_rehashed_forged_summary(self):
        for path, value in ((("cuda_gate",), True), (("peak_reserved", "whole2048"), 9999),
                            (("elapsed_ms", "priority-4", "p95"), .001), (("methods", "grid1024", "ap"), .02)):
            report = obj = json.loads(self.files["native8.json"])
            for name in path[:-1]:
                obj = obj[name]
            obj[path[-1]] = value
            with self.assertRaisesRegex(ValueError, "Changed .* summary"):
                self.verify({**self.files, "native8.json": encode(report)})

    def test_rehashed_inconsistent_requests(self):
        for edit, message in ((lambda r: r.reverse(), "order"), (lambda r: r[0].update(pixel_sha256="f"*64), "pixel"),
                              (lambda r: r[0].update(rep=False), "order"), (lambda r: r[0].update(ms=1.), "time"),
                              (lambda r: r[1].update(decode_ms=4.), "Decode"),
                              (lambda r: r[0]["memory"].update(reserved_peak=1), "peaks"),
                              (lambda r: r[0]["stats"].update(weights_sha256="a"*64), "input plan"),
                              (lambda r: r[0]["detections"][0].update(name="car"), "source box"),
                              (lambda r: r[0]["detections"][0].update(tile_id=1), "provenance")):
            rows = list(map(json.loads, self.files["native8.jsonl"].splitlines()))
            edit(rows)
            raw = b"".join(encode(row)+b"\n" for row in rows)
            with self.assertRaisesRegex(ValueError, message):
                self.verify({**self.files, "native8.jsonl": raw})
