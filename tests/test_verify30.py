"""Small synthetic CUDA reports exercise the verifier, including rehashed corruptions."""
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

from PIL import Image

from tools import verify30 as v
from volokitin_vision.datasets.coco import Dataset, Frame, pixel_digest
from volokitin_vision.detectors import Category


def encode(obj):
    return json.dumps(obj, allow_nan=False).encode()


def records(rows):
    return b"".join(encode(r)+b"\n" for r in rows)


def observation(frame, rep, method):
    from benchmarks import pilot30, routes30

    whole = [0, 0, frame.width, frame.height]
    grid = [list(crop) for crop in v.grid(frame.width, frame.height, 1024, 192)]
    signals = {"proposals": [[1, .9, 1., 1., 10., 10.]], "texture": [0]*len(grid)}
    stats = dict(weights_sha256=v.RF, retries=[], joins=[],
                 timings_ms=dict(decode=1., plan=.1, crop=.1, detector=2., project=.1, merge=.1, total=3.))
    if method in v.verify29.METHODS:
        control = v.verify29.METHODS[method]
        windows = grid if method == "grid1024" else [whole]
        stats.update(mode=control["mode"], input_size=control.get("input_size"),
                     windows=windows, batch_sizes=[len(windows)], calls=1, score=0., iou=.5,
                     dropped=dict(unknown_head=0, invalid_box=0, invalid_score=0, below_score=0, excluded_class=0))
        if method == "grid1024":
            stats.update(candidate_score_exclusive=0., seam_score_exclusive=.25, overview_tile_id=None)
        if method == "priority-4":
            stats.update(weights_sha256=v.verify29.COMBINED, iou=None, rf_weights=v.RF,
                         vote_weights=v.HEAD, vote_seed=42, vote_device="cpu", vote_windows=len(grid),
                         rf_inputs=len(grid)+4, rf_max_batch=4, rf_input_size=640, vote_iou=.5, extra_windows=[0])
    else:
        chosen = routes30.choose(method, frame.width, frame.height, frame.image_id, signals)
        windows = [whole] + [grid[i] for i in chosen]
        batches = [1, len(chosen)] if chosen else [1]
        stats.update(mode="route", input_size=640, chosen=chosen,
                     windows=windows, batch_sizes=batches, calls=len(batches))
    detections = [dict(category_id=1, name="person", score=.9, xyxy=[1., 1., 10., 10.], tile_id=0,
                       window=windows[0])]
    row = dict(ms=5., memory=dict(peak=1024, reserved_peak=2048), stats=stats, method=method, rep=rep,
               image_id=frame.image_id, pixel_sha256=frame.pixel_sha256, decode_ms=3.,
               prediction_sha256=pilot30.signature(detections))
    if not rep:
        row["detections"] = detections
        if method == "dense":
            row["route_input"] = signals
    return row


class Checks(unittest.TestCase):
    def test_texture_known_answers(self):
        for size, data, expected in (((1, 1), [1], 0), ((2, 1), [255, 0], 500_000),
                                     ((2, 2), [0, 255, 255, 0], 1_000_000),
                                     ((3, 1), [0, 0, 1], 980)):
            image = Image.new("L", size)
            image.putdata(data)
            self.assertEqual(v.texture(image), [expected])

    def test_kit_sha_is_checked_before_zip(self):
        with TemporaryDirectory() as tmp:
            kit = Path(tmp)/"kit.zip"
            kit.write_bytes(b"Unknown kit")
            with self.assertRaisesRegex(ValueError, "trusted kit"):
                v.kit_identity(kit, "0"*64)

    def test_return_must_use_local_protocol(self):
        blob = b"fixture"
        head = hashlib.sha256(blob).hexdigest()
        with TemporaryDirectory() as tmp, patch.object(v, "HEAD", head):
            kit = Path(tmp)/"kit.zip"
            for protocol in (None, b"changed"):
                with zipfile.ZipFile(kit, "w") as archive:
                    archive.writestr("__main__.py", b"")
                    archive.writestr("VV-Vote-22.vvpt", blob)
                    archive.writestr("kit.json", encode(dict(format="vv-pilot30/1", files={"VV-Vote-22.vvpt": head})))
                    if protocol is not None:
                        archive.writestr("benchmarks/protocol30.md", protocol)
                with self.assertRaisesRegex(ValueError, "kit protocol"):
                    v.kit_identity(kit, hashlib.sha256(kit.read_bytes()).hexdigest())

    def test_limit_applies_per_input_before_frame_cap(self):
        windows = [[0, 0, 40, 40], [40, 0, 80, 40]]
        person = dict(category_id=1, name="person", score=.9, xyxy=[1., 1., 10., 10.],
                      tile_id=0, window=windows[0])
        with self.assertRaisesRegex(ValueError, "RF input cap"):
            v.check_detections("grid1024", [person]*301, windows, {})

    def test_join_uses_local_tile_ids_after_preview(self):
        frame = Frame(Path("unused"), 1, 1500, 40, (), (), (), "a"*64)
        full = [0, 0, 1500, 40]
        stats = dict(mode="route", input_size=640, weights_sha256=v.RF, chosen=[0, 1],
                     windows=[full, [0, 0, 1024, 40], [476, 0, 1500, 40]], batch_sizes=[1, 2],
                     calls=2, retries=[], joins=[dict(detection=0, tile_ids=[1, 2])])
        windows, joins = v.geometry(frame, "dense", stats)
        box = dict(category_id=1, name="person", score=.9, xyxy=[400., 2., 1200., 35.],
                   tile_id=-1, window=full)
        v.check_detections("dense", [box], windows, joins)
        with self.assertRaisesRegex(ValueError, "source box"):
            v.check_detections("dense", [dict(box, score=.25)], windows, joins)

    def test_gates_not_interchangeable(self):
        methods = {k: dict(ap=.4, ap_small=.3, matched=dict(small_tp=7)) for k in v.METHODS}
        methods["reserve"]["ap_small"] = .5
        methods["whole2048"]["ap_small"] = .5
        times = {k: [5., 2., 4.] for k in v.METHODS}
        peaks = dict.fromkeys(v.METHODS, 10)
        summary = dict(methods=methods, elapsed_ms={k: dict(p95=5.) for k in v.METHODS},
                       cuda_gate=True, deployment_gate=False)
        v.check_gates(summary, times, peaks)
        methods["whole2048"]["ap_small"] = .4
        methods["focus"]["ap_small"] = .5
        summary.update(cuda_gate=False, deployment_gate=True)
        v.check_gates(summary, times, peaks)
        peaks["reserve"] += 1
        with self.assertRaisesRegex(ValueError, "deployment_gate"):
            v.check_gates(summary, times, peaks)


@unittest.skipUnless(find_spec("torch"), "needs the benchmark extra")
class ReturnTests(unittest.TestCase):
    def setUp(self):
        from benchmarks import pilot30

        root = Path(self.enterContext(TemporaryDirectory()))
        rgb = Image.new("RGB", (1200, 40))
        rgb.save(root/"frame.png")
        frame = Frame(root/"frame.png", 1, *rgb.size, ((1, (1., 1., 10., 10.)),), (1,), (("group_id", "g"),),
                      pixel_digest(rgb))
        self.data = Dataset(root, (Category(1, "person", 0),), (), (frame,))
        self.enterContext(patch.object(v, "DOMAINS", dict.fromkeys(v.DOMAINS, 1)))
        self.enterContext(patch.object(v.baselines18, "dataset", return_value=self.data))
        self.enterContext(patch.object(v, "kit_identity", return_value="b"*64))
        self.receipt = dict(format="vv-pilot30-results/1", kit_sha256="b"*64,
                            gpu=dict(index=0, name="NVIDIA GeForce RTX 3090", driver="550.12.1",
                                     uuid="GPU-11111111-2222-3333-4444-555555555555"),
                            versions=dict(python="3.12.8", torch="2.15.0+cu130", cuda="13.0",
                                          torchvision="0.30.0", numpy="2.3.0", pillow="12.0.0", rfdetr="1.13.2"),
                            started="2026-12-14T01:00:00+00:00", finished="2026-12-14T01:01:00+00:00")
        self.config = pilot30.configuration("cuda", "2.15.0+cu130", "1.13.2")
        self.files = {"config.json": encode(self.config)}
        rng = random.Random(v.SEED)
        for domain in v.DOMAINS:
            path = root/f"{domain}.jsonl"
            rows = [observation(f, rep, k) for rep in range(pilot30.REPEATS)
                    for f in rng.sample(list(self.data.valid), 1)
                    for k in rng.sample(pilot30.METHODS, len(pilot30.METHODS))]
            path.write_bytes(records(rows))
            self.files[path.name] = path.read_bytes()
            self.files[domain+".json"] = encode(pilot30.audit(self.data, path))

    def verify(self, changes=None, **edits):
        members = {**self.files, **(changes or {})}
        hashes = {k: hashlib.sha256(b).hexdigest() for k, b in members.items()}
        result = self.data.root/"results.zip"
        with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as z:
            for k, b in members.items():
                z.writestr(k, b)
            z.writestr("receipt.json", encode(dict(self.receipt, files=hashes, **edits)))
        return v.verify("kit.zip", result, self.data.root)

    def test_valid_return_can_fail_both_gates(self):
        output = self.verify()
        self.assertTrue(output["verified"])
        self.assertFalse(output["all_cuda_gates"])
        self.assertFalse(output["all_deployment_gates"])
        self.assertEqual(output["domains"]["uav"]["peak_allocated"]["grid1024"], 1024)

    def test_local_audit_rejects_missing_windows_and_incomplete_memory(self):
        from benchmarks import pilot30
        path = self.data.root/"edited.jsonl"
        for field in ("peak", "reserved_peak", "windows"):
            rows = list(map(json.loads, self.files["uav.jsonl"].splitlines()))
            for row in rows:
                if field != "windows":
                    row["memory"][field] = None
                elif row["method"] == "reserve":
                    row["stats"][field] = []
            path.write_bytes(records(rows))
            with self.assertRaises(ValueError):
                pilot30.audit(self.data, path)

    def test_receipt_and_protocol(self):
        for edit in (dict(kit_sha256="e"*64), dict(gpu=dict(self.receipt["gpu"], index=True)),
                     dict(finished="2026-12-14T00:00:00+00:00")):
            with self.assertRaises(ValueError):
                self.verify(**edit)
        for edit in ({"../extra": b"x"}, {"config.json": encode(dict(self.config, rf="0"*64))}):
            with self.assertRaises(ValueError):
                self.verify(edit)

    def test_rehashed_forged_summary(self):
        for path, value in ((("cuda_gate",), True), (("deployment_gate",), True),
                            (("inputs", "reserve"), 500),
                            (("peak_reserved", "whole2048"), 9999), (("elapsed_ms", "priority-4", "p95"), .001),
                            (("methods", "evidence", "ap"), .02)):
            report = obj = json.loads(self.files["native8.json"])
            for name in path[:-1]:
                obj = obj[name]
            obj[path[-1]] = value
            with self.assertRaisesRegex(ValueError, "Changed .*summary"):
                self.verify({"native8.json": encode(report)})

    def test_rehashed_requests(self):
        for rep, edit, message in (
            (0, lambda r: r.update(pixel_sha256="f"*64), "pixel"),
            (0, lambda r: r.update(rep=False), "order"),
            (0, lambda r: r.update(ms=1.), "time"),
            (0, lambda r: r.update(decode_ms=4.), "Decode"),
            (1, lambda r: r["memory"].update(reserved_peak=1), "peaks"),
            (0, lambda r: r["stats"].update(weights_sha256="a"*64), "input plan"),
            (0, lambda r: r["stats"].update(batch_sizes=[3]), "input plan"),
            (0, lambda r: r["stats"].update(chosen=[0]), "dense grid"),
            (0, lambda r: r["stats"].update(joins={}), "Invalid joins"),
            (0, lambda r: r["stats"].update(joins=[dict(detection=0, tile_ids=[0, 1])]), "local join"),
            (0, lambda r: r["detections"][0].update(tile_id=3), "provenance"),
            (0, lambda r: r["detections"][0].update(name="car"), "source box"),
            (0, lambda r: r["route_input"].update(texture=[0, 1]), "texture"),
            (0, lambda r: r["route_input"].update(proposals=[]), "Selected windows"),
            (0, lambda r: r["route_input"].update(proposals=[[1, .8, 1., 1., 10., 10.]]), "preview detections"),
            (0, lambda r: r["route_input"]["proposals"].append([1, .8, 1., 1., 10., 10.]), "overview ordering"),
            (0, lambda r: r.update(prediction_sha256="e"*64), "Prediction hash"),
            (1, lambda r: r.update(prediction_sha256="e"*64), "repeat"),
            (2, lambda r: r.update(detections=[]), "order"),
        ):
            rows = list(map(json.loads, self.files["native8.jsonl"].splitlines()))
            edit(next(r for r in rows if r["rep"] == rep and r["method"] == "dense"))
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.verify({"native8.jsonl": records(rows)})
