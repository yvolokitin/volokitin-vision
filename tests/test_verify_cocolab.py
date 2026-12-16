"""Synthetic COCO Lab returns. Exercise real wire transport with no models or GPUs."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from tools import cocolab_results as wire
from tools import pack_cocolab as kit
from tools import verify_cocolab as audit
from tools.field_runtime import encode, sha


def observation(step):
    lr = (
        kit.TRAIN["lr"]
        * min(1.0, 0.1 + step / min(200, kit.STEPS * 0.1))
        * (0.12 + 0.88 * (1 + math.cos(math.pi * (step - 1) / kit.STEPS)) / 2)
    )
    return (
        json.dumps({"step": step, "lr": lr, "loss": 2.0, "seconds": step / 10}) + "\n"
    ).encode()


class VerifyCOCO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        labels = SimpleNamespace(
            imgs={
                i: {"file_name": f"{i:012d}.jpg", "width": 640, "height": 480}
                for i in range(1, 5001)
            },
            cats={
                i: {"name": "person" if i == 1 else f"c{i}"}
                for i in sorted(wire._CATEGORIES)
            },
        )
        cls.labels = labels
        cls.classes = [
            {"name": v["name"], "category_id": i, "ap": 25.0}
            for i, v in labels.cats.items()
        ]
        cls.metrics = {
            k: 25.0
            for k in [
                "AP",
                "AP50",
                "AP75",
                "AP_S",
                "AP_M",
                "AP_L",
                "AR1",
                "AR10",
                "AR100",
                "AR_S",
                "AR_M",
                "AR_L",
            ]
        }
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "raw", Path(d) / "packed"
            row = {
                "image_id": 1,
                "category_id": 1,
                "bbox": [2.0, 1.0, 44.0, 33.0],
                "score": 0.75,
            }
            src.write_bytes(
                b"".join(
                    (
                        json.dumps({"id": i, "rows": [row] if i == 1 else []}) + "\n"
                    ).encode()
                    for i in labels.imgs
                )
            )
            cls.transport = wire.pack_predictions(src, dst)
            cls.packed = dst.read_bytes()

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(kit, "STEPS", 50))
        self.enterContext(
            patch.object(kit, "TRAIN", dict(kit.TRAIN, steps=50, save=25, finish=5))
        )
        self.app = self.root / "kit.zip"
        # These would raise if a returned program were ever imported.
        trap = b"raise RuntimeError('must never execute')"
        kit.archive(
            self.app,
            {
                "tools/pack_field32.py": trap,
                "volokitin_vision/__init__.py": trap,
                "LICENSE": b"license",
                "plan.json": encode(kit.plan()),
                "source-wheel.sha256": b"2" * 64,
            },
        )
        self.identity = sha(self.app)
        self.output = self.root / "verified"
        self.results = self.root / "results.zip"
        self.enterContext(patch.object(audit, "load_labels", return_value=self.labels))

        def fake_score(labels, detections, classes):
            self.assertIs(labels, self.labels)
            self.assertEqual(len(detections), 1)
            classes.extend(self.classes)
            return self.metrics

        self.score = self.enterContext(
            patch.object(audit, "score", side_effect=fake_score)
        )
        self.files = {"plan.json": encode(kit.plan()), audit.PROOF: self.packed}
        cards = {}
        for i, job in enumerate(kit.JOBS):
            uid = f"GPU-00000000-0000-0000-0000-{i:012d}"
            env = {
                "torch": "2.10.0+cu128",
                "cuda": "12.8",
                "python": "3.12.2",
                "torchvision": "0.25",
                "pycocotools": "2.0.11",
                "numpy": "2.0",
                "pillow": "11",
            }
            cards[str(i)] = {
                "kit_sha256": self.identity,
                "driver": "580.23",
                "uuid": uid,
                "versions": env,
                "probe": {"loss": [1.0, 2.0], "detections": 1, "portable_bytes": 1234},
            }
            self.add_job(job, uid, env)
        self.files["runs.json"] = encode(
            [
                {
                    "kit_sha256": self.identity,
                    "cards": cards,
                    "data": "/data",
                    "start": "2026-01-01T00:00:00+00:00",
                }
            ]
        )

    def add_job(self, job, uid, env):
        trial = kit.trial_id(self.identity, job)
        base = f"/work/jobs/{job}"
        options = dict(
            kit.TRAIN,
            **kit.plan()["jobs"][job],
            root="/data",
            coco="/data/train2017",
            output=base + "/fit",
            checkpoint=base + "/parent.pt",
            device="cuda",
            smoke=False,
            subset=None,
            native=None,
            cache=None,
            trial_id=trial,
            sha256="e" * 64,
            training={"coco80": [118253, 849779]},
            manifest=kit.MANIFEST,
            domains=["coco80"] * 10,
            category_ids=list(self.labels.cats),
            names=[c["name"] for c in self.classes],
        )
        del options["workers"]
        summary = {
            "frames": 256,
            "fps": 20.0,
            "mean_ms": 50.0,
            "p50_ms": 50.0,
            "p95_ms": 50.0,
        }
        speed = {
            "warmup": 4,
            "repeats": 2,
            "score": 0.25,
            "summary": summary,
            "rows": [
                {
                    "file": f"{i:012d}.jpg",
                    "repeat": rep,
                    "width": 640,
                    "height": 480,
                    "count": int(i == 1),
                    "seconds": 0.05,
                }
                for rep in range(2)
                for i in range(1, 129)
            ],
        }
        files = {
            f"VV-COCO-{job}.zip": "e" * 64,
            f"VV-COCO-{job}.bin": self.transport["packed_sha256"],
            "portable.pt": "b" * 64,
            "predictions.jsonl": self.transport["predictions_sha256"],
        }
        evaluation = {
            "checkpoint_sha256": files["portable.pt"],
            "labels_sha256": kit.LABELS,
            "frames": 5000,
            "category": "COCO-80",
            "maxDets": 100,
            "device": "cuda",
            "recipe": kit.RECIPES["fast"],
            "predictions_sha256": files["predictions.jsonl"],
            "metrics": self.metrics,
            "by_category": self.classes,
        }
        self.files[f"{job}/fit/options.json"] = encode(options)
        self.files[f"{job}/speed.json"] = encode(speed)
        self.files[f"{job}/fit/loss.jsonl"] = b"".join(
            observation(s) for s in (1, 25, 50)
        )
        self.files[f"{job}/complete.json"] = encode(
            {
                "kit_sha256": self.identity,
                "job": job,
                "uuid": uid,
                "versions": env,
                "trial_id": trial,
                "attempt_start": "2026-01-01T00:00:01+00:00",
                "finish": "2026-01-01T00:01:00+00:00",
                "post_fit": False,
                "resumed": False,
                "peak_allocated_bytes": 1000000000,
                "source_sha256": "a" * 64,
                "speed_sha256": kit.digest(encode(speed)),
                "options_sha256": kit.digest(encode(options)),
                "files": files,
                "speed": summary,
                "checkpoint_step": 76000 + kit.STEPS,
                "parameters": 9838084 if kit.JOBS[job][0] else 9580431,
                "evaluation": evaluation,
                "transport": self.transport,
            }
        )

    def bundle(self):
        receipt = {
            "kit_sha256": self.identity,
            "files": {k: kit.digest(v) for k, v in self.files.items()},
        }
        self.results.unlink(missing_ok=True)
        kit.archive(self.results, {**self.files, "receipt.json": encode(receipt)})

    def verify(self, *artifacts, app=None):
        self.bundle()
        return audit.verify(
            self.results, self.identity, self.root, self.output, artifacts, app=app
        )

    def test_only_transferred_predictions_are_marked_replayed(self):
        report = self.verify()
        self.assertEqual(report["replayed"], ["wide-rank"])
        self.assertEqual(report["reported_only"], ["base", "rank", "wide"])
        self.assertNotIn("recomputed", report["jobs"]["base"])
        self.assertEqual(report["jobs"]["wide-rank"]["recomputed"], self.metrics)
        self.assertEqual(
            sha(self.output / "wide-rank/predictions.jsonl"),
            self.transport["predictions_sha256"],
        )
        self.assertEqual(report, json.loads((self.output / "report.json").read_bytes()))
        with self.assertRaisesRegex(ValueError, "new directory"):
            self.verify()

    def test_optional_predictions_and_wrong_or_duplicate_artifacts(self):
        path = self.root / "VV-COCO-rank.bin"
        path.write_bytes(self.packed + b"x")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.verify(path)
        path.write_bytes(self.packed)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.verify(path, path)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.verify(path)["replayed"], ["rank", "wide-rank"])
        self.assertEqual(self.score.call_count, 2)

    def test_portable_model_requires_the_exact_pinned_code(self):
        job = "wide-rank"
        key = f"{job}/complete.json"
        model = self.root / f"VV-COCO-{job}.zip"
        code, wheel = audit.model_files(self.app, self.identity)
        payload = b"not a pickle"
        manifest = {
            "format": "vv-field-transport/1",
            "source_sha256": "a" * 64,
            "payload_sha256": kit.digest(payload),
            "wheel_sha256": wheel,
            "architecture": "vv-field-wide/1",
            "recipe_sha256": kit.digest(encode(kit.RECIPES)),
            "step": 76000 + kit.STEPS,
        }
        for modified in (True, False):
            model.unlink(missing_ok=True)
            files = {**code, "weights.bin": payload, "manifest.json": encode(manifest)}
            if modified:
                files["field_transport.py"] += b"\n"
            kit.archive(model, files)
            row = json.loads(self.files[key])
            row["files"][model.name] = sha(model)
            self.files[key] = encode(row)
            with self.assertRaisesRegex(ValueError, "--kit"):
                self.verify(model)
            if modified:
                with self.assertRaisesRegex(ValueError, "code differs"):
                    self.verify(model, app=self.app)
        self.assertEqual(
            self.verify(model, app=self.app)["model_archives_checked"], [job]
        )

    def test_no_missing_or_extra_members_and_no_untrusted_paths(self):
        data = self.files.pop(audit.PROOF)
        with self.assertRaisesRegex(ValueError, "member"):
            self.verify()
        self.files[audit.PROOF] = data
        self.files["../escape"] = b"forbidden"
        with self.assertRaisesRegex(ValueError, "member"):
            self.verify()
        self.assertFalse((self.root.parent / "escape").exists())
        del self.files["../escape"]
        self.bundle()
        with self.assertWarns(UserWarning), ZipFile(self.results, "a") as z:
            z.writestr("plan.json", self.files["plan.json"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.results_data(self.results.read_bytes(), self.identity)
        self.assertFalse(self.output.exists())

    def test_archive_budget_identity_and_checksum(self):
        self.bundle()
        with self.assertRaisesRegex(ValueError, "identity"):
            audit.results_data(self.results.read_bytes(), "0" * 64)
        with (
            patch.object(kit, "LIMIT", 100),
            self.assertRaisesRegex(ValueError, "transfer size"),
        ):
            audit.file_data(self.results)
        self.files["receipt.json"] = b"{}"
        bad = self.root / "changed.zip"
        kit.archive(bad, self.files)
        with self.assertRaisesRegex(ValueError, "hash"):
            audit.results_data(bad.read_bytes(), self.identity)
        with self.assertRaises(ValueError):
            audit.parse(b'{"AP":1,"AP":2}')
        with self.assertRaises(ValueError):
            audit.parse(b'{"AP":1e999}')

    def test_training_schedule_truncation_and_restart(self):
        entries = [observation(s) for s in (1, 25, 26, 50)]
        self.assertEqual(audit.training_log(b"".join(entries), 10), 5.0)
        for invalid in (
            entries[:-1],
            entries[1:],
            entries[:2] + entries,
            entries[:2] + [observation(27), entries[-1]],
            entries[:2] + [entries[-1][:-1]],
            entries[:2] + [encode(dict(json.loads(entries[-1]), lr=0))],
            entries[:2] + [encode(dict(json.loads(entries[-1]), seconds=1))],
        ):
            with self.assertRaises(ValueError):
                audit.training_log(b"".join(invalid), 10)

    def test_resealed_wrong_options_or_latency(self):
        for name, field in (
            ("speed.json", "speed_sha256"),
            ("fit/options.json", "options_sha256"),
        ):
            key = "rank/" + name
            row = "rank/complete.json"
            before = self.files.copy()
            obj = json.loads(before[key])
            if field == "speed_sha256":
                obj["rows"][5]["seconds"] = 1.2
            else:
                obj["rank_mix"] = 0.0
            self.files[key] = encode(obj)
            self.files[row] = encode(
                {**json.loads(before[row]), field: kit.digest(self.files[key])}
            )
            with self.assertRaises(ValueError):
                self.verify()
            self.files = before
        self.score.assert_not_called()

    def test_job_identity_gpu_overlap_and_category_checks(self):
        key = "rank/complete.json"
        original = self.files[key]
        self.files[key] = encode(dict(json.loads(original), trial_id="3" * 64))
        with self.assertRaisesRegex(ValueError, "trial"):
            self.verify()
        self.files[key] = encode(
            dict(
                json.loads(original),
                uuid=json.loads(self.files["base/complete.json"])["uuid"],
            )
        )
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            self.verify()
        row = json.loads(original)
        row["evaluation"]["by_category"][0]["ap"] += 1
        self.files[key] = encode(row)
        with self.assertRaisesRegex(ValueError, "means"):
            self.verify()
        self.assertFalse(self.output.exists())

    def test_resealed_altered_metric_or_per_category_mean_preserving_swap(self):
        key = "wide-rank/complete.json"
        original = self.files[key]
        for scalar in (False, True):
            row = json.loads(original)
            if scalar:
                row["evaluation"]["metrics"]["AP50"] += 1
            else:
                row["evaluation"]["by_category"][0]["ap"] += 1
                row["evaluation"]["by_category"][1]["ap"] -= 1
            self.files[key] = encode(row)
            with self.assertRaisesRegex(ValueError, "replay differs"):
                self.verify()
            self.assertFalse(self.output.exists())
