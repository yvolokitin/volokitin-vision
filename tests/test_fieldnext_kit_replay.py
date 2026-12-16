"""Fresh synthetic station results. Exercise the wire format and provenance without CUDA."""

import json
import math
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import cocolab_results as wire
from tools import fieldnext_kit as kit
from tools import fieldnext_replay as replay
from tools import fieldnext_split as split
from tools import fieldnext_verify as verify
from tools import pack_cocolab
from tools.field_runtime import encode, sha


def journal(lr):
    rows = []
    for step in (1, 25, 50):
        factor = min(1.0, 0.1 + step / 5) * (
            0.56 + 0.44 * math.cos(math.pi * (step - 1) / 50)
        )
        rows.append(
            json.dumps(
                {"step": step, "loss": 0.1, "lr": lr * factor, "seconds": step / 10}
            )
        )
    return ("\n".join(rows) + "\n").encode()


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(kit, "STEPS", {"screen": 50, "final": 50}))
        self.app = self.home / "kit.zip"
        self.model = self.home / kit.MODEL
        self.result = self.home / kit.RESULT
        self.output = self.home / "checked"
        self.stub = {
            "LICENSE": b"terms",
            "volokitin_vision/__init__.py": b"raise AssertionError()",
        }
        pack_cocolab.archive(
            self.app,
            {
                **self.stub,
                "tools/pack_field32.py": b"raise AssertionError()",
                "source-wheel.sha256": b"1" * 64,
            },
        )
        self.identity = sha(self.app)
        self.enterContext(patch.object(kit, "check", return_value=self.identity))
        self.classes = [
            {"category_id": i, "name": "person" if i == 1 else f"test{i}", "ap": 25.0}
            for i in sorted(wire._CATEGORIES)
        ]
        self.metrics = dict.fromkeys(verify.METRICS, 25.0)
        self.labels = SimpleNamespace(
            imgs={
                i: {"file_name": f"{i:012d}.jpg", "width": 640, "height": 480}
                for i in range(1, 5001)
            },
            cats={r["category_id"]: {"name": r["name"]} for r in self.classes},
        )
        self.panel = SimpleNamespace(
            imgs={k: v for k, v in self.labels.imgs.items() if k <= 2500},
            cats=self.labels.cats,
        )
        self.enterContext(
            patch.object(replay.audit, "load_labels", return_value=self.labels)
        )
        self.enterContext(patch.object(replay, "train_panel", return_value=self.panel))
        self.enterContext(patch.object(replay.audit, "score", side_effect=self.score))

    def score(self, labels, detections, classes):
        self.assertIs(labels, self.labels)
        self.assertEqual(len(detections), 1)
        classes.extend(self.classes)
        return self.metrics

    def build(self):
        payload = b"never unpickle a return"
        pack_cocolab.archive(
            self.model,
            {
                **self.stub,
                "field_transport.py": b"raise AssertionError()",
                "__main__.py": b"from field_transport import launch\nraise SystemExit(launch())\n",
                "weights.bin": payload,
                "manifest.json": encode(
                    {
                        "format": "vv-field-transport/1",
                        "source_sha256": "a" * 64,
                        "payload_sha256": pack_cocolab.digest(payload),
                        "architecture": "vv-field-wide/1",
                        "wheel_sha256": "1" * 64,
                        "recipe_sha256": pack_cocolab.digest(encode(kit.RECIPES)),
                        "step": 226050,
                    }
                ),
            },
        )
        lines = self.home / "raw"
        packed = self.home / "binary"
        box = {
            "image_id": 1,
            "category_id": 1,
            "bbox": [2.0, 3.0, 4.0, 5.0],
            "score": 0.5,
        }
        lines.write_bytes(
            b"".join(
                (json.dumps({"id": i, "rows": [box] if i == 1 else []}) + "\n").encode()
                for i in self.labels.imgs
            )
        )
        transport = wire.pack_predictions(lines, packed)
        versions = {
            "cuda": "12.6",
            "python": "3.12.0",
            "torch": "2.15",
            "torchvision": "0.29",
            "numpy": "2",
            "pycocotools": "2.0.11",
            "pillow": "11",
        }
        card = {
            "uuid": "GPU-00000000-0000-0000-0000-000000000000",
            "driver": "x",
            "versions": versions,
            "kit_sha256": self.identity,
            "probe": {"loss": [1, 2], "detections": 1, "portable_bytes": 1},
        }
        epoch = datetime(2026, 1, 1, tzinfo=UTC)
        self.files = {
            "plan.json": encode(kit.plan()),
            "runs.json": encode(
                [
                    {
                        "start": epoch.isoformat(),
                        "kit_sha256": self.identity,
                        "data": "/data",
                        "cards": {"0": card},
                    }
                ]
            ),
            verify.PROOF: packed.read_bytes(),
        }
        sample = {
            "frames": 256,
            "mean_ms": 10.0,
            "p50_ms": 10.0,
            "p95_ms": 10.0,
            "fps": 100.0,
        }
        timing = encode(
            {
                "summary": sample,
                "score": 0.25,
                "repeats": 2,
                "warmup": 4,
                "rows": [
                    {
                        "file": f"{i + 1:012d}.jpg",
                        "width": 640,
                        "height": 480,
                        "count": 1,
                        "repeat": r,
                        "seconds": 0.01,
                    }
                    for r in range(2)
                    for i in range(128)
                ],
            }
        )
        rows = {}
        for i, name in enumerate(
            (*kit.SCREEN, "final-base", "final-dynamic", "final-fusion", "final-object")
        ):
            stage, variant = kit.job_key(name)
            final = stage == "final"
            counts, manifest = replay.STAGES[stage]
            trial = kit.trial_id(self.identity, (stage, variant))
            args = split.schedule(stage, variant)
            del args["workers"]
            options = encode(
                dict(
                    **args,
                    root="/data",
                    coco="/data/train2017",
                    subset=None,
                    cache=None,
                    smoke=False,
                    coco_crops="paired",
                    device="cuda",
                    trial_id=trial,
                    sha256="d" * 64,
                    training={"coco80": counts},
                    heldout=[] if final else sorted(self.panel.imgs),
                    names=[c["name"] for c in self.classes],
                    category_ids=sorted(self.labels.cats),
                    manifest=manifest,
                )
            )
            history = journal(args["lr"])
            self.files[f"{name}/fit/options.json"] = options
            self.files[f"{name}/speed.json"] = timing
            self.files[f"{name}/fit/loss.jsonl"] = history
            files = {
                "portable.pt": "b" * 64,
                "predictions.jsonl": sha(lines),
                f"VV-COCO-{variant}.zip": sha(self.model),
            }
            if final:
                files[f"VV-COCO-{variant}.bin"] = sha(packed)
            evaluation = {
                "category": "COCO-80",
                "maxDets": 100,
                "device": "cuda",
                "labels_sha256": pack_cocolab.LABELS if final else split.TRAIN_SHA256,
                "selection_sha256": None if final else split.SELECTION_SHA256,
                "split": "val2017" if final else "train2017-holdout",
                "frames": 5000 if final else 2500,
                "recipe": kit.RECIPES["fast"],
                "checkpoint_sha256": files["portable.pt"],
                "predictions_sha256": files["predictions.jsonl"],
                "by_category": self.classes,
                "metrics": self.metrics,
            }
            row = {
                "attempt_start": (epoch + timedelta(seconds=i * 10)).isoformat(),
                "finish": (epoch + timedelta(seconds=i * 10 + 8)).isoformat(),
                "post_fit": False,
                "resumed": False,
                "peak_allocated_bytes": 100,
                "job": name,
                "files": files,
                "kit_sha256": self.identity,
                "evaluation": evaluation,
                "trial_id": trial,
                "parameters": 9838084,
                "checkpoint_step": 226050,
                "source_sha256": "a" * 64,
                "speed_sha256": pack_cocolab.digest(timing),
                "options_sha256": pack_cocolab.digest(options),
                "log_sha256": pack_cocolab.digest(history),
                "uuid": card["uuid"],
                "versions": versions,
                "transport": transport if final else None,
                "speed": sample,
            }
            self.files[f"{name}/complete.json"] = encode(row)
            if not final:
                rows[name] = row
        self.files["selection.json"] = encode(kit.select(rows))

    def run_replay(self):
        receipt = {
            "kit_sha256": self.identity,
            "files": {k: pack_cocolab.digest(v) for k, v in self.files.items()},
        }
        pack_cocolab.archive(
            self.result, {**self.files, "receipt.json": encode(receipt)}
        )
        return replay.replay(
            self.result, self.model, self.home, self.output, self.app, self.identity
        )

    def test_only_primary_predictions_replayed(self):
        self.build()
        result = self.run_replay()
        self.assertEqual(result["replayed"], ["final-base"])
        self.assertEqual(len(result["reported_only"]), 11)
        self.assertEqual(result["models_checked"], ["final-base"])
        self.assertTrue((self.output / "final-base/report.json").is_file())

    def test_resealed_wrong_choice_and_timing(self):
        self.build()
        choice = json.loads(self.files["selection.json"])
        choice["primary"] = "final-fusion"
        self.files["selection.json"] = encode(choice)
        with self.assertRaisesRegex(ValueError, "Different selection"):
            self.run_replay()
        self.result.unlink()
        choice["primary"] = "final-base"
        self.files["selection.json"] = encode(choice)
        row = json.loads(self.files["final-base/complete.json"])
        row["speed"]["fps"] = 9999
        self.files["final-base/complete.json"] = encode(row)
        with self.assertRaisesRegex(ValueError, "timing"):
            self.run_replay()
        self.assertFalse(self.output.exists())

    def test_no_truncated_or_changed_history(self):
        args = split.schedule("screen", "base")
        raw = journal(args["lr"])
        self.assertEqual(replay.validate_training(raw, args, 6), 5.0)
        for broken in (
            raw[:-1],
            raw[raw.index(b"\n") + 1 :],
            raw.replace(b'"loss": 0.1', b'"loss": -0.1'),
        ):
            with self.assertRaises(ValueError):
                replay.validate_training(broken, args, 6)
