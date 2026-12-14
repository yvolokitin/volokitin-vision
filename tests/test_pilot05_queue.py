"""Simulate CUDA jobs with real datasets, manifests and collector verification."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from benchmarks.collect import _digest, verify
from benchmarks.protocol import locked
from tools import pilot05_queue as queue


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.base / "set one"
        for index, split in enumerate(("train", "valid")):
            root = self.data / split
            root.mkdir(parents=True)
            Image.new("RGB", (4, 6), color=(1, index, 10)).save(root / "frame.png")
            queue._write(root / "_annotations.coco.json", dict(
                images=[dict(id=index, file_name="frame.png", width=4, height=6)],
                annotations=[], categories=[dict(id=1, name="person")]))
        self.weights = self.base / "weight file.pth"
        self.weights.write_bytes(b"unit test")
        self.enterContext(patch.object(queue, "COCO_SHA256", queue._hash(self.weights)))
        self.output = self.base / "output"
        self.args = ["--dataset", f"tiny={self.data}", "--weights", str(self.weights),
                     "--output", str(self.output), "--gpus", "2,3"]
        self.run = self.enterContext(patch.object(queue.subprocess, "run", side_effect=self.fake))
        self.log = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_locked_latency_profile_cannot_enter_the_parallel_queue(self):
        config = self.base / "train.json"
        queue._write(config, {**locked()[2], "split": "train"})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            queue.main([*self.args, "--config", str(config), "--splits", "train", "valid"])
        self.run.assert_not_called()
        self.assertFalse(self.output.exists())

    def fake(self, cmd, *, env, **kwargs):
        self.assertEqual(cmd[1:5], ["-m", "benchmarks.collect", "--device", "cuda"])
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        cfg = queue._read(Path(cmd[cmd.index("--config") + 1]))
        folder = Path(cmd[cmd.index("--output") + 1])
        folder.mkdir()
        dataset = queue.load_dataset(Path(cmd[cmd.index("--dataset") + 1]))
        source, = getattr(dataset, cfg["split"])
        frame = dict(image_id=source.image_id, width=4, height=6, pixel_sha256=source.pixel_sha256,
                     annotation_ids=source.annotation_ids, truth_xyxy=source.boxes, groups=dict(source.groups))
        common = dict(config_sha256=_digest(cfg), weights_sha256=queue.COCO_SHA256,
                      backend="stub", version="1", device="cuda")
        common["protocol_sha256"] = locked()[1]
        meta = dict(schema=2, config=cfg, frames=[frame], method_order=list(cfg["methods"]), score_exclusive=cfg["score"],
                    max_detections_per_frame=500, **common)
        stages = "decode plan crop detector project merge total".split()
        with (folder / "frames.jsonl").open("x") as stream:
            for repeat in range(cfg["repeats"]):
                for name, method in cfg["methods"].items():
                    stats = dict(**method, score=cfg["score"], iou=cfg["iou"], batch_sizes=[1],
                                 before_frame_cap=0,
                                 windows=[[0, 0, 4, 6]], calls=1, retries=[],
                                 timings_ms=dict.fromkeys(stages, 1.))
                    row = dict(method=name, split=cfg["split"], repeat=repeat, stats=stats,
                               candidates=[], detections=[], **frame, **common)
                    stream.write(json.dumps(row) + "\n")
        meta["frames_sha256"] = queue._hash(folder / "frames.jsonl")
        meta["manifest_sha256"] = _digest(meta)
        queue._write(folder / "manifest.json", meta)
        queue._write(folder / "summary.json", verify(folder))

    def test_explicit_private_log_bundle(self):
        queue.main(self.args + ["--include-logs"])
        with ZipFile(self.output / "results.zip") as z:
            self.assertIn("tiny-train/run.log", z.namelist())
            self.assertIn("tiny-valid/run.log", z.namelist())
        (self.output / "tiny-valid/run.log").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed result files"):
            queue.main(self.args + ["--include-logs", "--resume"])

    def test_dry_run_and_parallel_resume(self):
        queue.main(self.args + ["--dry-run"])
        self.assertFalse(self.output.exists())
        self.run.assert_not_called()
        self.assertIn("GPU 3 plan tiny-valid", self.log.getvalue())
        queue.main(self.args)
        self.assertEqual(sorted(c.kwargs["env"]["CUDA_VISIBLE_DEVICES"]
                                for c in self.run.call_args_list), ["2", "3"])
        archive = self.output / "results.zip"
        digest = queue._hash(archive)
        with ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
            self.assertIn("tiny-train/frames.jsonl", z.namelist())
            self.assertIn("tiny-valid/summary.json", z.namelist())
            self.assertFalse(any(f.endswith((".png", ".pth", ".log")) for f in z.namelist()))
            self.assertNotIn(str(self.base), z.read("queue.json").decode())
        with self.assertRaises(FileExistsError):
            queue.main(self.args)
        queue.main(self.args + ["--resume"])
        self.assertEqual(self.run.call_count, 2)
        self.assertEqual(queue._hash(archive), digest)
        (self.output / "tiny-valid/frames.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Changed result files"):
            queue.main(self.args + ["--resume"])

    def test_failed_attempt_does_not_replace_verified_job(self):
        def interrupt(cmd, **kwargs):
            if kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "3":
                raise subprocess.CalledProcessError(1, cmd)
            self.fake(cmd, **kwargs)

        self.run.side_effect = interrupt
        with self.assertRaises(subprocess.CalledProcessError):
            queue.main(self.args)
        self.assertTrue((self.output / "tiny-train/verified.json").exists())
        self.assertFalse((self.output / "results.zip").exists())
        self.run.reset_mock()
        self.run.side_effect = self.fake
        queue.main(self.args + ["--resume", "--dry-run"])
        self.run.assert_not_called()
        queue.main(self.args + ["--resume"])
        self.run.assert_called_once()
        self.assertEqual(self.run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "3")
        self.assertTrue((self.output / "results.zip").is_file())
        self.assertIn("skip tiny-train", self.log.getvalue())

    def test_changed_inputs_or_weights_are_rejected(self):
        queue.main(self.args)
        self.weights.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "weights"):
            queue.main(self.args + ["--resume"])
        self.weights.write_bytes(b"unit test")
        Image.new("RGB", (4, 6), "green").save(self.data / "valid/frame.png")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            queue.main(self.args + ["--resume"])
        self.assertEqual(self.run.call_count, 2)

    def test_mid_run_annotation_change_is_rejected_even_if_restored(self):
        annotation = self.data / "valid/_annotations.coco.json"
        original = annotation.read_bytes()

        def late_change(cmd, **kwargs):
            meta = queue._read(annotation)
            meta["annotations"] = [dict(id=1, image_id=1, category_id=1, bbox=[0, 0, 2, 2])]
            annotation.write_text(json.dumps(meta))
            self.fake(cmd, **kwargs)
            if restore:
                annotation.write_bytes(original)

        self.run.side_effect = late_change
        for restore in (False, True):
            output = self.base / f"changed-{restore}"
            annotation.write_bytes(original)
            message = "Unexpected result inputs" if restore else "annotations changed"
            args = [*self.args, "--output", str(output), "--splits", "valid"]
            with self.subTest(restore=restore), self.assertRaisesRegex(ValueError, message):
                queue.main(args)
            self.assertFalse((output / "tiny-valid").exists())
            self.assertFalse((output / "results.zip").exists())

    def test_preflight_validates_coco_names_and_configuration(self):
        config = self.base / "experiment.json"
        cfg = queue._read(queue.ROOT / "configs/pilot05.json")
        queue._write(config, {**cfg, "seed": cfg["seed"] + 1})
        queue.main(self.args)
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            queue.main(self.args + ["--config", str(config), "--resume"])
        for split in ("train", "valid"):
            path = self.data / split / "_annotations.coco.json"
            meta = queue._read(path)
            meta["categories"][0]["name"] = "car"
            path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "COCO"):
            queue.main(self.args + ["--dry-run", "--resume"])
        self.assertEqual(self.run.call_count, 2)

    def test_no_invalid_device_or_unsafe_paths(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (["--gpus", "0,0"], ["--gpus", "0,1,2,3,4"],
                        ["--dataset", f"../x={self.data}"]):
                with self.assertRaises(SystemExit):
                    queue.main(self.args + bad)
        with self.assertRaises(ValueError):
            queue.main(self.args + ["--output", str(self.data / "nested")])
        self.assertFalse(self.output.exists())
        self.run.assert_not_called()
