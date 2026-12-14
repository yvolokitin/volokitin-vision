"""Development-only decision logic, including a complete replay with known geometry."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from benchmarks import collect, decide, protocol
from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors import Category, Detection
from volokitin_vision.export import Result
from volokitin_vision.tiling import grid


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.protocol, _, cfg = decide.locked_decision()
        self.spec = self.protocol["diagnostic"]
        self.spec.update(min_scenes_with_small=2, min_small_people=2)
        self.tracks = {}
        whole = [name for name, options in cfg["methods"].items() if options["mode"] == "whole"]
        routes = [f"{name}@25" for name in ("gt_greedy", *self.spec["cheap_routes"])]
        for name in [*whole, *routes]:
            guided = name == "gt_greedy@25"
            self.tracks[name] = [
                dict(group=scene, image_id=i, gt=[(1, 1023, 31), (2, 1024, 32)],
                     hits=[(1, .9)] if guided else [(2, .95)], fp=[])
                for i, scene in enumerate(("a", "a", "b"))
            ]

    def test_strict_small_boundary_and_predeclared_decision_threshold(self):
        result = decide.summarize(self.tracks, self.protocol)
        row = result["gt_greedy@25"]
        self.assertEqual(row["fixed"]["small_gt"], 3)
        self.assertEqual(row["fixed"]["height_tp_gt"][1:3], [[3, 3], [0, 3]])
        verdict = decide.decision(result, self.protocol)
        self.assertEqual(verdict["groups_with_small"], 2)
        self.assertEqual(verdict["status"], "CONTINUE")
        self.assertEqual(verdict["fixed"]["ci"], [1., 1.])
        self.assertEqual(verdict["fixed"]["valid_draws"], 100000)
        self.spec["stop_if"]["matched_gain_at_most"] = 1.
        self.assertEqual(decide.decision(result, self.protocol)["status"], "STOP")
        self.spec["min_scenes_with_small"] = 3
        self.assertEqual(decide.decision(result, self.protocol)["status"], "INCONCLUSIVE")

    def _verdict(self):
        return decide.decision(decide.summarize(self.tracks, self.protocol), self.protocol)

    def test_whole_can_stop_a_previously_positive_routing_decision(self):
        self.tracks["whole-2048"] = self.tracks["gt_greedy@25"]
        result = self._verdict()
        self.assertEqual(result["status"], "STOP")
        self.assertTrue(result["point_stop"])
        for metric in ("fixed", "matched"):
            row = result[metric]
            self.assertEqual(row["best_baseline"], "whole-2048")
            self.assertEqual(row["gain"], 0.)
            self.assertEqual(row["guided_minus_cheap"], {"gain": 1., "ci": [1., 1.]})
            self.assertEqual(row["cheap_minus_whole"], {"gain": -1., "ci": [-1., -1.]})

    def test_strongest_whole_can_change_at_the_fp_ceiling(self):
        for row in self.tracks["whole-2048"]:
            row.update(hits=[(1, .4)], fp=[.4])
        for row in self.tracks["whole-1536"]:
            row.update(hits=[(1, .2)])
        verdict = self._verdict()
        self.assertEqual(verdict["fixed"]["best_whole"], "whole-2048")
        self.assertEqual(verdict["matched"]["best_whole"], "whole-1536")
        self.assertEqual(verdict["matched"]["gain"], 0.)
        # Only the matched operating point ties the guide once the noisy method is removed.
        for row in self.tracks["whole-2048"]:
            row.update(hits=[])
        verdict = self._verdict()
        self.assertEqual(verdict["fixed"]["gain"], 1.)
        self.assertEqual(verdict["status"], "STOP")

    def test_reselect_on_each_scene_draw_within_and_across_families(self):
        for challenger in ("whole-960", "local@25"):
            with self.subTest(challenger=challenger):
                for name, target in (("whole-512", "a"), (challenger, "b")):
                    for row in self.tracks[name]:
                        row["hits"] = [(1, .9)] if row["group"] == target else []
                verdict = self._verdict()
                for metric in ("fixed", "matched"):
                    row = verdict[metric]
                    self.assertEqual(row["best_baseline"], "whole-512")
                    self.assertEqual(row["gain"], 1 / 3)
                    # Resampling b twice changes the winner. Keeping 512 would give +1.
                    self.assertEqual(row["ci"], [0., 1 / 3])
                    expected = [-1., 1.] if challenger == "local@25" else [-1., -2 / 3]
                    self.assertEqual(row["cheap_minus_whole"]["ci"], expected)
                self.assertEqual(verdict["status"], "INCONCLUSIVE")
                for row in self.tracks[challenger]:
                    row["hits"] = []

    def test_incomplete_or_unpaired_baselines_are_ineligible(self):
        missing = self.tracks.pop("whole-960")
        with self.assertRaisesRegex(ValueError, "Missing decision method: whole-960"):
            self._verdict()
        self.tracks["whole-960"] = missing[:-1]
        with self.assertRaisesRegex(ValueError, "Unpaired decision cohort"):
            self._verdict()

    def test_equal_counts_do_not_imply_paired_observations(self):
        subset = self.tracks["whole-2048"]
        original = subset[0]
        for change in (dict(image_id=99), dict(image_id=1), dict(group="b"),
                       dict(gt=[(1, 960, 31), (2, 1024, 32)])):
            subset[0] = dict(original, **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Unpaired decision cohort"):
                self._verdict()

    def test_cheap_route_may_still_win_and_extra_methods_do_not_enter(self):
        self.tracks["local@25"] = self.tracks["gt_greedy@25"]
        self.tracks["whole-unregistered"] = self.tracks["gt_greedy@25"]
        verdict = self._verdict()
        self.assertEqual(verdict["matched"]["best_baseline"], "local@25")
        self.assertEqual(verdict["matched"]["cheap_minus_whole"]["gain"], 1.)
        self.assertEqual(verdict["comparison"]["whole"],
                         ["whole-512", "whole-960", "whole-1536", "whole-2048"])

    def test_tied_false_positives_cancel_fixed_gain(self):
        for row in self.tracks["gt_greedy@25"]:
            row["fp"] = [.9]
        results = decide.summarize(self.tracks, self.protocol)
        verdict = decide.decision(results, self.protocol)
        self.assertEqual(verdict["fixed"]["gain"], 1.)
        self.assertEqual(verdict["matched"]["gain"], 0.)
        self.assertEqual(verdict["status"], "STOP")

    def test_no_small_is_undefined(self):
        for rows in self.tracks.values():
            for row in rows:
                row["gt"] = [(1, 1024, 32), (2, 4000, 200)]
        results = decide.summarize(self.tracks, self.protocol)
        verdict = decide.decision(results, self.protocol)
        self.assertEqual(verdict["status"], "INCONCLUSIVE")
        self.assertIsNone(verdict["point_stop"])
        self.assertIsNone(verdict["fixed"]["ci"])

    def test_changed_protocol_is_rejected(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "research-protocol.json"
            p.write_text("{}")
            p.with_suffix(".sha256").write_text("0" * 64)
            with patch.object(protocol, "PROTOCOL", p), self.assertRaisesRegex(ValueError, "SHA-256"):
                protocol.locked()

    def test_decision_receipt_rejects_changed_rule_or_implementation(self):
        source = self.protocol["decision"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "decision.json"
            receipt = path.with_suffix(".sha256")
            with patch.object(decide, "DECISION_PROTOCOL", path):
                path.write_text(json.dumps(source))
                receipt.write_text("0" * 64)
                with self.assertRaisesRegex(ValueError, "protocol SHA-256"):
                    decide.locked_decision()
                for change, error in (
                    ({"collection_protocol_sha256": "0" * 64}, "collection protocol"),
                    ({"version": 2}, "collection protocol"),
                    ({"decide_sha256": "0" * 64}, "implementation SHA-256"),
                    ({"comparison": dict(source["comparison"], version="cheap-only")}, "comparison"),
                    ({"comparison": dict(source["comparison"], whole=["whole-512"])}, "comparison"),
                ):
                    path.write_text(json.dumps(dict(source, **change)))
                    receipt.write_text(hashlib.sha256(path.read_bytes()).hexdigest())
                    with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                        decide.locked_decision()

    def test_low_level_verdict_requires_matching_comparison(self):
        self.protocol["decision"]["comparison"]["version"] = "cheap-only"
        with self.assertRaisesRegex(ValueError, "comparison"):
            self._verdict()


class RecordedModel:
    """Fake boxes at one tile location. No framework, network or detector weights."""
    categories = (Category(1, "person", 0),)
    device, dtype = "cpu", "float32"

    def __init__(self):
        self.adapter = self
        spec = protocol.locked()[0]["diagnostic"]
        self.backend, self.version, self.weights_sha256 = spec["detector"], spec["version"], spec["weights_sha256"]

    def set_candidate_limit(self, count):
        self.max_detections = count

    def synchronize(self):
        pass

    def predict(self, path, *, mode, input_size, score, iou, batch_size, **kwargs):
        windows = grid(3840, 2160, 1024, 192) if mode == "tiled" else [(0, 0, 3840, 2160)]
        det = [Detection(1, "person", .9, (3400, 1800, 3420, 1820), 14, windows[14])] if len(windows) > 1 else []
        stages = "decode plan crop detector project merge total".split()
        sizes = [min(batch_size, len(windows) - i) for i in range(0, len(windows), batch_size)]
        stats = dict(mode=mode, windows=windows, input_size=input_size, score=score, iou=iou,
                     batch_sizes=sizes, calls=len(sizes), retries=[], timings_ms=dict.fromkeys(stages, 1.))
        return Result(self.backend, self.version, "cpu", 3840, 2160, det, stats, det, path)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for i, split in enumerate(("train", "valid")):
            folder = self.root / split
            folder.mkdir()
            image = Image.new("L", (3840, 2160), i)
            image.save(folder / "scene.png")
            data = dict(categories=[dict(id=1, name="person")], images=[
                dict(id=i, file_name="scene.png", group_id=split, width=3840, height=2160)
            ], annotations=[dict(id=1, image_id=i, category_id=1, bbox=[3400, 1800, 20, 20])])
            (folder / "_annotations.coco.json").write_text(json.dumps(data))
        self.output = self.root / "records"

    def test_cli_factory_and_locked_replay(self):
        args = ["benchmarks.collect", "--dataset", str(self.root), "--output", str(self.output),
                "--config", str(protocol.ROOT / "configs/diagnostic.json"), "--weights", "unused"]
        with patch("sys.argv", args), patch("volokitin_vision.load_model", return_value=RecordedModel()) as factory:
            stream = io.StringIO()
            with redirect_stdout(stream):
                collect.main()
        self.assertEqual(factory.call_args.args, ("rfdetr",))
        self.assertEqual(json.loads(stream.getvalue())["grid-1024"]["samples"], 5)
        report = decide.run(self.output, self.root)
        self.assertEqual(report["decision"]["status"], "INCONCLUSIVE")
        self.assertEqual(report["methods"]["gt_greedy@25"]["fixed"]["small_tp"], 1)
        self.assertEqual(report["methods"]["coarse@25"]["fixed"]["small_tp"], 0)
        self.assertEqual(report["baseline_ap"]["grid-1024"]["ap_small"], 1.)
        self.assertIsNone(report["prospective_limits"])
        self.assertEqual(report["protocol_version"], 3)
        self.assertEqual(report["collection_protocol_sha256"], protocol.locked()[1])
        self.assertEqual(report["protocol_sha256"], decide.locked_decision()[1])
        self.assertNotEqual(report["protocol_sha256"], report["collection_protocol_sha256"])
        json.dumps(report, allow_nan=False)

    def test_smoke_is_ineligible_for_decision(self):
        config = json.loads((protocol.ROOT / "configs/hires.json").read_text())
        collect.collect(load_dataset(self.root), config, self.output, RecordedModel)
        with self.assertRaisesRegex(ValueError, "locked diagnostic"):
            decide.run(self.output, self.root)
