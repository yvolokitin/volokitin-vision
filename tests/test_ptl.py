import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from tools import ptl


class GeometryTests(unittest.TestCase):
    def test_grid(self):
        rows = ptl.geometry(1)
        self.assertEqual(rows, ptl.geometry(1))
        self.assertNotEqual(rows[-1], ptl.geometry(2)[-1])
        self.assertEqual([r["views"] for r in rows[:4]], [51, 121, 221, 511])
        for r in rows:
            expected = sum(
                (r["width"] - w + 1) * (r["height"] - h + 1)
                for w in range(20, 31)
                for h in range(20, 31)
            )
            self.assertEqual(expected, r["integer_boxes"])

    def test_seam(self):
        self.assertEqual(ptl.axis_coverage([(0, 60), (22, 82)], 82, 4), 638)
        with self.assertRaisesRegex(ValueError, "Uncovered"):
            ptl.axis_coverage([(0, 60), (24, 84)], 84, 4)

    def test_missing_tile(self):
        from volokitin_vision.tiling import grid

        partial = grid(3840, 2160, 640, 256)
        partial.pop(8)
        with (
            patch("volokitin_vision.tiling.grid", return_value=partial),
            self.assertRaisesRegex(ValueError, "detail view"),
        ):
            ptl.coverage(3840, 2160, 640, 256)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"
        self.report = self.out / "ptl.json"
        # Tests may be run from an installed wheel without editable metadata.
        plan = patch.object(ptl, "plan", return_value={"format": 1})
        self.mock_plan = plan.start()
        self.addCleanup(plan.stop)

    def invoke(self, action="run", *args):
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(io.StringIO()):
            ptl.main([action, "--output", str(self.out), *args])
        return buf.getvalue()

    def status(self):
        return json.loads(self.invoke("status"))

    def test_resume_and_changed_plan(self):
        self.invoke()
        self.assertEqual(self.status()["phase"], "FINISHED")
        self.invoke()
        self.assertEqual(self.status()["last"]["cycle"], 2)
        self.mock_plan.return_value = {"format": 2}
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertEqual(self.status()["completed"], 2)

    def test_stop_and_bounded_history(self):
        def stop(*args):
            self.assertTrue(self.status()["active"])
            self.invoke("stop")

        self.invoke()
        with (
            patch.object(ptl, "HISTORY", 1),
            patch.object(ptl.time, "sleep", side_effect=stop),
        ):
            self.invoke("run", "--forever")
        self.assertEqual(self.status()["phase"], "STOPPED")
        self.assertEqual(len(ptl.read(self.report)["history"]), 1)
        self.invoke()
        self.assertEqual(self.status()["completed"], 3)
        with self.assertRaises(SystemExit):
            self.invoke("stop")

    def test_stop_during_plan_validation(self):
        self.invoke()

        def during_resume(args):
            self.invoke("stop")
            return {"format": 1}

        self.mock_plan.side_effect = during_resume
        with self.assertRaises(SystemExit):
            self.invoke()
        ptl.save(self.report, ptl.read(self.report), "RUNNING")
        self.invoke()
        self.assertEqual(self.status()["phase"], "STOPPED")
        self.assertEqual(self.status()["completed"], 1)

    def test_lock_and_stale(self):
        self.invoke()
        with ptl.lock(self.out), self.assertRaises(SystemExit):
            self.invoke()
        ptl.save(self.report, ptl.read(self.report), "RUNNING")
        self.assertEqual(self.status()["phase"], "INTERRUPTED")

    def test_resume_only_requires_interrupted_continuous_job(self):
        opts = ("run", "--forever", "--resume-only")
        self.invoke(*opts)
        self.assertFalse(self.report.exists())
        self.invoke()
        for phase in ("FINISHED", "STOPPED", "FAILED", "RUNNING"):
            state = ptl.read(self.report)
            state["forever"] = phase != "RUNNING"
            ptl.save(self.report, state, phase)
            before = self.report.read_bytes()
            self.invoke(*opts)
            self.assertEqual(self.report.read_bytes(), before)
        state["forever"] = True
        ptl.save(self.report, state, "WAITING")
        marker = self.out / "ptl.stop"
        marker.touch()
        self.invoke(*opts)
        self.assertEqual(self.status()["completed"], 1)
        marker.unlink()
        with patch.object(ptl.time, "sleep", side_effect=lambda _: self.invoke("stop")):
            self.invoke(*opts)
        self.assertEqual(self.status()["completed"], 2)
        self.assertEqual(self.status()["phase"], "STOPPED")
        self.invoke(*opts)
        self.assertEqual(self.status()["phase"], "STOPPED")

    def test_compare_progress_and_history(self):
        self.mock_plan.return_value = {
            "mode": "compare",
            "images": [ptl.sha(ptl.SAMPLE)],
            "conditions": ["contrast50", "blur2", "jpeg40"],
        }
        model = Mock()
        result = model.predict.return_value
        result.coco_results.return_value = []
        result.detections = []
        result.stats = {"windows": [None]}
        with patch.object(ptl, "prepare_model", return_value=model):
            for _ in range(4):
                self.invoke("run", "--mode", "compare", "--checkpoint", "fixture")
        status = self.status()
        self.assertEqual(model.predict.call_count, 24)
        self.assertEqual(status["pairs_completed"], status["pairs_planned"])
        self.assertEqual(status["pairs_completed"], 3)
        self.assertEqual(status["last"]["comparison"]["repetitions"], 2)
        self.assertNotIn("pairs", status)
        self.assertEqual(len(ptl.read(self.report)["pairs"]), 3)

    def test_refuse_bad_parameters_and_unrelated_folder(self):
        for params in (
            ("--hours", "nan"),
            ("--interval", "0"),
            ("--threads", "0"),
            ("--image", "any"),
            ("--mode", "compare"),
            ("--resume-only",),
            ("--hours", "1", "--forever"),
        ):
            with self.subTest(params=params), self.assertRaises(SystemExit):
                self.invoke("run", *params)
        self.out.mkdir()
        (self.out / "foo.txt").touch()
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertFalse(self.report.exists())

    def test_geometry_failure_is_final(self):
        with (
            patch.object(ptl, "geometry", side_effect=ValueError("test")),
            self.assertRaises(SystemExit),
        ):
            self.invoke()
        self.assertEqual(self.status()["phase"], "FAILED")
        self.assertEqual(self.status()["completed"], 0)
        with self.assertRaises(SystemExit):
            self.invoke()

    def test_measurement_drift(self):
        model = Mock()
        result = model.predict.return_value
        result.coco_results.return_value = [{"score": 0.3}]
        sample = ptl.measure(model, Mock(), None)
        self.assertEqual(len(sample["latency_ms"]), 3)
        result.coco_results.return_value = []
        with self.assertRaisesRegex(ValueError, "drift"):
            ptl.measure(model, Mock(), sample["sha256"])

    def test_checkpoint_replaced_after_planning(self):
        model = Mock()
        model.adapter.weights_sha256 = "different"
        with (
            patch.dict("sys.modules", {"torch": Mock()}),
            patch("volokitin_vision.load_model", return_value=model),
            self.assertRaisesRegex(ValueError, "Loaded checkpoint"),
        ):
            ptl.prepare_model(Mock(), {"weights": ptl.CURRENT_WEIGHTS})
        model.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
