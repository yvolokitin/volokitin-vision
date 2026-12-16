"""Field COCO device selection and worker scheduling with simulated GPUs."""

import os
import unittest
from unittest.mock import patch

from tools import field_runtime as n


class DeviceTests(unittest.TestCase):
    def test_selected_devices_and_busy_cards(self):
        devices = [f"{i}, GPU-{i}, RTX 3090, 22222, 1, 580" for i in range(7)]
        devices += ["7, GPU-7, RTX 3090, 22222, 80, 580", "8, GPU-8, RTX 3090, 123, 0, 580"]
        with patch.dict(os.environ, {}, clear=True), patch.object(
                n, "_smi", side_effect=lambda q: devices if q.startswith("--query-gpu=") else ["GPU-1"]):
            self.assertEqual(list(n.available("auto")), ["0", "2", "3", "4"])
            for index in ("1", "7", "8"):
                with self.assertRaises(RuntimeError):
                    n.available(index)
            os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-3,GPU-1"
            self.assertEqual(list(n.available("auto")), ["3"])
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
            with patch.object(n.subprocess, "check_output", return_value='["GPU-5","GPU-3"]'):
                self.assertEqual(list(n.available("auto")), ["3", "5"])

    def test_interrupted_queue_skips_completed_jobs_and_limits_retries(self):
        calls = []
        completed = ["earlier"]
        def run(index, card, key):
            calls.append(key)
            if key == "fails":
                raise ValueError("training error")
        with patch.object(n, "still_idle", return_value=True), patch.object(n.time, "sleep", return_value=None):
            failed = n.schedule(["earlier", "fails", "ok"], completed, {"0": {"uuid": "GPU-0"}},
                                run, lambda active, errors: None)
        self.assertEqual(failed, {"fails": "training error"})
        self.assertEqual(completed, ["earlier", "ok"])
        self.assertEqual(calls, ["fails", "ok", "fails"])
