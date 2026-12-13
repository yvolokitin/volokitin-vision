"""Opt-in real inference and fine-tuning. Never fetch images, weights or a dataset."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from volokitin_vision import VVHiResSmall
from volokitin_vision.datasets import load_dataset


@unittest.skipUnless(os.environ.get("VV_INTEGRATION") == "1", "Set VV_INTEGRATION=1 with local fixtures")
class RealRoundTrip(unittest.TestCase):
    def test_reload_in_another_process(self):
        weights = Path(os.environ["VV_WEIGHTS"]).resolve(strict=True)
        dataset = Path(os.environ["VV_DATASET"]).resolve(strict=True)
        device = os.environ.get("VV_DEVICE", "auto")
        data = load_dataset(dataset)
        image = data.valid[-1].path
        model = VVHiResSmall(device=device, weights=weights)
        self.assertEqual(len(model.categories), 80)
        model.predict(image, classes=["person"])
        with tempfile.TemporaryDirectory() as work:
            run = model.train(dataset, 1, Path(work) / "run")
            self.assertGreater(json.loads(run.report.read_text())["classifier_max_abs_update"], 0)
            before = run.model.predict(image, score=0.01)
            self.assertEqual(run.model.categories, data.categories)
            self.assertEqual(len(model.categories), 80)
            cmd = """
from volokitin_vision import VVHiResSmall
from dataclasses import asdict
from volokitin_vision.export import write_json
import sys
model = VVHiResSmall.from_checkpoint(sys.argv[1], device=sys.argv[2])
write_json('categories.json', [asdict(c) for c in model.categories])
model.predict(sys.argv[3], score=0.01).save_json('after.json')
"""
            env = {**os.environ, "RF_HOME": work, "HF_HUB_OFFLINE": "1"}
            env.pop("PYTHONPATH", None)
            subprocess.run([sys.executable, "-c", cmd, str(run.checkpoint), device, str(image)],
                           cwd=work, env=env, check=True)
            after = json.loads((Path(work) / "after.json").read_text())
            self.assertEqual(json.loads((Path(work) / "categories.json").read_text()),
                             [asdict(c) for c in data.categories])
            self.assertEqual(after["detections"], json.loads(json.dumps(before.to_dict()))["detections"])
