"""Exercise native training and the real CLI entry point without pretrained weights."""
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from volokitin_vision import load_model


@unittest.skipUnless(find_spec("torch"), "Install the detail extra")
class DetailTrainingTests(unittest.TestCase):
    def test_native_training_fresh_process(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for split, color in (("train", "red"), ("valid", "green")):
            directory = root / split
            directory.mkdir()
            image = directory / "scene.png"
            Image.new("RGB", (37, 65), color).save(image)
            data = dict(categories=[dict(id=7, name="custom")],
                        images=[dict(id=9, file_name=image.name, width=37, height=65, group_id=split)],
                        annotations=[dict(id=1, image_id=9, category_id=7, bbox=[1, 2, 4, 8])])
            (directory / "_annotations.coco.json").write_text(json.dumps(data))
        train = load_model("detail", device="cpu")
        run = train.train(root, 1, root / "out", tile_size=32, require_groups=True)
        expected = run.model.predict(image, score=0.)
        cmd = [sys.executable, "-m", "volokitin_vision.cli", "predict", str(image), "--mode", "native",
               "--adapter", "detail", "--device", "cpu", "--checkpoint", str(run.checkpoint), "--score", "0"]
        result = json.loads(subprocess.check_output(cmd))
        self.assertEqual(result["stats"]["internal_tiles"], 6)
        self.assertEqual(len(result["stats"]["refined"]), 2)
        self.assertEqual(result["detections"], json.loads(json.dumps(expected.to_dict()))["detections"])
        self.assertEqual(result["detections"][0]["category_id"], 7)
        self.assertEqual(result["weights_sha256"], json.loads(run.report.read_text())["checkpoint_sha256"])
