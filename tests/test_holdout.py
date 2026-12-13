"""Подготовка выборок из локальной части train.zip без Songdo и доступа к сети."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from vv import holdout, pilot
from vv.selector import training_rows


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(TemporaryDirectory()))
        train = self.data / "songdo-v2" / "train"
        self.images = train / "images"
        self.images.mkdir(parents=True)
        (train / ".vv-songdo-v2").touch()
        self.part = train.parent / "train.zip.part"
        coco = dict(categories=[dict(id=1, name="car")], images=[], annotations=[])
        ids = [int(Path(r["file"]).stem) for r in pilot._index()]
        # 3663 и 3664 отстоят от пилотного 3413 на 250 и 251 соответственно.
        # 3414 близок к 3664, а 1205 достаточно далеко от всего valid.
        ids.extend([3664, 3663, 3414, 1205, 3940])
        buf = BytesIO()
        Image.new("RGB", (64, 48)).save(buf, "JPEG")
        with ZipFile(self.part, "w", compression=ZIP_DEFLATED) as archive:
            archive.mkdir("train/")
            archive.mkdir("train/images/")
            for i in ids:
                name = f"{i:05}.jpg"
                coco["images"].append(dict(id=i, file_name=name, width=64, height=48))
                coco["annotations"].append(dict(id=i, image_id=i, category_id=1, bbox=[2, 3, 20, 10]))
                archive.writestr("train/images/" + name, buf.getvalue())
            end = archive.fp.tell()
            archive.writestr("train/images/05555.jpg", buf.getvalue())
        raw = json.dumps(coco).encode()
        (train / pilot.COCO).write_bytes(raw)
        self.full = self.part.read_bytes()
        self.prefix = self.full[:end]
        self.part.write_bytes(self.prefix + b"PK")
        self.enterContext(patch.multiple(pilot, COCO_SIZE=len(raw), COCO_SHA=hashlib.sha256(raw).hexdigest()))
        self.enterContext(patch.multiple(holdout, PREFIX_BYTES=end,
                                         PREFIX_SHA=hashlib.sha256(self.prefix).hexdigest()))

    def test_valid_only_and_idempotent_recovery(self):
        dest = holdout.prepare_holdout(self.data)
        self.assertEqual(dest.name, "holdout60")
        self.assertEqual(sorted(p.name for p in self.images.iterdir()), ["03664.jpg", "03940.jpg"])
        manifest = json.loads((dest / "manifest.json").read_bytes())
        selected = (dest / "selected.coco.json").read_bytes()
        self.assertEqual(manifest["source_sha256"], hashlib.sha256(selected).hexdigest())
        self.assertEqual(manifest["stats"], {"valid": {"frames": 2, "boxes": 2}})
        self.assertEqual([(s["id"], s["scene"], s["split"]) for s in manifest["sources"]],
                         [(3664, "3664", "valid"), (3940, "3940", "valid")])
        self.assertEqual(self.part.read_bytes(), self.prefix + b"PK")
        (self.images / "03664.jpg").unlink()
        self.part.unlink()
        (self.part.parent / "train.zip").write_bytes(self.full)
        self.assertEqual(holdout.prepare_holdout(self.data), dest)
        self.assertTrue((self.images / "03664.jpg").is_file())

    def test_training_separates_pilot_valid_buffer_and_extra_holdout(self):
        dest = holdout.prepare_holdout(self.data, training=True)
        self.assertEqual(dest.name, "selector151")
        sources = json.loads((dest / "manifest.json").read_bytes())["sources"]
        train = {s["id"] for s in training_rows(sources, gap=250)}
        valid = {s["id"] for s in sources if s["split"] == "valid"}
        # 1562, 1576 и 1589 теперь исключены из-за близости к 1748 из buffer.
        self.assertEqual(train, {1204, 1205, 1210, 1238, 2719, 2725,
                                 2916, 3349, 3361, 3375, 3407, 3413})
        self.assertEqual(len(valid), 26 + 2)
        self.assertTrue({1748, 3664, 3940} <= valid)
        self.assertEqual(len(sources), len(train) + len(valid))
        self.assertTrue(all(abs(i - j) > 250 for i in train for j in valid))
        self.assertFalse((self.images / "03414.jpg").exists())

    def test_replication_avoids_pilot_holdout_and_training(self):
        ids = sorted(int(r["file"][:5]) for r in pilot._index())
        # 430/431 are 100/101 away from pilot 330. 3664 is in holdout.
        # 3564, 3563 lie 100, 101 from holdout, both too close to training 3413.
        index = dict.fromkeys(ids + [430, 431, 1205, 3664, 3564, 3563])
        self.assertEqual(holdout._replication_ids(index, ids), {431})
        with self.assertRaises(ValueError):
            holdout.prepare_holdout(self.data, training=True, replication=True)

    def test_exclude_the_whole_overlapping_block(self):
        with self.assertRaises(ValueError):
            holdout.prepare_holdout(self.data, exclude_overlap=True)
        dest = holdout.prepare_holdout(self.data, training=True, exclude_overlap=True)
        self.assertEqual(dest.name, "selector108")
        manifest = json.loads((dest / "manifest.json").read_bytes())
        train = {r["id"] for r in training_rows(manifest["sources"], 250)}
        self.assertTrue(train)
        self.assertTrue(train.isdisjoint(range(1158, 1430)))
        self.assertEqual(manifest["stats"]["valid"]["frames"], 28)
        self.assertEqual(manifest["selection"]["excluded_train_range"], [1158, 1429])

    def test_corruption_and_truncation_before_any_extraction(self):
        for payload, error in [(self.prefix[:-1], "минимум"),
                               (self.prefix[:-1] + bytes([self.prefix[-1] ^ 1]), "SHA-256"),
                               (self.prefix.replace(b"train/images/03664", b"train/../bad/03664"), "запись")]:
            with self.subTest(error=error):
                self.part.write_bytes(payload)
                with self.assertRaisesRegex(ValueError, error):
                    holdout.prepare_holdout(self.data)
                self.assertEqual(self.part.read_bytes(), payload)
                self.assertFalse(list(self.images.iterdir()))
                self.assertFalse((self.data / "prepared").exists())

    def test_preserve_conflicting_image_and_manifest(self):
        path = self.images / "03664.jpg"
        path.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "отличается"):
            holdout.prepare_holdout(self.data)
        self.assertEqual(path.read_bytes(), b"keep")
        path.unlink()
        manifest = holdout.prepare_holdout(self.data) / "manifest.json"
        manifest.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "занят"):
            holdout.prepare_holdout(self.data)
        self.assertEqual(manifest.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
