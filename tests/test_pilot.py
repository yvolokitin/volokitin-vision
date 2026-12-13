"""Проверки восстановления по локальному фрагменту ZIP без сети и Songdo."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from vv import pilot


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.data / "songdo-v2"
        self.root.mkdir()
        self.part = self.root / "train.zip.part"
        self.train = self.root / "train"
        self.annotations = self.data / pilot.COCO
        # Первые два JPEG по расположению в ZIP имеют номера 3 и 2.
        coco = dict(categories=[dict(id=1, name="car")], images=[], annotations=[])
        index = []
        with ZipFile(self.part, "w", compression=ZIP_DEFLATED) as archive:
            for i in [3, 2, 1]:
                name = f"{i:05}.jpg"
                coco["images"].append(dict(id=i, file_name=name, width=64, height=48))
                coco["annotations"].append(dict(id=i, image_id=i, category_id=1, bbox=[2, 3, 20, 10]))
                buf = BytesIO()
                Image.new("RGB", (64, 48), (i * 20, 0, 0)).save(buf, "JPEG")
                member = "train/images/" + name
                archive.writestr(member, buf.getvalue())
                item = archive.getinfo(member)
                offset = item.header_offset + 30 + len(member)
                index.append(dict(file=name, offset=offset, length=item.compress_size,
                                  size=item.file_size, crc=item.CRC,
                                  jpeg_sha256=hashlib.sha256(buf.getvalue()).hexdigest()))
            raw = json.dumps(coco).encode()
            self.annotations.write_bytes(raw)
            archive.writestr("train/" + pilot.COCO, raw)
        self.full = self.part.read_bytes()
        self.rows = index[:2]
        for r in self.rows:
            block = self.full[r["offset"]:r["offset"] + r["length"]]
            r["sha256"] = hashlib.sha256(block).hexdigest()
        self.prefix = self.full[:self.rows[-1]["offset"] + self.rows[-1]["length"]]
        self.part.write_bytes(self.prefix)
        self.enterContext(patch.multiple(pilot, COCO_SIZE=len(raw), COCO_SHA=hashlib.sha256(raw).hexdigest()))
        self.enterContext(patch.multiple(pilot, PREFIX_BYTES=len(self.prefix),
                                        PREFIX_SHA=hashlib.sha256(self.prefix).hexdigest()))
        self.enterContext(patch.object(pilot, "_index", return_value=self.rows))

    def _response(self, content, status=206):
        response = BytesIO(content)
        response.status = status
        span = f"0-{len(self.prefix) - 1}"
        response.headers = {"Content-Range": f"bytes {span}/{pilot.ARCHIVE_BYTES['train']}"}
        return response

    def test_fetch_prefix_once(self):
        self.part.unlink()
        with patch.object(pilot, "urlopen", return_value=self._response(self.prefix)) as fetch:
            dest = pilot.recover(self.data, self.annotations, download_prefix=True)
            self.assertTrue(dest.is_dir())
            self.assertEqual(fetch.call_args.args[0].get_header("Range"), f"bytes=0-{len(self.prefix) - 1}")
            self.assertEqual(self.part.read_bytes(), self.prefix)
            self.assertEqual(pilot.fetch_prefix(self.data), self.part)
            self.part.write_bytes(self.prefix[:-1])
            with self.assertRaisesRegex(ValueError, "минимум"):
                pilot.fetch_prefix(self.data)
            self.assertEqual(self.part.read_bytes(), self.prefix[:-1])
            full = self.root / "train.zip"
            full.write_bytes(self.full)
            self.assertEqual(pilot.fetch_prefix(self.data), full)
            self.assertEqual(full.read_bytes(), self.full)
            fetch.assert_called_once()

    def test_reject_ignored_range_and_wrong_sha(self):
        self.part.unlink()
        ignored = self._response(self.full, status=200)
        ignored.read = lambda n: self.fail("Полный архив не должен загружаться")
        for response, error in [(ignored, "диапазон"), (self._response(self.prefix[::-1]), "SHA-256")]:
            with patch.object(pilot, "urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, error):
                    pilot.fetch_prefix(self.data)
                self.assertFalse(self.part.exists())

    def test_fragment_and_repeat(self):
        bundle = self.data / "pilot.zip"
        with ZipFile(bundle, "w") as archive:
            archive.write(self.annotations, pilot.COCO)
        dest = pilot.recover(self.data, bundle)
        manifest = json.loads((dest / "manifest.json").read_bytes())
        self.assertEqual([r["id"] for r in manifest["sources"]], [2, 3])
        self.assertEqual(manifest["stride"], 416)
        self.assertEqual(self.part.read_bytes(), self.prefix)
        self.assertEqual((self.train / pilot.COCO).read_bytes(), self.annotations.read_bytes())
        image = self.train / "images" / "00002.jpg"
        image.unlink()
        self.assertEqual(pilot.recover(self.data), dest)
        self.assertTrue(image.is_file())
        self.part.unlink()
        other = pilot.recover(self.data, tile=1024)
        self.assertEqual(json.loads((other / "manifest.json").read_bytes())["stride"], 832)
        self.assertEqual((other / "selected.coco.json").read_bytes(), (dest / "selected.coco.json").read_bytes())
        next((dest / "valid").glob("*.jpg")).unlink()
        with self.assertRaisesRegex(ValueError, "Отсутствует окно"):
            pilot.recover(self.data)

    def test_full_archive_without_separate_annotations(self):
        self.part.unlink()
        (self.root / "train.zip").write_bytes(self.full)
        self.assertTrue(pilot.recover(self.data, tile=768).is_dir())

    def test_bad_annotations(self):
        payload = self.annotations.read_bytes()
        self.annotations.write_bytes(payload[:-1] + b"X")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            pilot.recover(self.data, self.annotations)
        self.assertFalse(self.train.exists())

    def test_short_prefix_preserves_coco_and_input(self):
        self.part.write_bytes(self.prefix[:-1])
        with self.assertRaisesRegex(ValueError, "минимум"):
            pilot.recover(self.data, self.annotations)
        self.assertEqual(self.part.read_bytes(), self.prefix[:-1])
        self.assertEqual((self.train / pilot.COCO).read_bytes(), self.annotations.read_bytes())
        self.assertFalse((self.data / "prepared").exists())

    def test_corrupt_fragment_and_bad_crc(self):
        corrupt = self.prefix[:-1] + bytes([self.prefix[-1] ^ 1])
        self.part.write_bytes(corrupt)
        with self.assertRaisesRegex(ValueError, "блока"):
            pilot.recover(self.data, self.annotations)
        self.assertEqual(self.part.read_bytes(), corrupt)
        self.part.write_bytes(self.prefix)
        self.rows[-1]["crc"] ^= 1
        with self.assertRaisesRegex(ValueError, "JPEG"):
            pilot.recover(self.data)
        self.assertFalse((self.data / "prepared").exists())

    def test_no_overwrites(self):
        self.train.mkdir()
        with self.assertRaisesRegex(ValueError, "Чужой каталог"):
            pilot.recover(self.data, self.annotations)
        (self.train / ".vv-songdo-v2").touch()
        (self.train / "images").mkdir()
        path = self.train / "images" / self.rows[0]["file"]
        path.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "Изменён"):
            pilot.recover(self.data, self.annotations)
        self.assertEqual(path.read_bytes(), b"keep")
        dest = self.data / "prepared" / "pilot512"
        dest.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "занят"):
            pilot.recover(self.data)
        self.assertEqual(list(dest.iterdir()), [])

    def test_reject_symlinks(self):
        try:
            self.train.symlink_to(self.data, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Символические ссылки недоступны")
        with self.assertRaisesRegex(ValueError, "ссылка"):
            pilot.recover(self.data, self.annotations)
        self.assertFalse((self.data / "images").exists())


if __name__ == "__main__":
    unittest.main()
