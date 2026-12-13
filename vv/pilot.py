"""Восстановить 40 кадров Songdo Vision v2. Сеть используется только с --fetch-prefix.

Индекс songdo40.json описывает первые JPEG в порядке записи в официальном
train.zip (не по номерам). Источник, авторы и лицензия CC BY 4.0 в DATASETS.md.
"""
import argparse
from contextlib import ExitStack
import hashlib
from http.client import HTTPException
from importlib.resources import files
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED, ZIP_STORED
import zlib

from .download import ARCHIVE_BYTES, BASE
from .paths import DATA
from .prepare import prepare

COCO = "coco_annotations.json"
COCO_SIZE = 24_110_086
COCO_SHA = "21c2b1ff9016982a3d3f3a4ff86171d151efa22c2bb99fb0a4e35144d87680f5"
TILES = (512, 768, 1024, 1280)
PREFIX_BYTES = 119_812_287
PREFIX_SHA = "230139580d1dd00dba22d86d5e70f6fafbcdf6690c0802ae25e4fa52d292763c"


def _index():
    rows = json.loads(files(__package__).joinpath("songdo40.json").read_bytes())
    if len(rows) != 40 or len({r["file"] for r in rows}) != 40:
        raise ValueError("Повреждён индекс 40 JPEG")
    for r in rows:
        if not (re.fullmatch(r"[0-9]{5}\.jpg", r["file"]) and r["offset"] >= 0
                and 0 < r["length"] < 12_000_000 and 0 < r["size"] < 12_000_000):
            raise ValueError("Некорректная запись в индексе JPEG")
    return rows


def _check_path(*paths):
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"Недопустимая ссылка {path}")


def _read_coco(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            name = COCO if COCO in archive.namelist() else "train/" + COCO
            item = archive.getinfo(name)
            if (item.file_size != COCO_SIZE or item.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
                    or item.flag_bits & 1):
                raise ValueError(f"Неожиданная запись {name} в {path}")
            raw = archive.read(item)
    else:
        if not path.is_file() or path.stat().st_size != COCO_SIZE:
            raise ValueError(f"Ожидался полный {COCO} Songdo v2. Проверьте --annotations и VV_DATA.")
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != COCO_SHA:
        raise ValueError(f"Не совпал SHA-256 разметки {path}")
    return raw


def _add(path, payload):
    """Только новый файл или совпадающая копия, включая повтор после прерывания."""
    _check_path(path)
    if path.exists():
        if not path.is_file() or path.stat().st_size != len(payload) or path.read_bytes() != payload:
            raise ValueError(f"Существующий файл отличается, сохраняю его без изменений — {path}")
        return
    stream = path.open("xb")
    try:
        with stream:
            stream.write(payload)
    except OSError:
        path.unlink(missing_ok=True)
        raise


def fetch_prefix(data=DATA):
    """Запросить только начало архива, если нет локального ZIP или .part."""
    root = Path(data) / "songdo-v2"
    full, part = root / "train.zip", root / "train.zip.part"
    _check_path(root, full, part)
    for path in (full, part):
        if path.exists():
            if not path.is_file() or path.stat().st_size < PREFIX_BYTES:
                raise ValueError(f"Нужно минимум {PREFIX_BYTES} байт. {path} оставлен без изменений.")
            with path.open("rb") as stream:
                digest = hashlib.sha256(stream.read(PREFIX_BYTES)).hexdigest()
            if digest != PREFIX_SHA:
                raise ValueError(f"Не совпал SHA-256 начала {path}. Файл оставлен без изменений.")
            return path

    span = f"0-{PREFIX_BYTES - 1}"
    request = Request(f"{BASE}/train.zip?download=1", headers={"Range": f"bytes={span}"})
    print(f"Загружаю первые {PREFIX_BYTES} байт train.zip с Zenodo.", flush=True)
    with urlopen(request, timeout=120) as response:
        # При игнорировании Range не читаем тело ответа размером 12,9 ГБ.
        expected = f"bytes {span}/{ARCHIVE_BYTES['train']}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("Сервер не подтвердил запрошенный диапазон train.zip")
        payload = response.read(PREFIX_BYTES + 1)
    if len(payload) != PREFIX_BYTES or hashlib.sha256(payload).hexdigest() != PREFIX_SHA:
        raise ValueError("Не совпали длина или SHA-256 фрагмента train.zip. Файл не создан.")
    _check_path(root, full, part)
    if full.exists() or part.exists():
        raise FileExistsError("Во время загрузки уже появился локальный архив. Повторите команду.")
    root.mkdir(parents=True, exist_ok=True)
    _add(part, payload)
    return part


def _decode(stream, row):
    stream.seek(row["offset"])
    block = stream.read(row["length"])
    if len(block) != row["length"] or hashlib.sha256(block).hexdigest() != row["sha256"]:
        raise ValueError(f"Не совпал SHA-256 блока {row['file']} в {stream.name}")
    dec = zlib.decompressobj(-15)
    jpeg = dec.decompress(block, row["size"] + 1)
    if not dec.eof or dec.unused_data or len(jpeg) != row["size"] or zlib.crc32(jpeg) != row["crc"]:
        raise ValueError(f"Ошибка проверки JPEG {row['file']}")
    return jpeg


def _restore_images(root, images, rows):
    # При повторе можно обойтись без архива, если все исходные JPEG проверены.
    with ExitStack() as stack:
        stream = None
        for row in rows:
            path = images / row["file"]
            _check_path(path)
            already_present = path.exists()
            if already_present:
                if not path.is_file() or path.stat().st_size != row["size"]:
                    raise ValueError(f"Изменён файл {path}, не перезаписываю")
                jpeg = path.read_bytes()
            else:
                if stream is None:
                    archive = root / "train.zip"
                    if not archive.is_file():
                        archive = root / "train.zip.part"
                    needed = max(r["offset"] + r["length"] for r in rows)
                    if not archive.is_file() or archive.stat().st_size < needed:
                        raise ValueError(f"Нужно минимум {needed} начальных байт train.zip в {root}. "
                                         "Полная разметка уже доступна.")
                    stream = stack.enter_context(archive.open("rb"))
                jpeg = _decode(stream, row)
            if hashlib.sha256(jpeg).hexdigest() != row["jpeg_sha256"]:
                raise ValueError(f"Не совпал SHA-256 изображения {path}, не перезаписываю")
            if not already_present:
                _add(path, jpeg)


def _subset(raw, rows):
    names = {r["file"] for r in rows}
    coco = json.loads(raw)
    coco["images"] = [i for i in coco["images"] if i["file_name"] in names]
    ids = {i["id"] for i in coco["images"]}
    if len(ids) != len(names) or {i["file_name"] for i in coco["images"]} != names:
        raise ValueError("COCO не совпадает с индексом JPEG")
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
    return json.dumps(coco).encode("utf-8")


def _check_prepared(dest, selected, tile, stride, rows):
    """Принимаем также наборы, уже подготовленные исходным songdo-pilot.zip."""
    manifest, subset = dest / "manifest.json", dest / "selected.coco.json"
    _check_path(manifest, subset)
    if not manifest.is_file() or not subset.is_file() or subset.read_bytes() != selected:
        raise ValueError(f"Каталог {dest} занят или повреждён. Файлы оставлены без изменений.")
    meta = json.loads(manifest.read_bytes())
    expected = dict(source_sha256=hashlib.sha256(selected).hexdigest(), tile=tile, stride=stride,
                    seed=42, train_budget=12, grouped=False)
    if (any(meta.get(k) != v for k, v in expected.items())
            or sorted(f["file_name"] for f in meta["sources"]) != sorted(r["file"] for r in rows)):
        raise ValueError(f"Не совпадают параметры набора {dest}, не перезаписываю")
    for split in ("train", "valid"):
        folder = dest / split
        labels = folder / "_annotations.coco.json"
        _check_path(folder, labels)
        crops = json.loads(labels.read_bytes())["images"]
        if len(crops) != meta["stats"][split]["crops"]:
            raise ValueError(f"Не совпало число окон в {labels}")
        for crop in crops:
            name = crop["file_name"]
            if not re.fullmatch(r"[0-9]+_[0-9]+_[0-9]+\.jpg", name):
                raise ValueError(f"Недопустимое имя в {labels}")
            path = folder / name
            _check_path(path)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Отсутствует окно {path}. Набор оставлен без изменений.")


def recover(data=DATA, annotations=None, tile=512, *, download_prefix=False):
    if tile not in TILES:
        raise ValueError(f"Допустимые размеры окон {TILES}")
    root = Path(data) / "songdo-v2"
    train = root / "train"
    images, marker, coco = train / "images", train / ".vv-songdo-v2", train / COCO
    tag, stride = f"pilot{tile}", tile * 13 // 16
    dest = Path(data) / "prepared" / tag
    _check_path(root, train, images, marker, coco, root / "train.zip", root / "train.zip.part",
                dest.parent, dest)
    if train.exists() and not marker.is_file():
        raise ValueError(f"Чужой каталог {train}. Файлы оставлены без изменений.")
    source = Path(annotations).expanduser() if annotations else coco
    if not annotations and not coco.exists() and (root / "train.zip").is_file():
        source = root / "train.zip"
    raw = _read_coco(source)
    rows = _index()
    selected = _subset(raw, rows)
    already_prepared = dest.exists()
    if already_prepared:
        _check_prepared(dest, selected, tile, stride, rows)
    if not train.exists():
        train.mkdir(parents=True)
        marker.touch(exist_ok=False)
    _add(coco, raw)
    print(f"Проверена полная разметка — {coco}", flush=True)
    images.mkdir(exist_ok=True)
    if download_prefix and any(not (images / row["file"]).exists() for row in rows):
        fetch_prefix(data)
    _restore_images(root, images, rows)
    if already_prepared:
        print(f"Набор уже подготовлен — {dest}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        stage = work / "songdo-v2" / "train"
        (stage / "images").mkdir(parents=True)
        (stage / COCO).write_bytes(selected)
        for row in rows:
            name = row["file"]
            (stage / "images" / name).write_bytes((images / name).read_bytes())
        result = prepare(work, dataset=tag, budget=12, side=tile, stride=stride)
        (stage / COCO).rename(result / "selected.coco.json")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Каталог уже занят — {dest}")
        result.rename(dest)
    print(f"Готово — {dest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, help="Полный coco_annotations.json или songdo-pilot.zip")
    parser.add_argument("--tile", type=int, default=512, choices=TILES)
    parser.add_argument("--fetch-prefix", action="store_true",
                        help="При отсутствии ZIP и .part скачать первые 119812287 байт train.zip")
    args = parser.parse_args()
    try:
        recover(DATA, args.annotations, args.tile, download_prefix=args.fetch_prefix)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, zlib.error, HTTPException) as error:
        parser.exit(1, f"Остановлено. {error}\n")


if __name__ == "__main__":
    main()
