"""Дополнительные кадры Songdo v2 для проверки или обучения селектора после vv.pilot.

Достаточно локального начала train.zip или train.zip.part. Файл читается
без изменений. Разрыв в номерах кадров не гарантирует разные места съёмки.
Источник и условия распространения данных указаны в DATASETS.md.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
import zlib

from . import pilot
from .paths import DATA
from .prepare import assign_splits, load_songdo
from .selector import training_rows


# Ровно до конца 619-го JPEG. Содержимое после этого байта не влияет на отбор.
PREFIX_BYTES = 1_846_328_191
PREFIX_SHA = "e94ad326640894ffa15d8932eac3268408f7d099419294563791daf50553fd37"
GAP = 250
HEADER = struct.Struct("<I5H3I2H")


def _prefix_index(stream):
    """Read local ZIP headers, as the central directory may not be present."""
    digest = hashlib.sha256()

    def read(n):
        if stream.tell() + n > PREFIX_BYTES:
            raise ValueError("Запись выходит за границы префикса train.zip")
        block = stream.read(n)
        if len(block) != n:
            raise ValueError(f"Нужно минимум {PREFIX_BYTES} байт train.zip")
        digest.update(block)
        return block

    rows = {}
    while stream.tell() < PREFIX_BYTES:
        sig, _, flags, method, _, _, crc, length, size, n, extra = HEADER.unpack(read(HEADER.size))
        if sig != 0x04034B50 or flags:
            raise ValueError("Неожиданный заголовок ZIP в train.zip")
        name = read(n).decode("ascii")
        read(extra)
        if name in ("train/", "train/images/") and length == size == 0:
            continue
        match = re.fullmatch(r"train/images/([0-9]{5})\.jpg", name)
        if not match or method != 8 or not (0 < length < 12_000_000 and 0 < size < 12_000_000):
            raise ValueError(f"Неожиданная запись в train.zip — {name}")
        offset = stream.tell()
        block = read(length)
        rows[int(match[1])] = dict(file=Path(name).name, offset=offset, length=length,
                                   size=size, crc=crc, sha256=hashlib.sha256(block).hexdigest())
    if digest.hexdigest() != PREFIX_SHA:
        raise ValueError("Не совпал SHA-256 префикса train.zip")
    return rows


def _splits(index, pilot_ids, training):
    """Reconstruct the original valid + buffer split without reading predictions or boxes."""
    if set(pilot_ids) != set(list(index)[:len(pilot_ids)]):
        raise ValueError("Первые кадры train.zip не совпали с индексом пилота")
    valid = {i for i in index if all(abs(i - p) > GAP for p in pilot_ids)}
    train = set()
    if training:
        original = [dict(id=i) for i in pilot_ids]
        assign_splits(original, None, seed=42)
        fitted = {s["id"] for s in training_rows(original, GAP)}
        valid.update(set(pilot_ids) - fitted)
        train = {i for i in index if all(abs(i - v) > GAP for v in valid)}
    return valid, train


def _replication_ids(index, pilot_ids):
    """Additional frames away from both the original pilot and the larger selector training set."""
    holdout, _ = _splits(index, pilot_ids, False)
    _, trained = _splits(index, pilot_ids, True)
    previous = holdout | set(pilot_ids)
    return {i for i in index if all(abs(i - j) > 100 for j in previous)
            and all(abs(i - j) > GAP for j in trained)}


def prepare_holdout(data=DATA, *, training=False, exclude_overlap=False, replication=False):
    if replication and training:
        raise ValueError("Cannot combine replication with training")
    if exclude_overlap and not training:
        raise ValueError("--exclude-overlap requires --training")
    root = Path(data) / "songdo-v2"
    train, full, part = root / "train", root / "train.zip", root / "train.zip.part"
    images, marker, coco = train / "images", train / ".vv-songdo-v2", train / pilot.COCO
    dataset = "selector151" if training else "holdout60"
    if replication:
        dataset = "replication101"
    dest = Path(data) / "prepared" / ("selector108" if exclude_overlap else dataset)
    pilot._check_path(root, train, images, marker, coco, full, part, dest.parent, dest)
    if not marker.is_file() or not images.is_dir() or not coco.is_file():
        raise ValueError("Сначала подготовьте Songdo v2 через vv.pilot")
    pilot_ids = sorted(int(Path(r["file"]).stem) for r in pilot._index())
    archive = full if full.is_file() else part
    if not archive.is_file() or archive.stat().st_size < PREFIX_BYTES:
        raise ValueError(f"Нужно минимум {PREFIX_BYTES} байт train.zip или train.zip.part")
    with archive.open("rb") as stream:
        index = _prefix_index(stream)
        valid, train_ids = _splits(index, pilot_ids, training)
        if replication:
            valid = _replication_ids(index, pilot_ids)
        if exclude_overlap:
            # The entire contiguous training block containing all ORB matches (Songdo 02).
            train_ids.difference_update(range(1158, 1430))
        rows = [index[i] for i in sorted(valid | train_ids)]
        selected = pilot._subset(pilot._read_coco(coco), rows)
        for row in rows:
            pilot._add(images / row["file"], pilot._decode(stream, row))

    sources, digest = load_songdo(train, None, payload=selected)
    for frame in sources:
        if frame["id"] != int(Path(frame["file_name"]).stem):
            raise ValueError("Номер JPEG не совпал с COCO image_id")
        frame.update(split="valid" if frame["id"] in valid else "train", scene=str(frame["id"]))
    stats = {}
    for split in ("valid", "train"):
        subset = [s for s in sources if s["split"] == split]
        if subset:
            stats[split] = dict(frames=len(subset), boxes=sum(len(s["boxes"]) for s in subset))
    manifest = dict(version=1, source="10.5281/zenodo.21728430", source_sha256=digest,
                    tile=1024, stride=832, grouped=False, scene_key="image_id, not a location",
                    selection=dict(prefix_bytes=PREFIX_BYTES, prefix_sha256=PREFIX_SHA,
                                   pilot_ids=pilot_ids, gap=GAP),
                    sources=sources, stats=stats)
    if training or replication:
        manifest["selection"]["pilot_seed"] = 42
    if replication:
        manifest["selection"].update(previous_gap=100, training_reference="selector151")
    if exclude_overlap:
        manifest["selection"]["excluded_train_range"] = [1158, 1429]
    files = {"selected.coco.json": selected, "manifest.json": json.dumps(manifest).encode()}
    if dest.exists():
        for name, payload in files.items():
            path = dest / name
            pilot._check_path(path)
            if not path.is_file() or path.read_bytes() != payload:
                raise ValueError(f"Каталог {dest} занят или повреждён. Файлы оставлены без изменений.")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            for name, payload in files.items():
                pilot._add(Path(tmp) / name, payload)
            Path(tmp).rename(dest)
    print(f"{dest} | {stats} | SHA-256 {digest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replication", action="store_true", help="Подготовить дополнительную выборку replication101")
    mode.add_argument("--training", action="store_true",
                        help="Подготовить selector151 (151 train, 86 valid) вместо holdout60")
    parser.add_argument("--exclude-overlap", action="store_true",
                        help="Для selector108 исключить из обучения весь блок 01158–01429")
    args = parser.parse_args()
    try:
        prepare_holdout(training=args.training, exclude_overlap=args.exclude_overlap, replication=args.replication)
    except (OSError, ValueError, KeyError, zlib.error) as error:
        parser.exit(1, f"Остановлено. {error}\n")


if __name__ == "__main__":
    main()
