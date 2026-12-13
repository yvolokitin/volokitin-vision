"""Загрузка Songdo Vision v2 (CC BY 4.0, doi:10.5281/zenodo.21728430)."""

import argparse
import hashlib
import re
import shutil
import subprocess
import time
import zlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile, ZipInfo

from .paths import DATA

BASE = "https://zenodo.org/records/21728430/files"
MD5 = {
    "train": "521fff93d9a2d0034d1133188cde8fb6",
    "test": "4a84cebf5accd465e08e01bee6a3524e",
}
# Полная длина из Content-Range train.zip в записи Zenodo 21728430.
ARCHIVE_BYTES = {"train": 12_900_897_193}
TRANSIENT_CURL = {5, 6, 7, 16, 18, 28, 52, 55, 56, 92, 95}
MAX_ATTEMPTS = 25
MAX_STALLS = 5


def _resume(part: Path, split: str) -> None:
    """Каждый новый процесс curl заново определяет позицию по длине .part."""
    expected = ARCHIVE_BYTES.get(split)
    stalls = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if part.is_symlink() or (part.exists() and not part.is_file()):
            raise ValueError(f"Недопустимый путь {part}")
        before = part.stat().st_size if part.exists() else 0
        if expected is not None:
            if before > expected:
                raise ValueError(f"Размер {part} превышает ожидаемые {expected:,} байт.")
            if before == expected:
                return  # Остановка после загрузки, но до проверки MD5 и переименования.
        print(f"{split}.zip, попытка {attempt}/{MAX_ATTEMPTS}, скачано {before:,} байт", flush=True)
        try:
            # Встроенные повторы curl учитывают HTTP 429 и Retry-After.
            # После обрыва (код 18) нужен отдельный запуск с --continue-at -.
            subprocess.run([
                "curl", "--disable", "--fail", "--location", "--proto", "=https",
                "--retry", "2", "--retry-max-time", "90", "--connect-timeout", "30",
                "--speed-limit", "1", "--speed-time", "120",
                "--continue-at", "-", "--output", str(part), f"{BASE}/{split}.zip?download=1",
            ], check=True)
            return
        except subprocess.CalledProcessError as error:
            after = part.stat().st_size if part.exists() else 0
            if after == expected:
                return  # На диск уже попал весь файл. Проверим MD5.
            stalls = stalls + 1 if after == before else 0
            if (error.returncode not in TRANSIENT_CURL or after < before
                    or stalls >= MAX_STALLS or attempt == MAX_ATTEMPTS):
                raise
            delay = min(60, 5 * 2**stalls)
            print(f"curl {error.returncode}, скачано {after:,} байт. Повтор через {delay} с.", flush=True)
            time.sleep(delay)


def _archive(root: Path, split: str) -> Path:
    target = root / f"{split}.zip"
    part = target.with_suffix(".zip.part")
    if target.is_symlink() or part.is_symlink():
        raise ValueError(f"Недопустимая ссылка на архив в {root}")
    path = target if target.exists() else part
    if path == part:
        _resume(part, split)
    print(f"Проверяю MD5 {path}")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != MD5[split]:
            raise ValueError(f"MD5 не совпадает. Проверьте и переместите {path} перед повтором.")
    if path == part:
        part.rename(target)
    return target


def _copy(archive: ZipFile, item: ZipInfo, path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Недопустимая ссылка {path}")
    if path.exists():
        crc = 0
        with path.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                crc = zlib.crc32(chunk, crc)
        if path.stat().st_size != item.file_size or crc != item.CRC:
            raise ValueError(f"Файл изменён, не перезаписываю {path}")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            with archive.open(item) as src:
                shutil.copyfileobj(src, out)
            out.close()
            tmp.rename(path)
        finally:
            tmp.unlink(missing_ok=True)


def download(split: str = "train", limit: int | None = None, data: Path = DATA) -> Path:
    """Распаковать первые N JPEG и полный COCO. При повторе уже извлечённые кадры остаются."""
    if split not in MD5 or (limit is not None and limit < 1):
        raise ValueError("Нужны train или test и положительный --limit.")
    root = data / "songdo-v2"
    folder = root / split
    marker = folder / ".vv-songdo-v2"
    images = folder / "images"
    if root.is_symlink() or folder.is_symlink() or images.is_symlink() or marker.is_symlink():
        raise ValueError(f"Недопустимая ссылка в пути {images}")
    if folder.exists() and not marker.is_file():
        raise FileExistsError(f"Каталог {folder} создан вне vv.download, оставляю без изменений.")
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(_archive(root, split)) as archive:
        # Не используем extractall. В целевой путь попадают только имена вида 00001.jpg.
        names = sorted(n for n in archive.namelist() if re.fullmatch(
            rf"{split}/images/[0-9]{{5}}\.jpg", n
        ))
        coco = f"{split}/coco_annotations.json"
        if not names or coco not in archive.namelist() or len(set(names)) != len(names):
            raise ValueError(f"Неожиданная структура архива {split}.zip")
        if not folder.exists():
            folder.mkdir()
            marker.touch(exist_ok=False)
        images.mkdir(exist_ok=True)
        _copy(archive, archive.getinfo(coco), folder / "coco_annotations.json")
        for name in names[:limit]:
            _copy(archive, archive.getinfo(name), images / Path(name).name)
        print(f"Проверено или извлечено {len(names[:limit])} из {len(names)} кадров в {images}")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=MD5, default="train")
    parser.add_argument("--limit", type=int, help="Извлечь первые N JPEG. ZIP загружается целиком.")
    args = parser.parse_args()
    try:
        download(args.split, args.limit)
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
