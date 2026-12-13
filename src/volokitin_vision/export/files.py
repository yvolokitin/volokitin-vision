"""Preflight and publish complete files without ever truncating a destination."""
from contextlib import contextmanager, suppress
from itertools import combinations
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import normalize


def aliases(left, right):
    left, right = (Path(p).expanduser() for p in (left, right))
    if left.exists() and right.exists():
        return left.samefile(right)
    # Conservatively reject names that would collide on a case-insensitive
    # filesystem even before either destination exists.
    return normalize("NFC", str(left.resolve())).casefold() == normalize("NFC", str(right.resolve())).casefold()


def validate_paths(inputs, outputs):
    paths = [Path(p).expanduser() for p in (*inputs, *outputs) if p]
    if any(aliases(a, b) for a, b in combinations(paths, 2)):
        raise ValueError("Choose distinct image, model and output paths")
    for path in outputs:
        if path and (Path(path).expanduser().exists() or Path(path).expanduser().is_symlink()):
            raise FileExistsError(f"Output already exists. Choose a new path: {path}")


@contextmanager
def stage_outputs(**paths):
    """Stage siblings and publish each with atomic create-if-absent.

    If a later publication fails, remove only links to our own staged files.
    A process/power failure between links can leave a subset of complete files.
    """
    targets = {key: Path(p).expanduser() for key, p in paths.items() if p}
    validate_paths([], targets.values())
    if "overlay" in targets and targets["overlay"].suffix.lower() not in {
        ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp",
    }:
        raise ValueError("Choose a PNG, JPEG, WebP, TIFF or BMP overlay")
    staged, published = {}, []
    try:
        for key, dest in targets.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, prefix=".vv-", suffix=dest.suffix, delete=False) as f:
                staged[key] = Path(f.name)
        yield staged
        for key, path in staged.items():
            os.link(path, targets[key])
            published.append(key)
    except BaseException:
        for key in reversed(published):
            with suppress(FileNotFoundError):
                if targets[key].samefile(staged[key]):
                    targets[key].unlink()
        raise
    finally:
        for path in staged.values():
            path.unlink(missing_ok=True)
