"""Preflight and publish complete files without ever truncating a destination."""
from contextlib import ExitStack, contextmanager
from itertools import combinations
import os
from pathlib import Path
from tempfile import TemporaryDirectory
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


def _check_link(directory):
    """Probe the destination filesystem inside the private staging directory."""
    path = directory / "probe"
    path.touch(mode=0o600, exist_ok=False)
    probe = directory / "probe.link"
    try:
        os.link(path, probe)
    except OSError as exc:
        raise OSError(f"Cannot create hard links in {directory.parent}: {exc}") from exc
    probe.unlink()
    path.unlink()


@contextmanager
def stage_outputs(**paths):
    """Stage siblings and publish each with atomic create-if-absent.

    Recheck all names before the first publication. A race or failure between
    links can leave a subset of complete files. Never unlink a public name,
    since another writer could replace it between an identity check and unlink.
    """
    targets = {key: Path(p).expanduser() for key, p in paths.items() if p}
    validate_paths([], targets.values())
    if "overlay" in targets and targets["overlay"].suffix.lower() not in {
        ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp",
    }:
        raise ValueError("Choose a PNG, JPEG, WebP, TIFF or BMP overlay")
    staged, directories = {}, {}
    with ExitStack() as stack:
        for i, (key, dest) in enumerate(targets.items()):
            parent = dest.parent
            if parent not in directories:
                parent.mkdir(parents=True, exist_ok=True)
                tmp = stack.enter_context(TemporaryDirectory(dir=parent, prefix=".vv-"))
                directories[parent] = Path(tmp)
                _check_link(directories[parent])
            # Normal file creation applies the process umask without changing it.
            # Only the owner can traverse the directory while writing the file.
            path = directories[parent] / f"{i}{dest.suffix}"
            path.touch(mode=0o666, exist_ok=False)
            staged[key] = path
        yield staged
        validate_paths([], targets.values())
        for key, path in staged.items():
            os.link(path, targets[key])
