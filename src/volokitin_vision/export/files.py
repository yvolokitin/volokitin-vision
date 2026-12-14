"""Preflight and publish complete files without ever truncating a destination."""
from contextlib import ExitStack, contextmanager
import errno
from itertools import combinations
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize


def _path_key(path):
    return normalize("NFC", str(path.resolve())).casefold()


def aliases(left, right):
    left, right = (Path(p).expanduser() for p in (left, right))
    if left.exists() and right.exists():
        return left.samefile(right)
    # Conservatively reject names that would collide on a case-insensitive
    # filesystem even before either destination exists.
    return _path_key(left) == _path_key(right)


def validate_paths(inputs, outputs):
    outputs = [Path(p).expanduser() for p in outputs if p]
    paths = [Path(p).expanduser() for p in inputs if p] + outputs
    if any(aliases(a, b) for a, b in combinations(paths, 2)):
        raise ValueError("Choose distinct image, model and output paths")
    # Check before mkdir. A requested file must never become the parent
    # directory of another output, including through symlinks or case aliases.
    files = {Path(_path_key(p)) for p in paths}
    if any(parent in files for path in files for parent in path.parents):
        raise ValueError("Image, model and output paths cannot be nested inside each other")
    for path in outputs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists. Choose a new path: {path}")


def _check_link(directory, name):
    """Try the actual basename without exposing a probe at the public path."""
    path = directory / ("a" if name.casefold() != "a" else "b")
    path.touch(mode=0o600, exist_ok=False)
    probe = directory / name
    try:
        os.link(path, probe)
    except OSError as exc:
        if exc.errno in (errno.EILSEQ, errno.ENAMETOOLONG):
            raise ValueError(f"Invalid output filename: {name!r}") from exc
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
        for dest in targets.values():
            parent = dest.parent
            if parent not in directories:
                parent.mkdir(parents=True, exist_ok=True)
                tmp = stack.enter_context(TemporaryDirectory(dir=parent, prefix=".vv-"))
                directories[parent] = Path(tmp)
            _check_link(directories[parent], dest.name)
        # A destination basename may itself be one of our staging names.
        for i, (key, dest) in enumerate(targets.items()):
            # Normal file creation applies the process umask without changing it.
            # Only the owner can traverse the directory while writing the file.
            path = directories[dest.parent] / f"{i}{dest.suffix}"
            path.touch(mode=0o666, exist_ok=False)
            staged[key] = path
        yield staged
        validate_paths([], targets.values())
        # Concurrent writers of the same set must contend for the same
        # first name, even if they supplied different keyword orders.
        for key in sorted(targets, key=lambda k: _path_key(targets[k])):
            os.link(staged[key], targets[key])
