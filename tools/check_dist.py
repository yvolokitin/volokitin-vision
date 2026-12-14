"""Audit exactly the two release archives without extracting or importing them."""
import argparse
from email.parser import BytesParser
from pathlib import Path
import re
import stat
import tarfile
import tomllib
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
# This list is independent of build discovery. Review additions before shipping them.
MODULES = """
__init__ __main__ cli images registry
datasets/__init__ datasets/coco datasets/tiles
detectors/__init__ detectors/detail detectors/detail_net detectors/device
detectors/spatial detectors/spatial_net
detectors/rfdetr/__init__ detectors/rfdetr/classes detectors/rfdetr/fit
evaluation/__init__ evaluation/ap export/__init__ export/files inference/__init__
models/__init__ models/hires/__init__ tiling/__init__ tiling/seams training/__init__
""".split()
SOURCE_FILES = {".gitignore", "LICENSE", "README.md", "CHANGELOG.md", "pyproject.toml"}
DIST_INFO = {"METADATA", "WHEEL", "entry_points.txt", "licenses/LICENSE", "RECORD"}
PRIVATE = re.compile(
    rb"/(?:Users|Volumes|home|private/tmp)/|[A-Za-z]:\\Users\\|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    rb"|(?:pypi-|gh[pousr]_|github_pat_)[a-zA-Z0-9_-]{20,}|AKIA[A-Z0-9]{16}"
)


def check_names(label, names, expected):
    found = set(names)
    if len(found) != len(names) or found != expected:
        raise ValueError(f"{label}: duplicate or unexpected files. Missing {sorted(expected - found)}, "
                         f"extra {sorted(found - expected)}")


def compare(name, data, source=None):
    if PRIVATE.search(data) or b"\0" in data:
        raise ValueError(f"Possible private or binary content in {name}")
    if source and (source.is_symlink() or source.read_bytes() != data):
        raise ValueError(f"{name} differs from the checkout or is a link")


def check_dist(directory):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    base = f"volokitin_vision-{version}"
    wheel = directory / f"{base}-py3-none-any.whl"
    sdist = directory / f"{base}.tar.gz"
    check_names("dist", [f.name for f in directory.iterdir()], {wheel.name, sdist.name})
    if wheel.is_symlink() or sdist.is_symlink():
        raise ValueError("Release artifacts must be regular files")
    modules = {f"volokitin_vision/{module}.py" for module in MODULES}
    info = f"{base}.dist-info/"
    with ZipFile(wheel) as archive:
        check_names(wheel.name, archive.namelist(), modules | {info + name for name in DIST_INFO})
        for item in archive.infolist():
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f"Link in wheel: {item.filename}")
            source = ROOT / "src" / item.filename if item.filename in modules else None
            compare(item.filename, archive.read(item), source)
        compare("wheel license", archive.read(info + "licenses/LICENSE"), ROOT / "LICENSE")
        metadata = archive.read(info + "METADATA")
        if archive.read(info + "entry_points.txt").splitlines() != [
            b"[console_scripts]", b"volokitin-vision = volokitin_vision.cli:main"
        ]:
            raise ValueError("Unexpected CLI entry points")
    with tarfile.open(sdist, "r:gz") as archive:
        files = SOURCE_FILES | {"src/" + mod for mod in modules} | {"PKG-INFO"}
        check_names(sdist.name, archive.getnames(), {f"{base}/{name}" for name in files})
        for item in archive:
            if not item.isfile() or item.uid or item.gid or item.uname or item.gname:
                raise ValueError(f"Non-regular file or local owner in sdist: {item.name}")
            name = item.name.removeprefix(base + "/")
            data = archive.extractfile(item).read()
            if name == "PKG-INFO":
                if data != metadata:
                    raise ValueError("Wheel and sdist metadata differ")
            else:
                compare(name, data, ROOT / name)
    message = BytesParser().parsebytes(metadata)
    for field, expected in {
        "Name": "volokitin-vision", "Version": version, "License-Expression": "Apache-2.0",
        "License-File": "LICENSE", "Description-Content-Type": "text/markdown",
    }.items():
        if message.get_all(field) != [expected]:
            raise ValueError(f"Wrong metadata for {field}")
    if set(message.get_all("Provides-Extra", [])) != set(project["optional-dependencies"]):
        raise ValueError("Missing or unexpected extras")
    if message.get_payload(decode=True).strip() != (ROOT / "README.md").read_bytes().strip():
        raise ValueError("Long description differs from README.md")
    print(f"Verified {base}: {len(modules)} Python modules, {len(modules) + len(DIST_INFO)} wheel files, "
          f"{len(files)} sdist files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    check_dist(parser.parse_args().dist)
