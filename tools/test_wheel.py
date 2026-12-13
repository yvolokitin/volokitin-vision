"""Exercise the installed wheel first, then include checkout-only legacy tests."""
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
import sys
import tomllib
import unittest

import volokitin_vision
from volokitin_vision import models


def main():
    checkout = Path(__file__).resolve().parents[1]
    project = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    dist = distribution("volokitin-vision")
    origin = Path(volokitin_vision.__file__).resolve()
    print(f"Imported volokitin_vision from {origin}", flush=True)
    if origin.is_relative_to(checkout) or origin != dist.locate_file("volokitin_vision/__init__.py").resolve():
        raise RuntimeError("Run with python -I outside the checkout in a clean wheel environment")
    if dist.version != project["version"] or volokitin_vision.__version__ != dist.version:
        raise RuntimeError("Installed version differs from the release")
    commands = {ep.name: ep.value for ep in dist.entry_points if ep.group == "console_scripts"}
    if commands != {"volokitin-vision": "volokitin_vision.cli:main"}:
        raise RuntimeError(f"Unexpected installed commands: {commands}")
    if find_spec("vv") or find_spec("volokitin_vision.models.carmap"):
        raise RuntimeError("Checkout-only packages leaked into the clean environment")
    # Only the historical tests need vv/ and the source-only CarMap adapter.
    # The installed library and its public models have already been imported.
    sys.path.append(str(checkout))
    models.__path__.append(str(checkout / "src/volokitin_vision/models"))
    suite = unittest.defaultTestLoader.discover(str(checkout / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
