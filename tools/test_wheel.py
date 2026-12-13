"""Run offline tests against installed packages with the checkout last on sys.path."""
from pathlib import Path
import sys
import unittest

import volokitin_vision
import vv


def main():
    checkout = Path(__file__).resolve().parents[1]
    for package in (volokitin_vision, vv):
        origin = Path(package.__file__).resolve()
        print(f"Imported {package.__name__} from {origin}", flush=True)
        if origin.is_relative_to(checkout):
            raise RuntimeError("Run with python -I outside the checkout in a clean wheel environment")
    # Some tests need repository fixtures, tools and benchmarks. Packages in
    # site-packages must always win over the old top-level vv/ source tree.
    sys.path.append(str(checkout))
    suite = unittest.defaultTestLoader.discover(str(checkout / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
