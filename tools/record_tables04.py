"""Check stored tables by default. Regeneration is an explicit action."""
import argparse
import csv
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile


def arguments(description):
    if not __debug__:
        raise SystemExit("These historical verifiers require Python assertions. Remove -O.")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("run", type=Path)
    parser.add_argument("--write", action="store_true", help="Regenerate CSVs in this run")
    return parser.parse_args()


def table(path, rows, *, write=False):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = buffer.getvalue().encode("utf-8")
    if not write:
        if path.read_bytes() != raw:
            raise ValueError(f"{path} differs from underlying measurements")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(raw)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
