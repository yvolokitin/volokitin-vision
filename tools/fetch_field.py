"""Verify a VV Field COCO release and save its single-view checkpoint."""

import argparse
import csv
import hashlib
import json
import urllib.request
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

MIRRORS = (
    "https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.1.0",
    "https://huggingface.co/yuravolokitin/vv-field-coco80/resolve/a8cefe32d8b5fa48639637f2147ac3de3044859c",
)
BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks/cocolab.csv"
LIMIT = 15 * 2**20


def _https(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None:
        raise ValueError("Expected an anonymous HTTPS URL")
    return url


class _HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, _https(newurl))


def _verified(stream, expected):
    data = stream.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("Archive exceeds 15 MiB")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Archive SHA-256 mismatch")
    return data


def _archive(variant, archive):
    with BENCHMARK.open(encoding="utf-8", newline="") as stream:
        expected = {r["job"]: r["model_zip_sha256"] for r in csv.DictReader(stream)}
    digest = expected[variant]
    if archive is not None:
        if not archive.is_file():
            raise ValueError(f"Expected a local ZIP file: {archive}")
        with archive.open("rb") as stream:
            return _verified(stream, digest)

    opener = urllib.request.build_opener(_HTTPSRedirect())
    failures = []
    for index, base in enumerate(MIRRORS, 1):
        try:
            url = _https(f"{base.rstrip('/')}/VV-COCO-{variant}.zip")
            with opener.open(url, timeout=60) as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                return _verified(response, digest)
        except (OSError, HTTPException, ValueError) as exc:
            failures.append(f"Mirror {index}: {exc}")
    detail = " / ".join(failures)
    raise OSError(f"No verified download. Try --archive LOCAL_ZIP. {detail}")


def _save(payload, target):
    import torch

    from tools.pack_field32 import extract
    from volokitin_vision.detectors.field import metadata
    from volokitin_vision.detectors.field.net import build

    record = extract(payload, "fast", False)
    if len(metadata(record)) != 80:
        raise ValueError("Expected a COCO-80 checkpoint")
    build(record)
    torch.save(record, target)


def fetch(output, variant="wide-rank", archive=None):
    from volokitin_vision.export.files import stage_outputs

    if output.suffix != ".pt":
        raise ValueError("Expected a new .pt output path")
    with stage_outputs(checkpoint=output) as staged:
        # Never add the archive to sys.path or invoke its bundled Python code.
        with ZipFile(BytesIO(_archive(variant, archive))) as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
            payload = bundle.read("weights.bin")
        if hashlib.sha256(payload).hexdigest() != manifest["payload_sha256"]:
            raise ValueError("Payload SHA-256 mismatch")
        target = staged["checkpoint"]
        _save(payload, target)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"checkpoint": str(output), "variant": variant, "sha256": digest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--variant", choices=("base", "rank", "wide", "wide-rank"), default="wide-rank"
    )
    parser.add_argument("--archive", type=Path, help="Local ZIP, skip all downloads")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(fetch(**vars(args))))
    except ImportError as exc:
        parser.error(f"{exc}. Run python -m pip install -e '.[field]'")
    except (OSError, ValueError, RuntimeError, BadZipFile, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
