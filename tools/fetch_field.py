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

CURRENT = "0.2.0"
CURRENT_URLS = (
    "https://github.com/yvolokitin/volokitin-vision/releases/download/"
    "vv-field-coco80-v0.2.0/VV-Field-v0.2.0.zip",
    "https://huggingface.co/yuravolokitin/vv-field-coco80/resolve/"
    "784f196475916919d8131a6404f648b3e171dfcf/VV-Field-v0.2.0.zip",
)
CURRENT_SHA256 = "5255e72d3a97ea85b83f028bc865e42305fda4874fef366f332a341e7d4fbecc"
LEGACY = "0.1.0"
VARIANTS = ("base", "rank", "wide", "wide-rank")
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
    digest = hashlib.sha256(data).hexdigest()
    if digest not in expected:
        raise ValueError("Archive SHA-256 mismatch")
    version, variant = expected[digest]
    return data, version, variant


def _legacy_digest(variant):
    with BENCHMARK.open(encoding="utf-8", newline="") as stream:
        expected = {r["job"]: r["model_zip_sha256"] for r in csv.DictReader(stream)}
    return expected[variant]


def _archive(variant, archive, version):
    if version not in (None, CURRENT, LEGACY):
        raise ValueError(f"Unknown VV Field version: {version}")
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"Unknown VV Field variant: {variant}")
    if version == CURRENT and variant is not None:
        raise ValueError(f"--variant is only available for VV Field {LEGACY}")
    if variant is not None or version == LEGACY:
        variant = variant or "wide-rank"
        expected = {_legacy_digest(variant): (LEGACY, variant)}
        urls = [f"{base.rstrip('/')}/VV-COCO-{variant}.zip" for base in MIRRORS]
    else:
        expected = {CURRENT_SHA256: (CURRENT, None)}
        urls = CURRENT_URLS
        # Older offline examples supplied the previous default ZIP without flags.
        if archive is not None and version is None:
            expected[_legacy_digest("wide-rank")] = (LEGACY, "wide-rank")

    if archive is not None:
        if not archive.is_file():
            raise ValueError(f"Expected a local ZIP file: {archive}")
        with archive.open("rb") as stream:
            return _verified(stream, expected)

    opener = urllib.request.build_opener(_HTTPSRedirect())
    failures = []
    for index, url in enumerate(urls, 1):
        try:
            with opener.open(_https(url), timeout=60) as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                return _verified(response, expected)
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


def fetch(output, variant=None, archive=None, *, version=None):
    from volokitin_vision.export.files import stage_outputs

    if output.suffix != ".pt":
        raise ValueError("Expected a new .pt output path")
    with stage_outputs(checkpoint=output) as staged:
        # Never add the archive to sys.path or invoke its bundled Python code.
        data, version, variant = _archive(variant, archive, version)
        with ZipFile(BytesIO(data)) as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
            payload = bundle.read("weights.bin")
        if hashlib.sha256(payload).hexdigest() != manifest["payload_sha256"]:
            raise ValueError("Payload SHA-256 mismatch")
        target = staged["checkpoint"]
        _save(payload, target)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "checkpoint": str(output),
        "version": version,
        "variant": variant,
        "sha256": digest,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--version",
        choices=(CURRENT, LEGACY),
        help=f"VV Field model version (default {CURRENT})",
    )
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        help=f"Select a {LEGACY} variant (implies --version {LEGACY})",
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
