"""Download or verify a local VV Field COCO release and save its checkpoint."""

import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.request
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

V060 = "0.6.0"
V060_WEIGHTS = "e7f576aafe66c36573584e6db442c03fce9556a310557c1a1b180e931a0aec24"
V060_ZIP = "1fd458aa6fe1ebaec51a69f9c70088e407b9e8966c4b072aced3f3b7d7b0e50c"
V060_URLS = (
    "https://github.com/yvolokitin/volokitin-vision/releases/download/"
    "vv-field-coco80-v0.6.0/VV-Field-v0.6.0.pt",
)
V050 = "0.5.0"
V050_WEIGHTS = "86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698"
V050_ZIP = "8ce358ea4f4338f94f21bc05cf60354e8bea620290d837c68e2f4795b1ba9116"
V050_URLS = (
    "https://github.com/yvolokitin/volokitin-vision/releases/download/"
    "vv-field-coco80-v0.5.0/VV-Field-v0.5.0.pt",
)
CURRENT = "0.4.0"
CURRENT_WEIGHTS = "04769bcb49dfffccb0081fcc6a8f95f6abd0e635fd5ff35c2c791886eb8b0ec8"
CURRENT_ZIP = "e23298903d953472ba6975fd88ee8a42a83b0b3ef8c50da0bc3f094aa8ab6520"
CURRENT_URLS = (
    "https://github.com/yvolokitin/volokitin-vision/releases/download/"
    "vv-field-coco80-v0.4.0/VV-Field-v0.4.0.pt",
    "https://huggingface.co/yuravolokitin/vv-field-coco80/resolve/"
    "f362238c60880c22f2bf9c29e63ff21e7066fb7a/VV-Field-v0.4.0.pt",
)
PREVIOUS = "0.2.0"
PREVIOUS_WEIGHTS = "254dacc612366212edeb3b1075f8b07c73a6c0d163b0a047aba49234d2d029b8"
PREVIOUS_ZIP = "5255e72d3a97ea85b83f028bc865e42305fda4874fef366f332a341e7d4fbecc"
PREVIOUS_URLS = (
    "https://github.com/yvolokitin/volokitin-vision/releases/download/"
    "vv-field-coco80-v0.2.0/VV-Field-v0.2.0.zip",
    "https://huggingface.co/yuravolokitin/vv-field-coco80/resolve/"
    "784f196475916919d8131a6404f648b3e171dfcf/VV-Field-v0.2.0.zip",
)
LEGACY = "0.1.0"
VARIANTS = ("base", "rank", "wide", "wide-rank")
MIRRORS = (
    "https://github.com/yvolokitin/volokitin-vision/releases/download/vv-field-coco80-v0.1.0",
    "https://huggingface.co/yuravolokitin/vv-field-coco80/resolve/a8cefe32d8b5fa48639637f2147ac3de3044859c",
)
BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks/cocolab.csv"
LIMIT = 42 * 2**20


def _https(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None:
        raise ValueError("Expected an anonymous HTTPS URL")
    return url


class _HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, _https(newurl))


def _releases():
    """Published files by digest. Read at call time so the pins stay in one place."""
    return {
        V060_WEIGHTS: V060,
        V060_ZIP: V060,
        V050_WEIGHTS: V050,
        V050_ZIP: V050,
        CURRENT_WEIGHTS: CURRENT,
        CURRENT_ZIP: CURRENT,
        PREVIOUS_WEIGHTS: PREVIOUS,
        PREVIOUS_ZIP: PREVIOUS,
    }


def _verified(stream, expected, variant_asked=False):
    data = stream.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError(f"Archive exceeds {LIMIT / 2**20:g} MiB")
    digest = hashlib.sha256(data).hexdigest()
    if digest not in expected:
        other = _releases().get(digest)
        if other is not None:
            # A genuine file of another release is not a damaged download.
            raise ValueError(
                f"Archive SHA-256 mismatch for the requested version. "
                f"This file is VV Field {other}. Pass --version {other}"
                + (" without --variant." if variant_asked else ".")
            )
        raise ValueError("Archive SHA-256 mismatch")
    version, variant = expected[digest]
    return data, version, variant, digest


def _legacy_digest(variant):
    with BENCHMARK.open(encoding="utf-8", newline="") as stream:
        expected = {r["job"]: r["model_zip_sha256"] for r in csv.DictReader(stream)}
    return expected[variant]


def _archive(variant, archive, version):
    variant_asked = variant is not None
    if version not in (None, V060, V050, CURRENT, PREVIOUS, LEGACY):
        raise ValueError(f"Unknown VV Field version: {version}")
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"Unknown VV Field variant: {variant}")
    if version in (V060, V050, CURRENT, PREVIOUS) and variant is not None:
        raise ValueError(f"--variant is only available for VV Field {LEGACY}")
    if variant is not None or version == LEGACY:
        variant = variant or "wide-rank"
        expected = {_legacy_digest(variant): (LEGACY, variant)}
        urls = [f"{base.rstrip('/')}/VV-COCO-{variant}.zip" for base in MIRRORS]
    elif version == V060:
        expected = {V060_WEIGHTS: (V060, None)}
        urls = V060_URLS
        if archive is not None:
            expected[V060_ZIP] = (V060, None)
    elif version == V050:
        expected = {V050_WEIGHTS: (V050, None)}
        urls = V050_URLS
        if archive is not None:
            expected[V050_ZIP] = (V050, None)
    elif version == PREVIOUS:
        expected = {PREVIOUS_ZIP: (PREVIOUS, None)}
        urls = PREVIOUS_URLS
        if archive is not None:
            expected[PREVIOUS_WEIGHTS] = (PREVIOUS, None)
    else:
        expected = {CURRENT_WEIGHTS: (CURRENT, None)}
        urls = CURRENT_URLS
        if archive is not None:
            expected[CURRENT_ZIP] = (CURRENT, None)
        # Older offline examples supplied the previous default ZIP without flags.
        if archive is not None and version is None:
            expected[PREVIOUS_ZIP] = (PREVIOUS, None)
            expected[PREVIOUS_WEIGHTS] = (PREVIOUS, None)
            if BENCHMARK.is_file():
                expected[_legacy_digest("wide-rank")] = (LEGACY, "wide-rank")

    if archive is not None:
        if not archive.is_file():
            raise ValueError(f"Expected a local release ZIP or .pt file: {archive}")
        with archive.open("rb") as stream:
            return _verified(stream, expected, variant_asked)

    if os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {"1", "yes", "on", "true"}:
        raise ValueError("HF_HUB_OFFLINE is enabled. Supply a local release with --archive.")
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
    raise OSError(f"No verified download. Try --archive LOCAL_FILE. {detail}")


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
        data, version, variant, source_sha = _archive(variant, archive, version)
        target = staged["checkpoint"]
        # A PyTorch checkpoint can itself be a ZIP. Match the pinned digest
        # before looking for release-specific members.
        checkpoint_sha = None
        if source_sha in (V060_WEIGHTS, V050_WEIGHTS, CURRENT_WEIGHTS, PREVIOUS_WEIGHTS):
            checkpoint_sha = source_sha
            target.write_bytes(data)
        elif version in (V060, V050, CURRENT):
            # These release bundles carry the checkpoint under its published name.
            checkpoint_sha = {V060: V060_WEIGHTS, V050: V050_WEIGHTS, CURRENT: CURRENT_WEIGHTS}[version]
            with ZipFile(BytesIO(data)) as bundle:
                target.write_bytes(bundle.read(f"VV-Field-v{version}.pt"))
        else:
            with ZipFile(BytesIO(data)) as bundle:
                manifest = json.loads(bundle.read("manifest.json"))
                payload = bundle.read("weights.bin")
            if hashlib.sha256(payload).hexdigest() != manifest["payload_sha256"]:
                raise ValueError("Payload SHA-256 mismatch")
            _save(payload, target)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if checkpoint_sha is not None and digest != checkpoint_sha:
            raise ValueError("Checkpoint SHA-256 mismatch")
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
        choices=(V060, V050, CURRENT, PREVIOUS, LEGACY),
        help=f"VV Field model version (default {CURRENT})",
    )
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        help=f"Select a {LEGACY} variant (implies --version {LEGACY})",
    )
    parser.add_argument(
        "--archive", type=Path, help="Published release ZIP or .pt, skip all downloads"
    )
    args = parser.parse_args(argv)
    if args.version is None and args.variant is None and args.archive is None:
        # The default predates the newer models. Say so, because the README leads with the newest.
        print(
            f"No --version given. Fetching VV Field v{CURRENT}, the default. "
            f"Pass --version {V060} for the most accurate model, v{V060}.",
            file=sys.stderr,
        )
    try:
        print(json.dumps(fetch(**vars(args))))
    except ImportError as exc:
        parser.error(f"{exc}. Run python -m pip install -e '.[field]'")
    except (OSError, ValueError, RuntimeError, BadZipFile, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
