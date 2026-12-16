"""Exercise the release downloader without PyTorch, external data or network."""

import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tools import fetch_field as field


def bundle(payload=b"weights"):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("__main__.py", "raise RuntimeError('must never execute')")
        archive.writestr("weights.bin", payload)
        digest = hashlib.sha256(b"weights").hexdigest()
        archive.writestr("manifest.json", json.dumps({"payload_sha256": digest}))
    return data.getvalue()


class Response(BytesIO):
    status = 200


class FetchFieldTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = root / "model.pt"
        self.archive = root / "release.zip"
        self.csv = root / "benchmark.csv"
        self.pin(bundle())
        self.enterContext(patch.object(field, "BENCHMARK", self.csv))
        self.builder = self.enterContext(
            patch.object(field.urllib.request, "build_opener")
        )
        self.save = self.enterContext(
            patch.object(
                field, "_save", side_effect=lambda data, path: path.write_bytes(data)
            )
        )

    def pin(self, blob, variant="wide-rank"):
        self.archive.write_bytes(blob)
        self.csv.write_text(
            f"job,model_zip_sha256\n{variant},{hashlib.sha256(blob).hexdigest()}\n"
        )

    def test_local_cli_defaults_and_no_overwrite(self):
        with redirect_stdout(StringIO()) as stdout:
            field.main(["--archive", str(self.archive), "--output", str(self.output)])
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["version"], "0.1.0")
        self.assertEqual(report["variant"], "wide-rank")
        self.assertEqual(report["sha256"], hashlib.sha256(b"weights").hexdigest())
        with self.assertRaises(FileExistsError):
            field.fetch(self.output)
        self.assertEqual(self.output.read_bytes(), b"weights")
        self.builder.assert_not_called()

    def test_default_cli_downloads_current_release_only(self):
        blob = self.archive.read_bytes()
        request = self.builder.return_value.open
        request.return_value = Response(blob)
        with (
            patch.object(field, "CURRENT_SHA256", hashlib.sha256(blob).hexdigest()),
            redirect_stdout(StringIO()) as stdout,
        ):
            field.main(["--output", str(self.output)])
        request.assert_called_once_with(
            "https://github.com/yvolokitin/volokitin-vision/releases/download/"
            "vv-field-coco80-v0.2.0/VV-Field-v0.2.0.zip",
            timeout=60,
        )
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["version"], "0.2.0")
        self.assertIsNone(report["variant"])
        self.assertEqual(self.output.read_bytes(), b"weights")

    def test_current_falls_back_to_pinned_hugging_face_revision(self):
        blob = self.archive.read_bytes()
        request = self.builder.return_value.open
        request.side_effect = [Response(b"corrupt"), Response(blob)]
        with patch.object(field, "CURRENT_SHA256", hashlib.sha256(blob).hexdigest()):
            report = field.fetch(self.output, version="0.2.0")
        self.assertEqual(request.call_count, 2)
        self.assertEqual(
            request.call_args.args[0],
            "https://huggingface.co/yuravolokitin/vv-field-coco80/resolve/"
            "784f196475916919d8131a6404f648b3e171dfcf/VV-Field-v0.2.0.zip",
        )
        self.assertEqual(report["version"], "0.2.0")
        self.assertEqual(self.output.read_bytes(), b"weights")
        self.save.assert_called_once()

    def test_no_downgrade_on_timeout_or_legacy_download(self):
        request = self.builder.return_value.open
        for version in (None, "0.2.0"):
            request.side_effect = [TimeoutError(), Response(self.archive.read_bytes())]
            with self.assertRaisesRegex(OSError, "No verified download"):
                field.fetch(self.output, version=version)
        self.assertEqual(
            [c.args[0] for c in request.call_args_list], list(field.CURRENT_URLS) * 2
        )
        self.assertFalse(self.output.exists())
        self.save.assert_not_called()

    def test_local_archives_obey_version_and_preserve_legacy_arguments(self):
        old = self.archive.read_bytes()
        # A ZIP comment changes the digest without changing the model payload.
        with ZipFile(self.archive, "a") as z:
            z.comment = b"new"
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        with patch.object(field, "CURRENT_SHA256", digest):
            with self.assertRaisesRegex(ValueError, "Archive SHA-256"):
                field.fetch(self.output, archive=self.archive, version="0.1.0")
            for version in (None, "0.2.0"):
                output = self.output.with_name(f"current-{version}.pt")
                report = field.fetch(output, archive=self.archive, version=version)
                self.assertEqual(report["version"], "0.2.0")
                self.assertIsNone(report["variant"])
            self.archive.write_bytes(old)
            with self.assertRaisesRegex(ValueError, "Archive SHA-256"):
                field.fetch(self.output, archive=self.archive, version="0.2.0")
            report = field.fetch(self.output, "wide-rank", self.archive)
            self.assertEqual(report["version"], "0.1.0")
            self.assertEqual(report["variant"], "wide-rank")
        self.builder.assert_not_called()

    def test_invalid_versions_variants_and_flag_combinations_are_offline(self):
        for flags in (
            ["--version", "0.2.0", "--variant", "rank"],
            ["--version", "0.2"],
            ["--variant", "wider"],
            ["--ver", "0.1.0"],
        ):
            with (
                self.subTest(flags=flags),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                field.main(["--output", str(self.output), *flags])
        for version, variant in (("0.3.0", None), (None, "scale"), ("0.2.0", "base")):
            with self.assertRaises(ValueError):
                field.fetch(self.output, variant, version=version)
        self.assertFalse(self.output.exists())
        self.builder.assert_not_called()
        self.save.assert_not_called()

    def test_local_failures_are_offline_and_never_reach_decoder(self):
        self.archive.write_bytes(b"not even a zip")
        with self.assertRaisesRegex(ValueError, "Archive SHA-256"):
            field.fetch(self.output, archive=self.archive)
        self.pin(bundle(b"modified"))
        with self.assertRaisesRegex(ValueError, "Payload SHA-256"):
            field.fetch(self.output, archive=self.archive)
        with patch.object(field, "LIMIT", 8), self.assertRaisesRegex(ValueError, "MiB"):
            field.fetch(self.output, archive=self.archive)
        self.save.assert_not_called()
        self.builder.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_ordered_fallback_for_timeout_wrong_digest_and_size(self):
        self.pin(bundle(), "rank")
        mirrors = tuple(f"https://m{i}.example/files/" for i in range(4))
        request = self.builder.return_value.open
        data = self.archive.read_bytes()
        request.side_effect = [
            TimeoutError(),
            Response(b"bad"),
            Response(data + b"x"),
            Response(data),
        ]
        with (
            patch.object(field, "MIRRORS", mirrors),
            patch.object(field, "LIMIT", len(data)),
        ):
            field.fetch(self.output, "rank")
        self.assertEqual(
            [call.args[0] for call in request.call_args_list],
            [base + "VV-COCO-rank.zip" for base in mirrors],
        )
        for call in request.call_args_list:
            self.assertGreater(call.kwargs["timeout"], 0)
        self.assertEqual(self.output.read_bytes(), b"weights")
        self.save.assert_called_once()

    def test_unsafe_origins_and_redirects(self):
        urls = ("http://example.org", "file:///tmp", "https://user:pass@example.org")
        with (
            patch.object(field, "MIRRORS", urls),
            self.assertRaisesRegex(OSError, "HTTPS"),
        ):
            field.fetch(self.output, version="0.1.0")
        self.builder.return_value.open.assert_not_called()
        for url in urls:
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                field._HTTPSRedirect().redirect_request(None, None, 302, "", {}, url)
        self.assertFalse(self.output.exists())

    def test_failed_or_concurrent_write_never_publishes_partial_data(self):
        def partial(data, path):
            path.write_bytes(b"partial")
            raise OSError("disk full")

        self.save.side_effect = partial
        with self.assertRaisesRegex(OSError, "disk full"):
            field.fetch(self.output, archive=self.archive)
        self.assertFalse(self.output.exists())
        self.save.side_effect = lambda *_: self.output.write_bytes(b"other writer")
        with self.assertRaises(FileExistsError):
            field.fetch(self.output, archive=self.archive)
        self.assertEqual(self.output.read_bytes(), b"other writer")
