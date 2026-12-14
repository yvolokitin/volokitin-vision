"""Release checks use only the build environment and synthetic wheel members."""
import base64
from email.message import Message
import hashlib
from importlib.util import find_spec
import io
import unittest
from zipfile import ZipFile

from tools.check_dist import check_record, check_requirements


class ReleaseIntegrityTests(unittest.TestCase):
    def test_record_rejects_wrong_hash_length_self_entry_and_members(self):
        digest = base64.urlsafe_b64encode(hashlib.sha256(b"abc").digest()).rstrip(b"=").decode()
        line = f"a.py,sha256={digest},3\n"
        own = "info/RECORD,,\n"

        def verify(rows):
            with ZipFile(io.BytesIO(), "w") as archive:
                archive.writestr("a.py", b"abc")
                archive.writestr("info/RECORD", rows)
                check_record(archive, "info/RECORD")

        verify(line + own)
        for bad in (line, own, line * 2 + own, line.replace(digest, "wrong") + own,
                    line.replace(",3", ",4") + own, line + "info/RECORD,,0\n",
                    line + own + "extra.py,,\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify(bad)

    @unittest.skipUnless(find_spec("packaging"), "Requires build dependencies")
    def test_expected_metadata_includes_markers_and_python(self):
        project = {"dependencies": ["Pillow>=10,<14"], "requires-python": ">=3.11,<3.14",
                   "optional-dependencies": {"train": ["torch>=2.6"]}}
        base = "pillow<14,>=10"
        train = "torch>=2.6; extra == 'train'"

        def verify(deps, python="<3.14,>=3.11"):
            metadata = Message()
            metadata["Requires-Python"] = python
            for dep in deps:
                metadata["Requires-Dist"] = dep
            check_requirements(metadata, project)

        verify([base, train])
        for deps in ([base], [base, train, "unexpected"], [base, base, train],
                     [base, train.replace("train", "other")], [base, "torch>=2.6"]):
            with self.subTest(deps=deps), self.assertRaisesRegex(ValueError, "Requires-Dist"):
                verify(deps)
        with self.assertRaisesRegex(ValueError, "Requires-Python"):
            verify([base, train], ">=3")
