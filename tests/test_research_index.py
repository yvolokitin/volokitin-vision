"""The research register should stay searchable without installing any dependencies."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import research


def invoke(*args):
    with redirect_stdout(io.StringIO()) as output:
        research.main(args)
    return output.getvalue()


class ResearchIndexTests(unittest.TestCase):
    def test_checkout(self):
        self.assertIn("OK:", invoke("check"))
        self.assertIn("docs/research/origin.md#o18", invoke("show", "o18"))


class SmallRegisterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "research"
        self.root.mkdir()
        self.index = self.root / "index.md"
        self.chapter = self.root / "pilots.md"
        self.register = self.root.parent / "hypotheses.md"
        self.index.write_text(
            "**2 questions through today.**\n"
            "| ID | Question or prediction | Status | Study |\n"
            "|---|---|---|---|\n"
            "| P02 | [Second test](pilots.md#p02) | Supported | Pilot 22 |\n"
            "| P01 | [First test](pilots.md#p01) | Pending | Pilot 20 |\n",
            encoding="utf-8",
        )
        self.chapter.write_text(
            '# Pilots\n\n<a id="p01"></a>\n\n### P01 First test\n\n'
            "**Pending.** Waiting for the second\ncontrol.\n\n"
            '## Another topic\n\n<a id="p02"></a>\n\n### P02 Second test\n\n'
            "**Supported.** Saw a gain of 1.1 ± 0.1.\n",
            encoding="utf-8",
        )
        self.register.write_text(
            "[All 2 questions](research/index.md)\n"
            "| Supported | 1 | Observed |\n| Contradicted | 0 | Disproved |\n"
            "| Inconclusive | 0 | Insufficient |\n| Pending | 1 | Waiting |\n| Planned | 0 | Future |\n",
            encoding="utf-8",
        )
        self.enterContext(patch.object(research, "ROOT", self.root))

    def test_query_metadata_body_and_filter(self):
        results = json.loads(invoke("find", "--json"))
        self.assertEqual([row["id"] for row in results], ["P02", "P01"])
        self.assertIn("±", results[0]["body"])
        self.assertIn("P02", invoke("find", "pilot 22"))
        self.assertEqual(
            json.loads(
                invoke("find", "Second CONTROL", "--status", "pending", "--json")
            ),
            results[1:],
        )
        self.assertEqual(
            json.loads(invoke("find", "first test", "--status", "Supported", "--json")),
            [],
        )

    def test_show_ends_at_section_boundary(self):
        result = invoke("show", "P01")
        self.assertIn("Waiting for the second", result)
        self.assertNotIn("Another topic", result)
        self.assertNotIn("P02", result)

    def test_bad_arguments(self):
        for args in (("show", "P03"), ("find", "--status", "Unknown")):
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as exc,
            ):
                invoke(*args)
            self.assertEqual(exc.exception.code, 2)

    def test_reject_inconsistent_record(self):
        for file, before, after, error in (
            (self.index, "First test", "Changed test", "title"),
            (self.index, "pilots.md#p01", "pilots.md#p02", "link"),
            (self.index, "Pending", "Supported", "status"),
            (self.index, "Pending", "Unknown", "unknown status"),
            (self.index, "| P01 |", "| P02 |", "duplicate ID"),
            (self.index, "| P01 |", "| X10 |", "missing chapter"),
            (self.index, "| P01 |", "| bad |", "malformed"),
            (
                self.index,
                "| P01 | [First test](pilots.md#p01) | Pending | Pilot 20 |",
                "",
                "missing questions",
            ),
            (self.chapter, 'id="p02"', 'id="p01"', "anchor"),
            (self.chapter, '<a id="p01"></a>', "", "anchor"),
            (self.chapter, "### P02", "### P03", "anchor"),
            (self.chapter, "**Supported.**", "Supported.", "verdict"),
            (self.index, "2 questions", "3 questions", "total"),
            (self.register, "2 questions", "3 questions", "link"),
            (self.register, "research/index.md", "research/missing.md", "link"),
            (self.register, "Pending | 1", "Pending | 2", "Pending"),
        ):
            with self.subTest(file=file.name, before=before, after=after):
                original = file.read_text(encoding="utf-8")
                file.write_text(original.replace(before, after), encoding="utf-8")
                try:
                    with self.assertRaisesRegex(ValueError, error):
                        research.load(self.root)
                finally:
                    file.write_text(original, encoding="utf-8")

    def test_duplicate_question_in_another_chapter(self):
        (self.root / "extra.md").write_bytes(self.chapter.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate question"):
            research.load(self.root)

    def test_bad_catalogue_fails_before_listing(self):
        self.chapter.unlink()
        with (
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit) as exc,
        ):
            invoke("find", "--json")
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("index.md:4: P02: missing chapter entry", errors.getvalue())
