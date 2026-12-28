"""Verify the installed help and parse the examples without opening a model."""

import argparse
import re
import shlex
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from volokitin_vision import cli


class CliHelpTests(unittest.TestCase):
    def setUp(self):
        self.parser = cli._parser()
        self.commands = next(
            action.choices
            for action in self.parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        self.reference = (
            Path(__file__).resolve().parents[1] / "docs" / "commands.md"
        ).read_text(encoding="utf-8")

    def test_help_requires_no_model(self):
        with (
            patch.object(cli, "load_model") as load,
            patch.object(cli, "_doctor") as doctor,
        ):
            for name in (None, *self.commands):
                with self.subTest(name=name), redirect_stdout(StringIO()) as out:
                    args = [name, "--help"] if name else ["--help"]
                    with (
                        patch("sys.argv", ["volokitin-vision", *args]),
                        self.assertRaises(SystemExit) as result,
                    ):
                        cli.main()
                    self.assertEqual(result.exception.code, 0)
                    self.assertIn("volokitin-vision", out.getvalue())
                    self.assertIn(name or "--version", out.getvalue())
            load.assert_not_called()
            doctor.assert_not_called()

    def test_reference_covers_all_options_and_commands(self):
        for parser in (self.parser, *self.commands.values()):
            for action in parser._actions:
                for flag in action.option_strings:
                    if flag.startswith("--"):
                        with self.subTest(command=parser.prog, flag=flag):
                            self.assertTrue(action.help)
                            self.assertRegex(self.reference, re.escape(flag) + r"\b")
        commands = set()
        for example in re.findall(
            r"^volokitin-vision (.+)$", self.reference, re.MULTILINE
        ):
            with self.subTest(example=example):
                commands.add(self.parser.parse_args(shlex.split(example)).action)
        self.assertEqual(commands, set(self.commands))

    def test_checkout_tools_remain_separate(self):
        for tool in ("research", "ptl"):
            command = f"python -m tools.{tool} --help"
            self.assertIn(command, self.parser.format_help())
            self.assertIn(command, self.reference)
            self.assertNotIn(tool, self.commands)
