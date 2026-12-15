"""Small CPU-only interruption tests for the VV Field training journal."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install field extra"
)
class ResumeTests(unittest.TestCase):
    def setUp(self):
        from benchmarks import field32_person

        self.trainer = field32_person
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.loss = self.root / "loss.jsonl"

    def test_legacy_restarts_and_torn_tail(self):
        rows = [(1, 0.1), (25, 2.5), (50, 5), (26, 0.1), (50, 2.5), (75, 5)]
        self.loss.write_text(
            "".join(
                json.dumps({"step": i, "loss": 1, "lr": 0.1, "seconds": t}) + "\n"
                for i, t in rows
            )
            + '{"step": 100, "loss":'
        )
        self.assertEqual(self.trainer._resume_log(self.loss, 50), 5.0)
        saved = self.loss.read_bytes()
        entries = [json.loads(line) for line in saved.splitlines()]
        self.assertEqual([x["step"] for x in entries], [1, 25, 26, 50])
        self.assertEqual([x["seconds"] for x in entries], [0.1, 2.5, 2.6, 5.0])
        self.assertEqual(self.trainer._resume_log(self.loss, 50), 5.0)
        self.assertEqual(self.loss.read_bytes(), saved)

    def test_recipe_rename_failure_preserves_previous_file(self):
        path = self.root / "recipe.json"
        path.write_text('{"before": true}')
        with (
            patch.object(
                self.trainer.os, "replace", side_effect=OSError("interrupted")
            ),
            self.assertRaisesRegex(OSError, "interrupted"),
        ):
            self.trainer._replace_text(path, '{"before": false}')
        self.assertEqual(json.loads(path.read_text()), {"before": True})
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_fit_recovers_after_rollback_and_carries_trial_identity(self):
        import torch

        trainer = self.trainer
        parent = self.root / "parent.pt"
        parent.write_bytes(b"fixture")
        output = self.root / "fit"
        args = SimpleNamespace(
            plan="general",
            steps=52,
            save=20,
            workers=1,
            side=128,
            lr=0.001,
            seed=2,
            device="cpu",
            smoke=False,
            subset=None,
            trial_id="control",
            output=output,
            checkpoint=parent,
            resume=False,
        )

        # Exercise the actual trainer, checkpoints and restart with a tiny stand-in.
        def model(*_):
            m = torch.nn.Module()
            m.names = ("person",)
            m.stem = torch.nn.Linear(1, 1)
            m.mid = torch.nn.Linear(1, 1)
            m.head = torch.nn.Linear(1, 1)
            return m

        def batches(config, groups, encoder, start):
            for step in range(start + 1, config.steps + 1):
                if step == 27 and not config.resume:
                    raise InterruptedError("stopped")
                yield step

        with (
            patch.object(
                trainer.net, "load_record", return_value={"format": "test", "step": 3}
            ),
            patch.object(trainer.net, "build", model),
            patch.object(trainer, "transfer", model),
            patch.object(trainer, "load", return_value={}),
            patch.object(trainer, "batches", batches),
            patch.object(trainer, "update", lambda m, i, opt, **kw: float(i)),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(InterruptedError, "stopped"):
                trainer.train(args)
            path = output / "loss.jsonl"
            self.assertEqual(json.loads(path.read_bytes().splitlines()[-1])["step"], 25)
            with path.open("ab") as log:
                log.write(b'{"step": 27')
            args.resume = True
            args.trial_id = "different"
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "configuration"):
                trainer.train(args)
            self.assertEqual(path.read_bytes(), before)
            args.trial_id = "control"
            trainer.train(args)
            journal = path.read_bytes()
            entries = [json.loads(row) for row in journal.splitlines()]
            self.assertEqual([x["step"] for x in entries], [1, 20, 21, 25, 40, 50, 52])
            times = [x["seconds"] for x in entries]
            self.assertEqual(times, sorted(times))
            for step in (20, 40, 52):
                state = torch.load(
                    output / f"step-{step}.pt", map_location="cpu", weights_only=True
                )
                self.assertEqual(state["trial_id"], "control")
                self.assertEqual(state["step"], 3 + step)
            recipe = output / "recipe.json"
            complete = recipe.read_bytes()
            recipe.unlink()  # interruption between final snapshot and publication
            trainer.train(args)
            self.assertEqual(recipe.read_bytes(), complete)
            self.assertEqual(path.read_bytes(), journal)
