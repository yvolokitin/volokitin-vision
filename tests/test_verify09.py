"""Small end-to-end fixtures with the actual workstation packager."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools import night09 as n, verify09 as v


def digest(b):
    return hashlib.sha256(b).hexdigest()


class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.kit, self.result = self.root / "kit.zip", self.root / n.RESULT
        self.job = n.plan()["reference"]
        self.jobs = {"reference": self.job}
        self.enterContext(patch.object(v, "plan", return_value=self.jobs))
        for module in n, v:
            self.enterContext(patch.object(module, "WEIGHTS", digest(b"weights")))
        self.inputs = {k + "/valid": {str(i): digest(str(i).encode()) for i in range(size)}
                       for k, size in (("native8", 4), ("uav", 32))}
        files = {"rf-detr-small.pth": b"weights", "plan.json": n.encode(self.jobs),
                 "inputs.json": n.encode(self.inputs)}
        manifest = n.encode(dict(format="vv-pilot09/1", launcher_sha256=digest(b""),
                                 files={k: digest(b) for k, b in files.items()}))
        with ZipFile(self.kit, "w") as z:
            for k, b in files.items():
                z.writestr(k, b)
            z.writestr("kit.json", manifest)
            z.writestr("__main__.py", b"")
        (self.root / "kit").mkdir()
        n.save(self.root / "kit/inputs.json", self.inputs)
        self.identity = dict(device="cuda", kit_sha256=digest(manifest))
        self.env = dict(device="cuda", assignment=True)
        n.save(self.root / "environment.json", {"0": self.env})
        self.state = dict(status="PARTIAL", identity=self.identity, active={}, total=1,
                          done={}, failed={}, skipped={"reference": "time limit"})

    def package(self):
        with contextlib.redirect_stdout(io.StringIO()):
            n.package(self.root, self.identity, self.jobs, self.state)

    def complete(self):
        folder = self.root / "jobs/reference"
        ref = folder / "reference"
        ref.mkdir(parents=True)
        methods = ["whole-2048", "grid-512", "grid-1024", "context-512"]
        cohorts = {}
        with (ref / "frames.jsonl").open("w") as out:
            for split, ids in self.inputs.items():
                domain = split.split("/")[0]
                cohorts[domain] = dict(frames=len(ids),
                    sources=[dict(image_id=int(i), pixel_sha256=h) for i, h in ids.items()],
                    methods={m: dict(samples=len(ids)*5) for m in methods})
                for i in ids:
                    for m in methods:
                        for r in range(5):
                            print(json.dumps(dict(cohort=domain, image_id=int(i), method=m,
                                                  repeat=r, latency_ms=1.)), file=out)
        n.save(ref / "report.json", dict(device="cuda", weights_sha256=n.WEIGHTS, quick=False,
               warmup=10, repeats=5, requests=720, frames_sha256=n.sha(ref / "frames.jsonl"), cohorts=cohorts))
        n.save(folder / "receipt.json", dict(identity=self.identity, job=self.job, environment=self.env,
               sha256=n.hashes(folder), gpu="0", seconds=2, summary=dict(requests=720)))
        self.state.update(status="PASS", done={"reference": 2}, skipped={})
        self.package()

    def test_reference(self):
        self.complete()
        self.assertEqual(v.verify(self.kit, self.result)["status"], "PASS")

    def test_repeat_substitution_with_updated_digests(self):
        self.complete()
        with ZipFile(self.result) as z:
            data = {n: z.read(n) for n in z.namelist() if n != "SHA256SUMS"}
        sample = "reference/reference/frames.jsonl"
        report = "reference/reference/report.json"
        receipt = "reference/receipt.json"
        rows = data[sample].splitlines(keepends=True)
        rows[1] = rows[0]
        data[sample] = b"".join(rows)
        data[report] = n.encode(dict(json.loads(data[report]), frames_sha256=digest(data[sample])))
        rec = json.loads(data[receipt])
        rec["sha256"] = {p.split("/", 1)[1]: digest(data[p]) for p in (sample, report)}
        data[receipt] = n.encode(rec)
        data["SHA256SUMS"] = "".join(f"{digest(data[p])}  {p}\n" for p in sorted(data)).encode()
        with ZipFile(self.result, "w") as z:
            for k, b in data.items():
                z.writestr(k, b)
        with self.assertRaisesRegex(ValueError, "Unexpected reference sample"):
            v.verify(self.kit, self.result)

    def test_partial_and_intermediate(self):
        for status in ("PARTIAL", "RUNNING"):
            self.state["status"] = status
            self.package()
            result = v.verify(self.kit, self.result)
            self.assertEqual(result["status"], "PARTIAL")
            self.assertEqual(result["missing"], ["reference"])

    def test_forged_pass_and_identity(self):
        self.state.update(status="PASS")
        self.package()
        with self.assertRaisesRegex(ValueError, "coverage"):
            v.verify(self.kit, self.result)
        self.state.update(status="PARTIAL", identity={})
        self.package()
        with self.assertRaisesRegex(ValueError, "identity"):
            v.verify(self.kit, self.result)

    def test_extra_file_and_bad_digest(self):
        self.package()
        with ZipFile(self.result, "a") as z:
            z.writestr("other", "x")
        with self.assertRaisesRegex(ValueError, "entries"):
            v.verify(self.kit, self.result)
        self.complete()
        with ZipFile(self.result) as z:
            data = {n: z.read(n) for n in z.namelist()}
        data["reference/reference/frames.jsonl"] = b""
        with ZipFile(self.result, "w") as z:
            for k, b in data.items():
                z.writestr(k, b)
        with self.assertRaisesRegex(ValueError, "receipt hash"):
            v.verify(self.kit, self.result)
