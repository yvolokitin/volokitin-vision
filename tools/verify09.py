"""Verify Pilot 09 results against the original private kit without executing or extracting it.

Exit 0 for PASS, 2 for an intact partial snapshot, 1 for invalid evidence.
This verifies provenance and consistency. It cannot certify unexported weights or recompute AP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
import zlib

from tools.night09 import OUTPUTS, WEIGHTS, check_reference, encode, plan


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(archive, name):
    with archive.open(name) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _files(archive, names):
    actual = [entry.filename for entry in archive.infolist()]
    _require(len(actual) == len(names) and set(actual) == names,
             "Unexpected, missing or duplicate archive entries")


def _kit(z):
    manifest = json.loads(z.read("kit.json"))
    files = manifest["files"]
    _files(z, set(files) | {"kit.json", "__main__.py"})
    _require(manifest["format"] == "vv-pilot09/1" and files["rf-detr-small.pth"] == WEIGHTS
             and _digest(z, "__main__.py") == manifest["launcher_sha256"], "Unexpected kit")
    for name, digest in files.items():
        _require(_digest(z, name) == digest, f"Corrupt kit entry {name}")
    _require(json.loads(z.read("plan.json")) == plan(), "Unexpected kit plan")
    return hashlib.sha256(encode(manifest)).hexdigest(), json.loads(z.read("inputs.json"))


def _job(z, name, job, rec, inputs):
    kind = job["kind"]
    hashes = rec["sha256"]
    stage = "reference" if kind == "reference" else "eval"
    report = json.loads(z.read(f"{name}/{stage}/report.json"))
    _require(report["device"] == "cuda", name)
    if kind == "reference":
        _require(not report["quick"] and report["requests"] == 720 and report["weights_sha256"] == WEIGHTS
                 and report["warmup"] == job["warmup"] and report["repeats"] == job["repeats"]
                 and report["frames_sha256"] == hashes["reference/frames.jsonl"]
                 and len(inputs["uav/valid"]) == 32 and len(inputs["native8/valid"]) == 4, name)
        check_reference(report, zipfile.Path(z, name + "/reference/frames.jsonl"), inputs, job["repeats"])
        return {"requests": 720}
    expected = inputs[job["dataset"] + "/valid"]
    if job.get("overfit"):
        train = inputs["uav/train"]
        key = min(train, key=int)
        expected = {key: train[key]}
    rows, scores = [], []
    with z.open(name + "/eval/predictions.jsonl") as stream:
        for frame in map(json.loads, stream):
            rows.append((str(frame["image_id"]), frame["pixel_sha256"]))
            scores.extend(d["score"] for d in frame["detections"])
    _require(len(rows) == len(expected) and dict(rows) == expected, f"{name}: wrong evaluation inputs")
    metrics = report["metrics"]
    _require(metrics["fixed"]["score_exclusive"] == .25 and metrics["matched"]["fp"] <= len(rows)/2
             and all(0 <= score <= 1 for score in scores), name)
    for key in ("fixed", "matched"):
        counts = metrics[key]
        _require(counts["frames"] == len(rows) and counts["tp"] + counts["fn"] == counts["gt"]
                 and counts["tp"] + counts["fp"] == sum(s > counts["score_exclusive"] for s in scores)
                 and 0 <= counts["small_tp"] <= counts["tp"] and min(counts["fp"], counts["fn"]) >= 0, name)
    if kind in ("center", "rf"):
        fit = json.loads(z.read(name + "/fit/report.json"))
        _require(fit["checkpoint_sha256"] == hashes["fit/model.pt"], name)
    if kind == "center":
        _require(report["reloaded"] and not fit["reloaded"]
                 and all(fit[k] == report[k] == job[k] for k in ("seed", "variant", "steps", "overfit"))
                 and report["checkpoint_sha256"] == fit["checkpoint_sha256"]
                 and report["evaluation_sha256"] == fit["evaluation_sha256"]
                 and hashes["fit/predictions.jsonl"] == hashes["eval/predictions.jsonl"]
                 and metrics["fixed"] == fit["metrics"]["fixed"]
                 and (not job["overfit"] or report["gate_passed"]), name)
    else:
        if kind == "rf":
            _require(fit["base_sha256"] == WEIGHTS and fit["steps"]
                     and fit["manifest_sha256"] == hashes["fit/manifest.json"]
                     and all(fit["settings"][k] == job[k] for k in ("seed", "epochs"))
                     and fit["settings"]["input_size"] == job["size"], name)
        _require(report["weights_sha256"] == hashes.get("fit/model.pt", WEIGHTS)
                 and report["checkpoint"] == (kind == "rf") and report["input_size"] == job["size"]
                 and report["predictions_sha256"] == hashes["eval/predictions.jsonl"], name)
    return {k: metrics[k] for k in ("ap_small", "fixed", "matched")}


def verify(kit, results):
    with zipfile.ZipFile(kit) as source:
        fingerprint, inputs = _kit(source)
    identity = dict(device="cuda", kit_sha256=fingerprint)
    jobs = plan()
    with zipfile.ZipFile(results) as z:
        state = json.loads(z.read("status.json"))
        done, failed, skipped = (state[k] for k in ("done", "failed", "skipped"))
        status = state["status"]
        _require(all(isinstance(g, dict) for g in (done, failed, skipped))
                 and state["identity"] == identity and json.loads(z.read("plan.json")) == jobs
                 and status in ("PASS", "PARTIAL", "RUNNING") and state["total"] == len(jobs)
                 and not state["active"], "Inconsistent status, identity or plan")
        groups = [*done, *failed, *skipped]
        _require(len(groups) == len(set(groups)) and set(groups) <= jobs.keys()
                 and (status == "RUNNING" or (set(groups) == jobs.keys()
                                               and (status == "PASS") == (len(done) == len(jobs)))),
                 "Inconsistent job coverage")
        env = json.loads(z.read("environment.json"))
        _require(env and all(v["assignment"] and v["device"] == "cuda" for v in env.values()), "Preflight")
        names = {"status.json", "plan.json", "environment.json", "summary.csv"}
        table = ["job,gpu,seconds,ap_small,small_tp,tp,unmatched,fn"]
        for name, job in jobs.items():
            if name not in done:
                continue
            receipt = f"{name}/receipt.json"
            rec = json.loads(z.read(receipt))
            names.add(receipt)
            kind = job["kind"]
            exported = set(OUTPUTS[:2] if kind == "reference" else OUTPUTS[-2:])
            private = set()
            if kind in ("rf", "center"):
                exported.add("fit/report.json")
                private = {"fit/model.pt", "fit/predictions.jsonl"} if kind == "center" else {
                    "fit/model.pt", "fit/config.json", "fit/manifest.json"}
            if kind == "center" and not job["overfit"]:
                _require("gate-" + job["variant"] in done, f"{name}: missing gate")
            hashes = rec["sha256"]
            _require(set(hashes) == exported | private and rec["identity"] == identity and rec["job"] == job
                     and rec["seconds"] == done[name] > 0 and rec["environment"]["assignment"]
                     and rec["environment"]["device"] == "cuda"
                     and all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()), f"{name}: receipt")
            for path in exported:
                member = name + "/" + path
                names.add(member)
                _require(_digest(z, member) == hashes[path], f"{member}: receipt hash")
            info = _job(z, name, job, rec, inputs)
            _require(rec["summary"] == info, f"{name}: summary")
            row = [name, rec["gpu"], rec["seconds"], info.get("ap_small", "")]
            row.extend(info.get("fixed", {}).get(k, "") for k in ("small_tp", "tp", "fp", "fn"))
            table.append(",".join(map(str, row)))
        _files(z, names | {"SHA256SUMS"})
        _require(z.read("summary.csv") == ("\n".join(table) + "\n").encode(), "Wrong summary.csv")
        sums = "".join(f"{_digest(z, n)}  {n}\n" for n in sorted(names))
        _require(z.read("SHA256SUMS") == sums.encode(), "Wrong SHA256SUMS")
    return dict(status="PASS" if status == "PASS" else "PARTIAL", snapshot=status,
                completed=len(done), total=len(jobs), failed=failed, skipped=skipped,
                missing=sorted(jobs.keys() - done.keys()), kit_sha256=fingerprint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True)
    parser.add_argument("--results", required=True)
    try:
        result = verify(**vars(parser.parse_args()))
    except (OSError, EOFError, zipfile.BadZipFile, zlib.error, KeyError, TypeError, AttributeError,
            ValueError, RuntimeError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
