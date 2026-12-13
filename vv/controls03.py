"""Time two explicit operating points without re-fitting any threshold."""
import argparse
from collections import Counter
import csv
from pathlib import Path


from .capture03 import IMAGES, assemble, digest, models, plans, read_npz
from .manifest03 import read, save, validate
from .metrics03 import audit, stages, THRESHOLDS
from .study03 import write_csv
from .timing03 import benchmark, summary

CONTROLS = {"frozen25": ("grid", "pilot02"), "validation80": ("grid", "peaks")}


def evaluate(control, run, rows, locked, reference):
    keys = CONTROLS[control]
    fixed = control == "frozen25"
    target = .80 if not fixed else locked["config"]["target"]
    # The first pair is the original Pilot 02 operating point for both methods.
    # The second uses the validation-only sensitivity lock from the primary study.
    selected = locked["indices"][str(target)]
    points = {k: 100 if fixed else selected[k] for k in keys}
    cfg = dict(locked["config"], methods=list(keys), target=target, primary=keys[1], exploratory=[])
    spec = dict(config=cfg, thresholds={k: float(THRESHOLDS[i]) for k,i in points.items()},
                parent_lock_sha256=digest(run / "thresholds.json"), control=control)
    out = run / control
    out.mkdir()
    save(out / "points.json", spec)
    with (run / "precision_recall.csv").open() as stream:
        table = {(r["method"],r["split"]): r for r in csv.DictReader(stream)
                 if r["method"] in keys and float(r["threshold"]) == spec["thresholds"][r["method"]]}
    methods = {}
    for key in keys:
        method = methods[key] = dict(reference[key], threshold=spec["thresholds"][key], frozen=fixed)
        method.pop("excluded", None)
        for part in ("validation","evaluation"):
            row = table[key,part]
            method[part] = {k: typefn(row[k]) for k,typefn in
                            (("precision",float),("recall",float),("tp",int),("fp",int),("fn",int))}
    frames, ledger = [], []
    counts = {key: Counter() for key in keys}
    for source in rows:
        if source["split"] != "evaluation":
            continue
        name = f"{source['id']:05}.npz"
        heats, chunks = (read_npz(run / d / name) for d in ("heat", "candidates"))
        size = source["width"], source["height"]
        views = plans(size, heats)
        results = {}
        for key in keys:
            side, origins = views[key]
            raw = assemble(chunks, side, origins)
            data = stages(raw, origins, side, *size)
            sweep, result, misses = audit(key, source, heats, views[key], raw, data, points[key])
            counts[key].update(dict(zip(("tp","fp","fn"), sweep[points[key]])))
            results[key] = result
            for record in misses:
                x,y,w,h = source["boxes"][record["gt_index"]]
                ledger.append(dict(id=source["id"], method=key, threshold=spec["thresholds"][key],
                                   x=x, y=y, w=w, h=h, **record))
        frames.append(dict(source, results=results))
    for k in keys:
        if any(value != methods[k]["evaluation"][metric] for metric,value in counts[k].items()):
            raise ValueError(f"{control} disagrees with PR curve at locked point {k}")
    write_csv(out / "misses.csv", ledger)
    return spec, methods, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    inputs, run = args.inputs, args.run
    locked = read(run / "thresholds.json")
    report = read(run / "report.json")
    if (digest(run / "thresholds.json") != report["lock_sha256"] or
            digest(inputs / "manifest.json") != locked["manifest_sha256"]):
        parser.error("Input or threshold lock changed")
    frames = validate(inputs, read(inputs / "manifest.json"))
    valid = [s for s in frames if s["split"] == "validation"]
    runtime = models(inputs / "baseline02", report["device"], locked["config"]["seed"])
    for name in CONTROLS:
        print("Control", name, flush=True)
        spec, methods, evaluation = evaluate(name, run, frames, locked, report["methods"])
        benchmark(runtime, spec, evaluation, valid, run / name)
        summary(methods, evaluation, spec["config"], run / name)
        save(run / name / "report.json", dict(device=report["device"], control=name,
                                               target=spec["config"]["target"], protocol=spec["config"],
                                               methods=methods, frames=evaluation))
    from .report03 import build
    print(build(run, IMAGES, controls=tuple(CONTROLS)))


if __name__ == "__main__":
    main()
