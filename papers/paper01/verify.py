"""Recompute the Songdo abstract from the checked-in frame records."""

import argparse
import csv
import hashlib
import io
import math
import zipfile
from pathlib import Path

FRAMES = Path(__file__).with_name("frames.csv")
FRAMES_SHA256 = "2f0d8ec6cc90ed8de005553999f9246490977a806ab382f120a4282f0f15ea13"
INPUTS = "data/songdo-paper01-inputs.zip"
SELECTOR = "weights/selector.pt"
HASHES = {
    INPUTS: "aac4309529717fb55a9c1b7aee19bbf30f681d71867aa7a3d15a9df2f5373854",
    SELECTOR: "a355ecfd46962edaa782b46b7cb211e1c9a714cafe6fe47df8cfb7d9a0acb8f8",
}
DEVICES = ("m4", "rtx")
METHODS = ("grid", "fixed", "dynamic")


def checked_inputs(root=FRAMES.parent):
    """Verify the manifest and both files against independent, fixed hashes."""
    manifest = (root / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    if sorted(manifest) != sorted(f"{digest}  {name}" for name, digest in HASHES.items()):
        raise ValueError("Unexpected entries in SHA256SUMS")

    def checked(name):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != HASHES[name]:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        return data

    checked(SELECTOR)  # Hash only. The replay never deserializes weights.
    return checked(INPUTS)


def load(path=FRAMES):
    # Git can check out CSV text with CRLF on Windows.
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != FRAMES_SHA256:
        raise ValueError("Unexpected SHA-256 for frames.csv")
    records = {}
    for fields in csv.DictReader(io.StringIO(content.decode("utf-8"))):
        frame = int(fields.pop("id"))
        if frame in records:
            raise ValueError(f"Duplicate frame {frame}")
        row = {"group": fields.pop("group")}
        for key, value in fields.items():
            row[key] = float(value) if key.endswith("_ms") else int(value)
        records[frame] = row
    if len(records) != 175 or len({r["group"] for r in records.values()}) != 4:
        raise ValueError("Unexpected evaluation split")
    return records


def validate(frame, r):
    def require(ok, label):
        if not ok:
            raise ValueError(f"Frame {frame:05} inconsistent {label}")

    for key, val in r.items():
        if key == "group":
            continue
        require(math.isfinite(val) and val >= 0, key)
        if key.endswith("_ms"):
            require(val > 0, key)
        if key.endswith("_tp"):
            require(val <= r["gt"], key)
    require(r["strong_tp"] <= r["strong"], "strong detections")
    require(max(r["score_weak_tp"], r["map_weak_tp"]) <= r["quota"], "weak quota")
    require(r["strong"] + r["quota"] == r["m4_grid_tp"] + r["m4_grid_fp"], "grid count")
    require(r["strong_tp"] + r["score_weak_tp"] == r["m4_grid_tp"], "grid matches")
    require(r["strong_tp"] + r["map_weak_tp"] <= r["gt"], "map matches")
    for key, before, after in (
        ("map", r["fixed_tp"], r["map_tp"]),
        ("wide", r["map_tp"], r["wide_tp"]),
        ("weak", r["m4_grid_tp"], r["strong_tp"] + r["map_weak_tp"]),
    ):
        common = before - r[key + "_loss"]
        require(0 <= common == after - r[key + "_gain"], key + " pairing")
        require(before + after - common <= r["gt"], key + " union")


def summarize(records):
    for frame, row in records.items():
        validate(frame, row)

    def total(key):
        return sum(r[key] for r in records.values())

    gt = total("gt")
    lines = [f"Pilot 03, {len(records)} frames, {gt} annotations",
             "Device Method     TP    FP   FN Precision Recall Mean ms"]
    for device in DEVICES:
        metrics = {}
        for method in METHODS:
            key = f"{device}_{method}"
            tp, fp = total(key + "_tp"), total(key + "_fp")
            p, recall = 100 * tp / (tp + fp), 100 * tp / gt
            ms = total(key + "_ms") / len(records)
            metrics[method] = p, recall, ms
            lines.append(f"{device:6} {method:8} {tp:4} {fp:5} {gt-tp:4} {p:8.2f}% {recall:5.2f}% {ms:7.2f}")
        p0, r0, t0 = metrics["grid"]
        p, recall, ms = metrics["dynamic"]
        speed, dp, dr = t0 / ms, p - p0, recall - r0
        passed = speed >= 2 and abs(dp) <= 1 and dr >= -2
        lines.append(f"{device} adaptive vs grid {speed:.3f}x, precision {dp:+.2f} pp, "
                     f"recall {dr:+.2f} pp, joint target {'met' if passed else 'missed'}")

    gain = total("map_tp") - total("fixed_tp")
    lines.extend([
        "Post hoc M4, tile placement at score > 0.25",
        f"Map vs fixed 1024, {total('map_tp')} vs {total('fixed_tp')} matches, "
        f"recall {100 * gain / gt:+.2f} pp ({total('map_gain')} gained, {total('map_loss')} lost)",
        f"Fixed 1280 vs map 1024, {total('wide_tp') - total('map_tp'):+d} matches, "
        f"{total('wide_fp') - total('map_fp'):+d} unmatched "
        f"({total('wide_gain')} gained, {total('wide_loss')} lost)",
        f"Full grid, weak boxes, score vs map priority, {total('score_weak_tp')} vs {total('map_weak_tp')} "
        f"matches out of {total('quota')} per rule, {total('strong')} common strong boxes",
    ])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--replay", action="store_true", help="Replay the bundled archive in memory (requires NumPy)")
    source.add_argument("--inputs", type=Path, help="Replay an extracted supplement directory (requires NumPy)")
    args = parser.parse_args(argv)
    records = load()
    bundle = None if args.inputs else checked_inputs()
    if bundle is not None:
        print("SHA-256 verified for frames.csv, songdo-paper01-inputs.zip and selector.pt.")
    if args.replay or args.inputs:
        try:
            from .replay import rebuild
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            parser.error("Numerical replay requires NumPy. Run python -m pip install numpy")

        if bundle is not None:
            # Use the exact bytes that passed verification. Never extract or import the ZIP.
            with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
                observed = rebuild(zipfile.Path(archive))
        else:
            observed = rebuild(args.inputs)
        if observed.keys() != records.keys():
            raise ValueError("Different frame IDs in the supplement")
        for frame, expected in records.items():
            if observed[frame] != expected:
                differences = [k for k in expected if observed[frame].get(k) != expected[k]]
                raise ValueError(f"Frame {frame:05} differs in {differences}")
        print(f"Numerical replay matched all {len(records)} frame records.")
    print(summarize(records))


if __name__ == "__main__":
    main()
