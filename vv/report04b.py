"""Автономный сравнитель Pilot 04b по summary.csv и groups.csv."""
import argparse
import csv
from importlib.resources import files
import json
import math
from pathlib import Path


def _metrics(row):
    counts = {k: int(row[k]) for k in ("frames", "gt", "tp", "fp", "fn", "total_windows", "total_calls")}
    values = {k: float(row[k]) for k in ("mean_ms", "median_ms", "p95_ms", "fps", "precision",
                                         "recall", "windows", "calls")}
    n, tp = counts["frames"], counts["tp"]
    if (min(counts.values()) < 0 or not n or tp + counts["fn"] != counts["gt"]
            or not all(math.isfinite(x) and x >= 0 for x in values.values()) or not values["mean_ms"]
            or not math.isclose(values["precision"], tp / max(1, tp + counts["fp"]), abs_tol=1e-6)
            or not math.isclose(values["recall"], tp / max(1, counts["gt"]), abs_tol=1e-6)):
        raise ValueError(f"Invalid metrics for {row['method']}")
    for k in ("frames_2x", "frames_2x_grid15"):
        values[k] = int(row[k]) if row.get(k) else None
        if values[k] is not None and not 0 <= values[k] <= n:
            raise ValueError(f"Out-of-range {k}")
    return counts | values


def _payload(run):
    tables = {}
    for filename in ("summary.csv", "groups.csv"):
        with (run / filename).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                series, method, batch = row["series"], row["method"], int(row["batch"])
                scope, group = ("all", "") if filename == "summary.csv" else (row["scope"], row["group"])
                if (series not in ("main", "edge", "thread") or batch not in (8, 15)
                        or scope not in ("all", "group", "leave_one_out") or (scope != "all" and not group)):
                    raise ValueError(f"Unexpected mode or scope in {filename}")
                table = tables.setdefault((scope, group), {})
                key = f"{series}:{method}:{batch}"
                if key in table:
                    raise ValueError(f"Duplicate row for {key} in {scope}/{group}")
                table[key] = _metrics(row)
    summary = tables.get(("all", ""), {})
    if not summary:
        raise ValueError("No complete modes in summary.csv")
    groups = sorted(g for scope, g in tables if scope == "group")
    slices = []
    for (scope, group), table in sorted(tables.items()):
        if table.keys() != summary.keys() or len({(r["frames"], r["gt"]) for r in table.values()}) != 1:
            raise ValueError(f"Unpaired measurements in {scope}/{group}")
        slices.append(dict(scope=scope, group=group, modes=table))
    if not groups or groups != sorted(g for scope, g in tables if scope == "leave_one_out"):
        raise ValueError("Group and leave-one-out scopes differ")
    for key, all_row in summary.items():
        fields = ("frames", "gt", "tp", "fp", "fn", "total_windows", "total_calls")
        parts = [tables["group", g][key] for g in groups]
        if any(sum(r[k] for r in parts) != all_row[k] for k in fields):
            raise ValueError(f"Groups do not cover the full sample for {key}")
        for g, part in zip(groups, parts):
            rest = tables["leave_one_out", g][key]
            if any(part[k] + rest[k] != all_row[k] for k in fields):
                raise ValueError(f"Invalid complement for {g}/{key}")
    return slices


def build(run: Path):
    data = json.dumps(_payload(run), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = files(__package__).joinpath("report04b.html").read_text(encoding="utf-8")
    target = run / "index.html"
    with target.open("x", encoding="utf-8") as file:
        file.write(template.replace("/*DATA*/", data.replace("<", r"\u003c")))
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(build(parser.parse_args().run.resolve()))
