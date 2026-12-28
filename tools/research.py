"""Check and search the research register in a source checkout, using only Python."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs" / "research"
STATUSES = ("Supported", "Contradicted", "Inconclusive", "Pending", "Planned")

# These are the two formats maintained in docs/research. A chapter can
# interleave questions with introductions and unindexed level-two sections.
ROW = re.compile(
    r"\| ([A-Z][0-9]{2,}) \| \[([^|]+)\]\(([^|]+)\) \| (\w+) \| ([^|]+) \|"
)
ENTRY = re.compile(
    r'<a id="([^"]+)"></a>\s+### ([A-Z][0-9]{2,}) ([^\n]+)\s+\*\*(\w+)\.\*\*'
)


def chapters(root):
    entries = {}
    for path in sorted(root.glob("*.md")):
        if path.name == "index.md":
            continue
        text = path.read_text(encoding="utf-8")
        for block in re.split(r"(?=^<a |^## )", text, flags=re.MULTILINE):
            headings = re.findall(r"^### ([A-Z][0-9]+) ", block, re.MULTILINE)
            if not headings and not re.match(r'<a id="[a-zA-Z][0-9]', block):
                continue
            match = ENTRY.match(block)
            if not match or len(headings) != 1:
                raise ValueError(
                    f"{path.name}: expected one anchor, heading and verdict at {block[:55]!r}"
                )
            anchor, code, title, status = match.groups()
            if anchor != code.lower():
                raise ValueError(f"{path.name}: anchor #{anchor} does not match {code}")
            if code in entries:
                raise ValueError(f"{path.name}: duplicate question {code}")
            entries[code] = (title, status, f"{path.name}#{anchor}", block.strip())
    return entries


def check_counts(root, index, entries):
    counts = Counter(entry["status"] for entry in entries)
    total = len(entries)
    if not total or re.findall(r"^\*\*(\d+) questions\b", index, re.MULTILINE) != [
        str(total)
    ]:
        raise ValueError(f"index.md: expected a total of {total} questions")
    register = (root.parent / "hypotheses.md").read_text(encoding="utf-8")
    if re.findall(r"\[All (\d+) questions\]\(research/index.md\)", register) != [
        str(total)
    ]:
        raise ValueError(f"hypotheses.md: expected a link to {total} questions")
    for status in STATUSES:
        numbers = re.findall(rf"^\| {status} \| (\d+) \|", register, re.MULTILINE)
        if numbers != [str(counts[status])]:
            raise ValueError(f"hypotheses.md: expected {counts[status]} for {status}")
    return counts


def load(root):
    index = (root / "index.md").read_text(encoding="utf-8")
    remaining = chapters(root)
    entries = {}
    for number, line in enumerate(index.splitlines(), 1):
        if not line.startswith("|") or line.startswith(("| ID |", "|---")):
            continue
        match = ROW.fullmatch(line.rstrip())
        if not match:
            raise ValueError(f"index.md:{number}: malformed question row")
        code, title, link, status, study = match.groups()
        location = f"index.md:{number}: {code}"
        if code in entries:
            raise ValueError(f"{location}: duplicate ID")
        if code not in remaining:
            raise ValueError(f"{location}: missing chapter entry")
        if status not in STATUSES:
            raise ValueError(f"{location}: unknown status {status}")
        if not study.strip():
            raise ValueError(f"{location}: missing study")
        heading, verdict, target, body = remaining.pop(code)
        for key, actual, expected in (
            ("link", link, target),
            ("title", title, heading),
            ("status", status, verdict),
        ):
            if actual != expected:
                raise ValueError(
                    f"{location}: expected {key} {expected!r}, found {actual!r}"
                )
        entries[code] = {
            "id": code,
            "title": title,
            "status": status,
            "study": study,
            "link": f"docs/research/{link}",
            "body": body,
        }
    if remaining:
        raise ValueError(f"index.md: missing questions {', '.join(remaining)}")
    return entries, check_counts(root, index, entries.values())


def normalized(text):
    return " ".join(text.casefold().split())


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m tools.research", description=__doc__
    )
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser(
        "check",
        help="Compare the index with chapter entries and verdict counts",
        description="Check IDs, links, headings, statuses and counts against the research register.",
    )
    find = commands.add_parser("find", help="List matching questions in index order")
    find.add_argument(
        "text",
        nargs="?",
        default="",
        help="Case-insensitive phrase in metadata or evidence",
    )
    find.add_argument(
        "--status", choices=STATUSES, type=str.capitalize, help="Filter by verdict"
    )
    find.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON array with full Markdown evidence",
    )
    show = commands.add_parser("show", help="Read one question and its evidence")
    show.add_argument("id", type=str.upper, help="Question ID, e.g. O18")
    args = parser.parse_args(argv)
    try:
        entries, counts = load(ROOT)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.action == "check":
        print(f"OK: {len(entries)} questions")
        for status in STATUSES:
            print(f"{status}: {counts[status]}")
    elif args.action == "show":
        if args.id not in entries:
            parser.error(f"unknown question {args.id!r}")
        entry = entries[args.id]
        print(f"{entry['link']} · Study {entry['study']}\n\n{entry['body']}")
    else:
        query = normalized(args.text)
        matches = [
            e
            for e in entries.values()
            if (not args.status or e["status"] == args.status)
            and any(query in normalized(value) for value in e.values())
        ]
        if args.json:
            print(json.dumps(matches, indent=2))
        else:
            for entry in matches:
                print("{id}  {status:<13}  {title}  [{study}]  {link}".format(**entry))


if __name__ == "__main__":
    # Keep mathematical symbols intact when redirecting output on Windows.
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
