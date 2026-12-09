#!/usr/bin/env python3
"""The Python capri grading rows that already exist: the same arguments as `capri report`.

It assembles the report the way `capri/cli.py` does after its engines have run, so its
report.md and report.json are what the Rust build has to reproduce.
"""
import argparse, json, sys
from pathlib import Path

import _capri  # noqa: F401
from capri import cli, grade, suites


def read_rows(path, questions):
    rows = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line) if line.strip() else {}
        if "id" in r:
            rows[r["id"]] = r
    missing = [q["id"] for q in questions if q["id"] not in rows]
    if missing:
        sys.exit(f"{path}: no row for case {missing[0]}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", action="append")
    ap.add_argument("--cases")
    ap.add_argument("--tools")
    ap.add_argument("--prompt")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rows", action="append", default=[], metavar="NAME=FILE")
    ap.add_argument("--phone", action="append", default=[])
    ap.add_argument("--out", default="capri-out")
    a = ap.parse_args(argv)
    names = [n for s in (a.suite or ([] if a.cases else ["search"])) for n in (suites.SHIPPED if s == "all" else [s])]
    by_suite = {}
    for n in names:
        rows = suites.load(n, a.limit)
        by_suite[rows[0]["suite"]] = rows
    if a.cases:
        rows = suites.load(a.cases, a.limit, a.tools, a.prompt)
        by_suite[rows[0]["suite"]] = rows
    questions = [q for rows in by_suite.values() for q in rows]
    results = {}
    for spec in a.rows:
        name, _, file = spec.partition("=")
        results[name] = read_rows(file, questions)
    for f in a.phone:
        results[Path(f).stem + "@phone"] = cli.phone_rows(Path(f), questions)
    report = {
        "suites": {s: {"rows": len(rows), "label_counts": {lab: sum(q["label"] == lab for q in rows) for lab in grade.LABELS}}
                   for s, rows in by_suite.items()},
        "settings": {},
        "summary": {s: {n: grade.summarize(rows, r) for n, r in results.items()} for s, rows in by_suite.items()},
        "diff": {s: {n: grade.diff(rows, results["reference"], r) for n, r in results.items() if n != "reference"}
                 for s, rows in by_suite.items()} if "reference" in results else {},
        "per_tool": {n: grade.per_tool(questions, r) for n, r in results.items()},
        "rows_by_engine": {n: [{**r[q["id"]], **grade.grade_row(q, r[q["id"]])} for q in questions] for n, r in results.items()},
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    (out / "report.md").write_text(grade.markdown(report))


if __name__ == "__main__":
    main()
