#!/usr/bin/env python3
"""Freeze the Python capri's reports on its saved runs as tests/golden/<run>/.

Each folder gets the rows (old caches rewritten to today's ids), `args.json` (the arguments both
`tools/py_report.py` and `capri report` take, paths relative to the folder) and the Python
report.md and report.json. Rerun it when the Python grader changes.
"""
import json, shutil
from pathlib import Path

import _capri
import py_report

GOLDEN = _capri.ROOT / "tests" / "golden"
RUNS = _capri.CAPRI_PY / "runs"
# run -> (suite arguments, rows files that are phone runner output)
PLAN = {
    "lfm3": (["--suite", "all", "--limit", "40"], []),
    "lfm3-40": (["--suite", "search", "--limit", "40"], []),
    "lfm25-q4km-40": (["--suite", "search", "--limit", "40"], []),
    "lfm3-phone-160": (["--suite", "search"], ["LFM3-1.7B-8da4w-gptq-4k.pte.jsonl"]),
}


def engine_rows(src, dst):
    """Today's cache format: no header line, ids carry their suite."""
    with dst.open("w") as f:
        for line in src.read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if "id" in r:
                r["id"] = r["id"] if "/" in r["id"] else "search/" + r["id"]
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


for run, (suite_args, phone) in PLAN.items():
    out = GOLDEN / run
    shutil.rmtree(out, ignore_errors=True)
    (out / "rows").mkdir(parents=True)
    args = list(suite_args)
    files = sorted((RUNS / run).glob("*.jsonl"), key=lambda p: (p.stem != "reference", p.name))
    for src in files:
        if src.name in phone:
            shutil.copy(src, out / "rows" / src.name)
            args += ["--phone", f"rows/{src.name}"]
        else:
            engine_rows(src, out / "rows" / src.name)
            args += ["--rows", f"{src.stem}=rows/{src.name}"]
    (out / "args.json").write_text(json.dumps(args, indent=1) + "\n")
    resolved = [str(out / a) if a.startswith("rows/") else a.replace("=rows/", f"={out}/rows/") for a in args]
    py_report.main(resolved + ["--out", str(out)])
    print(run, len(files), "files")
