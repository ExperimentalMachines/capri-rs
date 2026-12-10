#!/usr/bin/env python3
"""Rewrite the reports in tests/golden/<run>/ with this build.

    cargo build && tools/make_golden.py     report.md and report.json of every run, from its rows
    tools/make_golden.py --rows             first copy the rows again from the Python capri's runs/ ($CAPRI_PY)

Each folder keeps the rows of a run the Python capri saved, `args.json` (the arguments `capri report`
takes, paths relative to the folder) and the report this build writes from them. `cargo test` fails
when the build's report and these files part: after a change to the report, run this and read
`git diff tests/golden` before committing it. `--rows` is for when the Python capri's saved runs change.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
BIN = os.environ.get("CAPRI_BIN") or str(ROOT / "target" / "debug" / "capri")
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


def copy_rows():
    import _capri

    for run, (suite_args, phone) in PLAN.items():
        out = GOLDEN / run
        shutil.rmtree(out, ignore_errors=True)
        (out / "rows").mkdir(parents=True)
        args = list(suite_args)
        for src in sorted((_capri.CAPRI_PY / "runs" / run).glob("*.jsonl"), key=lambda p: (p.stem != "reference", p.name)):
            if src.name in phone:
                shutil.copy(src, out / "rows" / src.name)
                args += ["--phone", f"rows/{src.name}"]
            else:
                engine_rows(src, out / "rows" / src.name)
                args += ["--rows", f"{src.stem}=rows/{src.name}"]
        (out / "args.json").write_text(json.dumps(args, indent=1) + "\n")


def report_args(run):
    """A run's `args.json` with its paths made absolute."""
    args = json.loads((run / "args.json").read_text())
    return [str(run / a) if a.startswith("rows/") else a.replace("=rows/", f"={run}/rows/") for a in args]


if __name__ == "__main__":
    if "--rows" in sys.argv:
        copy_rows()
    for run in sorted(p for p in GOLDEN.iterdir() if (p / "args.json").exists()):
        p = subprocess.run([BIN, "report", *report_args(run), "--out", str(run)], capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f"{run.name}: capri report failed: {p.stderr.strip()[-300:]}")
        print(run.name, "report.md and report.json written")
