#!/usr/bin/env python3
"""Check a report of this build against what it must still equal.

    tools/check_report.py counts
        Every count in tests/golden/<run>/report.json against the same number in the report the
        Python capri wrote (the file at the tag `python-parity`): each rate's k and n against the
        old "k/n", each diff and per-tool number against the old one. Then every interval, exact p,
        sensitivity and bias in the new report, recomputed from its counts with tools/py_stats.py.
    tools/check_report.py control RUN NAME
        Runs `capri report --control NAME` on tests/golden/RUN and reproduces what it says about the
        control from the rows files alone: the control's flips, each file's excess over them, the
        rows only one of the two flipped, and the exact p. Needs `cargo build` first.

Exit status 1 when anything differs.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

import make_golden
import py_stats

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
BIN = os.environ.get("CAPRI_BIN") or str(ROOT / "target" / "debug" / "capri")
TAG = "python-parity"


def rate(k, n):
    lo, hi = py_stats.wilson(k, n)
    return {"k": k, "n": n, "lo": lo, "hi": hi}


def shown(r):
    """A rate as the Markdown prints it."""
    return "n/a" if r["n"] == 0 else f"{r['k']}/{r['n']} ({100 * r['lo']:.0f}–{100 * r['hi']:.0f}%)"


def cmd_counts():
    bad, total = [], {"counts": 0, "statistics": 0, "errored rows": 0}

    def check(kind, where, got, want):
        total[kind] += 1
        if got != want or type(got) is not type(want):
            bad.append(f"{where}: {got!r}, expected {want!r}")

    for run in sorted(p for p in GOLDEN.iterdir() if (p / "report.json").exists()):
        old = json.loads(subprocess.run(["git", "show", f"{TAG}:tests/golden/{run.name}/report.json"], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
        new = json.loads((run / "report.json").read_text())
        before = dict(total)
        for suite, engines in old["summary"].items():
            for engine, was in engines.items():
                now, at = new["summary"][suite][engine], f"{run.name} summary {suite} {engine}"
                total["errored rows"] += now["errors"]["k"]
                for key, value in was.items():
                    if isinstance(value, str):  # "k/n", or "n/a" for none out of none
                        r = now[key]
                        check("counts", f"{at} {key}", "n/a" if r["n"] == 0 and r["k"] == 0 else f"{r['k']}/{r['n']}", value)
                        check("statistics", f"{at} {key} interval", r, rate(r["k"], r["n"]))
                    elif not key.startswith(("mean_", "median_")):
                        check("counts", f"{at} {key}", now[key], value)
                check("counts", f"{at} errors", now["errors"], rate(0, was["rows"]))
                needs, no_tool = now["called_when_needed"], now["called_when_not_needed"]
                sdt = py_stats.sdt(needs["k"], needs["n"], no_tool["k"], no_tool["n"]) if needs["n"] and no_tool["n"] else (None, None)
                check("statistics", f"{at} sensitivity, bias", (now["sensitivity"], now["bias"]), sdt)
        for suite, engines in old["diff"].items():
            for engine, was in engines.items():
                now, at = new["diff"][suite][engine], f"{run.name} diff {suite} {engine}"
                for key, value in was.items():
                    if isinstance(value, int):
                        check("counts", f"{at} {key}", now[key], value)
                    elif key.endswith("_rows"):
                        check("counts", f"{at} {key}", [r["id"] for r in now[key]], [r["id"] for r in value])
                check("counts", f"{at} flips", now["flips"], rate(was["rows"] - was["agree"], was["rows"]))
                check("counts", f"{at} churn, net", (now["churn"], now["net"]), (was["lost"] + was["gained"], was["gained"] - was["lost"]))
                check("statistics", f"{at} p_exact", now["p_exact"], py_stats.mcnemar(was["lost"], was["gained"]))
        for engine, tools in old["per_tool"].items():
            for tool, was in tools.items():
                for key, value in was.items():
                    check("counts", f"{run.name} per_tool {engine} {tool} {key}", new["per_tool"][engine][tool][key], value)
        print(f"{run.name:16s} counts compared with {TAG} {total['counts'] - before['counts']:5d}   statistics recomputed {total['statistics'] - before['statistics']:5d}")
    print(f"errored rows {total['errored rows']}   counts {total['counts']}   statistics {total['statistics']}   differ {len(bad)}")
    for line in bad[:20]:
        print("  ", line)
    return not bad


def cmd_control(run, name):
    run = GOLDEN / run
    args = make_golden.report_args(run)
    files = dict(a.split("=", 1) for a in args if "=" in a)  # engine -> its rows file
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([BIN, "report", *args, "--control", name, "--out", tmp], capture_output=True, text=True, check=True)
        report, md = json.loads((Path(tmp) / "report.json").read_text()), (Path(tmp) / "report.md").read_text()

    # The report is asked only which cases each suite holds; every decision is read from the rows files.
    ids, by_suite = iter(r["id"] for r in report["rows_by_engine"]["reference"]), {}
    for suite, info in report["suites"].items():
        by_suite[suite] = [next(ids) for _ in range(info["rows"])]
    rows = {engine: {r["id"]: r for r in map(json.loads, Path(f).read_text().splitlines())} for engine, f in files.items()}
    answered = lambda engine, i: not rows[engine][i].get("error")
    flipped = lambda engine, i: bool(rows[engine][i]["calls"]) != bool(rows["reference"][i]["calls"])

    def flips(engine, cases):
        compared = [i for i in cases if answered("reference", i) and answered(engine, i)]
        return rate(sum(flipped(engine, i) for i in compared), len(compared))

    bad = 0
    for suite, cases in by_suite.items():
        for engine in files:
            if engine in ("reference", name):
                continue
            shared = [i for i in cases if all(answered(e, i) for e in ("reference", name, engine))]
            file_only = sum(flipped(engine, i) and not flipped(name, i) for i in shared)
            control_only = sum(flipped(name, i) and not flipped(engine, i) for i in shared)
            mine, its = flips(engine, cases), flips(name, cases)
            want = {"name": name, "flips": its, "excess": round(100 * mine["k"] / mine["n"] - 100 * its["k"] / its["n"], 1),
                    "file_only": file_only, "control_only": control_only, "p_exact": py_stats.mcnemar(file_only, control_only)}
            sentence = (f"Quantisation effect: {want['excess']:+.1f} points of churn over the control `{name}`, whose own churn is {shown(its)}. "
                        f"Only this file flipped on {file_only} rows, only the control on {control_only} (exact p = {want['p_exact']}).")
            got = report["diff"][suite][engine].get("control")
            printed = md.count(sentence) >= 1
            ok = got == want and report["diff"][suite][engine]["flips"] == mine and printed
            bad += not ok
            print(f"{suite:22s} {engine}: churn {shown(mine)}, control {shown(its)}, excess {want['excess']:+.1f}, "
                  f"only file {file_only}, only control {control_only}, p {want['p_exact']}   "
                  f"{'same in report.json and report.md' if ok else f'DIFFERS: report.json has {got}, sentence in report.md: {printed}'}")
    control_marked = md.count("This is the control") == len(by_suite) and all("control" not in report["diff"][s][name] for s in by_suite)
    print(f"the control's own line is marked in {md.count('This is the control')} of {len(by_suite)} suites and carries no control of its own: {control_marked}")
    print(f"differ {bad + (not control_marked)}")
    return not bad and control_marked


if __name__ == "__main__":
    commands = {"counts": cmd_counts, "control": cmd_control}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    sys.exit(0 if commands[sys.argv[1]](*sys.argv[2:]) else 1)
