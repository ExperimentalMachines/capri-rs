#!/usr/bin/env python3
"""Run the Rust build against the Python capri, and against its own saved reports, and say where they differ.

    tools/diff.py eval INPUT.jsonl      the same `{"fn", "args"}` lines through both
    tools/diff.py golden                `capri report` on every tests/golden/<run> against the report saved there
    tools/diff.py reports DIR_A DIR_B   two report folders

A report matches when report.md is the same bytes and report.json is the same values (numbers
compared as numbers: Python writes 1e-07 and Rust 1e-7). Exit status 1 when anything differs.

The saved reports are this build's own since the tag `python-parity` (docs/additions.md):
`tools/make_golden.py` rewrites them, and `tools/check_report.py counts` holds their counts to the
Python capri's. At that tag `golden` compared with the Python capri's reports.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

import make_golden

ROOT = Path(__file__).resolve().parents[1]
BIN = os.environ.get("CAPRI_BIN") or str(ROOT / "target" / "debug" / "capri")
PYTHON = os.environ.get("CAPRI_PYTHON") or sys.executable


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    return type(a) is type(b) and a == b


# Answers to which this build adds keys the Python capri does not have (docs/additions.md).
ADDS_KEYS = {"grade_row", "row"}
# What the two builds no longer share: the report's shape and its Markdown are this build's own.
NOT_SHARED = {"markdown"}


def shared(fn, python, rust):
    """Rust's answer cut down to the keys Python's has, for the functions that add keys."""
    if fn in ADDS_KEYS and isinstance(python, dict) and isinstance(rust, dict):
        return {k: v for k, v in rust.items() if k in python}
    return rust


def where(a, b, path="$", names=("python", "rust")):
    """The first place two values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b:
                return f"{path}.{k}: only in {names[0] if k in a else names[1]}"
            if not same(a[k], b[k]):
                return where(a[k], b[k], f"{path}.{k}", names)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            if not same(x, y):
                return where(x, y, f"{path}[{i}]", names)
    return f"{path}: {names[0]} {json.dumps(a, ensure_ascii=False)[:300]} | {names[1]} {json.dumps(b, ensure_ascii=False)[:300]}"


def cmd_eval(path, show=15):
    text = Path(path).read_bytes()
    py = subprocess.run([PYTHON, str(ROOT / "tools" / "py_eval.py")], input=text, capture_output=True, check=True).stdout.decode()
    rs = subprocess.run([BIN, "eval"], input=text, capture_output=True, check=True).stdout.decode()
    # Lines end at "\n" only: a reply can hold U+2028 or U+0085, which str.splitlines would cut at.
    requests, py, rs = ([l for l in t.split("\n") if l.strip()] for t in (text.decode(), py, rs))
    if not len(requests) == len(py) == len(rs):
        sys.exit(f"{len(requests)} requests, {len(py)} python answers, {len(rs)} rust answers")
    counts, bad = {}, []
    for req, p, r in zip(requests, py, rs):
        fn = json.loads(req)["fn"]
        p, r = json.loads(p), json.loads(r)
        if fn in NOT_SHARED:
            kind = "not_shared"
        elif "error" in p:
            kind = "python_raised"  # nothing to match: Python has no answer for this input
        elif "ok" in r and same(p["ok"], shared(fn, p["ok"], r["ok"])):
            kind = "same"
        else:
            kind = "differ"
            bad.append((req, p, r))
        counts.setdefault(fn, {}).setdefault(kind, 0)
        counts[fn][kind] += 1
    for fn, c in sorted(counts.items()):
        print(f"{fn:12s} same {c.get('same', 0):6d}  differ {c.get('differ', 0):6d}  python raised {c.get('python_raised', 0):6d}"
              + (f"  not shared since python-parity {c['not_shared']:6d}" if "not_shared" in c else ""))
    for req, p, r in bad[:show]:
        print("\nDIFFER", req[:600])
        print("  ", where(p.get("ok"), r.get("ok")) if "ok" in r else f"rust error: {r['error']} | python {json.dumps(p['ok'], ensure_ascii=False)[:300]}")
    return not bad


def cmd_reports(a, b):
    a, b = Path(a), Path(b)
    md = (a / "report.md").read_bytes() == (b / "report.md").read_bytes()
    ja, jb = json.loads((a / "report.json").read_text()), json.loads((b / "report.json").read_text())
    js = same(ja, jb)
    print(f"{a.name:16s} report.md {'same bytes' if md else 'DIFFERS'}   report.json {'same values' if js else 'DIFFERS at ' + where(ja, jb, names=(a.name, b.name))}")
    if not md:
        la, lb = (a / "report.md").read_text().splitlines(), (b / "report.md").read_text().splitlines()
        for i, (x, y) in enumerate(zip(la, lb)):
            if x != y:
                print(f"   line {i + 1}\n   {a.name}: {x[:300]}\n   {b.name}: {y[:300]}")
                break
        else:
            print(f"   {len(la)} lines against {len(lb)}")
    return md and js


def cmd_golden():
    ok = True
    for run in sorted(p for p in (ROOT / "tests" / "golden").iterdir() if (p / "args.json").exists()):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "built"
            p = subprocess.run([BIN, "report", *make_golden.report_args(run), "--out", str(out)], capture_output=True, text=True)
            if p.returncode != 0:
                print(f"{run.name:16s} capri report failed: {p.stderr.strip()[-300:]}")
                ok = False
            else:
                ok = cmd_reports(run, out) and ok
    return ok


if __name__ == "__main__":
    commands = {"eval": cmd_eval, "golden": cmd_golden, "reports": cmd_reports}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    sys.exit(0 if commands[sys.argv[1]](*sys.argv[2:]) else 1)
