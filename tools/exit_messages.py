#!/usr/bin/env python3
"""Where the Python capri exits with a message, does `capri eval` give the same message?

    tools/gen.py suite | tools/exit_messages.py

`tools/diff.py eval` counts a line Python exits on as `python raised` and compares nothing. This
compares the text of `sys.exit` with the Rust `Err`, for the `suite` lines of the input.
"""
import json, os, subprocess, sys
from pathlib import Path

import _capri
from capri import suites

BIN = os.environ.get("CAPRI_BIN") or str(_capri.ROOT / "target" / "debug" / "capri")
SHIPPED_DATA = str(Path(suites.__file__).parent / "data" / "suites") + "/"

lines = [l for l in sys.stdin.read().split("\n") if l.strip() and json.loads(l)["fn"] == "suite"]
rust = subprocess.run([BIN, "eval"], input="\n".join(lines).encode(), capture_output=True, check=True).stdout.decode().split("\n")
exits = differ = 0
for line, answer in zip(lines, rust):
    try:
        suites.load(*json.loads(line)["args"])
    except SystemExit as e:
        exits += 1
        # A shipped suite has no path in the Rust build, which prints `shipped:<name>/cases.jsonl`.
        want, got = str(e).replace(SHIPPED_DATA, "shipped:"), json.loads(answer).get("error")
        if want != got:
            differ += 1
            print(f"DIFFER {line[:300]}\n   python: {want}\n   rust:   {got}")
    except Exception:
        pass
print(f"suite exits  same {exits - differ:6d}  differ {differ:6d}")
sys.exit(1 if differ else 0)
