#!/usr/bin/env python3
"""The Python capri answering the same `{"fn": name, "args": [...]}` lines as `capri eval`.

One JSON line out per line in: `{"ok": value}`, or `{"error": type}` when Python raises or the
value is not JSON (a set, a complex number, infinity).
"""
import json, sys

import _capri  # noqa: F401
from capri import grade, parse, suites

FN = {
    "parse": lambda t: {"calls": parse.parse_calls(t), "unread": parse.unread(t), "started": parse.started(t)},
    "plain": grade.plain, "normalize": grade.normalize, "token_f1": grade.token_f1, "contains": grade.contains,
    "correct": grade.correct, "args_ok": grade.args_ok, "args_match": grade.args_match, "grade_row": grade.grade_row,
    "suite": lambda name, limit=None: suites.load(name, limit), "markdown": grade.markdown,
}

for line in sys.stdin:
    if not line.strip():
        continue
    request = json.loads(line)
    try:
        out = json.dumps({"ok": FN[request["fn"]](*request["args"])}, ensure_ascii=False, allow_nan=False)
    except (Exception, SystemExit) as e:
        out = json.dumps({"error": type(e).__name__})
    print(out)
