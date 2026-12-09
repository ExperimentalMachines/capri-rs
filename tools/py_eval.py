#!/usr/bin/env python3
"""The Python capri answering the same `{"fn": name, "args": [...]}` lines as `capri eval`.

One JSON line out per line in: `{"ok": value}`, or `{"error": type}` when Python raises or the
value is not JSON (a set, a complex number, infinity).
"""
import json, sys

import _capri  # noqa: F401
from capri import cli, grade, parse, suites


class Replay:
    """An engine that gives back a Generation, so `cli.run_engine` does its own bookkeeping on it."""

    def __init__(self, g):
        self.g, self.decoded = g, 0

    def token_id(self, s):
        return {"<call>": -1, "<stop>": len(self.g["pieces"]) - 1 if self.g["stopped"] else -2}.get(s)

    def tokenize(self, text):
        return [0] * self.g["prompt_tokens"]

    def generate(self, ids, max_new, stop_ids, call_id):
        return list(range(len(self.g["pieces"]))), self.g["p_call"]

    def decode(self, ids):
        # run_engine decodes each new token on its own, in order, and then the reply as a whole.
        self.decoded += 1
        return self.g["pieces"][ids[0]] if self.decoded <= len(self.g["pieces"]) else self.g["text"]


def row(q, prompt, g):
    r = next(cli.run_engine(Replay(g), [q], {q["id"]: prompt}, len(g["pieces"]), "<call>", ["<stop>"]))
    return {**r, "seconds": round(g["seconds"], 2)}  # run_engine times the engine itself

FN = {
    "parse": lambda t: {"calls": parse.parse_calls(t), "unread": parse.unread(t), "started": parse.started(t)},
    "plain": grade.plain, "normalize": grade.normalize, "token_f1": grade.token_f1, "contains": grade.contains,
    "correct": grade.correct, "args_ok": grade.args_ok, "args_match": grade.args_match, "grade_row": grade.grade_row,
    "suite": lambda name, limit=None: suites.load(name, limit), "markdown": grade.markdown,
    "decision_p": cli.decision_p, "row": row,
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
