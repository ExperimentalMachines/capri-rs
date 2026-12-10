#!/usr/bin/env python3
"""python/capri_ref.py against the Python capri, over its protocol.

    tools/check_ref.py render   --reference REPO [--suite S]... [--limit N] [--saved ROWS.jsonl]
    tools/check_ref.py generate --reference REPO [--suite S]... [--limit N] [--first K] [--saved ROWS.jsonl]

`render`: every prompt against the one `tools/py_prompts.py` prints, and with --saved how many of
the saved rows carry the Python cache key of today's prompt. `generate`: the first K cases of each
suite through the script and then through `cli.run_engine` with `capri.engines.HF`, one after the
other so the model is never loaded twice, and the rows compared in every field but `seconds`.
`call_margin`, which the Python capri has no field for, is compared at every step with the margin
of the logits `HF.generate` read (the call token's logit minus the largest other, in numpy).
Exit status 1 when a prompt, a row or a margin differs.
"""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np

import _capri  # noqa: F401
from capri import cli, suites

ROOT = Path(__file__).resolve().parents[1]


class Ref:
    """capri_ref.py as a child: one request line in, one answer line out."""

    def __init__(self, *args):
        self.child = subprocess.Popen([sys.executable, str(ROOT / "python" / "capri_ref.py"), *args],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def ask(self, **request):
        self.child.stdin.write(json.dumps(request).encode() + b"\n")
        self.child.stdin.flush()
        line = self.child.stdout.readline()
        if not line:
            sys.exit(f"capri_ref.py ended with status {self.child.wait()} before answering")
        answer = json.loads(line)
        if "error" in answer:
            sys.exit(f"capri_ref.py: {answer['error']}")
        return answer["ok"]

    def close(self):
        self.child.stdin.close()
        rest, status = self.child.stdout.read(), self.child.wait()
        if rest or status:
            sys.exit(f"capri_ref.py ended with status {status} and {len(rest)} bytes nobody asked for")


def questions(a, first=None):
    return [q for s in a.suite or ["search"] for name in (suites.SHIPPED if s == "all" else [s])
            for q in suites.load(name, a.limit)[:first]]


def reference_args(a):
    return ["--reference", a.reference, *(["--template", a.template] if a.template else []),
            "--template-kwargs", a.template_kwargs, "--device", a.device, "--dtype", a.dtype]


def saved_rows(path):
    return {r["id"]: r for line in Path(path).read_text().splitlines() if line.strip() for r in [json.loads(line)]}


def render(a):
    qs = questions(a)
    ref = Ref(*reference_args(a))
    mine = {q["id"]: ref.ask(op="render", messages=q["messages"], tools=q["tools"]) for q in qs}
    ref.close()
    args = [x for s in a.suite or ["search"] for x in ("--suite", s)] + (["--limit", str(a.limit)] if a.limit else []) \
        + (["--template", a.template] if a.template else []) + ["--template-kwargs", a.template_kwargs]
    printed = subprocess.run([sys.executable, str(ROOT / "tools" / "py_prompts.py"), "--reference", a.reference, *args],
                             stdout=subprocess.PIPE, check=True).stdout.decode()
    theirs = [json.loads(line) for line in printed.split("\n") if line]
    differ = [r["id"] for r in theirs if mine.get(r["id"]) != r["prompt"]]
    same_cases = [r["id"] for r in theirs] == [q["id"] for q in qs]
    print(f"prompts equal to py_prompts.py's   {len(theirs) - len(differ)} of {len(theirs)}"
          + ("" if same_cases else f"   (the script rendered {len(qs)} cases: not the same list)"))
    for i in differ[:5]:
        print(f"  differs: {i}")
    if a.saved:
        saved = saved_rows(a.saved)
        keyed = [q["id"] for q in qs if q["id"] in saved
                 and saved[q["id"]].get("key") == cli.row_key(mine[q["id"]], a.max_tokens, a.call_token, a.dtype)]
        print(f"saved rows with today's key        {len(keyed)} of {len(saved)} in {a.saved}"
              f"   (cases without a saved row: {sum(q['id'] not in saved for q in qs)})")
    return not differ and same_cases


def generate(a):
    qs = questions(a, a.first)
    ref = Ref(*reference_args(a))
    eos = ref.ask(op="info")["eos_token"]
    stop_strings = [*cli.STOP_STRINGS, eos]
    prompts = {q["id"]: ref.ask(op="render", messages=q["messages"], tools=q["tools"]) for q in qs}
    made = [ref.ask(op="generate", prompt=prompts[q["id"]], max_new=a.max_tokens, call_token=a.call_token,
                    stop_strings=stop_strings) for q in qs]
    ref.close()  # the script's copy of the model is gone before the Python capri loads its own
    lines = "".join(json.dumps({"fn": "row", "args": [q, prompts[q["id"]], g]}) + "\n" for q, g in zip(qs, made))
    built = subprocess.run([sys.executable, str(ROOT / "tools" / "py_eval.py")], input=lines.encode(),
                           stdout=subprocess.PIPE, check=True).stdout.decode()
    mine = [json.loads(line)["ok"] for line in built.split("\n") if line]

    from transformers import AutoTokenizer
    from capri import engines
    tok = AutoTokenizer.from_pretrained(a.reference)
    template = Path(a.template).read_text() if a.template else None
    kwargs = json.loads(a.template_kwargs)
    same_prompts = all(cli.render(tok, template, q, kwargs) == prompts[q["id"]] for q in qs)
    engine = engines.HF(a.reference, tok, a.device, a.dtype)
    # Keep the logits of each model.generate that HF.generate runs: one tuple of steps per case.
    kept, real = [], engine.model.generate
    engine.model.generate = lambda *args, **kwargs: (kept.append(g := real(*args, **kwargs)), g)[1]
    call_id = engine.token_id(a.call_token) if a.call_token else next(
        (i for o in cli.CALL_OPENERS if (i := engine.token_id(o)) is not None), None)
    theirs, expected = [], []
    for q in qs:
        theirs.append(next(cli.run_engine(engine, [q], prompts, a.max_tokens, a.call_token, (*cli.STOP_STRINGS, tok.eos_token))))
        steps = [np.asarray(l[0].float().cpu(), dtype=np.float64) for l in kept.pop().logits]
        expected.append([None if call_id is None else float(l[call_id] - np.delete(l, call_id).max()) for l in steps])

    saved = saved_rows(a.saved) if a.saved else {}
    bad = off = 0
    for q, m, t, g, e in zip(qs, mine, theirs, made, expected):
        fields = [k for k in sorted(set(m) | set(t)) if k != "seconds" and m.get(k) != t.get(k)]
        bad += bool(fields)
        off += g["call_margin"] != e
        chosen = [x is not None and x > 0 for x in g["call_margin"]] == [call_id is not None and p == a.call_token for p in g["pieces"]]
        line = f"{q['id'][:44]:<44} {'same row' if not fields else 'DIFFERS in ' + ', '.join(fields)}" \
               f"   p_call {m['p_call']!r} new_tokens {m['new_tokens']} seconds {m['seconds']} vs {t['seconds']}" \
               f"   margins {'same' if g['call_margin'] == e else 'DIFFER'} at {len(e)} steps" \
               f" ({'positive exactly at the call token' if chosen else 'sign and chosen token DISAGREE'})"
        if q["id"] in saved:
            s = saved[q["id"]]
            line += "   saved row: " + ", ".join(f"{k} {'same' if s.get(k) == m[k] else 'DIFFERS'}" for k in ("calls", "reply"))
        print(line)
    print(f"rows equal to cli.run_engine's in every field but seconds   {len(qs) - bad} of {len(qs)}"
          f"   (eos token {eos!r}, prompts {'equal' if same_prompts else 'DIFFER'})")
    print(f"call_margin equal to the margin of HF.generate's logits at every step   {len(qs) - off} of {len(qs)}")
    if saved:
        on = [(m, saved[q["id"]]) for q, m in zip(qs, mine) if q["id"] in saved]
        print(f"same calls as the saved rows {sum(m['calls'] == s['calls'] for m, s in on)} of {len(on)}, "
              f"same reply {sum(m['reply'] == s['reply'] for m, s in on)} of {len(on)}   ({a.saved})")
    return not bad and not off and same_prompts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("check", choices=["render", "generate"])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--suite", action="append")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--first", type=int, default=3, help="generate: this many cases of each suite")
    ap.add_argument("--template")
    ap.add_argument("--template-kwargs", default="{}")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--call-token", default="<tool_call>")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--saved", help="rows a Python capri run kept, e.g. $CAPRI_PY/runs/lfm3/reference.jsonl")
    a = ap.parse_args()
    sys.exit(0 if {"render": render, "generate": generate}[a.check](a) else 1)
