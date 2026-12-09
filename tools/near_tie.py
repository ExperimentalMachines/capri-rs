#!/usr/bin/env python3
"""Where two builds' replies to one prompt part: was it a near tie between two tokens?

    tools/near_tie.py A.jsonl B.jsonl --prompts prompts.jsonl --file model.gguf [--n-ctx 8192]

For every case whose raw text differs between the two row files, the prompt and the tokens both
replies share are run through the Python capri's GGUF engine, and the tokens the two replies go on
with are printed with their probabilities at that step. Two llama.cpp versions can flip a near tie
(the two tokens are the top two and close); a wide margin is a porting error. A reply that ends
where the other goes on took a stop token there. Exit status 1 when a margin is over --margin (0.05).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

import _capri  # noqa: F401
from capri import cli, engines


def rows(path):
    out = {}
    for line in Path(path).read_text().split("\n"):
        r = json.loads(line) if line.strip() else {}
        if "id" in r:
            out[r["id"]] = r
    return out


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--prompts", required=True)
ap.add_argument("--file", required=True)
ap.add_argument("--n-ctx", type=int, default=8192)
ap.add_argument("--margin", type=float, default=0.05)
args = ap.parse_args()

a, b = rows(args.a), rows(args.b)
prompts = {i: r["prompt"] for i, r in rows(args.prompts).items()}
differ = [i for i in a if i in b and a[i].get("raw") != b[i].get("raw")]
print(f"rows on both sides {sum(i in b for i in a)}   raw text differs {len(differ)}")
if not differ:
    sys.exit(0)
engine = engines.GGUF(args.file, args.n_ctx)
llm = engine.llm
stops = [t for s in cli.STOP_STRINGS if (t := engine.token_id(s)) is not None]
wide = 0
for i in differ:
    n = len(engine.tokenize(prompts[i]))
    x, y = engine.tokenize(prompts[i] + a[i]["raw"]), engine.tokenize(prompts[i] + b[i]["raw"])
    k = next((j for j, (s, t) in enumerate(zip(x, y)) if s != t), min(len(x), len(y)))
    llm.reset()
    llm.eval(x[:k])
    logits = np.ctypeslib.as_array(llm._ctx.get_logits_ith(-1), shape=(llm.n_vocab(),)).astype(np.float64)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = [int(t) for t in np.argsort(-p)[:2]]
    show = lambda t: f"{engine.decode([t])!r} p={p[t]:.4f}"
    # A reply that ended here took a stop token; its text does not say which, so take the likeliest.
    end = max(stops, key=lambda t: p[t])
    ta, tb = (x[k] if k < len(x) else end), (y[k] if k < len(y) else end)
    pa, pb = p[ta], p[tb]
    margin = abs(pa - pb)
    near = margin <= args.margin and {ta, tb} == set(top)
    wide += not near
    print(f"{'near tie' if near else 'WIDE    '} {i}: parts at reply token {k - n} of {a[i].get('new_tokens')}/{b[i].get('new_tokens')}   "
          f"A {show(ta)}   B {show(tb)}   margin {margin:.4f}   top two: {show(top[0])}, {show(top[1])}")
sys.exit(1 if wide else 0)
