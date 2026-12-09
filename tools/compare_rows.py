#!/usr/bin/env python3
"""Two engines' rows for the same cases: where the decision, the reply or the numbers differ.

    tools/compare_rows.py A.jsonl B.jsonl [--ids-from prompts.jsonl]

A line without an id is skipped and the last line for an id wins, as the cache reads them. Exit
status 1 when any row's decision (the calls it made) differs or a row is missing on one side.
"""
import json, sys
from pathlib import Path


def rows(path):
    out = {}
    for line in Path(path).read_text().split("\n"):
        r = json.loads(line) if line.strip() else {}
        if "id" in r:
            out[r["id"]] = r
    return out


def main(a_path, b_path, ids_from=None):
    a, b = rows(a_path), rows(b_path)
    ids = list(rows(ids_from)) if ids_from else [i for i in a if i in b]
    missing = [i for i in ids if i not in a or i not in b]
    ids = [i for i in ids if i in a and i in b]
    decision = [i for i in ids if a[i]["calls"] != b[i]["calls"]]
    called = [i for i in ids if bool(a[i]["calls"]) != bool(b[i]["calls"])]
    reply = [i for i in ids if a[i]["reply"] != b[i]["reply"]]
    raw = [i for i in ids if a[i].get("raw") != b[i].get("raw")]
    tokens = [i for i in ids if a[i].get("new_tokens") != b[i].get("new_tokens")]
    prompt = [i for i in ids if a[i].get("prompt_tokens") != b[i].get("prompt_tokens")]
    flags = [i for i in ids if (a[i]["started"], a[i].get("truncated")) != (b[i]["started"], b[i].get("truncated"))]
    gaps = [(abs(a[i]["p_call"] - b[i]["p_call"]), i) for i in ids if a[i]["p_call"] is not None and b[i]["p_call"] is not None]
    none = [i for i in ids if (a[i]["p_call"] is None) != (b[i]["p_call"] is None)]
    print(f"rows compared            {len(ids)}" + (f"   missing on one side {len(missing)}" if missing else ""))
    print(f"call or no call differs  {len(called)}")
    print(f"calls differ             {len(decision)}")
    print(f"reply text differs       {len(reply)}   raw text differs {len(raw)}")
    print(f"new token count differs  {len(tokens)}   prompt token count differs {len(prompt)}")
    print(f"started/truncated differ {len(flags)}   p(call) present on one side only {len(none)}")
    if gaps:
        gap, worst = max(gaps)
        print(f"largest p(call) gap      {gap:.3g} on {worst}   rows with a gap over 0.01: {sum(g > 0.01 for g, _ in gaps)}")
    for i in (decision + [i for i in reply if i not in decision])[:12]:
        x, y = a[i]["reply"], b[i]["reply"]
        k = next((n for n, (c, d) in enumerate(zip(x, y)) if c != d), min(len(x), len(y)))
        print(f"\n{'CALLS' if i in decision else 'reply'} {i}: same for {k} characters\n  A: {x[max(0, k - 40):k + 80]!r}\n  B: {y[max(0, k - 40):k + 80]!r}")
    return not decision and not missing


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    ids_from = sys.argv[sys.argv.index("--ids-from") + 1] if "--ids-from" in sys.argv else None
    if ids_from:
        args.remove(ids_from)
    if len(args) != 2:
        sys.exit(__doc__)
    sys.exit(0 if main(*args, ids_from=ids_from) else 1)
