#!/usr/bin/env python3
"""The prompts the Python capri renders, as `{"id", "prompt"}` lines: what `capri run --prompts` takes.

    tools/py_prompts.py --reference REPO [--suite S]... [--limit N] [--template FILE] [--template-kwargs JSON] > prompts.jsonl
"""
import argparse, json, sys
from pathlib import Path

import _capri  # noqa: F401
from capri import cli, suites

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--reference", required=True)
ap.add_argument("--suite", action="append")
ap.add_argument("--limit", type=int)
ap.add_argument("--template")
ap.add_argument("--template-kwargs", default="{}")
a = ap.parse_args()

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(a.reference)
template = Path(a.template).read_text() if a.template else None
kwargs = json.loads(a.template_kwargs)
for s in a.suite or ["search"]:
    for name in suites.SHIPPED if s == "all" else [s]:
        for q in suites.load(name, a.limit):
            sys.stdout.write(json.dumps({"id": q["id"], "prompt": cli.render(tok, template, q, kwargs)}, ensure_ascii=False) + "\n")
