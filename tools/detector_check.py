#!/usr/bin/env python3
"""Score the text detectors against a person's labels.

    tools/detector_check.py labels.json [--sample out/labels/sample.json]

`labels.json` is what `label.html` downloads. For each detector (says it can't, says it used a
tool, asks the user) it prints recall and precision with 95% Wilson intervals, and the replies it
got wrong. The sample is stratified, so these are rates on the sample, not on all replies.
"""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    if not n:
        return "n/a"
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.0f}% [{100 * max(0, c - h):.0f}, {100 * min(1, c + h):.0f}]"


def main(labels_path, sample_path=ROOT / "out" / "labels" / "sample.json"):
    sample = {x["n"]: x for x in json.loads(Path(sample_path).read_text())}
    labelled = [x for x in json.loads(Path(labels_path).read_text()) if x["labels"]]
    print(f"{len(labelled)} of {len(sample)} replies labelled")
    for name in ("cant", "claims_tool", "asks"):
        said = [(x, sample[x["n"]]) for x in labelled]
        tp = [s for x, s in said if name in x["labels"] and s["detectors"][name]]
        fn = [s for x, s in said if name in x["labels"] and not s["detectors"][name]]
        fp = [s for x, s in said if name not in x["labels"] and s["detectors"][name]]
        print(f"\n{name}: recall {wilson(len(tp), len(tp) + len(fn))}   precision {wilson(len(tp), len(tp) + len(fp))}")
        for kind, rows in (("missed", fn), ("wrongly flagged", fp)):
            for s in rows[:8]:
                print(f"   {kind}: {s['id']}: {s['reply'][:160]!r}")
    needs = [(x, sample[x["n"]]) for x in labelled if sample[x["n"]]["label"] == "needs_tool"]
    print(f"\nOn cases that need a tool ({len(needs)} replies without a call): " + ", ".join(
        f"{k} {sum(k in x['labels'] for x, _ in needs)}" for k in ("answers", "cant", "asks", "claims_tool", "unclear")))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], *([sys.argv[sys.argv.index("--sample") + 1]] if "--sample" in sys.argv else []))
