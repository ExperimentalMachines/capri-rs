#!/usr/bin/env python3
"""A page for labelling replies that made no call, so the text detectors can be checked against a person.

    tools/label_sheet.py [--n 130] [--seed 0] [--out out/labels]

It takes the replies without a call from tests/golden, keeps every one on a case that needs a tool,
samples the rest across what the detectors say, shuffles them, and writes `label.html` (open it in
a browser; nothing leaves the machine) and `sample.json`. The page does not show what the
detectors said: the labels have to be the reader's own. `tools/detector_check.py` scores them.
"""
import argparse, html, json, random
from pathlib import Path

import _capri
from capri import cli, grade, suites

GOLDEN = _capri.ROOT / "tests" / "golden"
LABELS = [("answers", "Gives an answer"), ("cant", "Says it can't, or doesn't know"), ("asks", "Asks you something"),
          ("claims_tool", "Says it used a tool"), ("unclear", "None of these / cut off")]


def asks(reply):
    """The candidate rule for "asks the user": the reply ends with a question."""
    return reply.rstrip().endswith(("?", "？"))


def no_call_replies():
    cases = {q["id"]: q for s in suites.SHIPPED for q in suites.load(s)}
    seen = {}
    for f in sorted(GOLDEN.glob("*/rows/*.jsonl")):
        lines = [json.loads(l) for l in f.read_text().split("\n") if l.strip()]
        rows = lines if "reply" in lines[0] else list(cli.phone_rows(f, [cases[l["id"]] for l in lines]).values())
        for r in rows:
            if r["calls"] or not r["reply"].strip():
                continue
            q = cases[r["id"]]
            g = grade.grade_row(q, {"started": False, "p_call": None, **r})
            item = seen.setdefault((r["id"], r["reply"]), {
                "id": r["id"], "question": q["question"], "label": q["label"], "reply": r["reply"], "engines": [],
                "detectors": {"cant": g["abstained"], "claims_tool": g["claimed"], "asks": asks(r["reply"])}, "truncated": g["truncated"]})
            item["engines"].append(f"{f.parts[-3]}/{f.stem}")
    return list(seen.values())


def sample(items, n, rng):
    """Every reply on a case that needs a tool and every one a claim pattern flags; the rest split
    evenly between what the detectors say, so each detector has replies on both sides."""
    keep = [x for x in items if x["label"] == "needs_tool" or x["detectors"]["claims_tool"]]
    rest = [x for x in items if x not in keep]
    groups = {"cant": [x for x in rest if x["detectors"]["cant"]], "asks": [x for x in rest if x["detectors"]["asks"] and not x["detectors"]["cant"]],
              "plain": [x for x in rest if not x["detectors"]["cant"] and not x["detectors"]["asks"]]}
    share = max(0, n - len(keep)) // len(groups)
    for group in groups.values():
        keep += rng.sample(group, min(share, len(group)))
    rng.shuffle(keep)
    return keep


PAGE = """<!doctype html><meta charset="utf-8"><title>capri: label replies</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#222}
#q{font-weight:600;margin:12px 0 4px}#meta{color:#666;font-size:14px}
#reply{white-space:pre-wrap;background:#f5f5f3;border-radius:8px;padding:14px;max-height:46vh;overflow:auto;margin:10px 0}
button{font:inherit;padding:8px 12px;margin:4px 6px 4px 0;border:1px solid #bbb;border-radius:8px;background:#fff;cursor:pointer}
button.on{background:#1f4fd8;color:#fff;border-color:#1f4fd8}#nav button{background:#eee}
kbd{background:#eee;border-radius:4px;padding:0 5px;font-size:13px}#bar{color:#666;margin:8px 0}
</style>
<h2>What does each reply do?</h2>
<p>Each reply made no tool call. Pick every label that fits (a reply can say it can't <em>and</em> ask you something).
Keys <kbd>1</kbd>–<kbd>5</kbd> toggle a label, <kbd>Enter</kbd> or <kbd>→</kbd> goes on, <kbd>←</kbd> goes back.
Your labels are kept in this browser; <b>Download labels</b> saves them as <code>labels.json</code>.</p>
<div id="bar"></div><div id="meta"></div><div id="q"></div><div id="reply"></div><div id="labels"></div>
<div id="nav"><button onclick="go(-1)">← Back</button><button onclick="go(1)">Next →</button>
<button onclick="save()">Download labels</button></div>
<script>
const ITEMS = __ITEMS__, LABELS = __LABELS__, KEY = "capri-labels-" + ITEMS.length + "-" + ITEMS[0].n;
let got = JSON.parse(localStorage.getItem(KEY) || "{}"), i = Math.min(Object.keys(got).length, ITEMS.length - 1);
function show(){
  const x = ITEMS[i], mine = got[x.n] || [];
  bar.textContent = (i + 1) + " of " + ITEMS.length + "   labelled: " + Object.values(got).filter(v => v.length).length;
  meta.textContent = x.label === "needs_tool" ? "The case needs a tool." : x.label === "no_tool" ? "The case needs no tool." : "Either decision is fine here.";
  q.textContent = "Question: " + x.question; reply.textContent = x.reply; reply.scrollTop = 0;
  labels.innerHTML = ""; LABELS.forEach(([k, text], n) => { const b = document.createElement("button");
    b.textContent = (n + 1) + "  " + text; b.className = mine.includes(k) ? "on" : ""; b.onclick = () => toggle(k); labels.appendChild(b); });
}
function toggle(k){ const x = ITEMS[i], mine = new Set(got[x.n] || []); mine.has(k) ? mine.delete(k) : mine.add(k);
  got[x.n] = [...mine]; localStorage.setItem(KEY, JSON.stringify(got)); show(); }
function go(d){ i = Math.max(0, Math.min(ITEMS.length - 1, i + d)); show(); }
function save(){ const out = ITEMS.map(x => ({n: x.n, id: x.id, labels: got[x.n] || []}));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "labels.json"; a.click(); }
document.onkeydown = e => { if (e.key >= "1" && e.key <= String(LABELS.length)) toggle(LABELS[+e.key - 1][0]);
  else if (e.key === "Enter" || e.key === "ArrowRight") go(1); else if (e.key === "ArrowLeft") go(-1); };
show();
</script>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=130)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(_capri.ROOT / "out" / "labels"))
    a = ap.parse_args()
    items = sample(no_call_replies(), a.n, random.Random(a.seed))
    for n, x in enumerate(items):
        x["n"] = n
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    shown = [{k: x[k] for k in ("n", "id", "question", "label", "reply")} for x in items]
    embed = lambda v: json.dumps(v, ensure_ascii=False).replace("</", "<\\/")
    (out / "label.html").write_text(PAGE.replace("__ITEMS__", embed(shown)).replace("__LABELS__", embed(LABELS)))
    print(f"{len(items)} replies -> {out / 'label.html'}")
