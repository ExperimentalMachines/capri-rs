#!/usr/bin/env python3
"""Inputs for `tools/diff.py eval`: `{"fn", "args"}` lines built from the saved runs and the
shipped suites, then damaged at random. Same seed, same lines.

    tools/gen.py parse|text|args|rows|suite|markdown|all [--seed 0] [--n 5000] > input.jsonl
"""
import argparse, json, random, sys
from pathlib import Path

import _capri
from capri import suites

GOLDEN = _capri.ROOT / "tests" / "golden"

FORMATS = [
    '<tool_call>\n{"name": "web_search", "arguments": {"query": "Manila weather"}}\n</tool_call>',
    '<tool_call>{"name": "web_search", "parameters": {"query": "Manila weather"}}</tool_call>',
    '<tool_call>{"name": "f", "arguments": "{\\"n\\": 3}"}</tool_call>',
    '<tool_call>\n<function=web_search>\n<parameter=query>\nManila weather\n</parameter>\n</function>\n</tool_call>',
    '<tool_call><function=f><parameter=n>3</parameter><parameter=ok>true</parameter><parameter=xs>[1, "a"]</parameter><parameter=s>-2.50</parameter></function></tool_call>',
    '<|tool_call_start|>[web_search(query="Manila weather")]<|tool_call_end|>',
    "<|tool_call_start|>[f(n=3, ok=True, xs=[1, 'a', None], o={'k': -1.5}, t=(1, 2)), math.sqrt(x=2)]<|tool_call_end|>",
    '<|tool_call_start|>web_search(query="a" "b", n=1_000, h=0x1f, e=1e3)<|tool_call_end|>',
    '<|tool_call>call:web_search{query:<|"|>Manila weather<|"|>}<tool_call|>',
    '<|tool_call>call:f{n:3,ok:true,xs:[1,<|"|>a, b: c<|"|>],o:{<|"|>k<|"|>:null}}<tool_call|>',
    '<|tool_call>call:a{}<tool_call|><|tool_call>call:b{x:1}<tool_call|>',
    "I will look that up. <tool_call>{\"name\": \"web_search\", \"arguments\": {\"query\": \"x\"}}</tool_call> Done.",
]
SPLICE = ["<|tool_call_start|>", "<|tool_call_end|>", "<tool_call>", "</tool_call>", "<|tool_call>", "<tool_call|>", '<|"|>',
          "<function=f>", "</function>", "<parameter=q>", "</parameter>", "call:", "[", "]", "(", ")", "{", "}", ",", ":", "=",
          '"', "'", "\\", "\n", " ", "None", "True", "False", "null", "true", "-1", "1.5", "1e3", "0x1f", "1_000", "10j",
          "{1, 2}", "(1, 2)", "b'x'", "f'x'", "'a' 'b'", "...", "**k", "*a", "lambda: 0", "2+2", "x.y", "f()", "’", "“", "東京", "é",
          "\u00a0", "\u200b", "_", "\t"]
WORDS = ["Canada", "CA", "U.S.", "3.5", "C++", "Jean-Luc Godard", "東京", "서울", "กรุงเทพ", "the", "a", "an", "São Paulo",
         "naïve", "ß", "İstanbul", "x_y", "1,000", "’s", "“quoted”", "Ⅷ", "²", "١٢", "e\u0301", "\u00a0", "—", "ǅ", "Σας", "ΟΔΟΣ"]


def rows():
    """Every saved row once, with the case it answers."""
    cases = {q["id"]: q for s in suites.SHIPPED for q in suites.load(s)}
    for f in sorted(GOLDEN.glob("*/rows/*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["id"] in cases and "reply" in r:
                yield cases[r["id"]], r


def damage(rng, s, pool):
    k = rng.randrange(8)
    i, j = sorted((rng.randrange(len(s) + 1), rng.randrange(len(s) + 1)))
    if k == 0:
        return s[:i]
    if k == 1:
        return s[:i] + s[j:]
    if k == 2:
        return s[:i] + rng.choice(SPLICE) + s[i:]
    if k == 3:
        return s[:i] + s[i:j] + s[i:j] + s[j:]
    if k == 4:
        return s + rng.choice(pool)
    if k == 5:
        return s[:i] + rng.choice(SPLICE) + s[j:]
    if k == 6:
        return s[j:] + s[:i]
    return s[:i] + rng.choice(pool)[: rng.randrange(80)] + s[i:]


def gen_parse(rng, n):
    seeds = sorted({r[k] for _, r in rows() for k in ("reply", "raw") if r.get(k)} | set(FORMATS))
    for s in seeds:
        yield "parse", [s]
    marked = [s for s in seeds if "tool_call" in s]
    for _ in range(n):
        s = rng.choice(marked)
        for _ in range(rng.randrange(1, 4)):
            s = damage(rng, s, marked)
        yield "parse", [s]


def gen_text(rng, n):
    pairs = [(q, r) for q, r in rows() if q["answers"]]
    aliases = sorted({a for q, _ in pairs for a in q["answers"]} | set(WORDS))
    for q, r in pairs:
        yield "correct", [r["reply"], q["answers"]]
    for _ in range(n):
        q, r = rng.choice(pairs)
        reply = r["reply"][: rng.choice([10, 14, 15, 16, 40, 200, 2000])]
        for _ in range(rng.randrange(3)):
            i = rng.randrange(len(reply) + 1)
            reply = reply[:i] + rng.choice([" ", ""]) + rng.choice(aliases + SPLICE) + rng.choice([" ", ""]) + reply[i:]
        pool = q["answers"] if rng.random() < 0.5 else rng.sample(aliases, 3)
        alias = rng.choice(pool)
        yield rng.choice([("correct", [reply, pool]), ("normalize", [reply]), ("plain", [reply]), ("token_f1", [reply[:60], alias]),
                          ("contains", [reply.lower(), alias.lower()]), ("contains", [reply, alias])])


def gen_args(rng, n):
    calls = []
    for q, r in rows():
        offered = {t["function"]["name"]: t["function"].get("parameters") for t in q["tools"]}
        for c in r["calls"]:
            calls.append((c["arguments"], offered.get(c["name"]), q))
    values = [1, -2, 1.5, True, False, None, "", "x", "2024", [], ["a", 1], {}, {"k": "v"}, "Snow Leopards", "https://www.python.org/x", 10]
    wants = [q["args"] for q in (q for s in suites.SHIPPED for q in suites.load(s)) if q.get("args")]
    for args, schema, q in calls:
        yield "args_ok", [args, schema]
    for _ in range(n):
        args, schema, q = rng.choice(calls)
        args = dict(args)
        for _ in range(rng.randrange(3)):
            k = rng.randrange(4)
            if k == 0 and args:
                del args[rng.choice(sorted(args))]
            elif k == 1:
                args[rng.choice(["qeury", "extra", "n", "query", "path"])] = rng.choice(values)
            elif k == 2 and args:
                args[rng.choice(sorted(args))] = rng.choice(values)
            elif schema and schema.get("properties"):
                args[rng.choice(sorted(schema["properties"]))] = rng.choice(values)
        if rng.random() < 0.5:
            yield "args_ok", [args, schema if rng.random() < 0.9 else None]
        else:
            want = dict(rng.choice(wants))
            if args and rng.random() < 0.7:
                key = rng.choice(sorted(args))
                words = str(args[key]).split() or ["x"]
                w = rng.choice(words)
                want = {key: rng.choice([None, w, w[:-1], w + "s", w[1:], w.upper(), " ".join(words[:2]), rng.choice(WORDS), 1, True])}
            yield "args_match", [args, want]


def gen_rows(rng, n):
    all_rows = list(rows())
    for q, r in all_rows:
        yield "grade_row", [q, r]
    for _ in range(n):
        q, r = rng.choice(all_rows)
        r = dict(r)
        for _ in range(rng.randrange(1, 4)):
            other = rng.choice(all_rows)[1]
            k = rng.randrange(7)
            if k == 0:
                r["reply"] = other["reply"]
            elif k == 1:
                r["calls"] = other["calls"]
            elif k == 2:
                r["calls"] = []
            elif k == 3:
                r["started"] = not r["started"]
            elif k == 4:
                r["p_call"] = rng.choice([None, 0.0, 1.0, 0.5])
            elif k == 5:
                r["reply"] = damage(rng, r["reply"], FORMATS)
            else:
                r["calls"] = r["calls"] + [{"name": rng.choice(["web_search", "nope", "calc"]), "arguments": {"query": rng.choice(WORDS)}}]
        if rng.random() < 0.3:
            q = dict(q, answers=rng.sample(WORDS, 2))
        yield "grade_row", [q, r]


def gen_suite(rng, n):
    for s in suites.SHIPPED:
        for limit in (None, 1, 7, 16, 40, 10000):
            yield "suite", [s, limit]


def gen_markdown(rng, n):
    for f in sorted(GOLDEN.glob("*/report.json")):
        yield "markdown", [json.loads(f.read_text())]


KINDS = {"parse": gen_parse, "text": gen_text, "args": gen_args, "rows": gen_rows, "suite": gen_suite, "markdown": gen_markdown}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=[*KINDS, "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    for kind in KINDS if a.kind == "all" else [a.kind]:
        for fn, args in KINDS[kind](random.Random(f"{kind}-{a.seed}"), a.n):
            sys.stdout.write(json.dumps({"fn": fn, "args": args}, ensure_ascii=False) + "\n")
