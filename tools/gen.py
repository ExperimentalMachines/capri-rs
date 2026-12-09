#!/usr/bin/env python3
"""Inputs for `tools/diff.py eval`: `{"fn", "args"}` lines built from the saved runs and the
shipped suites, then damaged at random. Same seed, same lines.

    tools/gen.py parse|text|args|rows|suite|markdown|row|all [--seed 0] [--n 5000] > input.jsonl
"""
import argparse, json, random, shutil, sys, tempfile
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
          "<function=f>", "</function>", "<parameter=q>", "</parameter>", "<function=", "<function=g >", "<parameter=", "<parameter=k\t>", "call:", "[", "]", "(", ")", "{", "}", ",", ":", "=",
          '"', "'", "\\", "\n", " ", "None", "True", "False", "null", "true", "-1", "1.5", "1e3", "0x1f", "1_000", "10j",
          "{1, 2}", "(1, 2)", "b'x'", "f'x'", "'a' 'b'", "...", "**k", "*a", "lambda: 0", "2+2", "x.y", "f()", "’", "“", "東京", "é",
          "\u00a0", "\u200b", "_", "\t"]
WORDS = ["Canada", "CA", "U.S.", "3.5", "C++", "Jean-Luc Godard", "東京", "서울", "กรุงเทพ", "the", "a", "an", "São Paulo",
         "naïve", "ß", "İstanbul", "x_y", "1,000", "’s", "“quoted”", "Ⅷ", "²", "١٢", "e\u0301", "\u00a0", "—", "ǅ", "Σας", "ΟΔΟΣ",
         "\x1c", "\u2028", "ſ", "K", "ı", "ẞ", "ᾈ", "ŉ", "½", "x\u0e31", "A\u00adΣ", "Σ\u0301.", "a_the", "the²", "an\u200ban", "5,000.50", "a’s"]


# Claim patterns a suite could ship: each reaches a part of Python's `re` the shipped patterns do not
# (look-behind, group references, classes and literals under re.I, inline flags, lazy and possessive
# repeats). The last few are patterns `re` refuses, which Rust must refuse without crashing.
CLAIMS = [
    r"(?<![a-z])sure\b", r"\b(\w+) \1\b", r"(?P<w>\b\w{4}\b).*(?P=w)", r"^i\b", r"(?m)^\w+:$", r"(?s)<think>.*</think>",
    "(?x) i \\s+ (have|did|can) \\s # then\n \\w+ed", r"\d{4}", r"\d+(?:\.\d+)?%", r"[a-z]+ly\b", r"[^\W\d_]{12,}", r"\bİstanbul\b",
    r"istanbul", r"ı", r"\u212a", r"straße|STRASSE", r"ſ", r"[k-m]{2}", r"[^a-z\s]{3}", r"(?:the|a)\s+\S+?s\b", r"\w++\s",
    r"(?>\w+)\d", r"(a)?(?(1)b|c)", r"i'?ve\Z", r"\.$", r"\A\s*i\b", r"[\]\-.]{2}", r"[]a-c]{3}", r"x{2,}|\{", r"a{,2}b",
    r"\x41\101\0", r"(?i:Rome)|(?-i:Paris)", r"(?a)\w+é", r"(?a:\bcaf\b)", r"\bσ", r"ς\b", r"(?<=\d)(?=(\d{3})+\b)",
    r"(?<!\S)-?\d", r"\B'\B", r"(?#note)search(?:ed|ing)?", r"[\w'-]+@", r"\s{2,}", r"[\d\s]+\Z", r"東京|서울", r"[一-龥]+",
    r"[\u0e00-\u0e7f]+", r"(\w)\1", r"((a)|b)+\2", r"(?:(?:a|ab)(?:c|bcd))+d", r"(a*)*b", r"(a|b)*?c", r".{5,}?\.", r"e\u0301",
    r"[A-Z][a-z]+ [A-Z][a-z]+", r"(?-i:I) (?:have|HAVE)", r"[[:alpha:]]", r"\W\D\S", r"[\D]{3}[\S][\W]", r"µ|ǆ", r"(?s:.)\Z",
    r"a{2}{3}", r"(", r"(?<=a+)b", r"\8", r"[z-a]", r"a)", r"(?i)x(?m)", r"\q",
]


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


# Pythonic bodies beyond what damage to the saved replies reaches: `_pythonic` takes any one
# Python expression, so these walk the expression grammar and then break it a little.
NAMES = ["f", "web_search", "math.sqrt", "a.b.c", "x", "東京", "ｆ", "é", "_", "match", "type", "set", "print", "__debug__"]
NUMBERS = ["0", "1", "-1", "+2", "1_000", "0x1f", "0o17", "0b1_0", "00", "1.5", "1.", ".5", "1e3", "1e-7", "1E+16", "1e999", "-0.0", "0e0",
           "09.5", "1_0.0_1", "10j", "1.5J", "123456789012345678", "9223372036854775807", "-9223372036854775808", "18446744073709551615",
           "4e-324", "1e22", "1e16", "1e15", "0.0001", "0.00001", "123456789.125", "5e-324", "1.7976931348623157e308", "0.1", "2.5e-5"]
Q3 = "'" * 3
# `\N{...}`: Python takes a name or an alias spelled out in full, in any case; the two computed
# families in capitals only; nothing looser, no named sequence, no name newer than Unicode 15.1.
NAMED = ["'\\N{%s}'" % n for n in [
    "-", "-1", "", " ", "latin small letter a", "Latin Small Letter A", "LATINSMALLLETTERA", "LATIN_SMALL_LETTER_A", "LATIN SMALL LETTER A ", "LATIN-SMALL LETTER A",
    "LF", "lf", "NUL", "BELL", "ALERT", "LINEFEED", "VS1", "vs17", "VS256", "VS257", "VS01", "TIBETAN LETTER -A", "TIBETAN LETTER-A", "HANGUL JUNGSEONG O-E",
    "HANGUL JUNGSEONG OE", "CJK UNIFIED IDEOGRAPH-4E00", "CJK UNIFIED IDEOGRAPH-04E00", "CJK UNIFIED IDEOGRAPH-4e00", "cjk unified ideograph-4e00",
    "CJK UNIFIED IDEOGRAPH-2B73A", "CJK UNIFIED IDEOGRAPH-323B0", "HANGUL SYLLABLE GA", "hangul syllable ga", "HANGUL SYLLABLE G", "TANGUT IDEOGRAPH-17000",
    "KEYCAP NUMBER SIGN", "CYRILLIC CAPITAL LETTER TJE", "É"]] + ["f'\\N{-}'", "f'\\N{lf}{x}'", "rf'\\N{-}'", "b'\\N{-}'"]
STRINGS = ['"x"', "'x'", '"Manila weather"', "'a' 'b'", '"a" "b" \'c\'', "u'x'", "r'\\n'", "R'\\d'", Q3 + "x\ny" + Q3, '"""q"""', "'it\\'s'", '"it\'s"',
           "'say \"hi\"'", "'\\x41\\101\\u00e9\\n\\t\\\\'", "'\\N{DIGIT ONE}'", "'\\N{LINE FEED}'", "'\\N{nope}'", *NAMED, "'\\x4'", "'\\d'", "'\\0'", "'東京'",
           "'é\\u200b\\x7f'", "''", '""', "b'x'", "rb'\\x'", "Br'y'", "b'a' b'b'", "f'x'", "f'{x}'", "f'{x!r:>{w}}'", "f'{x=}'", "F'{{}}'",
           "rf'{x}\\n'", "f'a' 'b'", "'a' f'{b}'", "f'{x:{y}}'", "f'{\"k\"}'", "f'{x}", "f'}'", "f'{}'", "f'{x!z}'", "f'{lambda: 0}'",
           "f'{(lambda: 0)}'", "f'{x, y}'", "f'{x:=5}'", "f'{ {1: 2}[1] }'", "f" + Q3 + "{\nx\n}" + Q3, "'x", '"x', Q3 + "x", "ur'x'", "bf'x'", "'a' b'b'"]
ATOMS = ["None", "True", "False", "...", "()", "[]", "{}", "set()", "(1,)", "(1, 2)", "[1, 'a', None]", "{'k': 1}", "{1, 2}", "{1: 'a', 1.0: 'b', True: 'c'}",
         "{'a': 1, 'a': 2}", "{None: 1, 2: 3, 1.5: 4, 'null': 5}", "{-1: 1, +2: 2}", "{(1, 2): 3}", "{[1]: 2}", "{**{'a': 1}}", "{1e16: 1, 1e-5: 2, -0.0: 3}",
         "[*a]", "(yield)", "(yield x)", "(yield from x)", "(x := 1)", "(x for x in y)", "[x for x in y if z]", "{x: y for x, y in z}", "{x async for x in y}",
         "lambda: 0", "lambda x, /, y=1, *a, k, **kw: x", "lambda *, k: k", "lambda *: 0", "lambda x=1, y: 0", "x if y else z", "not x", "await x",
         "x[1:2, ::3]", "x[*a]", "x[a:=1]", "x[:]", "a < b <= c != d is not e not in f", "a or b and not c", "-x ** -y", "(a, b)[0]", "1 .real", "1.5.real",
         "0x1f.x", "True.x", "'s'.join", "f().g", "f[0].g", "(lambda: 0).g", "(a + b).g", "((a + b) * c).g", "(a.b)[0].c", "(((a)))", "[1, 2].g", "{1: 2}.g", "(a if b else c).g", "(not a).g", "(-a).g",
         "(a, b).g", "(x for x in y).g", "f'{x}'.g", "b'x'.g", "10j.g", "1e999.g", "....g", "(yield).g", "(await a).g", "(a := 1).g", "a[1:2].g", "a[b, c].g",
         "f(*a, b=1, **c).g", "f(x for x in y).g", "(a ** b).g", "(a < b).g", "(a or b).g", "[x for x in y].g", "{**a}.g", "(*a,).g", "'it\\'s'.g", "'\\n\\x00é'.g"]
GLUE = [" ", "", ", ", " + ", " - ", " * ", " ** ", " // ", " @ ", " | ", " & ", " ^ ", " << ", " == ", " != ", " < ", " >= ", " <> ", " and ", " or ", " in ",
        " not in ", " is ", " is not ", " if ", " else ", " for ", " := ", "=", ": ", ".", "\n", " \\\n", " # c\n", ";", "\t", "\x0c", "\r\n", "!", "->", "~", "*", "**"]
KEYS = ["a", "query", "n", "é", "ｋ", "null", "match", "lambda", "None", "a.b", "1"]


def python_value(rng, depth=0):
    k = rng.randrange(12 if depth < 3 else 6)
    if k < 2:
        return rng.choice(NUMBERS)
    if k < 4:
        return rng.choice(STRINGS)
    if k < 6:
        return rng.choice(ATOMS)
    if k == 6:
        return rng.choice(NAMES)
    items = [python_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    if k == 7:
        return "[" + ", ".join(items) + rng.choice(["]", ",]"])
    if k == 8:
        return "(" + ", ".join(items) + rng.choice([")", ",)"])
    if k == 9:
        return "{" + ", ".join(f"{python_value(rng, depth + 1)}: {i}" for i in items) + "}"
    if k == 10:
        return rng.choice(["-", "+", "~", "not ", "- -", "*", "**"]) + python_value(rng, depth + 1)
    return python_value(rng, depth + 1) + rng.choice(GLUE) + python_value(rng, depth + 1)


def python_call(rng):
    k = rng.randrange(10)
    if k == 0:
        return python_value(rng)
    args = [f"{rng.choice(KEYS)}={python_value(rng)}" for _ in range(rng.randrange(4))]
    if k == 1:
        args.insert(rng.randrange(len(args) + 1), rng.choice([python_value(rng), "*a", "**k", "**{'a': 1}", "**{}", "x for x in y", ""]))
    name = rng.choice(NAMES) if k < 8 else rng.choice(ATOMS + NUMBERS + STRINGS) + rng.choice([".g", " .g", ".g.h", "", "()", "[0].g"])
    return f"{name}({', '.join(args)}{rng.choice(['', '', ',', ' '])})"


def python_body(rng):
    calls = [python_call(rng) for _ in range(rng.randrange(1, 4))]
    body = rng.choice(["[%s]", "[%s]", "%s", "(%s)", "[%s,]", " [ %s ] ", "%s,", "[%s] # c", "# c\n[%s]", "\n[%s]\n", "[\n%s\n]", "{%s}", "[[%s]]"]) % ", ".join(calls)
    for _ in range(rng.choice([0, 0, 0, 1, 1, 2])):
        i, j = sorted((rng.randrange(len(body) + 1), rng.randrange(len(body) + 1)))
        j = min(j, i + 6)
        body = rng.choice([body[:i] + body[j:], body[:i] + rng.choice(GLUE + NUMBERS + STRINGS + ATOMS + SPLICE) + body[i:], body[:i] + body[i:j] * 2 + body[j:]])
    return body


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
    for _ in range(n // 2):
        s = "<|tool_call_start|>" + python_body(rng) + "<|tool_call_end|>"
        yield "parse", [rng.choice(["", "", "Checking. "]) + s + rng.choice(["", "", s, "<|tool_call_start|>"])]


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
    values = [1, -2, 1.5, True, False, None, "", "x", "2024", [], ["a", 1], {}, {"k": "v"}, "Snow Leopards", "https://www.python.org/x", 10,
              3.0, -0.0, 1e16, 1e-05, 123456789012345678, 0.1, "it's", 'say "hi"', "a\u00a0b", ["x\u200by", "it's", 2.5, None, True, 'q"\'\n\\'],
              {"k": ["v", {"n": 1.0}], "it's": False}, "กรุงเทพ", "東京", "İstanbul", "boxes", "notes/todo.md", "\U0001f600", ["\x7f\U000e0001"]]
    # Schemas the shipped tools do not have: every keyword here changes what `jsonschema.validate` says.
    schemas = [
        {"type": "object", "properties": {"n": {"type": "integer"}, "query": {"type": "string", "minLength": 2, "maxLength": 5}}},
        {"type": "object", "properties": {"n": {"type": "number", "minimum": 0, "exclusiveMaximum": 10}, "path": {"enum": [1, "x", True, None, [], {"k": "v"}]}}},
        {"type": "object", "properties": {"extra": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True}}, "required": ["extra"]},
        {"type": "object", "properties": {"extra": {"type": "object", "properties": {"k": {"type": "string"}}}, "n": {"type": ["integer", "null"]}}},
        {"type": "object", "properties": {"query": {"type": "string", "pattern": "^[a-z]+$", "format": "email"}}, "additionalProperties": True},
        {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object", "properties": {"query": {"type": "string", "format": "date"}, "n": {"const": 1}}},
        {"properties": {"n": {"type": "boolean"}, "path": {"type": "null"}, "extra": {"items": {"properties": {"k": {}}}}}, "minProperties": 1, "maxProperties": 2},
        {"type": "object", "properties": {"n": {"type": "string"}, "query": {"anyOf": [{"type": "integer"}, {"type": "array", "maxItems": 1}]}}},
        {"type": "object", "properties": {"n": {"type": "integer", "multipleOf": 2}, "query": {"not": {"type": "string"}}}, "additionalProperties": {"type": "number"}},
        {"type": "object", "properties": {"n": {"type": "float"}}}, {"type": "object", "required": "query"}, {}, True, False, [], "object",
        {"properties": {"n": True}}, {"properties": []},
    ]
    calls += [(args, schema, q) for schema in schemas for args, _, q in rng.sample(calls, 8)]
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
            elif isinstance(schema, dict) and isinstance(schema.get("properties"), dict) and schema["properties"]:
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
        if rng.random() < 0.3:
            q = dict(q, claim=rng.choice(CLAIMS))
            if rng.random() < 0.7:
                r["calls"] = []
            for _ in range(rng.randrange(3)):
                i = rng.randrange(len(r["reply"]) + 1)
                r["reply"] = r["reply"][:i] + rng.choice([" ", "", "\n"]) + rng.choice(WORDS + SPLICE) + rng.choice([" ", ""]) + r["reply"][i:]
        yield "grade_row", [q, r]


TOOL = {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}
USER, SYSTEM, ASSISTANT = ({"role": r, "content": c} for r, c in (("user", "Capital of Italy?"), ("system", "Be brief."), ("assistant", "Rome.")))
ABSENT = object()
# What a case file, and the files beside it, may hold: the usual value first, then the odd ones.
# Left out, because `Case` cannot hold them and docs in suites.rs say so: a null `args`, `pair`,
# `stale_risk`, `answers` or `question`, and a `pair`, `tools` or `expect` of the wrong JSON type.
CASE_KEYS = {
    "id": ["a", "b/c", "東京", 3, 1.5, 1e-07, 1e16, True, None, ABSENT],
    "question": ["Capital of Italy?", "", ABSENT, "naïve\u00a0café", "line\u2028break"],
    "messages": [ABSENT, [], None, [USER], [SYSTEM, USER], [USER, ASSISTANT, dict(USER, content="And France?")], [SYSTEM], [ASSISTANT],
                 [{"content": "no role"}], [dict(USER, extra=1), {"role": "tool"}], "text", {"role": "user"}, [USER, {"role": "user"}]],
    "tools": [ABSENT, None, [], [TOOL], [TOOL, {"type": "function", "function": {"name": "calc"}}]],
    "expect": [ABSENT, "any", "none", "either", "web_search", ["web_search", "calc"], ["none"], [], "", None],
    "label": [ABSENT, "needs_tool", "no_tool", "no_target", "bogus", None, 5],
    "args": [ABSENT, {"query": None}, {"query": "Italy"}, {}],
    "pair": [ABSENT, "web_search"],
    "answers": [ABSENT, ["Rome", "Roma"], []],
    "stale_risk": [ABSENT, True, False],
    "note": [ABSENT, "kept as it is", {"k": [1, None]}, None],
}
BESIDE = {
    "tools.json": [[TOOL], ABSENT, [], None],
    "prompt.json": [ABSENT, {"system": "Be brief."}, {"system": "", "preamble": [USER, ASSISTANT]}, {"preamble": []}, {"system": None},
                    {"preamble": None}, {"system": ["not", "text"]}, [], {}],
    "suite.json": [ABSENT, {"claim": "I (have )?searched"}, {"claim": None}, {"other": 1}, {}, []],
}


def odd(rng, choices, usual=0.75):
    """The first choice most of the time, so most suites load and a few reach each refusal."""
    return choices[0] if rng.random() < usual else rng.choice(choices)


def gen_suite(rng, n):
    for s in suites.SHIPPED:
        for limit in (None, 1, 7, 16, 40, 10000):
            yield "suite", [s, limit]
    # Suites written to a folder the seed names, so the same seed gives the same lines.
    root = Path(tempfile.gettempdir()) / f"capri-gen-suite-{rng.getrandbits(32):08x}"
    shutil.rmtree(root, ignore_errors=True)
    for i in range(n):
        lone = rng.random() < 0.3  # a cases file on its own: no tools.json beside it, so each case brings its tools
        lines = []
        for _ in range(rng.choice([0, 1, 2, 3, 5, 9])):
            case = {k: v for k in CASE_KEYS if (v := odd(rng, CASE_KEYS[k], 0.95)) is not ABSENT}
            if "expect" not in case and "label" not in case and rng.random() < 0.9:
                case["expect"] = rng.choice(["any", "none", "web_search"])
            if lone and "tools" not in case and rng.random() < 0.9:
                case["tools"] = [TOOL]
            lines.append(json.dumps(case, ensure_ascii=False) + rng.choice(["", " ", "\t"]))
            lines += odd(rng, [[], [""], ["  "], ["\x1f"], ["not json"], ["[1]"]], 0.9)
        text = odd(rng, ["\n", "\r\n", "\r", "\n\n", "\x0c", "\x1e", "\u2028", "\x85"], 0.6).join(lines) + rng.choice(["", "\n"])
        (root / str(i)).mkdir(parents=True)
        if lone:
            spec = str(root / str(i) / rng.choice(["q.jsonl", "q", "q.v2.jsonl", ".hidden", "q.", "..q"]))
            if rng.random() < 0.95:
                Path(spec).write_text(text)
        else:
            folder = root / str(i) / rng.choice(["mine", "my.suite", "q.jsonl", ".hidden", "search", "東京"])
            folder.mkdir()
            for name, choices in BESIDE.items():
                if (v := odd(rng, choices, 0.8)) is not ABSENT:
                    (folder / name).write_text(json.dumps(v) if rng.random() < 0.95 else "{not json")
            if rng.random() < 0.95:
                (folder / "cases.jsonl").write_text(text)
            spec = str(folder) + rng.choice(["", "", "/", "/.", "/cases.jsonl"])
        yield "suite", [spec, rng.choice([None, None, 0, 1, 2, 3, 100])]


def gen_markdown(rng, n):
    reports = [json.loads(f.read_text()) for f in sorted(GOLDEN.glob("*/report.json"))]
    for r in reports:
        yield "markdown", [r]
    # The saved reports hold few floats and short questions: put odd ones where the Markdown prints them.
    floats = [0.0, 1.0, 0.5, 0.123, 1e-05, 1e-07, 0.0001, 0.00012, 1e15, 1e16, 1.5e300, 123456789012345680.0, 0.1 + 0.2, -0.0, 2.5e-05,
              5e-324, 9999999999999998.0, 1e22, -1.25e-10, 22.0, 7.99]
    questions = ["Capital of Italy?", "x" * 159, "x" * 160, "x" * 161, "é" * 200, "e\u0301" * 100, "東京" * 90, "👩‍👩‍👧" * 60, "a\nb | c `d`", ""]
    for _ in range(n):
        r = json.loads(json.dumps(rng.choice(reports)))
        r["rows_by_engine"] = {e: [] for e in r["rows_by_engine"]}  # the Markdown does not read the rows
        for s in r["suites"].values():
            if rng.random() < 0.3:
                s["label_counts"] = {k: rng.choice([0, v]) for k, v in s["label_counts"].items()}
        for by_engine in r["summary"].values():
            for s in by_engine.values():
                s["mean_p_call_needs_tool"], s["mean_p_call_no_tool"] = (rng.choice([None, *floats]) for _ in range(2))
                s["median_seconds"] = abs(rng.choice(floats))
        for by_engine in r["diff"].values():
            for d in by_engine.values():
                d["mean_p_call_on_reference_calls"] = {k: rng.choice(["n/a", *floats]) for k in ("reference", "file")}
                d["prompt_token_count_differs"] = rng.choice([[], [], ["a"], ["a", "b", "c"]])
                for kind in ("lost", "gained", "changed_tool"):
                    d[f"{kind}_rows"] = [{"id": str(i), "label": rng.choice(["needs_tool", "no_tool", "no_target"]), "question": rng.choice(questions)}
                                         for i in range(rng.choice([0, 0, 1, 3]))]
        k = rng.randrange(6)
        if k == 0:
            r["diff"] = {}
        elif k == 1 and r["diff"]:
            del r["diff"][rng.choice(sorted(r["diff"]))]
        elif k == 2:
            r["per_tool"] = {e: {} for e in r["per_tool"]}
        elif k == 3:
            r["per_tool"][rng.choice(sorted(r["per_tool"]))] = {}
        elif k == 4:
            for tools in r["per_tool"].values():
                for name in [t for t in tools if rng.random() < 0.3]:
                    del tools[name]
        yield "markdown", [r]


def gen_row(rng, n):
    """Generations cut from the saved replies: `run::row` and `run::decision_p` against `cli.run_engine`."""
    all_rows = list(rows())
    for _ in range(n):
        q, r = rng.choice(all_rows)
        text = r.get("raw") or r["reply"]
        if rng.random() < 0.3:
            text = damage(rng, text, FORMATS)
        if rng.random() < 0.3:
            text = rng.choice(["<think>", "<think>\nhm", "", " \n"]) + text[:50] + rng.choice(["</think>", "</think>\n\n", "", "\u2028"]) + text
        pieces, i = [], 0
        while i < len(text):
            j = i + rng.choice([1, 1, 2, 3, 5, 8, 30])
            pieces.append(text[i:j])
            i = j
        for _ in range(rng.randrange(3)):
            pieces.insert(rng.randrange(len(pieces) + 1), rng.choice(["", " ", "\n", "<think>", "</think>", "\x1f", "a<think>b"]))
        text = "".join(pieces)
        stopped = rng.random() < 0.8
        if stopped:
            pieces.append("<|im_end|>")
        p = [None if rng.random() < 0.05 else rng.choice([0.0, 1.0, rng.random(), rng.random() ** 9]) for _ in pieces]
        if rng.random() < 0.1:
            p = [None] * len(pieces)
        prompt = rng.choice(["<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", "{}<think>", "{} <think>x</think>", "</think>{}<think>\n", "no question here"]).format(q["question"])
        g = {"pieces": pieces, "p_call": p, "text": text, "stopped": stopped, "prompt_tokens": rng.randrange(4000),
             "seconds": rng.choice([0.0, 1.005, 2.675, 0.125, rng.random() * 30, float(rng.randrange(9))])}
        yield "row", [q, prompt, g]
        yield "decision_p", [pieces, p, rng.random() < 0.3]


KINDS = {"parse": gen_parse, "text": gen_text, "args": gen_args, "rows": gen_rows, "suite": gen_suite, "markdown": gen_markdown, "row": gen_row}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=[*KINDS, "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    for kind in KINDS if a.kind == "all" else [a.kind]:
        for fn, args in KINDS[kind](random.Random(f"{kind}-{a.seed}"), a.n):
            sys.stdout.write(json.dumps({"fn": fn, "args": args}, ensure_ascii=False) + "\n")
