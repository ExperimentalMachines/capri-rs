"""python/capri_ref.py, driven over its protocol.

The fast tests use a tokenizer and a one-layer random model made on the spot, and where the Python
capri is at hand ($CAPRI_PY, or ../capri) compare with `cli.render` and with `cli.run_engine` over
`engines.HF` on that same model. The tests that need the real reference from the Hugging Face cache
run only with CAPRI_SLOW=1 (CAPRI_SLOW_REFERENCE names it; default LiquidAI/LFM3-1.7B).
"""
import json, os, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "python" / "capri_ref.py"
CAPRI_PY = Path(os.environ.get("CAPRI_PY") or ROOT.parent / "capri")
HAVE_CAPRI = (CAPRI_PY / "capri" / "cli.py").exists()
needs_capri = pytest.mark.skipif(not HAVE_CAPRI, reason="the Python capri is not at $CAPRI_PY or ../capri")
slow = pytest.mark.skipif(not os.environ.get("CAPRI_SLOW"), reason="loads the real reference: set CAPRI_SLOW=1")
if HAVE_CAPRI:
    sys.path.insert(0, str(CAPRI_PY))

WORDS = ["<unk>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<think>", "</think>", "user", "assistant",
         "system", "tools", "what", "is", "the", "weather", "in", "paris", "today", "search", "boom"] + [f"w{i}" for i in range(12)]
TEMPLATE = ("{%- for m in messages -%}{%- if m.content == 'boom' -%}{{ raise_exception('no boom allowed') }}{%- endif -%}"
            "{{ m.role }} {{ m.content }} <|im_end|> {% endfor -%}"
            "{%- if tools -%}tools {{ tools | tojson }} {% endif -%}"
            "{%- if add_generation_prompt -%}assistant{{ suffix | default('') }}{%- endif -%}")
STOPS = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>", "<|im_end|>"]  # cli.STOP_STRINGS and the eos token
Q = {"id": "t/1", "question": "what is the weather in paris today", "tools": [{"type": "function", "function": {"name": "search"}}],
     "messages": [{"role": "system", "content": "w1 w2"}, {"role": "user", "content": "what is the weather in paris today"}]}


def tiny_tokenizer(folder):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", eos_token="<|im_end|>")
    tok.chat_template = TEMPLATE
    tok.save_pretrained(folder)


@pytest.fixture(scope="session")
def tokenizer_only(tmp_path_factory):
    """A reference with a tokenizer and no model: whatever needs the model fails."""
    folder = tmp_path_factory.mktemp("tokenizer-only")
    tiny_tokenizer(folder)
    return str(folder)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """A reference with a tokenizer and a random one-layer GPT-2 over its 32 words."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    folder = tmp_path_factory.mktemp("tiny")
    tiny_tokenizer(folder)
    torch.manual_seed(7)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(WORDS), n_positions=128, n_embd=16, n_layer=1, n_head=2,
                               bos_token_id=1, eos_token_id=1)).save_pretrained(folder)
    return str(folder)


class Ref:
    """The script as a child. `ask` gives the whole answer line, parsed; `send` takes a raw line."""

    def __init__(self, reference, *args, python=None):
        self.child = subprocess.Popen(python or [sys.executable, str(SCRIPT), "--reference", reference, "--device", "cpu", *args],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.answers = 0

    def send(self, raw):
        self.child.stdin.write(raw + b"\n")
        self.child.stdin.flush()
        line = self.child.stdout.readline()
        assert line.endswith(b"\n"), f"no answer; stderr: {self.child.stderr.read().decode()[-2000:]}"
        self.answers += 1
        return json.loads(line)

    def ask(self, **request):
        return self.send(json.dumps(request).encode())

    def ok(self, **request):
        answer = self.ask(**request)
        assert list(answer) == ["ok"], answer
        return answer["ok"]

    def error(self, **request):
        answer = self.ask(**request)
        assert list(answer) == ["error"] and isinstance(answer["error"], str) and answer["error"], answer
        return answer["error"]

    def close(self):
        """End of input: (exit status, what was left on stdout, stderr)."""
        self.child.stdin.close()
        rest, err = self.child.stdout.read(), self.child.stderr.read().decode()
        return self.child.wait(), rest, err

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        status, rest, err = self.close()
        if kind is None:
            assert (status, rest) == (0, b""), err[-2000:]


def generate(ref, prompt, max_new=6, call_token="<tool_call>", stop_strings=STOPS):
    return dict(op="generate", prompt=prompt, max_new=max_new, call_token=call_token, stop_strings=stop_strings)


def test_info_is_the_template_source_and_the_eos_token(tokenizer_only, tmp_path):
    with Ref(tokenizer_only) as ref:
        assert ref.ok(op="info") == {"chat_template": TEMPLATE, "eos_token": "<|im_end|>"}
    other = tmp_path / "other.jinja"
    other.write_text("{{ messages[0].content }} <|tool_call_start|>")
    with Ref(tokenizer_only, "--template", str(other)) as ref:
        assert ref.ok(op="info")["chat_template"] == other.read_text()  # what cli.main looks for the call opener in


def test_render_is_the_chat_template_with_tools_and_the_generation_prompt(tokenizer_only):
    with Ref(tokenizer_only) as ref:
        assert ref.ok(op="render", messages=[{"role": "user", "content": "héllo \u4e16\u754c \U0001f600"}], tools=None) \
            == "user héllo \u4e16\u754c \U0001f600 <|im_end|> assistant"
        assert ref.ok(op="render", messages=Q["messages"], tools=Q["tools"]) == (
            "system w1 w2 <|im_end|> user what is the weather in paris today <|im_end|> "
            'tools [{"type": "function", "function": {"name": "search"}}] assistant')


@needs_capri
def test_render_matches_cli_render_on_shipped_cases(tokenizer_only, tmp_path):
    from capri import cli, suites
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_only)
    cases = [q for name in suites.SHIPPED for q in suites.load(name, 5)]
    other = tmp_path / "other.jinja"
    other.write_text("{{ flag }}|{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}{{ tools | tojson(indent=1) }}")
    for args, template, kwargs in [((), None, {}), (("--template-kwargs", '{"suffix": " <think>"}'), None, {"suffix": " <think>"}),
                                   (("--template", str(other), "--template-kwargs", '{"flag": 3}'), other.read_text(), {"flag": 3})]:
        with Ref(tokenizer_only, *args) as ref:
            for q in cases:
                assert ref.ok(op="render", messages=q["messages"], tools=q["tools"]) == cli.render(tok, template, q, kwargs), q["id"]


BAD_LINES = [b"not json", b"", b"   ", b"[1]", b'"info"', b"null", b"\xff\xfe{", b'{"op": "info"',
             b"{}", b'{"op": "nope"}', b'{"op": 7}', b'{"op": ["info"]}',
             b'{"op": "render", "messages": []}', b'{"op": "render", "messages": {}, "tools": []}',
             b'{"op": "render", "messages": ["hi"], "tools": []}', b'{"op": "render", "messages": [], "tools": "x"}',
             b'{"op": "generate", "prompt": "w1", "max_new": 4, "call_token": null}',
             b'{"op": "generate", "prompt": 3, "max_new": 4, "call_token": null, "stop_strings": []}',
             b'{"op": "generate", "prompt": "w1", "max_new": true, "call_token": null, "stop_strings": []}',
             b'{"op": "generate", "prompt": "w1", "max_new": 4.5, "call_token": null, "stop_strings": []}',
             b'{"op": "generate", "prompt": "w1", "max_new": 4, "call_token": 5, "stop_strings": []}',
             b'{"op": "generate", "prompt": "w1", "max_new": 4, "call_token": null, "stop_strings": "<|im_end|>"}',
             b'{"op": "generate", "prompt": "w1", "max_new": 4, "call_token": null, "stop_strings": [1]}']


def test_bad_requests_are_answered_as_errors_and_the_process_keeps_serving(tokenizer_only):
    ref = Ref(tokenizer_only)
    for raw in BAD_LINES:
        answer = ref.send(raw)
        assert list(answer) == ["error"] and isinstance(answer["error"], str) and answer["error"], (raw, answer)
        assert ref.ok(op="render", messages=[{"role": "user", "content": "w1"}], tools=[]) == "user w1 <|im_end|> assistant"
    assert "nope" in ref.send(b'{"op": "nope"}')["error"]
    assert "tools" in ref.send(b'{"op": "render", "messages": []}')["error"]
    status, rest, err = ref.close()
    assert (status, rest) == (0, b""), err


def test_an_exception_inside_an_op_is_answered_and_the_process_keeps_serving(tokenizer_only):
    with Ref(tokenizer_only) as ref:
        assert "no boom allowed" in ref.error(op="render", messages=[{"role": "user", "content": "boom"}], tools=[])
        assert ref.ok(op="render", messages=[{"role": "user", "content": "w1"}], tools=[]) == "user w1 <|im_end|> assistant"
        # No stop string is one token: HF.generate would die on next(iter(set())).
        assert "stop strings" in ref.error(**generate(ref, "user w1", stop_strings=["<|eot_id|>", None, ""]))
        # The model is loaded on the first generate, and this reference has none.
        ref.error(**generate(ref, "user w1"))
        ref.error(**generate(ref, "user w1"))
        assert ref.ok(op="info")["eos_token"] == "<|im_end|>"


def test_end_of_input_ends_it_with_status_0_and_nothing_on_stdout(tokenizer_only):
    assert Ref(tokenizer_only).close()[:2] == (0, b"")


def test_startup_failures_exit_nonzero_with_a_message_and_an_empty_stdout(tokenizer_only, tmp_path):
    for args in [("--template-kwargs", "{"), ("--template-kwargs", "[1]"), ("--template", str(tmp_path / "missing.jinja"))]:
        status, out, err = Ref(tokenizer_only, *args).close()
        assert status == 1 and out == b"" and err.startswith("capri_ref: " + args[0]), (args, err)
    status, out, err = Ref(str(tmp_path / "no-such-reference")).close()
    assert status == 1 and out == b"" and "capri_ref: cannot load the tokenizer" in err


def test_what_libraries_print_goes_to_stderr_not_into_the_protocol(tokenizer_only):
    noisy = ("import os, sys; sys.path.insert(0, sys.argv[1]); import capri_ref\n"
             "info = capri_ref.Reference.info\n"
             "def loud(self):\n"
             "    print('python noise'); sys.stdout.flush(); os.write(1, b'descriptor noise\\n')\n"
             "    return info(self)\n"
             "capri_ref.Reference.info = loud\n"
             "capri_ref.main(sys.argv[2:])\n")
    ref = Ref(None, python=[sys.executable, "-c", noisy, str(SCRIPT.parent), "--reference", tokenizer_only])
    assert ref.ok(op="info")["eos_token"] == "<|im_end|>"
    assert ref.ok(op="info")["eos_token"] == "<|im_end|>"
    status, rest, err = ref.close()
    assert (status, rest) == (0, b"")
    assert err.count("python noise") == 2 and err.count("descriptor noise") == 2


def py_rows(triples):
    """`row` of tools/py_eval.py: the row cli.run_engine builds when an engine replays a Generation."""
    lines = "".join(json.dumps({"fn": "row", "args": list(t)}) + "\n" for t in triples)
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "py_eval.py")], input=lines.encode(), stdout=subprocess.PIPE,
                         env={**os.environ, "CAPRI_PY": str(CAPRI_PY)}, check=True).stdout.decode()
    return [json.loads(line)["ok"] for line in out.split("\n") if line]


def free_run(ref, prompt, max_new):
    """What the random model writes when nothing stops it, and a stop word it never reaches in those tokens."""
    g = {"pieces": []}
    for _ in range(max_new + 1):
        unused = next(w for w in WORDS[1:] if w not in g["pieces"])  # not <unk>: no token_id finds it
        g = ref.ok(**generate(ref, prompt, max_new, stop_strings=[unused]))
        if not g["stopped"]:
            return g, unused
    raise AssertionError("a word outside the reply stopped it")


def recorded_logits(engine):
    """Makes `engines.HF` keep the logits of each `model.generate` it runs: a list, the last run last."""
    kept, real = [], engine.model.generate

    def generate_and_keep(*args, **kwargs):
        g = real(*args, **kwargs)
        kept.append(g.logits)
        return g

    engine.model.generate = generate_and_keep
    return kept


def margins(logits, call_id):
    """The margin at each step, worked out apart from the script: numpy, float64, the call token's column left out."""
    import numpy as np
    if call_id is None:
        return [None] * len(logits)
    steps = [np.asarray(l[0].float().cpu(), dtype=np.float64) for l in logits]
    return [float(l[call_id] - np.delete(l, call_id).max()) for l in steps]


def test_generation_shape(tiny):
    prompt = "user what is the weather in paris today <|im_end|> assistant"
    with Ref(tiny) as ref:
        g, unused = free_run(ref, prompt, 6)
        assert set(g) == {"pieces", "p_call", "call_margin", "text", "stopped", "prompt_tokens", "seconds"}
        assert len(g["pieces"]) == len(g["p_call"]) == len(g["call_margin"]) == 6 and all(p in WORDS for p in g["pieces"])
        assert all(isinstance(p, float) and 0 < p < 1 for p in g["p_call"])
        assert all(isinstance(m, float) for m in g["call_margin"])
        assert g["prompt_tokens"] == 10 and g["stopped"] is False and g["text"] == " ".join(g["pieces"])
        assert isinstance(g["seconds"], float) and g["seconds"] > 0
        # The same prompt again gives the same answer: nothing is carried from one prompt to the next.
        again = ref.ok(**generate(ref, prompt, stop_strings=[unused]))
        assert {**again, "seconds": 0} == {**g, "seconds": 0}
        # A stop token ends the reply, is the last piece, and is left out of the text.
        stop = next(p for p in g["pieces"][2:] + g["pieces"] if p != "<unk>")
        cut = g["pieces"].index(stop)
        s = ref.ok(**generate(ref, prompt, stop_strings=["<|eot_id|>", stop, None, ""]))
        assert s["pieces"] == g["pieces"][:cut + 1] and s["stopped"] is True and s["text"] == " ".join(g["pieces"][:cut])
        assert s["p_call"] == g["p_call"][:cut + 1] and s["call_margin"] == g["call_margin"][:cut + 1]
        # No call token named: the first of CALL_OPENERS the vocabulary has. One it lacks: no probability, no fallback.
        assert ref.ok(**generate(ref, prompt, call_token=None, stop_strings=[unused]))["p_call"] == g["p_call"]
        assert ref.ok(**generate(ref, prompt, call_token="", stop_strings=[unused]))["p_call"] == g["p_call"]
        blind = ref.ok(**generate(ref, prompt, call_token="<|tool_call_start|>", stop_strings=[unused]))
        assert blind["p_call"] == [None] * 6 and blind["call_margin"] == [None] * 6
        # The margin is positive at the steps where the call token is the one chosen, and at no other.
        for token in {p for p in g["pieces"] if p != "<unk>"}:
            m = ref.ok(**generate(ref, prompt, call_token=token, stop_strings=[unused]))
            assert [x > 0 for x in m["call_margin"]] == [p == token for p in m["pieces"]], (token, m)
        assert ref.ok(**generate(ref, prompt, call_token="w3", stop_strings=[unused]))["p_call"] != g["p_call"]


def test_describe_names_the_libraries_the_device_and_the_context_without_loading_the_model(tiny, tokenizer_only):
    import torch, transformers
    with Ref(tiny) as ref:
        assert ref.ok(op="describe") == {"library": "transformers", "version": transformers.__version__,
                                         "build": f"torch {torch.__version__}", "device": "cpu", "dtype": "float32", "n_ctx": 128}
    # Nothing is loaded for a description: the script says on stderr when it loads the model.
    ref = Ref(tiny, "--dtype", "float16")
    assert ref.ok(op="describe")["dtype"] == "float16"
    status, rest, err = ref.close()
    assert (status, rest) == (0, b"") and "loading" not in err, err
    # A reference with no model has no configuration to describe: an error, and not the case's.
    with Ref(tokenizer_only) as ref:
        ref.error(op="describe")


def test_a_prompt_the_model_cannot_take_is_that_cases_failure_and_the_next_prompt_is_answered(tiny):
    with Ref(tiny) as ref:
        # 200 tokens into a model with 128 positions.
        answer = ref.ask(**generate(ref, " ".join(["w1"] * 200)))
        assert set(answer) == {"error", "case"} and answer["case"] is True and answer["error"], answer
        assert len(ref.ok(**generate(ref, "user w1"))["pieces"]) >= 1
        # What is wrong with the request or the settings is nobody's case.
        assert set(ref.ask(**generate(ref, "user w1", stop_strings=["<|eot_id|>"]))) == {"error"}


@needs_capri
def test_rows_match_cli_run_engine_over_engines_hf(tiny):
    """The differential check of the real reference (tools/check_ref.py generate), on a model small enough to load twice."""
    from capri import cli, engines
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny)
    engine = engines.HF(tiny, tok, "cpu", "float32")
    logits = recorded_logits(engine)
    stops = (*cli.STOP_STRINGS, tok.eos_token)
    plain = cli.render(tok, None, Q, {})
    thinking = cli.render(tok, None, Q, {"suffix": " <think>"})
    with Ref(tiny) as ref:
        free, unused = free_run(ref, plain, 12)
        free = [p for p in free["pieces"] if p != "<unk>"]
        runs = [(prompt, max_new, call_token, stop_strings)
                for prompt in (plain, thinking, "w1", "what is the weather in paris today <think> w2 </think> w3")
                for max_new in (1, 12)
                for call_token in ("<tool_call>", None, "<|tool_call_start|>", "w3")
                for stop_strings in (stops, [unused], [free[0]], [*stops, free[len(free) // 2]], ["</think>", free[-1], None])]
        made = [ref.ok(**generate(ref, *run)) for run in runs]
    mine = py_rows((Q, prompt, g) for (prompt, *_), g in zip(runs, made))
    for (prompt, max_new, call_token, stop_strings), m, g in zip(runs, mine, made):
        theirs = next(cli.run_engine(engine, [Q], {Q["id"]: prompt}, max_new, call_token, stop_strings))
        assert {**m, "seconds": 0} == {**theirs, "seconds": 0}, (prompt, max_new, call_token, stop_strings)
        # call_margin, which Python has no row field for: the margin of the logits HF.generate just read.
        call_id = engine.token_id(call_token) if call_token else engine.token_id("<tool_call>")
        assert g["call_margin"] == margins(logits[-1], call_id), (prompt, max_new, call_token, stop_strings)
    # The runs reach both ends of each branch: stopped and cut off, with and without a probability.
    assert {g["stopped"] for g in made} == {True, False} and {m["truncated"] for m in mine} == {True, False}
    assert any(m["p_call"] is None for m in mine) and any(m["p_call"] is not None for m in mine)
    assert any(x is not None and x > 0 for g in made for x in g["call_margin"]) and any(x is not None and x < 0 for g in made for x in g["call_margin"])


def check(*args):
    return subprocess.run([sys.executable, str(ROOT / "tools" / "check_ref.py"), *args, "--reference",
                           os.environ.get("CAPRI_SLOW_REFERENCE", "LiquidAI/LFM3-1.7B")],
                          stdout=subprocess.PIPE, env={**os.environ, "CAPRI_PY": str(CAPRI_PY)}).stdout.decode()


@slow
@needs_capri
def test_real_reference_prompts_match_py_prompts():
    assert "prompts equal to py_prompts.py's   170 of 170\n" in check("render", "--suite", "all", "--limit", "40")


@slow
@needs_capri
def test_real_reference_rows_match_cli_run_engine():
    """One reply that stops and one cut off at 128 tokens; the model is loaded twice, one copy after the other."""
    out = check("generate", "--suite", "search", "--suite", "openweights", "--limit", "40", "--first", "1", "--max-tokens", "128")
    assert "in every field but seconds   2 of 2 " in out, out
