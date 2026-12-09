# Engines: the contract

`capri run` is the Python capri's `capri` command: render every case once, run it through the
unquantised reference and through each file, grade, report. Rust does all of it except two things
that stay in Python, in one script: rendering prompts with the reference's chat template, and
running the reference with transformers.

## One shape for every engine

An engine takes the prompt text and answers with a `Generation` (`crates/core/src/run.rs`):
`pieces`, `p_call`, `text`, `stopped`, `prompt_tokens`, `seconds`. `run::row` turns a case, its
prompt and a `Generation` into the row the cache and the report keep. No engine parses calls.

The engine does what `capri/cli.py` asks of one in `run_engine`:

- tokenise the prompt with no BOS added and special tokens parsed;
- `call_id`: the id of `settings.call_token` when it is one token, else of the first of
  `parse::CALL_OPENERS` that is; `stop_ids`: the ids of the stop strings that are one token;
- decode greedily: at each step record the probability of `call_id` (softmax over the whole
  vocabulary, in float64), take the arg-max token, stop after a stop token or `max_new` tokens;
- `pieces`: each new token decoded on its own; `text`: the new tokens that are not stop tokens,
  decoded together; `stopped`: whether the last token is a stop token.

## The Python half

`python/capri_ref.py`, one file, compiled into the binary and written to the output folder. It is
started once per run:

    python capri_ref.py --reference REPO [--template FILE] [--template-kwargs JSON] --device auto --dtype float32

and answers one JSON line per JSON line on stdin. Anything it prints for people goes to stderr.

| Request | Answer |
|---|---|
| `{"op": "info"}` | `{"ok": {"chat_template": str, "eos_token": str or null}}` |
| `{"op": "render", "messages": [...], "tools": [...]}` | `{"ok": "<prompt>"}` |
| `{"op": "generate", "prompt": str, "max_new": int, "call_token": str or null, "stop_strings": [...]}` | `{"ok": <Generation>}` |
| anything it cannot do | `{"error": "<message>"}` |

The tokenizer is loaded at start, the model on the first `generate`. `render` is
`apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False,
chat_template=<--template>, **<--template-kwargs>)`. `generate` is `capri.engines.HF.generate`
with the bookkeeping above.

## `capri run`

The Python capri's flags, without the ones that drive a phone: `--reference`, `--file` (repeatable,
`.gguf`), `--suite`, `--cases`, `--tools`, `--prompt`, `--template`, `--template-kwargs`,
`--call-token`, `--limit`, `--max-tokens` (384), `--n-ctx` (8192), `--device`, `--dtype`,
`--no-reference-run`, `--phone FILE`, `--out`. New: `--python` (the interpreter; `$CAPRI_PYTHON`,
then `python3`) and `--prompts FILE` (`{"id", "prompt"}` lines someone else rendered; with it and
`--no-reference-run` and `--call-token`, Python is never started).

- The call token is `--call-token`, else the first of `CALL_OPENERS` found in the template source.
- Stop strings are `run::STOP_STRINGS` and the tokenizer's end-of-sequence token.
- Each engine's rows are kept in `<out>/<name>.jsonl`, one per line with its `key`, appended and
  flushed as each lands. A row is reused when its key is `run::key` of today's prompt and settings.
  The key is versioned: Python capri's caches are never reused.
- The report is `report::build` with `settings` filled in as the Python capri fills it.
- `.pte` files and driving a phone are not ported yet: refuse them with a message that says so.

## Checking it against Python

| Command | What it shows |
|---|---|
| `tools/py_prompts.py --reference R --suite all --limit 40 > prompts.jsonl` | The prompts the Python capri renders. |
| `tools/gen.py row` then `tools/diff.py eval` | `run::row` and `run::decision_p` against `cli.run_engine`. |
| `tools/compare_rows.py PY.jsonl RS.jsonl` | Two engines' rows: same decision, same reply, same token count, largest p(call) gap. |

Greedy decoding is not bit-stable across llama.cpp versions or kernels, so two builds of the same
engine can differ on a few rows. `compare_rows.py` prints every row that differs; the bar is the
same decision on every row, and each differing reply explained.
