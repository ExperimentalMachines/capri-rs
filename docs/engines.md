# Engines: the contract

`capri run` is the Python capri's `capri` command: render every case once, run it through the
unquantised reference and through each file, grade, report. Rust does all of it except two things
that stay in Python, in one script: rendering prompts with the reference's chat template, and
running the reference with transformers.

## One shape for every engine

An engine takes the prompt text and answers with a `Generation` (`crates/core/src/run.rs`):
`pieces`, `p_call`, `call_margin`, `text`, `stopped`, `prompt_tokens`, `seconds`. `run::row` turns a
case, its prompt and a `Generation` into the row the cache and the report keep. No engine parses calls.

An engine (`capri_engines::Engine`) is made without loading anything and does two things:

- `describe()`: a `run::Description` (`library`, `version`, `build`, `device`, `dtype`, `n_ctx`),
  read without loading the weights and the same before and after they are loaded. It is part of
  every row's key and is written to `settings.engines` in the report.
- `generate(prompt)`: a `Generation`, or a `Failure`. `Failure::Case`: this prompt got no reply (it
  does not fit the context, the reply ran out of context, the library refused it) and the next
  prompt can be asked; the case gets `run::failed`'s row, with `error`, no calls and an empty
  reply. `Failure::Engine`: the model did not load or the engine is gone; the run stops, with the
  rows it has on disk. The model is loaded on the first `generate`.

The engine does what `capri/cli.py` asks of one in `run_engine`:

- tokenise the prompt with no BOS added and special tokens parsed;
- `call_id`: the id of `settings.call_token` when it is one token, else of the first of
  `parse::CALL_OPENERS` that is; `stop_ids`: the ids of the stop strings that are one token;
- decode greedily: at each step record the probability of `call_id` (softmax over the whole
  vocabulary, in float64) and its margin (its logit minus the largest other logit, the difference
  in float64; null when that is not a number), take the arg-max token, stop after a stop token or
  `max_new` tokens;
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
| `{"op": "describe"}` | `{"ok": <Description>}`: transformers and torch versions, the device `auto` comes to, the dtype, the configuration's `max_position_embeddings` or null. Imports torch, loads no weights. |
| `{"op": "generate", "prompt": str, "max_new": int, "call_token": str or null, "stop_strings": [...]}` | `{"ok": <Generation>}` |
| a `generate` the loaded model raised on | `{"error": "<message>", "case": true}`: this case's failure, the next prompt can be asked |
| anything else it cannot do | `{"error": "<message>"}`: the run stops |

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
  flushed as each lands. A row is reused when its key is `run::key` of today's prompt, settings and
  engine description, so another `--n-ctx`, device, dtype or library version generates again.
  The key is versioned: Python capri's caches are never reused. A row with `error` is kept and
  reused like any other; to ask a case again, take its line out of the file.
- A `.gguf` case whose prompt is longer than the context, or whose reply runs out of it, is a row
  with `error`; llama.cpp makes the context a multiple of 256 tokens, and that length is the limit.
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
