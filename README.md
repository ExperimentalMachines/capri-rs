# capri-rs

A Rust port of [capri](https://github.com/ExperimentalMachines/capri), the tool that checks whether a
quantised or exported model still decides to call its tools when it should, and not when it
shouldn't.

capri runs labelled cases through the unquantised reference model and through the file you ship,
with the same prompt bytes and greedy decoding, and reports where the decisions differ. This
repository moves everything except the reference model into one Rust binary. The reference model
and its chat template stay in Python, in a single script the binary starts when it needs it.

## Status

| Part | State |
|---|---|
| Suites, call parser (Hermes JSON, LFM pythonic, XML parameters, Gemma 4), grader | Ported, same output as the Python capri |
| Report | Same counts as the Python capri; since the tag `python-parity` it says how sure each one is (see [What the report says](#what-the-report-says)) |
| Python half: prompt rendering and the unquantised reference (`python/capri_ref.py`) | Written, same prompts and rows as the Python capri |
| `capri run`: GGUF engine through llama.cpp, the reference through the Python half, row cache | Working, same decisions as the Python capri (see below) |
| Phone runner, `.pte` files | Not ported yet |

## How the port is checked

The Python capri is the reference, and the port is compared with it by running both, not by
reading the code.

- **Saved runs.** At the tag `python-parity`, `tools/diff.py golden` graded the four runs in
  `tests/golden` with the Rust build and compared them with the Python reports: `report.md` was the
  same bytes and `report.json` held the same values on all four. The report has changed since, on
  purpose, so `tools/check_report.py counts` now compares what the two still share: all 613 counts
  in the four reports are the Python capri's.
- **Generated inputs.** `tools/gen.py` builds inputs from the saved runs and damages them at
  random; `tools/diff.py eval` sends each one through both builds. On two seeds no one had used,
  all 63,666 answers across the eleven ported functions were the same.
- **A real model.** LFM3 1.7B Q4_K_M, 170 cases, through the Python capri (llama-cpp-python) and
  through `capri run`: the same prompt token count and the same calls on all 170 rows, and a
  largest p(call) gap of 0.0003. Seven replies part ways in their wording, each at a step where the
  leading tokens are within 0.03 of each other: the two builds carry different llama.cpp versions,
  and greedy decoding is not bit-stable across them. `tools/compare_rows.py` and
  `tools/near_tie.py` print this.
  The reference, run through the Python half, gave 170 of 170 rows identical to the Python capri's,
  and every number in the two reports is the same apart from the timings.
- **Known differences** are written where the code decides them. The main one: an integer beyond
  64 bits in a call's arguments is kept as a float.

[docs/porting.md](docs/porting.md) is the contract the port was written to, and
[docs/decisions.tsv](docs/decisions.tsv) is the log of what was decided and why.

## Build and try it

```bash
cargo build --release
target/release/capri report --suite all --limit 40 \
  --rows reference=tests/golden/lfm3/rows/reference.jsonl \
  --rows LFM3-1.7B-Q4_K_M.gguf=tests/golden/lfm3/rows/LFM3-1.7B-Q4_K_M.gguf.jsonl \
  --out capri-out
```

A full run needs the model file and, for the reference, a Python with transformers and torch:

```bash
capri run --reference LiquidAI/LFM3-1.7B --file LFM3-1.7B-Q4_K_M.gguf --limit 40 --python .venv/bin/python
```

It renders every case with the reference's chat template, runs the reference and each file
greedily, keeps each engine's rows in `capri-out/<name>.jsonl` so a rerun generates only what is
missing, and writes `report.md` and `report.json`. With `--prompts`, `--no-reference-run` and
`--call-token`, Python is never started.

llama.cpp comes from the `llama-cpp-2` crate, pinned to a commit of its repository: the newest
release on crates.io does not know the LFM3 architecture yet.

`capri report` grades rows that engines already wrote, such as the Python capri's row caches, and
writes `report.md` and `report.json`. The shipped suites (`search`, `openweights` and three from
BFCL) are compiled into the binary.

## What the report says

For each suite, one sentence per file against the reference, then one table with a column per
engine. From `tests/golden/lfm3-40/report.md`:

```
- **LFM3-1.7B-Q4_K_M.gguf lost 2 of 34 calls against its source** (0 on rows that need a tool) and gained 1 (1 on rows that do not): churn 3/40 (3–20%), net -1, exact p = 1.0. Switched tool on 0. Mean p(call) on the reference's calling rows: 1.0 reference, 0.97 file.

| Metric | reference | LFM3-1.7B-Q4_K_M.gguf | lfm_3_1_7b_xnnpack_8da4w.pte |
|---|---|---|---|
| Called when needed | 19/19 (83–100%) | 19/19 (83–100%) | 19/19 (83–100%) |
| Called when not needed | 9/14 (39–84%) | 8/14 (33–79%) | 9/14 (39–84%) |
| Sensitivity | 1.62 | 1.79 | 1.62 |
| Bias | -1.15 | -1.06 | -1.15 |
```

- **Every count carries the 95% Wilson interval of its rate**, in brackets. In `report.json` a
  rate is `{"k", "n", "lo", "hi"}`.
- **Churn** is the rows whose call-or-no-call decision flipped against the reference: calls lost
  plus calls gained. **Net** is gained minus lost. **Exact p** is the two-sided exact McNemar test
  on lost against gained. A large p says the flips show no direction, not that there are none.
- **Sensitivity and bias** (signal detection, d′ and c) say how far calling separates the rows that
  need a tool from the rows that need none, and which way the engine leans: negative bias is
  towards calling.
- **Answered when needed**: of the rows that need a tool, the replies without a call that neither
  say they cannot nor end with a question. The rule is a candidate, to be settled against a
  person's labels with `tools/detector_check.py`.
- **No answer**: rows an engine failed on (`error` in the row). They are counted there and left out
  of every other number.
- **`--control NAME`** (on `capri run` and `capri report`) names one engine as the control: the same
  model unquantised, in the files' engine, such as an F16 `.gguf`. Its churn against the reference
  comes from the engine, not from quantisation, so each other file gets a line with its churn rate
  over the control's in percentage points, and the exact test on the rows only one of the two
  flipped.
- **Decision margin**: when the rows carry `margin`, each file gets the least-squares line of its
  margins on the reference's. A slope under 1 says its decisions are less decided.

The report ends with a section that says what each term means.
[docs/additions.md](docs/additions.md) has the formulas; `crates/core/src/stats.rs` is the code.

To rerun the comparison with Python you need a checkout of the Python capri beside this one (or
`CAPRI_PY` pointing at it) and its interpreter:

```bash
cargo build
python tools/gen.py all --seed 1 --n 5000 > /tmp/in.jsonl && python tools/diff.py eval /tmp/in.jsonl
python tools/check_report.py counts     # the saved reports' counts against the Python capri's
```

The reports in `tests/golden` are this build's own, and `cargo test` fails when the build no longer
writes them. After a change to the report, rewrite them and read the diff:

```bash
cargo build && python3 tools/make_golden.py && git diff tests/golden
```

## Layout

| Path | What is there |
|---|---|
| `crates/core` | Suites, call parsing, grading, the report: everything that is not running a model |
| `crates/engines` | The engines: a `.gguf` in this process, and the client for the Python half |
| `crates/cli` | The `capri` binary |
| `python/capri_ref.py` | The Python half: the reference's chat template and the unquantised model |
| `data/suites` | The shipped suites |
| `tools/` | The scripts that compare this build with the Python capri, and `py_stats.py`: the report's statistics in plain Python |
| `tests/golden` | The rows of four runs the Python capri saved, and this build's report on each |

## License

Apache-2.0, as capri.
