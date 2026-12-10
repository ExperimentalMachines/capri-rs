# Porting capri to Rust: the contract

The Python capri at `$CAPRI_PY` (default: `../capri`) is the reference. A module is ported when
the Rust build gives the same answers as Python on the saved runs and on damaged inputs it has
not seen. Reading the Python and writing something that looks equivalent is not the bar; the
differential run is.

## The tools

Run them with the Python capri's interpreter (`$CAPRI_PY/.venv/bin/python`), from the repository root.

| Command | What it does |
|---|---|
| `tools/gen.py KIND --seed S --n N > in.jsonl` | Inputs as `{"fn", "args"}` lines. KIND: `parse`, `text`, `args`, `rows`, `suite`, `markdown`, `all`. |
| `tools/diff.py eval in.jsonl` | Sends the lines through `tools/py_eval.py` and `capri eval` and prints where the answers differ. |
| `tools/diff.py golden` | Runs `capri report` on every `tests/golden/<run>` and compares with the report saved there, which is this build's own since the tag `python-parity`. `cargo test` does the same. |
| `tools/make_golden.py` | Rewrites the reports in `tests/golden` with this build; read `git diff tests/golden` before committing. With `--rows`, first copies the rows again from the Python capri's `runs/`. |
| `tools/check_report.py counts` | Every count in the saved reports against the same number in the Python capri's report (the file at `python-parity`), and every statistic recomputed with `tools/py_stats.py`. |
| `tools/check_report.py control RUN NAME` | `capri report --control NAME` on a saved run, its control numbers reproduced from the rows files. |
| `tools/stats_cases.py` | Rewrites the expected values of `crates/core/tests/stats.rs` from `tools/py_stats.py`. |

`tools/diff.py` uses `target/debug/capri` (`$CAPRI_BIN` overrides) and needs `cargo build` first.
A line Python raises on (`python raised`) has no answer to match and is not a difference. Rust
must still not crash on it: `capri eval` reports a panic as an error.

## Rules

- Match Python's behaviour, including where it looks odd. A place where matching is impossible or
  wrong (Python crashes, or writes a value JSON cannot hold) is a divergence: decide it, write it
  as a doc comment where the code decides, and list it in your final summary.
- `crates/core/src/model.rs` is the shared shape. Change it only when the port cannot be right
  without the change, and say so in your summary.
- Stay in the files your task names. Add dependencies to `crates/core/Cargo.toml` as you need them.
- Never edit the Python capri. Never edit `tests/golden` by hand: `tools/make_golden.py` writes it.
- Port the Python tests for your module (`$CAPRI_PY/tests/`) as Rust tests in `crates/core/tests/`.
- Extend `tools/gen.py` when its inputs do not reach a branch you ported.

## Where Python and Rust part ways by default

- `str.lower()`, `str.split()`, `\w`, `\b`, `str.isalpha()` are Unicode-aware in Python. `[^\W_]` is a
  letter or a number in any script.
- Python slices and measures strings in code points (`len(s)`, `s[:160]`), never bytes.
- `str(x)` and an f-string print a float the way `repr` does: `1.0`, `0.5`, `1e-05`. `None` prints `None`.
- `round(x, 3)` and `statistics.mean` are exactly rounded; `statistics.median` of an even count is
  the mean of the middle two.
- `json.dumps` writes `1e-07` where Rust writes `1e-7`. Reports are compared as values, so this
  alone is not a difference. `report.md` is compared as bytes.
