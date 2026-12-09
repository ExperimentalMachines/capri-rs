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
| Suites, call parser (Hermes JSON, LFM pythonic, XML parameters, Gemma 4), grader, report | Ported, same output as the Python capri |
| Python half: prompt rendering and the unquantised reference (`python/capri_ref.py`) | Written, same prompts and rows as the Python capri |
| `capri run`: GGUF engine through llama.cpp, row cache | In progress |
| Phone runner, `.pte` files | Not ported yet |

## How the port is checked

The Python capri is the reference, and the port is compared with it by running both, not by
reading the code.

- **Saved runs.** `tools/diff.py golden` grades the four runs in `tests/golden` with the Rust
  build and compares them with the Python reports: `report.md` is the same bytes and `report.json`
  holds the same values on all four.
- **Generated inputs.** `tools/gen.py` builds inputs from the saved runs and damages them at
  random; `tools/diff.py eval` sends each one through both builds. On two seeds no one had used,
  all 63,666 answers across the eleven ported functions were the same.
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

`capri report` grades rows that engines already wrote, such as the Python capri's row caches, and
writes `report.md` and `report.json`. The shipped suites (`search`, `openweights` and three from
BFCL) are compiled into the binary.

To rerun the comparison with Python you need a checkout of the Python capri beside this one (or
`CAPRI_PY` pointing at it) and its interpreter:

```bash
cargo build
python tools/diff.py golden
python tools/gen.py all --seed 1 --n 5000 > /tmp/in.jsonl && python tools/diff.py eval /tmp/in.jsonl
```

## Layout

| Path | What is there |
|---|---|
| `crates/core` | Suites, call parsing, grading, the report: everything that is not running a model |
| `crates/engines` | The engines: a `.gguf` in this process, and the client for the Python half |
| `crates/cli` | The `capri` binary |
| `python/capri_ref.py` | The Python half: the reference's chat template and the unquantised model |
| `data/suites` | The shipped suites |
| `tools/` | The scripts that compare this build with the Python capri |
| `tests/golden` | The Python capri's reports on its saved runs |

## License

Apache-2.0, as capri.
