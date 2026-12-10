# Beyond the Python capri: what the report adds

Up to the tag `python-parity` this build writes the Python capri's report byte for byte. From here
the report changes, on purpose, in the ways below. Each comes from the methodology review: compare
decisions row by row, say how sure a rate is, and separate what the engine did from what
quantisation did. `tools/diff.py eval` still compares everything the two builds share: where Rust
answers with more keys than Python, the keys Python has must be equal.

## Rows (owner: the engines work)

| Field | Meaning |
|---|---|
| `margin` | At the decision step (the step `decision_p` picks), the call token's logit minus the largest other logit. Positive exactly when the call token was chosen. Null when the engine has no call token or the reply never reached a decision step. |
| `decision_piece` | The token chosen at that step, decoded. |
| `error` | Set when the engine could not answer this case (prompt longer than the context, the engine failed). Such a row has no calls and an empty reply, and the run goes on. |

`Generation` gains `call_margin`: one value per step, as `p_call` has. `run::row` picks the
decision step for both. An engine describes itself (`Engine::describe`): name and version of the
library, the llama.cpp or torch build, device, dtype, context length. The descriptions go to
`settings.engines` in the report, and the description is part of the cache key, so rows from
another engine version are generated again, never reused. The key's version goes up.

## Rates (owner: the report work)

Every rate in the summary is a `Rate`: `{"k", "n", "lo", "hi"}`, with the 95% Wilson interval
(z = 1.959963984540054) as fractions rounded to three places, null when n is 0. The Markdown
prints `74/75 (93–100%)`, or `n/a`.

- Rows with `error` are left out of every rate and counted in a new one, `errors` (of all rows).
  They are left out of the means, the medians and the per-tool counts too, and of a diff when
  either side has the error: a diff's `rows` is the rows compared. In a row's flags `error` is the
  reason or null, not a yes or no, so the flags merged into the row keep it.
- `asked`: no call, and the reply ends with a question mark (`?` or `？`) once trailing whitespace
  is off. `answered`: no call, not `abstained`, not `asked`, and no `error`. New rate `answered_when_needed`: of the
  rows that need a tool, those that answered. A candidate rule, to be settled by
  `tools/detector_check.py` on a person's labels.
- `sensitivity` and `bias` (signal detection), when a suite has rows that need a tool and rows that
  need none: with H = (hits + 0.5) / (needs + 1) and F = (false alarms + 0.5) / (no-tool + 1),
  sensitivity = Z(H) − Z(F) and bias = −(Z(H) + Z(F)) / 2, Z the inverse normal CDF, both rounded to
  two places. Negative bias leans towards calling.

## Against the reference

`Diff` gains, for each file:

- `flips`: rows whose call-or-no-call decision differs from the reference's, as a `Rate`. Its `k`
  is `churn`; the Markdown prints the two as one number, `churn 3/40 (3–20%)`.
- `churn` = lost + gained, `net` = gained − lost, and `p_exact`: the exact two-sided McNemar test on
  lost against gained, min(1, 2 · Σ_{i ≤ min(lost, gained)} C(n, i) / 2ⁿ) with n = lost + gained, 1
  when n is 0, rounded to four places.
- `margin_fit`: least squares of the file's `margin` on the reference's over the rows where both
  have one: `{"slope", "offset", "n"}`, rounded to three places, null under 3 rows or when the
  reference's margins are all one value. A slope under 1 says the file's decisions are less
  decided; an offset says it leans.

`capri run --control NAME` and `capri report --control NAME` name one engine as the control: the
same model unquantised, in the same engine as the files (an F16 `.gguf`). For every other file the
diff then carries `control`: the control's `name` and `flips`, `excess` = the file's flip rate minus
the control's in points (one decimal), and `p_exact`, the same exact test on the rows where exactly
one of the two flipped, with the two counts it is made of: `file_only` and `control_only`. The
Markdown states the quantisation effect as the excess over the control. A name that is no engine,
or `reference`, or a control without a reference, is refused before anything runs.

`tools/py_stats.py` holds these formulas in Python, for expected values in tests.

## Reports and tests

`tests/golden/<run>` keeps the rows; its report files are this build's own, rewritten by
`cargo build && tools/make_golden.py` and reviewed in the diff. `cargo test` runs `capri report` on
each run and fails when the report is not the saved one. The comparison with the Python capri's
reports stays runnable at the tag `python-parity`, and `tools/check_report.py counts` holds every
count the two builds still share to the Python report of that tag. `tools/diff.py eval` no longer
compares `markdown`: the report's shape is not shared.
