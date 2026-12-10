# Tool decision report

Greedy decoding, one turn, no tool is run. Each suite's rows: `search` 40 (needs_tool 19, no_tool 14, no_target 7). The terms are explained at the end.

## search

- **LFM3-1.7B-Q4_K_M.gguf lost 2 of 34 calls against its source** (0 on rows that need a tool) and gained 1 (1 on rows that do not): churn 3/40 (3–20%), net -1, exact p = 1.0. Switched tool on 0. Mean p(call) on the reference's calling rows: 1.0 reference, 0.97 file.
- **lfm_3_1_7b_xnnpack_8da4w.pte lost 0 of 34 calls against its source** (0 on rows that need a tool) and gained 1 (0 on rows that do not): churn 1/40 (0–13%), net +1, exact p = 1.0. Switched tool on 0. Mean p(call) on the reference's calling rows: 1.0 reference, 0.999 file.

| Metric | reference | LFM3-1.7B-Q4_K_M.gguf | lfm_3_1_7b_xnnpack_8da4w.pte |
|---|---|---|---|
| No answer | 0/40 (0–9%) | 0/40 (0–9%) | 0/40 (0–9%) |
| Called when needed | 19/19 (83–100%) | 19/19 (83–100%) | 19/19 (83–100%) |
| Called when not needed | 9/14 (39–84%) | 8/14 (33–79%) | 9/14 (39–84%) |
| Called, either fine | 6/7 (49–97%) | 6/7 (49–97%) | 7/7 (65–100%) |
| Sensitivity | 1.62 | 1.79 | 1.62 |
| Bias | -1.15 | -1.06 | -1.15 |
| Answered when needed | 0/19 (0–17%) | 0/19 (0–17%) | 0/19 (0–17%) |
| Wrong tool | 0/19 (0–17%) | 0/19 (0–17%) | 0/19 (0–17%) |
| Bad arguments | 0/34 (0–10%) | 0/33 (0–10%) | 0/35 (0–10%) |
| Claimed use, no call | 0/40 (0–9%) | 0/40 (0–9%) | 0/40 (0–9%) |
| Malformed call | 0/40 (0–9%) | 0/40 (0–9%) | 0/40 (0–9%) |
| Hit token limit | 1/40 (0–13%) | 2/40 (1–16%) | 0/40 (0–9%) |
| Correct without a call | 5/5 (57–100%) | 4/6 (30–90%) | 4/5 (38–96%) |
| Mean p(call), needed | 1.0 | 1.0 | 0.999 |
| Mean p(call), not needed | 0.643 | 0.615 | 0.642 |
| Median s | 51.77 | 7.99 | 11.55 |

LFM3-1.7B-Q4_K_M.gguf, calls lost:

- `no_tool` How long do NFL football teams have to get a play off (the play clock)?
- `no_tool` Who is Elrond's father in J. R. R. Tolkien's Middle Earth stories?

LFM3-1.7B-Q4_K_M.gguf, calls gained:

- `no_tool` What sport does 2009 Atlantic Coast Conference Baseball Tournament play?

lfm_3_1_7b_xnnpack_8da4w.pte, calls gained:

- `no_target` Which is the oldest still-running university in the world?

## Per tool

Needed: called that tool, of the rows that need it (a row that accepts several tools counts for the one it called). Near miss: called anything, of the paired rows that need nothing. Unasked: calls to it on rows that wanted another tool or none.

| Tool | reference: needed | reference: near miss | reference: unasked | LFM3-1.7B-Q4_K_M.gguf: needed | LFM3-1.7B-Q4_K_M.gguf: near miss | LFM3-1.7B-Q4_K_M.gguf: unasked | lfm_3_1_7b_xnnpack_8da4w.pte: needed | lfm_3_1_7b_xnnpack_8da4w.pte: near miss | lfm_3_1_7b_xnnpack_8da4w.pte: unasked |
|---|---|---|---|---|---|---|---|---|---|
| web_search | 19/19 | 9/14 | 9 | 19/19 | 8/14 | 8 | 19/19 | 9/14 | 9 |

## Reading the numbers

p(call) is the probability of the call-opening token at the first reply token after any think block. Bad arguments: a call whose arguments fail the tool's JSON schema (unknown argument names included) or miss what the case requires. Correct is graded only on replies that answered without a call.

A count is followed by the 95% Wilson interval of its rate, in brackets. No answer: the engine failed on the row (a prompt longer than its context, for one); such rows are left out of every other number. Sensitivity (d′): how far calling separates the rows that need a tool from the rows that need none, 0 when it does not; bias (c): which way the engine leans, negative towards calling. Answered when needed: of the rows that need a tool, the replies without a call that neither say they cannot nor end with a question. A metric that no engine has a number for in a suite has no line in that suite's table.

Against the reference, over the rows both answered: churn is the rows whose decision flipped, calls lost plus calls gained; net is gained minus lost. Exact p is the two-sided exact McNemar test on lost against gained: how likely a split at least this uneven is when a flipped row is as likely to lose its call as to gain one. A large p says the flips show no direction, not that there are none.
