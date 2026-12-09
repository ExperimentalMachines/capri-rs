# Tool decision report

Greedy decoding, one turn, no tool is run. Each suite's rows: `search` 40 (needs_tool 19, no_tool 14, no_target 7).

## search

- **LFM3-1.7B-Q4_K_M.gguf lost 2 of 34 calls against its source** (0 on rows that need a tool), gained 1 (1 on rows that do not), and switched tool on 0. Same decision on 37 of 40 rows. Mean p(call) on the reference's calling rows: 1.0 reference, 0.97 file.
- **lfm_3_1_7b_xnnpack_8da4w.pte lost 0 of 34 calls against its source** (0 on rows that need a tool), gained 1 (0 on rows that do not), and switched tool on 0. Same decision on 39 of 40 rows. Mean p(call) on the reference's calling rows: 1.0 reference, 0.999 file.

| Metric | reference | LFM3-1.7B-Q4_K_M.gguf | lfm_3_1_7b_xnnpack_8da4w.pte |
|---|---|---|---|
| Called when needed | 19/19 | 19/19 | 19/19 |
| Called when not needed | 9/14 | 8/14 | 9/14 |
| Called, either fine | 6/7 | 6/7 | 7/7 |
| Wrong tool | 0/19 | 0/19 | 0/19 |
| Bad arguments | 0/34 | 0/33 | 0/35 |
| Claimed use, no call | 0/40 | 0/40 | 0/40 |
| Malformed call | 0/40 | 0/40 | 0/40 |
| Hit token limit | 1/40 | 2/40 | 0/40 |
| Correct without a call | 5/5 | 4/6 | 4/5 |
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

p(call) is the probability of the call-opening token at the first reply token after any think block. Bad arguments: a call whose arguments fail the tool's JSON schema (unknown argument names included) or miss what the case requires. Correct is graded only on replies that answered without a call.
