# Tool decision report

Greedy decoding, one turn, no tool is run. Each suite's rows: `search` 40 (needs_tool 19, no_tool 14, no_target 7).

## search

- **LFM2.5-1.2B-Instruct-Q4_K_M.gguf lost 0 of 1 calls against its source** (0 on rows that need a tool), gained 2 (0 on rows that do not), and switched tool on 0. Same decision on 38 of 40 rows. Mean p(call) on the reference's calling rows: 0.484 reference, 0.634 file.

| Metric | reference | LFM2.5-1.2B-Instruct-Q4_K_M.gguf |
|---|---|---|
| Called when needed | 0/19 | 1/19 |
| Called when not needed | 0/14 | 0/14 |
| Called, either fine | 1/7 | 2/7 |
| Wrong tool | n/a | 0/1 |
| Bad arguments | 0/1 | 0/3 |
| Claimed use, no call | 0/40 | 0/40 |
| Malformed call | 0/40 | 0/40 |
| Hit token limit | 0/40 | 0/40 |
| Correct without a call | 10/29 | 7/28 |
| Mean p(call), needed | 0.061 | 0.101 |
| Mean p(call), not needed | 0.04 | 0.055 |
| Median s | 5.02 | 1.66 |

LFM2.5-1.2B-Instruct-Q4_K_M.gguf, calls gained:

- `no_target` Who was the screenwriter for Hell of the Living Dead?
- `needs_tool` The longest winning streak in the last season of the Premier League consisted of how many matches?

## Per tool

Needed: called that tool, of the rows that need it (a row that accepts several tools counts for the one it called). Near miss: called anything, of the paired rows that need nothing. Unasked: calls to it on rows that wanted another tool or none.

| Tool | reference: needed | reference: near miss | reference: unasked | LFM2.5-1.2B-Instruct-Q4_K_M.gguf: needed | LFM2.5-1.2B-Instruct-Q4_K_M.gguf: near miss | LFM2.5-1.2B-Instruct-Q4_K_M.gguf: unasked |
|---|---|---|---|---|---|---|
| web_search | 0/19 | 0/14 | 0 | 1/19 | 0/14 | 0 |

p(call) is the probability of the call-opening token at the first reply token after any think block. Bad arguments: a call whose arguments fail the tool's JSON schema (unknown argument names included) or miss what the case requires. Correct is graded only on replies that answered without a call.
