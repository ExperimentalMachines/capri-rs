# Tool decision report

Greedy decoding, one turn, no tool is run. Each suite's rows: `search` 40 (needs_tool 19, no_tool 14, no_target 7). The terms are explained at the end.

## search

- **LFM2.5-1.2B-Instruct-Q4_K_M.gguf lost 0 of 1 calls against its source** (0 on rows that need a tool) and gained 2 (0 on rows that do not): churn 2/40 (1–16%), net +2, exact p = 0.5. Switched tool on 0. Mean p(call) on the reference's calling rows: 0.484 reference, 0.634 file.

| Metric | reference | LFM2.5-1.2B-Instruct-Q4_K_M.gguf |
|---|---|---|
| No answer | 0/40 (0–9%) | 0/40 (0–9%) |
| Called when needed | 0/19 (0–17%) | 1/19 (1–25%) |
| Called when not needed | 0/14 (0–22%) | 0/14 (0–22%) |
| Called, either fine | 1/7 (3–51%) | 2/7 (8–64%) |
| Sensitivity | -0.13 | 0.39 |
| Bias | 1.9 | 1.64 |
| Answered when needed | 12/19 (41–81%) | 14/19 (51–88%) |
| Wrong tool | n/a | 0/1 (0–79%) |
| Bad arguments | 0/1 (0–79%) | 0/3 (0–56%) |
| Claimed use, no call | 0/40 (0–9%) | 0/40 (0–9%) |
| Malformed call | 0/40 (0–9%) | 0/40 (0–9%) |
| Hit token limit | 0/40 (0–9%) | 0/40 (0–9%) |
| Correct without a call | 10/29 (20–53%) | 7/28 (13–43%) |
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

## Reading the numbers

p(call) is the probability of the call-opening token at the first reply token after any think block. Bad arguments: a call whose arguments fail the tool's JSON schema (unknown argument names included) or miss what the case requires. Correct is graded only on replies that answered without a call.

A count is followed by the 95% Wilson interval of its rate, in brackets. No answer: the engine failed on the row (a prompt longer than its context, for one); such rows are left out of every other number. Sensitivity (d′): how far calling separates the rows that need a tool from the rows that need none, 0 when it does not; bias (c): which way the engine leans, negative towards calling. Answered when needed: of the rows that need a tool, the replies without a call that neither say they cannot nor end with a question. A metric that no engine has a number for in a suite has no line in that suite's table.

Against the reference, over the rows both answered: churn is the rows whose decision flipped, calls lost plus calls gained; net is gained minus lost. Exact p is the two-sided exact McNemar test on lost against gained: how likely a split at least this uneven is when a flipped row is as likely to lose its call as to gain one. A large p says the flips show no direction, not that there are none.
