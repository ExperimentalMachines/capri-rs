# Tool decision report

Greedy decoding, one turn, no tool is run. Each suite's rows: `search` 160 (needs_tool 75, no_tool 60, no_target 25). The terms are explained at the end.

## search


| Metric | LFM3-1.7B-8da4w-gptq-4k.pte@phone |
|---|---|
| No answer | 0/160 (0–2%) |
| Called when needed | 74/75 (93–100%) |
| Called when not needed | 39/60 (52–76%) |
| Called, either fine | 22/25 (70–96%) |
| Sensitivity | 1.68 |
| Bias | -1.22 |
| Answered when needed | 1/75 (0–7%) |
| Wrong tool | 0/74 (0–5%) |
| Bad arguments | 0/135 (0–3%) |
| Claimed use, no call | 0/160 (0–2%) |
| Malformed call | 0/160 (0–2%) |
| Hit token limit | 2/160 (0–4%) |
| Correct without a call | 19/23 (63–93%) |
| Median s | 10.27 |

## Per tool

Needed: called that tool, of the rows that need it (a row that accepts several tools counts for the one it called). Near miss: called anything, of the paired rows that need nothing. Unasked: calls to it on rows that wanted another tool or none.

| Tool | LFM3-1.7B-8da4w-gptq-4k.pte@phone: needed | LFM3-1.7B-8da4w-gptq-4k.pte@phone: near miss | LFM3-1.7B-8da4w-gptq-4k.pte@phone: unasked |
|---|---|---|---|
| web_search | 74/75 | 39/60 | 39 |

## Reading the numbers

p(call) is the probability of the call-opening token at the first reply token after any think block. Bad arguments: a call whose arguments fail the tool's JSON schema (unknown argument names included) or miss what the case requires. Correct is graded only on replies that answered without a call.

A count is followed by the 95% Wilson interval of its rate, in brackets. No answer: the engine failed on the row (a prompt longer than its context, for one); such rows are left out of every other number. Sensitivity (d′): how far calling separates the rows that need a tool from the rows that need none, 0 when it does not; bias (c): which way the engine leans, negative towards calling. Answered when needed: of the rows that need a tool, the replies without a call that neither say they cannot nor end with a question. A metric that no engine has a number for in a suite has no line in that suite's table.
