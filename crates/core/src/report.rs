//! The report: the numbers per suite and engine, and the Markdown that prints them.
use crate::grade;
use crate::model::{Call, Case, Diff, Label, MeanOrNa, Report, Row, RowRef, Rows, Summary, SuiteInfo, ToolStats};
use crate::parse;
use crate::suites::{nonblank_lines, py_float, py_strip, truthy};
use indexmap::IndexMap;
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// Assemble the report as `capri/cli.py` does: suites and engines in the order given.
pub fn build(by_suite: &IndexMap<String, Vec<Case>>, results: &IndexMap<String, Rows>) -> Report {
    let questions: Vec<Case> = by_suite.values().flatten().cloned().collect();
    Report {
        suites: by_suite
            .iter()
            .map(|(s, cases)| {
                let label_counts = Label::ALL.iter().map(|l| (l.as_str().to_string(), cases.iter().filter(|q| q.label == *l).count())).collect();
                (s.clone(), SuiteInfo { rows: cases.len(), label_counts })
            })
            .collect(),
        settings: Map::new(),
        summary: by_suite
            .iter()
            .map(|(s, cases)| (s.clone(), results.iter().map(|(n, r)| (n.clone(), grade::summarize(cases, r))).collect()))
            .collect(),
        diff: match results.get("reference") {
            Some(reference) => by_suite
                .iter()
                .map(|(s, cases)| {
                    (s.clone(), results.iter().filter(|(n, _)| n.as_str() != "reference").map(|(n, r)| (n.clone(), grade::diff(cases, reference, r))).collect())
                })
                .collect(),
            None => IndexMap::new(),
        },
        per_tool: results.iter().map(|(n, r)| (n.clone(), grade::per_tool(&questions, r))).collect(),
        rows_by_engine: results
            .iter()
            .map(|(n, r)| {
                let rows = questions
                    .iter()
                    .map(|q| {
                        let row = &r[&q.id];
                        let mut merged = serde_json::to_value(row).expect("a row is JSON");
                        let flags = serde_json::to_value(grade::grade_row(q, row)).expect("flags are JSON");
                        merged.as_object_mut().unwrap().extend(flags.as_object().unwrap().clone());
                        merged
                    })
                    .collect();
                (n.clone(), rows)
            })
            .collect(),
    }
}

/// A title, and the cell under it as Python's `str()` prints it.
type Column<T> = (&'static str, fn(&T) -> String);

/// The rows of the summary table.
const SUMMARY_COLUMNS: [Column<Summary>; 12] = [
    ("Called when needed", |s| s.called_when_needed.clone()),
    ("Called when not needed", |s| s.called_when_not_needed.clone()),
    ("Called, either fine", |s| s.called_either_fine.clone()),
    ("Wrong tool", |s| s.wrong_tool.clone()),
    ("Bad arguments", |s| s.bad_arguments.clone()),
    ("Claimed use, no call", |s| s.claimed_use_without_calling.clone()),
    ("Malformed call", |s| s.malformed_calls.clone()),
    ("Hit token limit", |s| s.hit_token_limit.clone()),
    ("Correct without a call", |s| s.correct_without_call.clone()),
    ("Mean p(call), needed", |s| s.mean_p_call_needs_tool.map_or("None".into(), py_float)),
    ("Mean p(call), not needed", |s| s.mean_p_call_no_tool.map_or("None".into(), py_float)),
    ("Median s", |s| py_float(s.median_seconds)),
];

/// The columns each engine has in the per-tool table.
const PER_TOOL: [Column<ToolStats>; 3] = [
    ("needed", |t| t.called_when_needed.clone()),
    ("near miss", |t| t.near_miss_called_anything.clone()),
    ("unasked", |t| t.called_unasked.to_string()),
];

/// The kinds of row a diff lists, as the Markdown names them.
const LISTED: [Listed; 3] = [("lost", |d| &d.lost_rows), ("gained", |d| &d.gained_rows), ("changed tool", |d| &d.changed_tool_rows)];
type Listed = (&'static str, fn(&Diff) -> &[RowRef]);

fn table(header: Vec<String>, rows: Vec<Vec<String>>) -> Vec<String> {
    let line = |cells: &[String]| format!("| {} |", cells.join(" | "));
    let mut out = vec![line(&header), format!("|---|{}", "---|".repeat(header.len() - 1))];
    out.extend(rows.iter().map(|r| line(r)));
    out
}

fn mean(m: &MeanOrNa) -> String {
    match m {
        MeanOrNa::Mean(x) => py_float(*x),
        MeanOrNa::Na(s) => s.clone(),
    }
}

/// The report as Markdown, byte for byte what `capri.grade.markdown` writes.
///
/// One divergence: `Summary` and `MeanOrNa` hold floats, so a whole number prints as `3.0`.
/// Python prints `3` when the number was an int, which happens to `median_seconds` when every
/// row's `seconds` is an int.
pub fn markdown(report: &Report) -> String {
    let suites: Vec<String> = report
        .suites
        .iter()
        .map(|(s, n)| {
            let counts: Vec<String> = n.label_counts.iter().filter(|(_, v)| **v != 0).map(|(k, v)| format!("{k} {v}")).collect();
            format!("`{s}` {} ({})", n.rows, counts.join(", "))
        })
        .collect();
    let mut out = vec![
        "# Tool decision report".to_string(),
        String::new(),
        format!("Greedy decoding, one turn, no tool is run. Each suite's rows: {}.", suites.join("; ")),
        String::new(),
    ];
    let no_diff = IndexMap::new();
    for (suite, by_engine) in &report.summary {
        let diffs = report.diff.get(suite).unwrap_or(&no_diff);
        out.extend([format!("## {suite}"), String::new()]);
        for (name, d) in diffs {
            out.push(format!(
                "- **{name} lost {} of {} calls against its source** ({} on rows that need a tool), gained {} ({} on rows that do not), \
                 and switched tool on {}. Same decision on {} of {} rows. Mean p(call) on the reference's calling rows: {} reference, {} file.",
                d.lost,
                d.reference_calls,
                d.lost_needs_tool,
                d.gained,
                d.gained_no_tool,
                d.changed_tool,
                d.agree,
                d.rows,
                mean(&d.mean_p_call_on_reference_calls.reference),
                mean(&d.mean_p_call_on_reference_calls.file),
            ));
            if !d.prompt_token_count_differs.is_empty() {
                out.push(format!(
                    "  - Prompt tokenised differently from the reference on {} rows; check the tokenizer before reading the diff.",
                    d.prompt_token_count_differs.len()
                ));
            }
        }
        // One column per engine, so reference, file on the laptop and file on the phone sit side by side.
        let header = std::iter::once("Metric".to_string()).chain(by_engine.keys().cloned()).collect();
        let rows = SUMMARY_COLUMNS.iter().map(|(title, cell)| std::iter::once(title.to_string()).chain(by_engine.values().map(cell)).collect()).collect();
        out.push(String::new());
        out.extend(table(header, rows));
        out.push(String::new());
        for (name, d) in diffs {
            for (kind, rows) in LISTED {
                if !rows(d).is_empty() {
                    out.extend([format!("{name}, calls {kind}:"), String::new()]);
                    out.extend(rows(d).iter().map(|r| format!("- `{}` {}", r.label.as_str(), r.question.chars().take(160).collect::<String>())));
                    out.push(String::new());
                }
            }
        }
    }
    let tools = &report.per_tool;
    if tools.values().any(|t| !t.is_empty()) {
        let names: BTreeSet<&String> = tools.values().flat_map(IndexMap::keys).collect();
        out.extend([
            "## Per tool".to_string(),
            String::new(),
            "Needed: called that tool, of the rows that need it (a row that accepts several tools counts for the one it called). \
             Near miss: called anything, of the paired rows that need nothing. Unasked: calls to it on rows that wanted another tool or none."
                .to_string(),
            String::new(),
        ]);
        let header = std::iter::once("Tool".to_string()).chain(tools.keys().flat_map(|e| PER_TOOL.iter().map(move |(c, _)| format!("{e}: {c}")))).collect();
        let rows = names
            .into_iter()
            .map(|n| {
                let cells = tools.values().flat_map(|t| PER_TOOL.iter().map(move |(_, cell)| t.get(n).map_or(String::new(), cell)));
                std::iter::once(n.clone()).chain(cells).collect()
            })
            .collect();
        out.extend(table(header, rows));
        out.push(String::new());
    }
    out.push(
        "p(call) is the probability of the call-opening token at the first reply token after any think block. \
         Bad arguments: a call whose arguments fail the tool's JSON schema (unknown argument names included) or \
         miss what the case requires. Correct is graded only on replies that answered without a call."
            .to_string(),
    );
    out.join("\n") + "\n"
}

/// The phone runner's lines as engine rows. Calls are parsed from the raw stream with the laptop's
/// parsers; the app's own parsed calls stand in only when the stream carries no call markup.
/// Port of `capri.cli.phone_rows`.
///
/// `Err` carries the message Python exits with when cases have no phone row, or says what Python
/// raised on. `Row` is typed where Python's row is a dict: a phone line whose `prompt_tokens` is
/// not a whole number, whose `seconds` is not a number, whose `app_calls` is not a list, or whose
/// app call has a name that is not text is an `Err` here and passes through in Python.
pub fn phone_rows(path: &Path, questions: &[Case]) -> Result<Rows, String> {
    let wrong = |what: &str| format!("{}: {what}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| wrong(&e.to_string()))?;
    let mut have: HashMap<String, Map<String, Value>> = HashMap::new();
    for line in nonblank_lines(&text) {
        let r: Map<String, Value> = serde_json::from_str(line).map_err(|e| wrong(&e.to_string()))?;
        match r.get("id") {
            Some(Value::String(id)) => have.insert(id.clone(), r),
            // No case has such an id, so the line answers none.
            Some(_) => None,
            None => return Err(wrong("a line has no id")),
        };
    }
    let missing: Vec<&str> = questions.iter().map(|q| q.id.as_str()).filter(|id| !have.contains_key(*id)).collect();
    if let Some(first) = missing.first() {
        return Err(wrong(&format!("{} cases have no phone row (first: {first}); run the phone again, it resumes", missing.len())));
    }
    let mut rows = Rows::new();
    for q in questions {
        let r = &have[&q.id];
        let wrong = |what: &str| wrong(&format!("row {}: {what}", q.id));
        let text = match r.get("raw").filter(|raw| truthy(raw)).or(r.get("content")) {
            Some(Value::String(text)) => text.clone(),
            None => String::new(),
            Some(_) => return Err(wrong("raw and content must be text")),
        };
        let reply = py_strip(text.rsplit("</think>").next().unwrap_or_default()).to_string();
        let mut calls = parse::parse_calls(&reply);
        if calls.is_empty() && !parse::started(&reply) {
            calls = match r.get("app_calls") {
                None => vec![],
                Some(Value::Array(app_calls)) => app_calls.iter().map(app_call).collect::<Option<_>>().ok_or_else(|| wrong("an app call needs a name and arguments"))?,
                Some(_) => return Err(wrong("app_calls must be a list")),
            };
        }
        let number = |key: &str| r.get(key).cloned().unwrap_or(json!(0));
        let mut extra = Map::new();
        extra.insert("raw".into(), json!(text));
        extra.insert("new_tokens".into(), number("new_tokens"));
        // The phone runner writes why a case failed; a row without a failure keeps the null it wrote.
        let error = r.get("error").and_then(Value::as_str).map(str::to_string);
        if error.is_none() {
            extra.insert("error".into(), Value::Null);
        }
        let row = Row {
            id: q.id.clone(),
            started: parse::started(&reply) || !calls.is_empty(),
            calls,
            reply,
            p_call: None,
            truncated: Some(r.get("stop") == Some(&json!("MAX_TOKENS"))),
            prompt_tokens: number("prompt_tokens").as_u64().ok_or_else(|| wrong("prompt_tokens must be a whole number"))?,
            seconds: number("seconds").as_f64().ok_or_else(|| wrong("seconds must be a number"))?,
            margin: None,
            decision_piece: None,
            error,
            extra,
        };
        rows.insert(q.id.clone(), row);
    }
    Ok(rows)
}

/// One of the app's own parsed calls. Its arguments arrive as JSON text; anything that is not
/// the text of a JSON object reads as no arguments.
fn app_call(c: &Value) -> Option<Call> {
    let arguments = c.get("arguments")?.as_str().and_then(|s| serde_json::from_str(s).ok()).unwrap_or_default();
    Some(Call { name: c.get("name")?.as_str()?.to_string(), arguments })
}
