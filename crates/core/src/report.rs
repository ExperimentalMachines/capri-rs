//! The report: the numbers per suite and engine, and the Markdown that prints them.
use crate::grade;
use crate::model::{Call, Case, Diff, Label, MeanOrNa, Report, Row, RowRef, Rows, Summary, SuiteInfo, ToolStats};
use crate::parse;
use crate::suites::{nonblank_lines, py_float, py_strip, truthy};
use indexmap::IndexMap;
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// Why `control` cannot be the control of these engines, in the words the command line prints.
pub fn check_control<'a>(control: &str, engines: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
    let engines: Vec<&str> = engines.into_iter().collect();
    if control == "reference" {
        return Err("--control reference: the control is a file in the files' engine (an F16 .gguf), read against the reference like the others".into());
    }
    if !engines.contains(&"reference") {
        return Err(format!("--control {control}: there is no reference to read the control and the files against"));
    }
    if !engines.contains(&control) {
        let files: Vec<&str> = engines.into_iter().filter(|e| *e != "reference").collect();
        return Err(format!("--control {control}: no engine of that name; the engines are {}", files.join(", ")));
    }
    Ok(())
}

/// Assemble the report: suites and engines in the order given. With `control` (the name of one
/// engine, see [`check_control`]), every other file's diff says how it stands against it.
pub fn build(by_suite: &IndexMap<String, Vec<Case>>, results: &IndexMap<String, Rows>, control: Option<&str>) -> Report {
    let questions: Vec<Case> = by_suite.values().flatten().cloned().collect();
    let diff = |cases: &[Case], reference: &Rows, name: &str, rows: &Rows| {
        let against = control.filter(|c| *c != name).and_then(|c| Some((c, results.get(c)?)));
        Diff { control: against.map(|(c, control)| grade::control(cases, reference, c, control, rows)), ..grade::diff(cases, reference, rows) }
    };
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
                .map(|(s, cases)| (s.clone(), results.iter().filter(|(n, _)| n.as_str() != "reference").map(|(n, r)| (n.clone(), diff(cases, reference, n, r))).collect()))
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

/// A title, and the cell under it.
type Column<T> = (&'static str, fn(&T) -> String);

/// A number that may be missing, as the table prints it: Python's `repr` of the float, or `n/a`.
fn number(x: Option<f64>) -> String {
    x.map_or("n/a".into(), py_float)
}

/// The rows of the summary table.
const SUMMARY_COLUMNS: [Column<Summary>; 16] = [
    ("No answer", |s| s.errors.to_string()),
    ("Called when needed", |s| s.called_when_needed.to_string()),
    ("Called when not needed", |s| s.called_when_not_needed.to_string()),
    ("Called, either fine", |s| s.called_either_fine.to_string()),
    ("Sensitivity", |s| number(s.sensitivity)),
    ("Bias", |s| number(s.bias)),
    ("Answered when needed", |s| s.answered_when_needed.to_string()),
    ("Wrong tool", |s| s.wrong_tool.to_string()),
    ("Bad arguments", |s| s.bad_arguments.to_string()),
    ("Claimed use, no call", |s| s.claimed_use_without_calling.to_string()),
    ("Malformed call", |s| s.malformed_calls.to_string()),
    ("Hit token limit", |s| s.hit_token_limit.to_string()),
    ("Correct without a call", |s| s.correct_without_call.to_string()),
    ("Mean p(call), needed", |s| number(s.mean_p_call_needs_tool)),
    ("Mean p(call), not needed", |s| number(s.mean_p_call_no_tool)),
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

/// `+3`, `-1`, or `0`.
fn signed(x: i64) -> String {
    if x == 0 { "0".into() } else { format!("{x:+}") }
}

/// What one file's diff says, as a list item and the items under it.
fn diff_lines(name: &str, d: &Diff, suite_rows: usize, is_control: bool) -> Vec<String> {
    let mut out = vec![format!(
        "- **{name} lost {} of {} calls against its source** ({} on rows that need a tool) and gained {} ({} on rows that do not): \
         churn {}, net {}, exact p = {}. Switched tool on {}. \
         Mean p(call) on the reference's calling rows: {} reference, {} file.",
        d.lost,
        d.reference_calls,
        d.lost_needs_tool,
        d.gained,
        d.gained_no_tool,
        d.flips,
        signed(d.net),
        py_float(d.p_exact),
        d.changed_tool,
        mean(&d.mean_p_call_on_reference_calls.reference),
        mean(&d.mean_p_call_on_reference_calls.file),
    )];
    if is_control {
        out.push("  - This is the control: the same model unquantised, in the files' engine. Its churn is what the engine changes by itself.".into());
    }
    if let Some(c) = &d.control {
        out.push(format!(
            "  - Quantisation effect: {} points of churn over the control `{}`, whose own churn is {}. \
             Only this file flipped on {} rows, only the control on {} (exact p = {}).",
            c.excess.map_or("n/a".into(), |x| format!("{x:+.1}")),
            c.name,
            c.flips,
            c.file_only,
            c.control_only,
            py_float(c.p_exact),
        ));
    }
    if let Some(fit) = &d.margin_fit {
        out.push(format!(
            "  - Decision margin, this file's against the reference's over {} rows: slope {}, offset {}.",
            fit.n,
            py_float(fit.slope),
            py_float(fit.offset)
        ));
    }
    if d.rows < suite_rows {
        out.push(format!("  - {} rows left out: the reference or this file gave no answer.", suite_rows - d.rows));
    }
    if !d.prompt_token_count_differs.is_empty() {
        out.push(format!(
            "  - Prompt tokenised differently from the reference on {} rows; check the tokenizer before reading the diff.",
            d.prompt_token_count_differs.len()
        ));
    }
    out
}

/// What the report's terms mean, for the terms this report uses.
fn notes(report: &Report) -> Vec<String> {
    let diffs = || report.diff.values().flat_map(IndexMap::values);
    let mut out = vec![
        "p(call) is the probability of the call-opening token at the first reply token after any think block. \
         Bad arguments: a call whose arguments fail the tool's JSON schema (unknown argument names included) or \
         miss what the case requires. Correct is graded only on replies that answered without a call."
            .to_string(),
        "A count is followed by the 95% Wilson interval of its rate, in brackets. No answer: the engine failed on the row \
         (a prompt longer than its context, for one); such rows are left out of every other number. \
         Sensitivity (d′): how far calling separates the rows that need a tool from the rows that need none, 0 when it does not; \
         bias (c): which way the engine leans, negative towards calling. \
         Answered when needed: of the rows that need a tool, the replies without a call that neither say they cannot nor end with a question. \
         A metric that no engine has a number for in a suite has no line in that suite's table."
            .to_string(),
    ];
    if diffs().next().is_some() {
        out.push(
            "Against the reference, over the rows both answered: churn is the rows whose decision flipped, calls lost plus calls gained; \
             net is gained minus lost. Exact p is the two-sided exact McNemar test on lost against gained: how likely a split at least \
             this uneven is when a flipped row is as likely to lose its call as to gain one. A large p says the flips show no direction, \
             not that there are none."
                .to_string(),
        );
    }
    if diffs().any(|d| d.control.is_some()) {
        out.push(
            "The control is the same model unquantised, run in the files' engine: its churn against the reference comes from the engine, \
             so a file's churn rate over the control's, in percentage points, is what quantisation adds. The exact p beside it is the \
             same test on the rows that only the file or only the control flipped."
                .to_string(),
        );
    }
    if diffs().any(|d| d.margin_fit.is_some()) {
        out.push(
            "The decision margin is the call token's logit minus the largest other logit at the token that decides. \
             A slope under 1 says the file's decisions are less decided than the reference's; an offset says it leans, positive towards calling."
                .to_string(),
        );
    }
    out
}

/// The report as Markdown. Up to the tag `python-parity` this was `capri.grade.markdown` byte
/// for byte; from there it is this build's own (`docs/additions.md`).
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
        format!("Greedy decoding, one turn, no tool is run. Each suite's rows: {}. The terms are explained at the end.", suites.join("; ")),
        String::new(),
    ];
    let no_diff = IndexMap::new();
    for (suite, by_engine) in &report.summary {
        let diffs = report.diff.get(suite).unwrap_or(&no_diff);
        let suite_rows = report.suites.get(suite).map_or(0, |s| s.rows);
        out.extend([format!("## {suite}"), String::new()]);
        for (name, d) in diffs {
            let is_control = diffs.values().any(|other| other.control.as_ref().is_some_and(|c| c.name == *name));
            out.extend(diff_lines(name, d, suite_rows, is_control));
        }
        // One column per engine, so reference, file on the laptop and file on the phone sit side by side.
        let header = std::iter::once("Metric".to_string()).chain(by_engine.keys().cloned()).collect();
        // A metric no engine has a number for (a suite with no row that needs a tool, say) has no line.
        let cells = |cell: &fn(&Summary) -> String| by_engine.values().map(cell).collect::<Vec<_>>();
        let rows = SUMMARY_COLUMNS
            .iter()
            .map(|(title, cell)| (title, cells(cell)))
            .filter(|(_, cells)| cells.iter().any(|c| c != "n/a"))
            .map(|(title, cells)| std::iter::once(title.to_string()).chain(cells).collect())
            .collect();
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
    out.extend([String::from("## Reading the numbers"), String::new(), notes(report).join("\n\n")]);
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
