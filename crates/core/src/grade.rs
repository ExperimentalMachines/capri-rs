//! Grading rules. Port of `capri/grade.py`, except `markdown`, which is in `report`.
use crate::model::{Case, Diff, Flags, Row, Rows, Summary, ToolStats};
use indexmap::IndexMap;
use serde_json::{Map, Value};

pub fn plain(text: &str) -> String {
    let _ = text;
    todo!()
}

pub fn normalize(text: &str) -> String {
    let _ = text;
    todo!()
}

pub fn token_f1(pred: &str, gold: &str) -> f64 {
    let _ = (pred, gold);
    todo!()
}

/// Normalised `alias` in normalised `text` as whole words; plain containment for unspaced scripts.
pub fn contains(text: &str, alias: &str) -> bool {
    let _ = (text, alias);
    todo!()
}

pub fn correct(answer: &str, aliases: &[String]) -> bool {
    let _ = (answer, aliases);
    todo!()
}

/// Whether `args` pass the tool's JSON schema, with unknown argument names refused.
pub fn args_ok(args: &Map<String, Value>, schema: Option<&Value>) -> bool {
    let _ = (args, schema);
    todo!()
}

/// Every argument the case names is present, and holds the case's value as whole words.
pub fn args_match(args: &Map<String, Value>, want: &Map<String, Value>) -> bool {
    let _ = (args, want);
    todo!()
}

/// One case and one engine's reply -> the flags the report counts.
pub fn grade_row(q: &Case, r: &Row) -> Flags {
    let _ = (q, r);
    todo!()
}

pub fn summarize(questions: &[Case], rows: &Rows) -> Summary {
    let _ = (questions, rows);
    todo!()
}

/// For each tool a case names, sorted by name.
pub fn per_tool(questions: &[Case], rows: &Rows) -> IndexMap<String, ToolStats> {
    let _ = (questions, rows);
    todo!()
}

/// Row by row against the reference.
pub fn diff(questions: &[Case], reference: &Rows, rows: &Rows) -> Diff {
    let _ = (questions, reference, rows);
    todo!()
}
