//! Suites: a folder with cases.jsonl, and optionally tools.json, prompt.json and suite.json.
//! Port of `capri/suites.py`.
use crate::model::Case;
use std::path::Path;

/// The shipped suite names, sorted.
pub fn shipped() -> Vec<String> {
    todo!("port suites.SHIPPED")
}

/// `spec` is a shipped suite name, a suite folder, or a cases .jsonl (then pass `tools`).
/// `Err` carries the message the Python capri exits with.
pub fn load(spec: &str, limit: Option<usize>, tools: Option<&Path>, prompt: Option<&Path>) -> Result<Vec<Case>, String> {
    let _ = (spec, limit, tools, prompt);
    todo!("port suites.load")
}
