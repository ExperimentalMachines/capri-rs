//! The report: the numbers per suite and engine, and the Markdown that prints them.
use crate::grade;
use crate::model::{Case, Label, Report, Rows, SuiteInfo};
use indexmap::IndexMap;
use serde_json::Map;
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

/// The report as Markdown, byte for byte what `capri.grade.markdown` writes.
pub fn markdown(report: &Report) -> String {
    let _ = report;
    todo!("port grade.markdown")
}

/// The phone runner's lines as engine rows. Port of `capri.cli.phone_rows`.
pub fn phone_rows(path: &Path, questions: &[Case]) -> Result<Rows, String> {
    let _ = (path, questions);
    todo!("port cli.phone_rows")
}
