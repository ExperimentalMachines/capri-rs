//! `report::markdown` against the reports the Python capri saved, and `report::phone_rows`.
use capri_core::model::{Case, Report};
use capri_core::report;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn golden() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden");
    let mut runs: Vec<PathBuf> = std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.join("report.json").exists()).collect();
    runs.sort();
    runs
}

fn saved_report(run: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(run.join("report.json")).unwrap()).unwrap()
}

fn markdown(report: Value) -> String {
    report::markdown(&serde_json::from_value::<Report>(report).unwrap())
}

#[test]
fn markdown_of_each_golden_report_is_its_report_md() {
    let runs = golden();
    assert!(runs.len() >= 4, "found {} saved runs", runs.len());
    for run in runs {
        let want = std::fs::read_to_string(run.join("report.md")).unwrap();
        assert!(markdown(saved_report(&run)) == want, "{}: report.md differs", run.display());
    }
}

#[test]
fn markdown_prints_floats_and_cuts_questions_as_python_does() {
    let mut report = saved_report(&golden().into_iter().find(|run| run.ends_with("lfm3-40")).unwrap());
    let suite = report["summary"].as_object().unwrap().keys().next().unwrap().clone();
    let engine = report["diff"][&suite].as_object().unwrap().keys().next().unwrap().clone();
    let floats = [(json!(1e-5), "1e-05"), (json!(1e16), "1e+16"), (json!(0.0001), "0.0001"), (json!(1e15), "1000000000000000.0"), (json!(22.0), "22.0"), (json!(1.5e300), "1.5e+300")];
    for (float, printed) in floats {
        report["summary"][&suite][&engine]["mean_p_call_needs_tool"] = float.clone();
        report["diff"][&suite][&engine]["mean_p_call_on_reference_calls"]["file"] = float;
        let md = markdown(report.clone());
        assert!(md.contains(&format!("| {printed} |")) && md.contains(&format!(", {printed} file.")), "{printed}");
    }
    report["summary"][&suite][&engine]["mean_p_call_needs_tool"] = Value::Null;
    report["diff"][&suite][&engine]["mean_p_call_on_reference_calls"]["file"] = json!("n/a");
    report["diff"][&suite][&engine]["lost_rows"] = json!([{"id": "a", "label": "no_tool", "question": "é".repeat(161)}]);
    let md = markdown(report);
    assert!(md.contains("| None |") && md.contains(", n/a file."));
    assert!(md.contains(&format!("{engine}, calls lost:\n\n- `no_tool` {}\n\n", "é".repeat(160))));
}

fn case(id: &str) -> Case {
    let tools = json!([{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}]);
    serde_json::from_value(json!({"id": id, "suite": "s", "question": "q", "messages": [], "tools": tools, "expect": "web_search", "label": "needs_tool", "claim": null})).unwrap()
}

fn phone_file(test: &str, lines: &[Value]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("capri-report-{}-{test}.jsonl", std::process::id()));
    std::fs::write(&path, lines.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    path
}

/// `test_phone_rows` of the Python capri's `tests/test_grade.py`.
#[test]
#[ignore = "parse::parse_calls is a stub on this branch; drop this line once the parser is merged"]
fn phone_rows() {
    let raw = "<think>x</think><tool_call>\n<function=web_search>\n<parameter=query>\nRome\n</parameter>\n</function>\n</tool_call>";
    let path = phone_file(
        "rows",
        &[
            json!({"id": "a", "raw": raw, "stop": "END_OF_TURN", "prompt_tokens": 9}),
            json!({"id": "b", "raw": "Rome.", "stop": "MAX_TOKENS"}),
            json!({"id": "c", "raw": "", "content": "", "app_calls": [{"name": "web_search", "arguments": "{\"query\": \"x\"}"}]}),
        ],
    );
    let rows = report::phone_rows(&path, &[case("a"), case("b"), case("c")]).unwrap();
    assert!(json!(rows["a"].calls) == json!([{"name": "web_search", "arguments": {"query": "Rome"}}]) && rows["a"].p_call.is_none());
    assert!(rows["b"].calls.is_empty() && rows["b"].truncated == Some(true));
    assert_eq!(json!(rows["c"].calls), json!([{"name": "web_search", "arguments": {"query": "x"}}])); // the app's parse stands in
    // The phone fields the grader does not read ride along.
    assert!(rows["a"].prompt_tokens == 9 && rows["a"].extra["raw"] == raw && rows["a"].extra["error"].is_null() && rows["a"].extra["new_tokens"] == 0);
}

#[test]
fn phone_rows_names_the_first_case_without_a_row() {
    let path = phone_file("missing", &[json!({"id": "b", "raw": "Rome."})]);
    let message = report::phone_rows(&path, &[case("a"), case("b"), case("c")]).unwrap_err();
    assert_eq!(message, format!("{}: 2 cases have no phone row (first: a); run the phone again, it resumes", path.display()));
}
