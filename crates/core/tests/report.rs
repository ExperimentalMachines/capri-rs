//! `report::markdown` on the saved reports and on what they do not hold (a control, margins, rows without an answer), and `report::phone_rows`.
use capri_core::model::{Case, Report, Rows};
use indexmap::IndexMap;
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
fn markdown_prints_floats_as_python_does_and_cuts_questions() {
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
    assert!(md.contains("| n/a |") && md.contains(", n/a file."));
    assert!(md.contains(&format!("{engine}, calls lost:\n\n- `no_tool` {}\n\n", "é".repeat(160))));
}

fn case(id: &str) -> Case {
    let tools = json!([{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}]);
    serde_json::from_value(json!({"id": id, "suite": "s", "question": "q", "messages": [], "tools": tools, "expect": "web_search", "label": "needs_tool", "claim": null})).unwrap()
}

/// A reply to case `id`: a call when `calls`, with the decision margin `margin`.
fn reply(id: &str, calls: bool, margin: f64) -> Value {
    let calls = if calls { json!([{"name": "web_search", "arguments": {"query": "x"}}]) } else { json!([]) };
    json!({"id": id, "calls": calls, "started": false, "reply": "Rome.", "p_call": 0.5, "prompt_tokens": 10, "seconds": 1.0, "margin": margin})
}

#[test]
fn markdown_states_the_control_the_margins_and_the_rows_left_out() {
    let cases: Vec<Case> = (0..8).map(|i| case(&format!("s/{i}"))).collect();
    let rows = |row: &dyn Fn(usize, &str) -> Value| -> Rows { cases.iter().enumerate().map(|(i, q)| (q.id.clone(), serde_json::from_value(row(i, &q.id)).unwrap())).collect() };
    let failed = |id: &str| json!({"id": id, "calls": [], "started": false, "reply": "", "p_call": null, "prompt_tokens": 0, "seconds": 0.0, "error": "the prompt is longer than the context"});
    let results = IndexMap::from([
        ("reference".to_string(), rows(&|i, id| reply(id, true, i as f64))),
        // The control loses the call of case 0; the file loses 0, 1 and 2 and fails on 7.
        ("f16.gguf".to_string(), rows(&|i, id| reply(id, i != 0, i as f64 - 0.5))),
        ("q4.gguf".to_string(), rows(&|i, id| if i == 7 { failed(id) } else { reply(id, i > 2, 0.5 * i as f64 - 1.0) })),
    ]);
    let names = || results.keys().map(String::as_str);
    assert_eq!(report::check_control("f16.gguf", names()), Ok(()));
    assert!(report::check_control("f32.gguf", names()).unwrap_err().ends_with("the engines are f16.gguf, q4.gguf"));
    assert!(report::check_control("reference", names()).is_err() && report::check_control("q4.gguf", ["q4.gguf"]).is_err());

    let built = report::build(&IndexMap::from([("s".to_string(), cases.clone())]), &results, Some("f16.gguf"));
    let md = report::markdown(&built);
    let has = |line: &str| assert!(md.contains(line), "no line {line:?} in\n{md}");
    has("- **f16.gguf lost 1 of 8 calls against its source** (1 on rows that need a tool) and gained 0 (0 on rows that do not): churn 1/8 (2–47%), net -1, exact p = 1.0. Switched tool on 0.");
    has("\n  - This is the control: the same model unquantised, in the files' engine. Its churn is what the engine changes by itself.\n  - Decision margin, this file's against the reference's over 8 rows: slope 1.0, offset -0.5.\n");
    has("- **q4.gguf lost 3 of 7 calls against its source** (3 on rows that need a tool) and gained 0 (0 on rows that do not): churn 3/7 (16–75%), net -3, exact p = 0.25. Switched tool on 0.");
    has("\n  - Quantisation effect: +30.4 points of churn over the control `f16.gguf`, whose own churn is 1/8 (2–47%). Only this file flipped on 2 rows, only the control on 0 (exact p = 0.5).\n");
    has("\n  - Decision margin, this file's against the reference's over 7 rows: slope 0.5, offset -1.0.\n");
    has("\n  - 1 rows left out: the reference or this file gave no answer.\n");
    has("| No answer | 0/8 (0–32%) | 0/8 (0–32%) | 1/8 (2–47%) |");
    has("| Called when needed | 8/8 (68–100%) | 7/8 (53–98%) | 4/7 (25–84%) |");
    // Every case needs a tool, so nothing has a sensitivity or a rate on the rows that need none: no such lines.
    assert!(!md.contains("| Sensitivity |") && !md.contains("| Called when not needed |") && md.contains("| Answered when needed | 0/8 (0–32%) |"), "{md}");
    has("\nThe control is the same model unquantised, run in the files' engine");
    has("\nThe decision margin is the call token's logit minus the largest other logit");
    // The flags ride on each row, and the reason an engine gave no answer stays the row's.
    let row = |i: usize| &built.rows_by_engine["q4.gguf"][i];
    assert_eq!((&row(7)["error"], &row(7)["answered"], &row(0)["error"], &row(0)["answered"]), (&json!("the prompt is longer than the context"), &json!(false), &Value::Null, &json!(true)));

    // Without a control, without margins and with every row answered, none of those lines.
    let plain = report::markdown(&report::build(&IndexMap::from([("s".to_string(), cases[..3].to_vec())]), &results, None));
    assert!(!plain.contains("control") && !plain.contains("rows left out:"), "{plain}");
    assert!(!report::markdown(&serde_json::from_value::<Report>(saved_report(&golden()[0])).unwrap()).contains("margin"));
}

fn phone_file(test: &str, lines: &[Value]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("capri-report-{}-{test}.jsonl", std::process::id()));
    std::fs::write(&path, lines.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    path
}

/// `test_phone_rows` of the Python capri's `tests/test_grade.py`.
#[test]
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
