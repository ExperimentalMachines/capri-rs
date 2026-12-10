//! `capri run` end to end, with a fake in place of the Python half and no model file.
#![cfg(unix)]
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn folder(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("../engines/tests/fake_ref.sh"), dir.join("fake_ref.sh")).unwrap();
    dir
}

fn capri(dir: &Path, args: &[&str]) -> Output {
    let out = dir.join("out");
    Command::new(env!("CARGO_BIN_EXE_capri")).arg("run").args(args).arg("--python").arg(dir.join("fake_ref.sh")).arg("--out").arg(&out).env_remove("CAPRI_PYTHON").output().unwrap()
}

fn requests(dir: &Path, op: &str) -> usize {
    let log = std::fs::read_to_string(dir.join("requests.log")).unwrap_or_default();
    log.lines().filter(|l| l.contains(&format!("\"op\":\"{op}\""))).count()
}

#[test]
fn the_reference_runs_through_the_python_half_and_a_second_run_generates_nothing() {
    let dir = folder("reference");
    let args = ["--reference", "org/model", "--suite", "search", "--limit", "5", "--max-tokens", "64"];
    let first = capri(&dir, &args);
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));
    assert_eq!((requests(&dir, "info"), requests(&dir, "render"), requests(&dir, "describe"), requests(&dir, "generate")), (1, 5, 1, 5));

    let out = dir.join("out");
    let rows = std::fs::read_to_string(out.join("reference.jsonl")).unwrap();
    assert_eq!(rows.lines().count(), 5);
    let row: Value = serde_json::from_str(rows.lines().next().unwrap()).unwrap();
    assert_eq!(row["calls"][0]["name"], "web_search");
    assert_eq!(row["p_call"], 0.75);
    assert_eq!(row["seconds"], 0.13);
    assert_eq!((&row["margin"], &row["decision_piece"]), (&serde_json::json!(1.5), &serde_json::json!("<tool_call>")));

    let report: Value = serde_json::from_str(&std::fs::read_to_string(out.join("report.json")).unwrap()).unwrap();
    let expected = serde_json::json!({"reference": "org/model", "files": [], "max_tokens": 64, "template_kwargs": {}, "template": "reference",
        "call_token": "<tool_call>", "limit": 5, "decoding": "greedy",
        "engines": {"reference": {"library": "transformers", "version": "4.0", "build": "torch 2.0", "device": "cpu", "dtype": "float32", "n_ctx": 128000}}});
    assert_eq!(report["settings"], expected);
    assert_eq!(report["rows_by_engine"]["reference"].as_array().unwrap().len(), 5);
    // The stop strings carry the tokenizer's end-of-sequence token.
    let log = std::fs::read_to_string(dir.join("requests.log")).unwrap();
    assert!(log.contains(r#""stop_strings":["<|im_end|>","<|endoftext|>","<|eot_id|>","<|end|>","<|eos|>"]"#), "{log}");

    let md = std::fs::read(out.join("report.md")).unwrap();
    let second = capri(&dir, &args);
    assert!(second.status.success(), "{}", String::from_utf8_lossy(&second.stderr));
    assert_eq!(requests(&dir, "generate"), 5);
    assert_eq!(std::fs::read_to_string(out.join("reference.jsonl")).unwrap(), rows);
    assert_eq!(std::fs::read(out.join("report.md")).unwrap(), md);
    assert_eq!(second.stdout, first.stdout);

    // Another token limit is another key: every row is run again.
    assert!(capri(&dir, &["--reference", "org/model", "--suite", "search", "--limit", "5", "--max-tokens", "65"]).status.success());
    assert_eq!(requests(&dir, "generate"), 10);
}

const FOUR: [&str; 6] = ["--reference", "org/model", "--suite", "search", "--limit", "4"];

/// `{"id", "prompt"}` lines for the four cases `--suite search --limit 4` keeps, the `marked`th
/// with `mark` as its prompt, and the four ids.
fn prompts(dir: &Path, marked: usize, mark: &str) -> (PathBuf, Vec<String>) {
    let cases = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/suites/search/cases.jsonl")).unwrap();
    let all: Vec<String> = cases.lines().map(|l| format!("search/{}", serde_json::from_str::<Value>(l).unwrap()["id"].as_str().unwrap())).collect();
    let ids: Vec<String> = (0..4).map(|i| all[i * all.len() / 4].clone()).collect();
    let lines: String = ids.iter().enumerate().map(|(i, id)| serde_json::json!({"id": id, "prompt": if i == marked { mark } else { "a prompt" }}).to_string() + "\n").collect();
    let file = dir.join("prompts.jsonl");
    std::fs::write(&file, lines).unwrap();
    (file, ids)
}

#[test]
fn a_case_the_engine_cannot_answer_is_a_row_with_an_error_and_the_report_is_written() {
    let dir = folder("case-error");
    let (file, ids) = prompts(&dir, 1, "FAKE-CASE");
    let args = [&FOUR[..], &["--prompts", file.to_str().unwrap()]].concat();
    let first = capri(&dir, &args);
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));
    assert_eq!(requests(&dir, "generate"), 4);
    let out = dir.join("out");
    let rows: Vec<Value> = std::fs::read_to_string(out.join("reference.jsonl")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let by_id = |id: &str| rows.iter().find(|r| r["id"] == id).unwrap();
    let failed = by_id(&ids[1]);
    assert_eq!(failed["error"], "RuntimeError: this prompt is too long");
    assert_eq!((&failed["calls"], &failed["reply"], &failed["p_call"]), (&serde_json::json!([]), &serde_json::json!(""), &Value::Null));
    for i in [0, 2, 3] {
        assert_eq!((&by_id(&ids[i])["calls"][0]["name"], by_id(&ids[i]).get("error")), (&serde_json::json!("web_search"), None));
    }
    assert!(out.join("report.md").exists() && out.join("report.json").exists());
    // The row with the error is kept: the same run again asks nothing.
    assert!(capri(&dir, &args).status.success());
    assert_eq!(requests(&dir, "generate"), 4);
}

#[test]
fn an_engine_that_fails_as_a_whole_stops_the_run_and_keeps_the_rows_it_made() {
    let dir = folder("engine-error");
    let (file, ids) = prompts(&dir, 2, "FAKE-ERROR");
    let output = capri(&dir, &[&FOUR[..], &["--prompts", file.to_str().unwrap()]].concat());
    assert_eq!(output.status.code(), Some(1));
    let message = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(message.contains(&format!("case {}: the Python half could not generate: the model is on fire", ids[2])), "{message}");
    let out = dir.join("out");
    assert_eq!(std::fs::read_to_string(out.join("reference.jsonl")).unwrap().lines().count(), 2);
    assert!(!out.join("report.json").exists());
}

#[test]
fn what_cannot_be_run_is_refused_with_a_reason() {
    let dir = folder("refused");
    let message = |args: &[&str]| {
        let output = capri(&dir, args);
        assert_eq!(output.status.code(), Some(1));
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    assert!(message(&["--reference", "r", "--file", "model.pte"]).contains(".pte files are not ported"));
    assert!(message(&["--reference", "r", "--file", "model.bin"]).contains("expected .gguf"));
    assert!(message(&["--reference", "r", "--file", "a/m.gguf", "--file", "b/m.gguf"]).contains("two files named m.gguf"));
    assert!(message(&["--reference", "r", "--no-reference-run"]).starts_with("nothing to run"));
    assert!(message(&["--file", "m.gguf"]).starts_with("--reference is needed"));
    // None of these started the Python half.
    assert!(!dir.join("requests.log").exists());
}
