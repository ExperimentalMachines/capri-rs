//! `suites::load` and `suites::shipped`. The first three are the suite tests of the Python capri's
//! `tests/test_grade.py`; the rest pin what `tools/gen.py suite` compares with Python.
use capri_core::model::{Case, Expect, Label};
use capri_core::suites;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Held by every test that loads a suite by name, because one test changes the working directory
/// and a folder there wins over a shipped name.
static WORKING_DIRECTORY: Mutex<()> = Mutex::new(());

fn search_tool() -> Value {
    json!({"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}})
}

/// A fresh folder for one test, with the files given.
fn folder(test: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("capri-suites-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for (name, text) in files {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    dir
}

fn load(spec: &Path, limit: Option<usize>) -> Result<Vec<Case>, String> {
    suites::load(spec.to_str().unwrap(), limit, None, None)
}

fn ids(cases: &[Case]) -> Vec<&str> {
    cases.iter().map(|c| c.id.as_str()).collect()
}

#[test]
fn shipped_suites_load() {
    let _held = WORKING_DIRECTORY.lock().unwrap();
    for name in suites::shipped() {
        let rows = suites::load(&name, Some(40), None, None).unwrap();
        assert!(!rows.is_empty() && ids(&rows).into_iter().collect::<HashSet<_>>().len() == rows.len(), "{name}");
        assert!(rows.iter().all(|r| !r.tools.is_empty() && r.messages.last().unwrap()["role"] == "user"), "{name}");
    }
    let search = suites::load("search", Some(40), None, None).unwrap();
    assert_eq!(search.iter().map(|r| r.label).collect::<HashSet<_>>(), HashSet::from(Label::ALL));
    let ow = suites::load("openweights", None, None, None).unwrap();
    let pairs: HashSet<&str> = ow.iter().filter_map(|r| r.pair.as_deref()).collect();
    let offered: HashSet<&str> = ow[0].tools.iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
    assert!(ow.len() == 34 && pairs == offered);
}

#[test]
fn v01_question_sets_still_load() {
    let dir = folder("v01", &[("q.jsonl", "{\"id\": \"x\", \"question\": \"q\", \"label\": \"needs_tool\"}\n"), ("t.json", &json!([search_tool()]).to_string())]);
    let rows = suites::load(dir.join("q.jsonl").to_str().unwrap(), None, Some(&dir.join("t.json")), None).unwrap();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].expect == Expect::Any && rows[0].id == "q/x" && rows[0].messages == [json!({"role": "user", "content": "q"})]);
}

#[test]
fn every_shipped_suite_loads_in_full() {
    let _held = WORKING_DIRECTORY.lock().unwrap();
    assert_eq!(suites::shipped(), ["bfcl_irrelevance", "bfcl_live_irrelevance", "bfcl_relevance", "openweights", "search"]);
    for name in suites::shipped() {
        assert!(!suites::load(&name, None, None, None).unwrap().is_empty(), "{name}");
    }
}

#[test]
fn a_folder_on_disk_wins_over_a_shipped_name() {
    let _held = WORKING_DIRECTORY.lock().unwrap();
    let dir = folder("disk-wins", &[("search/cases.jsonl", r#"{"id": "mine", "question": "q", "expect": "none", "tools": []}"#)]);
    let before = std::env::current_dir().unwrap();
    std::env::set_current_dir(&dir).unwrap();
    let on_disk = suites::load("search", None, None, None);
    let shipped = suites::load("openweights", None, None, None);
    std::env::set_current_dir(before).unwrap();
    assert_eq!(ids(&on_disk.unwrap()), ["search/mine"]);
    assert_eq!(shipped.unwrap().len(), 34);
}

#[test]
fn limit_takes_evenly_spaced_rows() {
    let cases: String = (0..10).map(|i| format!("{{\"id\": {i}, \"question\": \"q\", \"expect\": \"none\", \"tools\": []}}\n\n")).collect();
    let dir = folder("limit", &[("ten/cases.jsonl", &cases)]);
    let ten = dir.join("ten");
    assert_eq!(ids(&load(&ten, Some(3)).unwrap()), ["ten/0", "ten/3", "ten/6"]);
    assert_eq!(ids(&load(&ten, Some(4)).unwrap()), ["ten/0", "ten/2", "ten/5", "ten/7"]);
    for all in [None, Some(0), Some(10), Some(11)] {
        assert_eq!(load(&ten, all).unwrap().len(), 10, "{all:?}");
    }
}

#[test]
fn a_case_keeps_the_keys_its_line_had() {
    let lines = [
        json!({"id": "plain", "question": "q", "expect": "web_search", "label": "no_tool", "source": {"page": 3}}),
        json!({"id": "full", "question": "q", "expect": ["web_search", "calc"], "args": {"query": null}, "pair": "web_search", "answers": ["Rome"], "stale_risk": true}),
    ];
    let dir = folder("keys", &[("mine/cases.jsonl", &format!("{}\n{}\n", lines[0], lines[1])), ("mine/tools.json", &json!([search_tool()]).to_string())]);
    let rows = load(&dir.join("mine"), None).unwrap();
    let keys = |c: &Case| serde_json::to_value(c).unwrap().as_object().unwrap().keys().cloned().collect::<HashSet<_>>();
    let always = ["id", "suite", "question", "messages", "tools", "expect", "label", "answers", "claim"];
    assert_eq!(keys(&rows[0]), always.into_iter().chain(["source"]).map(String::from).collect());
    assert_eq!(keys(&rows[1]), always.into_iter().chain(["args", "pair", "stale_risk"]).map(String::from).collect());
    // The old `label` key is dropped; the label comes from `expect`.
    assert!(rows[0].label == Label::NeedsTool && rows[0].extra["source"] == json!({"page": 3}) && rows[0].claim.is_none());
    assert_eq!(rows[1].expect, Expect::Tools(vec!["web_search".into(), "calc".into()]));
}

#[test]
fn the_prompt_goes_before_the_messages_unless_the_case_has_its_own_system_message() {
    let user = json!({"role": "user", "content": "And France?"});
    let lines = [json!({"id": "a", "question": "q", "expect": "any"}), json!({"id": "b", "messages": [{"role": "system", "content": "Mine."}, user], "expect": "any"})];
    let preamble = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]);
    let dir = folder(
        "prompt",
        &[
            ("mine/cases.jsonl", &format!("{}\n{}\n", lines[0], lines[1])),
            ("mine/tools.json", &json!([search_tool()]).to_string()),
            ("mine/prompt.json", &json!({"system": "Be brief.", "preamble": preamble}).to_string()),
            ("mine/suite.json", r#"{"claim": "I searched"}"#),
        ],
    );
    let rows = load(&dir.join("mine"), None).unwrap();
    assert_eq!(json!(rows[0].messages), json!([{"role": "system", "content": "Be brief."}, preamble[0], preamble[1], {"role": "user", "content": "q"}]));
    assert_eq!(json!(rows[1].messages), json!([{"role": "system", "content": "Mine."}, preamble[0], preamble[1], user]));
    assert!(rows[1].question == "And France?" && rows[1].claim.as_deref() == Some("I searched"));
}

#[test]
fn load_refuses_with_the_message_python_exits_with() {
    let _held = WORKING_DIRECTORY.lock().unwrap();
    assert_eq!(
        suites::load("nope", None, None, None).unwrap_err(),
        "nope: not a shipped suite (bfcl_irrelevance, bfcl_live_irrelevance, bfcl_relevance, openweights, search), a suite folder, or a cases file"
    );
    let no_tools = r#"{"id": "a", "question": "q", "expect": "any"}"#;
    let no_expect = r#"{"question": "q", "tools": []}"#;
    let empty_tools = r#"{"id": "c", "question": "q", "expect": "any", "tools": []}"#;
    for (name, case, id) in [("no-tools", no_tools, "a"), ("no-expect", no_expect, "None"), ("empty-tools", empty_tools, "c")] {
        let path = folder(name, &[("q.jsonl", case)]).join("q.jsonl");
        assert_eq!(load(&path, None).unwrap_err(), format!("{}: case {id} needs an expect and tools (on the case, tools.json or --tools)", path.display()));
    }
}
