//! The client for the Python half, against a fake that speaks the protocol of docs/engines.md.
#![cfg(unix)]
use capri_core::run::{Description, Generation, Settings};
use capri_core::suites;
use capri_engines::python::{Python, Start, SCRIPT};
use capri_engines::{Engine, Failure};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// A fresh folder with the fake in it.
fn folder(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fake_ref.sh"), dir.join("fake_ref.sh")).unwrap();
    dir
}

fn start(dir: &Path, template: Option<&Path>) -> Python {
    let interpreter = dir.join("fake_ref.sh");
    Python::start(&Start {
        interpreter: interpreter.to_str().unwrap(),
        reference: "org/model",
        template,
        template_kwargs: &json!({"enable_thinking": false}),
        device: "auto",
        dtype: "float32",
        work_dir: dir,
    })
    .unwrap()
}

/// What the fake was started with, and each request it read.
fn log(dir: &Path) -> (String, Vec<Value>) {
    let text = std::fs::read_to_string(dir.join("requests.log")).unwrap();
    let mut lines = text.lines();
    let args = lines.next().unwrap().to_string();
    (args, lines.map(|l| serde_json::from_str(l).unwrap()).collect())
}

#[test]
fn starts_the_script_and_speaks_the_protocol() {
    let dir = folder("protocol");
    let mut python = start(&dir, Some(Path::new("my.jinja")));
    let info = python.info().unwrap();
    assert_eq!(info.chat_template, "{% if tools %}<tool_call>{% endif %}");
    assert_eq!(info.eos_token.as_deref(), Some("<|eos|>"));

    let q = &suites::load("search", Some(1), None, None).unwrap()[0];
    assert_eq!(python.render(q).unwrap(), "<|user|>rendered<|assistant|>");

    let settings = Settings { max_new: 12, call_token: Some("<tool_call>".into()), stop_strings: vec!["<|im_end|>".into(), "<|eos|>".into()] };
    let mut reference = python.reference(&settings);
    let described = reference.describe().unwrap();
    assert_eq!(described, Description { library: "transformers".into(), version: "4.0".into(), build: "torch 2.0".into(), device: "cpu".into(), dtype: "float32".into(), n_ctx: Some(128_000) });
    let g = reference.generate("a prompt\nwith \"quotes\" and \u{2028}").unwrap();
    let expected = Generation {
        pieces: vec!["<tool_call>".into(), r#"{"name": "web_search", "arguments": {"query": "x"}}"#.into(), "</tool_call>".into(), "<|eos|>".into()],
        p_call: vec![Some(0.75), Some(0.0), Some(0.0), Some(0.0)],
        call_margin: vec![Some(1.5), Some(-20.25), None, Some(-3.0)],
        text: r#"<tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>"#.into(),
        stopped: true,
        prompt_tokens: 7,
        seconds: 0.126,
    };
    assert_eq!(g, expected);
    drop(python);

    assert_eq!(std::fs::read_to_string(dir.join("capri_ref.py")).unwrap(), SCRIPT);
    let (args, requests) = log(&dir);
    let script = dir.join("capri_ref.py");
    assert_eq!(args, format!("args {} --reference org/model --template my.jinja --template-kwargs {{\"enable_thinking\":false}} --device auto --dtype float32", script.display()));
    assert_eq!(
        requests,
        vec![
            json!({"op": "info"}),
            json!({"op": "render", "messages": q.messages, "tools": q.tools}),
            json!({"op": "describe"}),
            json!({"op": "generate", "prompt": "a prompt\nwith \"quotes\" and \u{2028}", "max_new": 12, "call_token": "<tool_call>", "stop_strings": ["<|im_end|>", "<|eos|>"]}),
        ]
    );
}

#[test]
fn an_error_answer_and_a_dead_child_are_errors_that_say_what_was_asked() {
    let dir = folder("errors");
    let mut python = start(&dir, None);
    let settings = Settings { max_new: 1, call_token: None, stop_strings: vec![] };
    let mut reference = python.reference(&settings);
    assert!(reference.generate("p").is_ok());
    // An error the child does not call the case's own is the engine's: nothing says the next prompt fares better.
    assert_eq!(reference.generate("FAKE-ERROR").unwrap_err(), Failure::Engine("the Python half could not generate: the model is on fire".into()));
    // After an error answer the child still answers.
    assert!(reference.generate("p").is_ok());
    assert_eq!(reference.generate("FAKE-CASE").unwrap_err(), Failure::Case("RuntimeError: this prompt is too long".into()));
    assert!(reference.generate("p").is_ok());
    let Failure::Engine(message) = reference.generate("FAKE-STOP").unwrap_err() else { panic!("a dead child is the case's failure") };
    assert!(message.starts_with("the Python half stopped during generate (") && message.contains('3'), "{message}");
    assert!(python.info().is_err());

    let (args, requests) = log(&dir);
    assert!(!args.contains("--template "), "{args}");
    assert_eq!(requests[0]["call_token"], Value::Null);
}

#[test]
fn an_interpreter_that_is_not_there_is_named() {
    let dir = folder("no-interpreter");
    let start = Start { interpreter: "/no/such/python", reference: "r", template: None, template_kwargs: &json!({}), device: "auto", dtype: "float32", work_dir: &dir };
    let message = Python::start(&start).err().unwrap();
    assert!(message.starts_with("/no/such/python: "), "{message}");
}
