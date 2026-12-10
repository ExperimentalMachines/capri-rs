//! `run`: from what an engine generated to a row. `decision_p` is ported from the Python capri's
//! `tests/test_grade.py`; the rest is checked against `cli.run_engine` by `tools/diff.py`, and
//! these tests pin the cases a reader would ask about.
use capri_core::run::{decision_p, decision_step, failed, key, row, Description, Generation};
use capri_core::suites;

fn strings(pieces: &[&str]) -> Vec<String> {
    pieces.iter().map(|p| p.to_string()).collect()
}

#[test]
fn decision_p_skips_think_blocks_and_whitespace() {
    let some = |p: &[f64]| p.iter().copied().map(Some).collect::<Vec<_>>();
    assert_eq!(decision_p(&strings(&["<think>", "hmm", "</think>", "\n\n", "<tool_call>"]), &some(&[0.0, 0.0, 0.0, 0.2, 0.9]), false), Some(0.9));
    // The template opened the think block.
    assert_eq!(decision_p(&strings(&["hmm", "</think>", "Rome"]), &some(&[0.5, 0.0, 0.3]), true), Some(0.3));
    // Never left the think block.
    assert_eq!(decision_p(&strings(&["<think>", "hmm"]), &some(&[0.0, 0.0]), false), None);
    // An engine without a call token.
    assert_eq!(decision_p(&strings(&["Rome"]), &[None], false), None);
}

fn generation(pieces: &[&str], p: &[f64], stopped: bool) -> Generation {
    let text = pieces.iter().filter(|p| **p != "<|im_end|>").copied().collect();
    // A margin that is positive exactly when p(call) is over a half: enough to tell the steps apart.
    let call_margin = p.iter().map(|p| Some(p - 0.5)).collect();
    Generation { pieces: strings(pieces), p_call: p.iter().copied().map(Some).collect(), call_margin, text, stopped, prompt_tokens: 41, seconds: 2.675 }
}

#[test]
fn a_row_is_the_reply_after_the_think_block_with_its_calls_read() {
    let q = &suites::load("search", Some(1), None, None).unwrap()[0];
    let prompt = format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", q.question);
    let call = r#"{"name": "web_search", "arguments": {"query": "x"}}"#;
    let g = generation(&["<think>", "search?", "</think>", "\n", "<tool_call>", call, "</tool_call>", "<|im_end|>"], &[0.1, 0.2, 0.3, 0.4, 0.9, 0.0, 0.0, 0.0], true);
    let r = row(q, &prompt, &g);
    assert_eq!(r.id, q.id);
    assert_eq!(r.reply, format!("<tool_call>{call}</tool_call>"));
    assert_eq!(r.calls.len(), 1);
    assert_eq!(r.calls[0].name, "web_search");
    assert!(r.started);
    assert_eq!(r.p_call, Some(0.9));
    // The margin and the chosen token are read at the step p(call) is read at.
    assert_eq!(r.margin, Some(0.4));
    assert_eq!(r.decision_piece.as_deref(), Some("<tool_call>"));
    assert_eq!(r.error, None);
    assert_eq!(r.truncated, Some(false));
    assert_eq!(r.prompt_tokens, 41);
    // round(2.675, 2): the double is just under 2.675.
    assert_eq!(r.seconds, 2.67);
    assert_eq!(r.extra["raw"], g.text.as_str());
    assert_eq!(r.extra["new_tokens"], 8);
}

#[test]
fn a_reply_that_ran_into_the_limit_is_truncated_and_a_prompt_can_open_the_think_block() {
    let q = &suites::load("search", Some(1), None, None).unwrap()[0];
    let g = generation(&["still", " thinking", "</think>", "Rome"], &[0.5, 0.5, 0.5, 0.3], false);
    let open = row(q, &format!("{}<|assistant|><think>\n", q.question), &g);
    assert_eq!(open.p_call, Some(0.3));
    assert_eq!(open.truncated, Some(true));
    assert_eq!(open.reply, "Rome");
    // The same reply after a prompt that leaves no think block open: the first token decides.
    assert_eq!(row(q, &format!("<think>x</think>{}<|assistant|>", q.question), &g).p_call, Some(0.5));
    // Nothing generated: not truncated.
    assert_eq!(row(q, "p", &generation(&[], &[], false)).truncated, Some(false));
}

#[test]
fn one_step_gives_p_call_the_margin_and_the_chosen_token() {
    let q = &suites::load("search", Some(1), None, None).unwrap()[0];
    let pieces = strings(&["<think>", "hmm", "</think>", "\n\n", "Rome", "<|im_end|>"]);
    assert_eq!(decision_step(&pieces, false), Some(4));
    assert_eq!(decision_step(&pieces[..4], false), None);
    assert_eq!(decision_step(&strings(&["hmm", "</think>", " ", "Rome"]), true), Some(3));
    let g = generation(&["<think>", "hmm", "</think>", "\n\n", "Rome", "<|im_end|>"], &[0.9, 0.9, 0.9, 0.9, 0.125, 0.9], true);
    let r = row(q, "p", &g);
    assert_eq!((r.p_call, r.margin, r.decision_piece.as_deref()), (Some(0.125), Some(-0.375), Some("Rome")));
    // An engine with no call token: the step is there, and only the chosen token is known at it.
    let blind = Generation { p_call: vec![None; 6], call_margin: vec![None; 6], ..g.clone() };
    let r = row(q, "p", &blind);
    assert_eq!((r.p_call, r.margin, r.decision_piece.as_deref()), (None, None, Some("Rome")));
    // A Generation from before `call_margin` (a line of tools/gen.py) reads as one without margins.
    let mut old = serde_json::to_value(&g).unwrap();
    old.as_object_mut().unwrap().remove("call_margin");
    let r = row(q, "p", &serde_json::from_value(old).unwrap());
    assert_eq!((r.p_call, r.margin, r.decision_piece.as_deref()), (Some(0.125), None, Some("Rome")));
    // A reply that never leaves its think block decides nothing.
    let r = row(q, "p", &generation(&["<think>", "hmm"], &[0.9, 0.9], false));
    assert_eq!((r.p_call, r.margin, r.decision_piece.clone()), (None, None, None));
    // The fields are left out of a row that has none, and written into one that has.
    let written = serde_json::to_value(&r).unwrap();
    assert!(written.get("margin").is_none() && written.get("decision_piece").is_none() && written.get("error").is_none());
    let written = serde_json::to_value(row(q, "p", &g)).unwrap();
    assert_eq!((&written["margin"], &written["decision_piece"]), (&serde_json::json!(-0.375), &serde_json::json!("Rome")));
}

#[test]
fn a_case_the_engine_could_not_answer_is_a_row_with_the_error_and_nothing_else() {
    let q = &suites::load("search", Some(1), None, None).unwrap()[0];
    let r = failed(q, "the prompt has 300 tokens and the context holds 256".into());
    assert_eq!(r.id, q.id);
    assert!(r.calls.is_empty() && r.reply.is_empty() && !r.started);
    assert_eq!((r.p_call, r.margin, r.decision_piece.clone(), r.truncated), (None, None, None, None));
    assert_eq!(r.error.as_deref(), Some("the prompt has 300 tokens and the context holds 256"));
    let written = serde_json::to_value(&r).unwrap();
    assert_eq!(written["error"], "the prompt has 300 tokens and the context holds 256");
    assert_eq!(serde_json::from_value::<capri_core::model::Row>(written).unwrap(), r);
}

fn engine() -> Description {
    Description { library: "llama-cpp-2".into(), version: "0.1.162".into(), build: "llama.cpp 1579b02".into(), device: "Metal".into(), dtype: "Q4_K_M".into(), n_ctx: Some(8192) }
}

#[test]
fn the_key_changes_with_each_setting_and_each_part_of_the_engine_and_is_never_a_python_key() {
    let e = engine();
    let k = key("prompt", 384, Some("<tool_call>"), &e);
    assert_eq!(k, key("prompt", 384, Some("<tool_call>"), &engine()));
    for other in [key("prompt!", 384, Some("<tool_call>"), &e), key("prompt", 385, Some("<tool_call>"), &e), key("prompt", 384, None, &e)] {
        assert_ne!(k, other);
    }
    let others = [
        Description { library: "transformers".into(), ..engine() },
        Description { version: "0.1.163".into(), ..engine() },
        Description { build: "llama.cpp 0000000".into(), ..engine() },
        Description { device: "cpu".into(), ..engine() },
        Description { dtype: "Q8_0".into(), ..engine() },
        Description { n_ctx: Some(256), ..engine() },
        Description { n_ctx: None, ..engine() },
    ];
    for other in &others {
        assert_ne!(k, key("prompt", 384, Some("<tool_call>"), other), "{other:?}");
    }
    // Python's row_key is 40 hex digits; version 1 of this key did not hold the engine.
    assert!(k.starts_with("rs2-") && k.len() == 44, "{k}");
}
