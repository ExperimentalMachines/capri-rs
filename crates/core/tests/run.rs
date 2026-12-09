//! `run`: from what an engine generated to a row. `decision_p` is ported from the Python capri's
//! `tests/test_grade.py`; the rest is checked against `cli.run_engine` by `tools/diff.py`, and
//! these tests pin the cases a reader would ask about.
use capri_core::run::{decision_p, key, row, Generation};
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
    Generation { pieces: strings(pieces), p_call: p.iter().copied().map(Some).collect(), text, stopped, prompt_tokens: 41, seconds: 2.675 }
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
fn the_key_changes_with_each_setting_and_is_never_a_python_key() {
    let k = key("prompt", 384, Some("<tool_call>"), "float32");
    assert_eq!(k, key("prompt", 384, Some("<tool_call>"), "float32"));
    for other in [key("prompt!", 384, Some("<tool_call>"), "float32"), key("prompt", 385, Some("<tool_call>"), "float32"), key("prompt", 384, None, "float32"), key("prompt", 384, Some("<tool_call>"), "float16")] {
        assert_ne!(k, other);
    }
    // Python's row_key is 40 hex digits.
    assert!(k.starts_with("rs1-") && k.len() == 44, "{k}");
}
