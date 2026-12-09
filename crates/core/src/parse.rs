//! Tool calls out of a model's raw reply. Port of `capri/parse.py`.
use crate::model::Call;

/// The token a call opens with, per format.
pub const CALL_OPENERS: [&str; 3] = ["<|tool_call_start|>", "<tool_call>", "<|tool_call>"];

/// Every readable call in `text`.
pub fn parse_calls(text: &str) -> Vec<Call> {
    let _ = text;
    todo!("port parse.parse_calls")
}

/// How many calls `text` started that could not be read: damaged, empty, or never closed.
pub fn unread(text: &str) -> usize {
    let _ = text;
    todo!("port parse.unread")
}

/// Whether the reply opened a call at all, readable or not.
pub fn started(text: &str) -> bool {
    CALL_OPENERS.iter().any(|o| text.contains(o))
}
