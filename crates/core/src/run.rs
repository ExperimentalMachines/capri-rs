//! From what an engine generated to a row: the part of `capri/cli.py`'s `run_engine` that is the
//! same for every engine.
use crate::model::{Case, Row};
use serde::{Deserialize, Serialize};

/// Stop strings every run uses; the reference tokenizer's end-of-sequence token is added to them.
pub const STOP_STRINGS: [&str; 4] = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"];

/// What an engine is told for a whole run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub max_new: usize,
    /// The token that opens a call, whose probability is tracked; an engine that does not have
    /// it as one token falls back to the first of `parse::CALL_OPENERS` it has.
    pub call_token: Option<String>,
    pub stop_strings: Vec<String>,
}

/// What an engine says about one prompt, before anything is parsed. Every engine, in this
/// process or another, answers in this shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Generation {
    /// Each new token decoded on its own, in order, the stop token included when one ended the reply.
    pub pieces: Vec<String>,
    /// The probability of the call-opening token at each step: one per piece, `None` when the
    /// engine has no such token.
    pub p_call: Vec<Option<f64>>,
    /// The new tokens decoded together, stop tokens left out.
    pub text: String,
    /// Whether a stop token ended the reply. False: it ran into `max_new`.
    pub stopped: bool,
    pub prompt_tokens: u64,
    pub seconds: f64,
}

/// p(call) at the first reply token that is not inside a think block and not whitespace.
pub fn decision_p(pieces: &[String], p: &[Option<f64>], in_think: bool) -> Option<f64> {
    let _ = (pieces, p, in_think);
    todo!("port cli.decision_p")
}

/// One case, its prompt and what the engine generated -> the row the cache and the report keep.
pub fn row(q: &Case, prompt: &str, g: &Generation) -> Row {
    let _ = (q, prompt, g);
    todo!("port the body of cli.run_engine")
}

/// The cache key of a row: a row on disk is reused only when its key is the key of today's
/// prompt and settings. Versioned, so rows from the Python capri are never taken for these.
pub fn key(prompt: &str, max_tokens: usize, call_token: Option<&str>, dtype: &str) -> String {
    let _ = (prompt, max_tokens, call_token, dtype);
    todo!()
}
