//! From what an engine generated to a row: the part of `capri/cli.py`'s `run_engine` that is the
//! same for every engine.
use crate::model::{Case, Row};
use crate::parse;
use crate::suites::py_strip;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map};

/// Stop strings every run uses; the reference tokenizer's end-of-sequence token is added to them.
pub const STOP_STRINGS: [&str; 4] = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"];

/// What an engine is told for a whole run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub max_new: usize,
    /// The token that opens a call, whose probability is tracked. An engine that does not have it
    /// as one token tracks nothing; with `None` an engine tracks the first of
    /// `parse::CALL_OPENERS` it has as one token.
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
pub fn decision_p(pieces: &[String], p: &[Option<f64>], mut in_think: bool) -> Option<f64> {
    for (piece, prob) in pieces.iter().zip(p) {
        if piece.contains("<think>") {
            in_think = true;
        } else if piece.contains("</think>") {
            in_think = false;
        } else if !in_think && !py_strip(piece).is_empty() {
            return *prob;
        }
    }
    None
}

/// One case, its prompt and what the engine generated -> the row the cache and the report keep.
pub fn row(q: &Case, prompt: &str, g: &Generation) -> Row {
    // Whether the prompt leaves a think block open after the question: then the reply starts inside it.
    let tail = prompt.rfind(&q.question).map_or("", |at| &prompt[at..]);
    let in_think = tail.rfind("<think>") > tail.rfind("</think>");
    let reply = py_strip(g.text.rsplit("</think>").next().unwrap_or_default()).to_string();
    let mut extra = Map::new();
    extra.insert("raw".into(), json!(g.text));
    extra.insert("new_tokens".into(), json!(g.pieces.len()));
    Row {
        id: q.id.clone(),
        calls: parse::parse_calls(&reply),
        started: parse::started(&reply),
        p_call: decision_p(&g.pieces, &g.p_call, in_think),
        truncated: Some(!g.pieces.is_empty() && !g.stopped),
        prompt_tokens: g.prompt_tokens,
        // `round(seconds, 2)`: the nearest decimal to the exact value, ties to even.
        seconds: format!("{:.2}", g.seconds).parse().unwrap_or(g.seconds),
        reply,
        margin: None,
        decision_piece: None,
        error: None,
        extra,
    }
}

/// The cache key of a row: a row on disk is reused only when its key is the key of today's
/// prompt and settings. Versioned, so rows from the Python capri are never taken for these.
///
/// Python's `row_key` is the SHA-1 of the same four values as JSON; this one adds the version and
/// a prefix that says which build wrote the row.
pub fn key(prompt: &str, max_tokens: usize, call_token: Option<&str>, dtype: &str) -> String {
    use sha1::{Digest, Sha1};
    let hashed = json!([KEY_VERSION, prompt, max_tokens, call_token, dtype]).to_string();
    let hex: String = Sha1::digest(hashed.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    format!("rs{KEY_VERSION}-{hex}")
}

/// Raise when a change to an engine or to `row` makes rows on disk wrong for the same prompt.
const KEY_VERSION: u32 = 1;
