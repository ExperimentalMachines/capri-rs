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
    /// The call-opening token's logit minus the largest other logit at each step: one per piece,
    /// `None` when the engine has no such token. Positive when the token was chosen, negative
    /// when another was, zero when it tied for the largest (the engine then took the lower id).
    #[serde(default)]
    pub call_margin: Vec<Option<f64>>,
    /// The new tokens decoded together, stop tokens left out.
    pub text: String,
    /// Whether a stop token ended the reply. False: it ran into `max_new`.
    pub stopped: bool,
    pub prompt_tokens: u64,
    pub seconds: f64,
}

/// The step at which the model decides: the first reply token that is not inside a think block
/// and not whitespace. `p_call`, `margin` and `decision_piece` of a row are all read at this step.
pub fn decision_step(pieces: &[String], mut in_think: bool) -> Option<usize> {
    for (step, piece) in pieces.iter().enumerate() {
        if piece.contains("<think>") {
            in_think = true;
        } else if piece.contains("</think>") {
            in_think = false;
        } else if !in_think && !py_strip(piece).is_empty() {
            return Some(step);
        }
    }
    None
}

/// p(call) at the decision step. As Python's `zip(pieces, p)`, it looks no further than the
/// shorter of the two.
pub fn decision_p(pieces: &[String], p: &[Option<f64>], in_think: bool) -> Option<f64> {
    decision_step(&pieces[..pieces.len().min(p.len())], in_think).and_then(|step| p[step])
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
    // A step counts only when the engine gave a p(call) for it, as in `decision_p`.
    let step = decision_step(&g.pieces[..g.pieces.len().min(g.p_call.len())], in_think);
    Row {
        id: q.id.clone(),
        calls: parse::parse_calls(&reply),
        started: parse::started(&reply),
        p_call: step.and_then(|step| g.p_call[step]),
        truncated: Some(!g.pieces.is_empty() && !g.stopped),
        prompt_tokens: g.prompt_tokens,
        // `round(seconds, 2)`: the nearest decimal to the exact value, ties to even.
        seconds: format!("{:.2}", g.seconds).parse().unwrap_or(g.seconds),
        reply,
        margin: step.and_then(|step| *g.call_margin.get(step)?),
        decision_piece: step.map(|step| g.pieces[step].clone()),
        error: None,
        extra,
    }
}

/// The row of a case the engine could not answer: no calls, an empty reply, and why.
pub fn failed(q: &Case, error: String) -> Row {
    Row {
        id: q.id.clone(),
        calls: Vec::new(),
        started: false,
        reply: String::new(),
        p_call: None,
        truncated: None,
        prompt_tokens: 0,
        seconds: 0.0,
        margin: None,
        decision_piece: None,
        error: Some(error),
        extra: Map::new(),
    }
}

/// What an engine says about itself: enough to tell which build of which library gave a row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Description {
    /// The library that ran the model: `llama-cpp-2`, `transformers`.
    pub library: String,
    pub version: String,
    /// What computes under the library: `llama.cpp <commit>`, `torch <version>`.
    pub build: String,
    pub device: String,
    /// The precision of the weights: the file's quantisation, or the dtype the reference was loaded as.
    pub dtype: String,
    /// The context length in tokens, when the engine has one.
    pub n_ctx: Option<u64>,
}

/// The cache key of a row: a row on disk is reused only when its key is the key of today's
/// prompt, settings and engine. Versioned, so rows from the Python capri are never taken for these.
///
/// Python's `row_key` is the SHA-1 of the prompt, the token limit, the call token and the
/// reference's dtype as JSON. This one takes the engine's own description in place of that dtype,
/// so a row from another library version, device, precision or context length is generated again;
/// and it adds the version and a prefix that says which build wrote the row.
pub fn key(prompt: &str, max_tokens: usize, call_token: Option<&str>, engine: &Description) -> String {
    use sha1::{Digest, Sha1};
    let hashed = json!([KEY_VERSION, prompt, max_tokens, call_token, engine]).to_string();
    let hex: String = Sha1::digest(hashed.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    format!("rs{KEY_VERSION}-{hex}")
}

/// Raise when a change to an engine or to `row` makes rows on disk wrong for the same prompt.
/// 2: the key holds the engine's description, and rows carry `margin` and `decision_piece`.
const KEY_VERSION: u32 = 2;
