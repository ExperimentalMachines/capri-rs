//! A .gguf through llama.cpp, every layer on the GPU when there is one. Port of `capri.engines.GGUF`
//! and `_greedy`, with the bookkeeping `cli.run_engine` does around them.
//!
//! The context is set up as llama-cpp-python's `Llama(n_ctx=..., n_gpu_layers=-1)` sets it up
//! (batches of 512, flash attention off, half the cores for single tokens), so that the two builds
//! ask llama.cpp for the same computation.
use crate::Engine;
use capri_core::parse::CALL_OPENERS;
use capri_core::run::{Generation, Settings};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

/// llama-cpp-python's default `n_batch` and `n_ubatch`.
const N_BATCH: u32 = 512;

/// llama.cpp is started once per process and says nothing, as with `verbose=False`. With
/// `CAPRI_LLAMA_LOG` set it writes its log to stderr, which is where it says why a file did not load.
fn backend() -> Result<&'static LlamaBackend, String> {
    static BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();
    let started = BACKEND.get_or_init(|| {
        if std::env::var_os("CAPRI_LLAMA_LOG").is_none() {
            llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
        }
        LlamaBackend::init().map_err(|e| format!("llama.cpp: {e}"))
    });
    started.as_ref().map_err(String::clone)
}

/// The weights of one file.
pub struct Gguf {
    model: LlamaModel,
}

impl Gguf {
    pub fn load(path: &Path) -> Result<Self, String> {
        // `n_gpu_layers=-1`: every layer.
        let params = LlamaModelParams::default().with_n_gpu_layers(u32::MAX);
        let model = LlamaModel::load_from_file(backend()?, path, &params).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Gguf { model })
    }

    /// The file as an engine: a context of `n_ctx` tokens (0: the length the model was trained
    /// with), and the tokens the settings name.
    pub fn session(&self, n_ctx: u32, settings: &Settings) -> Result<Session<'_>, String> {
        let n_batch = N_BATCH.min(if n_ctx == 0 { self.model.n_ctx_train() } else { n_ctx });
        let cores = std::thread::available_parallelism().map_or(1, |n| i32::try_from(n.get()).unwrap_or(i32::MAX));
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(n_batch)
            .with_n_ubatch(n_batch)
            .with_n_threads((cores / 2).max(1))
            .with_n_threads_batch(cores)
            .with_flash_attention_policy(llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_DISABLED);
        let ctx = self.model.new_context(backend()?, params).map_err(|e| format!("llama.cpp: {e}"))?;
        // `run_engine`: the call token when it was named, else the first opener the model has. A
        // named token the model does not have as one token is not tracked at all.
        let call_id = match settings.call_token.as_deref().filter(|t| !t.is_empty()) {
            Some(token) => self.token_id(token),
            None => CALL_OPENERS.iter().find_map(|o| self.token_id(o)),
        };
        let stop_ids = settings.stop_strings.iter().filter(|s| !s.is_empty()).filter_map(|s| self.token_id(s)).collect();
        Ok(Session { model: &self.model, ctx, batch: LlamaBatch::new(n_batch as usize, 1), n_batch: n_batch as usize, call_id, stop_ids, max_new: settings.max_new })
    }

    /// `GGUF.tokenize`: no BOS added, special tokens parsed.
    fn tokenize(&self, text: &str) -> Vec<LlamaToken> {
        self.model.vocab().tokenize(text.as_bytes(), false, true)
    }

    /// The id of `s` when the model has it as one token.
    fn token_id(&self, s: &str) -> Option<LlamaToken> {
        match self.tokenize(s)[..] {
            [id] => Some(id),
            _ => None,
        }
    }
}

/// One file, loaded and ready to answer prompts one after another.
pub struct Session<'m> {
    model: &'m LlamaModel,
    ctx: LlamaContext<'m>,
    batch: LlamaBatch<'static>,
    n_batch: usize,
    call_id: Option<LlamaToken>,
    stop_ids: Vec<LlamaToken>,
    max_new: usize,
}

impl Session<'_> {
    /// `Llama.eval`: the tokens in batches, at the positions from `at` on, logits kept for the
    /// last token of each batch.
    fn eval(&mut self, tokens: &[LlamaToken], at: usize) -> Result<(), String> {
        let mut pos = i32::try_from(at).map_err(|_| "the prompt is too long".to_string())?;
        for chunk in tokens.chunks(self.n_batch) {
            self.batch.clear();
            for (i, token) in chunk.iter().enumerate() {
                self.batch.add(*token, pos, &[0], i + 1 == chunk.len()).map_err(|e| format!("llama.cpp: {e}"))?;
                pos += 1;
            }
            self.ctx.decode(&mut self.batch).map_err(|e| format!("llama.cpp: {e} ({} tokens in a context of {})", at + tokens.len(), self.ctx.n_ctx()))?;
        }
        Ok(())
    }

    /// `GGUF.decode`: the tokens' bytes, special tokens written out, read as UTF-8 with U+FFFD
    /// for what is not.
    ///
    /// Divergence: llama-cpp-python 0.3.37 reads each token into 32 bytes and silently drops a
    /// token whose text is longer, so such a token is missing from the Python capri's reply. Here
    /// it is kept: the reference engine keeps it too, and a reply that differs from the
    /// reference's only because the harness lost a token is a false difference.
    fn decode(&self, tokens: &[LlamaToken]) -> String {
        let vocab = self.model.vocab();
        let mut bytes = Vec::new();
        for token in tokens {
            vocab.token_to_piece_into(*token, &mut bytes, true, None);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

impl Engine for Session<'_> {
    fn generate(&mut self, prompt: &str) -> Result<Generation, String> {
        let ids = self.model.vocab().tokenize(prompt.as_bytes(), false, true);
        if ids.is_empty() {
            return Err("the prompt has no tokens".into());
        }
        let started = Instant::now();
        // `Llama.reset` and the start of `Llama.eval`: forget the last prompt. Python removes
        // positions 0 on of every sequence (`seq_rm(-1, 0, -1)`), which this llama.cpp refuses
        // for a model with recurrent state such as LFM3; clearing the memory is the same request.
        self.ctx.clear_kv_cache();
        self.eval(&ids, 0)?;
        let (mut out, mut p_call) = (Vec::new(), Vec::new());
        // `_greedy`.
        for _ in 0..self.max_new {
            // The last position's logits, straight from the context.
            let logits = self.ctx.get_logits_ith(-1);
            p_call.push(self.call_id.and_then(|id| probability(logits, id)));
            let token = arg_max(logits);
            out.push(token);
            if self.stop_ids.contains(&token) {
                break;
            }
            self.eval(&[token], ids.len() + out.len() - 1)?;
        }
        let seconds = started.elapsed().as_secs_f64();
        let stopped = out.last().is_some_and(|t| self.stop_ids.contains(t));
        let kept: Vec<LlamaToken> = out.iter().copied().filter(|t| !self.stop_ids.contains(t)).collect();
        Ok(Generation {
            pieces: out.iter().map(|t| self.decode(&[*t])).collect(),
            p_call,
            text: self.decode(&kept),
            stopped,
            prompt_tokens: ids.len() as u64,
            seconds,
        })
    }
}

/// `numpy.argmax`: the first of the largest.
fn arg_max(logits: &[f32]) -> LlamaToken {
    let mut best = 0;
    for (i, logit) in logits.iter().enumerate() {
        if *logit > logits[best] {
            best = i;
        }
    }
    LlamaToken::new(best as i32)
}

/// Softmax over the whole vocabulary in float64, as `_greedy` computes it, at one token.
fn probability(logits: &[f32], LlamaToken(id): LlamaToken) -> Option<f64> {
    let at = f64::from(*logits.get(usize::try_from(id).ok()?)?);
    let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let sum: f64 = logits.iter().map(|l| (f64::from(*l) - max).exp()).sum();
    Some((at - max).exp() / sum)
}
