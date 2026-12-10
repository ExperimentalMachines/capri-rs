//! A .gguf through llama.cpp, every layer on the GPU when there is one. Port of `capri.engines.GGUF`
//! and `_greedy`, with the bookkeeping `cli.run_engine` does around them.
//!
//! The context is set up as llama-cpp-python's `Llama(n_ctx=..., n_gpu_layers=-1)` sets it up
//! (batches of 512, flash attention off, half the cores for single tokens), so that the two builds
//! ask llama.cpp for the same computation.
use crate::{Engine, Failure};
use capri_core::parse::CALL_OPENERS;
use capri_core::run::{Description, Generation, Settings};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::LlamaBackendDeviceType;
use std::cell::OnceCell;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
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

/// One .gguf file. Nothing is read until it is asked for.
pub struct Gguf {
    path: PathBuf,
    model: OnceCell<LlamaModel>,
}

impl Gguf {
    pub fn new(path: &Path) -> Self {
        Gguf { path: path.to_path_buf(), model: OnceCell::new() }
    }

    /// The weights, loaded the first time they are needed.
    fn model(&self) -> Result<&LlamaModel, String> {
        if self.model.get().is_none() {
            // `n_gpu_layers=-1`: every layer.
            let params = LlamaModelParams::default().with_n_gpu_layers(u32::MAX);
            let model = LlamaModel::load_from_file(backend()?, &self.path, &params).map_err(|e| format!("{}: {e}", self.path.display()))?;
            let _ = self.model.set(model);
        }
        self.model.get().ok_or_else(|| format!("{}: not loaded", self.path.display()))
    }

    /// What the file's header says: its quantisation and the context length it was trained with.
    /// Read from the loaded model when there is one, else from the header alone, without the weights.
    fn header(&self) -> Result<(String, u32), String> {
        let read = |model: &LlamaModel| {
            let file_type = model.meta_val_str("general.file_type").ok().and_then(|v| v.parse::<u32>().ok());
            (file_type.map_or("unknown".to_string(), file_type_name), model.n_ctx_train())
        };
        if let Some(model) = self.model.get() {
            return Ok(read(model));
        }
        let params = LlamaModelParams::default().with_vocab_only(true);
        let header = LlamaModel::load_from_file(backend()?, &self.path, &params).map_err(|e| format!("{}: {e}", self.path.display()))?;
        Ok(read(&header))
    }

    /// The file as an engine: a context of `n_ctx` tokens (0: the length the model was trained
    /// with), and the tokens the settings name.
    pub fn session(&self, n_ctx: u32, settings: &Settings) -> Session<'_> {
        Session { file: self, n_ctx, settings: settings.clone(), loaded: None }
    }
}

/// `GGUF.tokenize`: no BOS added, special tokens parsed.
fn tokenize(model: &LlamaModel, text: &str) -> Vec<LlamaToken> {
    model.vocab().tokenize(text.as_bytes(), false, true)
}

/// The id of `s` when the model has it as one token.
fn token_id(model: &LlamaModel, s: &str) -> Option<LlamaToken> {
    match tokenize(model, s)[..] {
        [id] => Some(id),
        _ => None,
    }
}

/// llama.cpp's name for `general.file_type`, without its `MOSTLY_`: what most of the weights are stored as.
fn file_type_name(file_type: u32) -> String {
    use llama_cpp_sys_2 as sys;
    let known = [
        (sys::LLAMA_FTYPE_ALL_F32, "F32"),
        (sys::LLAMA_FTYPE_MOSTLY_F16, "F16"),
        (sys::LLAMA_FTYPE_MOSTLY_BF16, "BF16"),
        (sys::LLAMA_FTYPE_MOSTLY_Q8_0, "Q8_0"),
        (sys::LLAMA_FTYPE_MOSTLY_Q6_K, "Q6_K"),
        (sys::LLAMA_FTYPE_MOSTLY_Q5_K_M, "Q5_K_M"),
        (sys::LLAMA_FTYPE_MOSTLY_Q5_K_S, "Q5_K_S"),
        (sys::LLAMA_FTYPE_MOSTLY_Q5_0, "Q5_0"),
        (sys::LLAMA_FTYPE_MOSTLY_Q4_K_M, "Q4_K_M"),
        (sys::LLAMA_FTYPE_MOSTLY_Q4_K_S, "Q4_K_S"),
        (sys::LLAMA_FTYPE_MOSTLY_Q4_0, "Q4_0"),
        (sys::LLAMA_FTYPE_MOSTLY_Q3_K_L, "Q3_K_L"),
        (sys::LLAMA_FTYPE_MOSTLY_Q3_K_M, "Q3_K_M"),
        (sys::LLAMA_FTYPE_MOSTLY_Q3_K_S, "Q3_K_S"),
        (sys::LLAMA_FTYPE_MOSTLY_Q2_K, "Q2_K"),
    ];
    known.iter().find(|(id, _)| u32::try_from(*id).ok() == Some(file_type)).map_or_else(|| format!("file type {file_type}"), |(_, name)| name.to_string())
}

/// One file as an engine. The weights and the context are made on the first prompt.
pub struct Session<'m> {
    file: &'m Gguf,
    n_ctx: u32,
    settings: Settings,
    loaded: Option<Loaded<'m>>,
}

/// The weights, a context over them, and the tokens the settings name.
struct Loaded<'m> {
    model: &'m LlamaModel,
    ctx: LlamaContext<'m>,
    batch: LlamaBatch<'static>,
    n_batch: usize,
    call_id: Option<LlamaToken>,
    stop_ids: Vec<LlamaToken>,
}

impl<'m> Session<'m> {
    fn load(&mut self) -> Result<&mut Loaded<'m>, String> {
        if self.loaded.is_none() {
            let (model, n_ctx, settings) = (self.file.model()?, self.n_ctx, &self.settings);
            let n_batch = N_BATCH.min(if n_ctx == 0 { model.n_ctx_train() } else { n_ctx });
            let cores = std::thread::available_parallelism().map_or(1, |n| i32::try_from(n.get()).unwrap_or(i32::MAX));
            let params = LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(n_ctx))
                .with_n_batch(n_batch)
                .with_n_ubatch(n_batch)
                .with_n_threads((cores / 2).max(1))
                .with_n_threads_batch(cores)
                .with_flash_attention_policy(llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_DISABLED);
            let ctx = model.new_context(backend()?, params).map_err(|e| format!("llama.cpp: {e}"))?;
            // `run_engine`: the call token when it was named, else the first opener the model has. A
            // named token the model does not have as one token is not tracked at all.
            let call_id = match settings.call_token.as_deref().filter(|t| !t.is_empty()) {
                Some(token) => token_id(model, token),
                None => CALL_OPENERS.iter().find_map(|o| token_id(model, o)),
            };
            let stop_ids = settings.stop_strings.iter().filter(|s| !s.is_empty()).filter_map(|s| token_id(model, s)).collect();
            self.loaded = Some(Loaded { model, ctx, batch: LlamaBatch::new(n_batch as usize, 1), n_batch: n_batch as usize, call_id, stop_ids });
        }
        self.loaded.as_mut().ok_or_else(|| "llama.cpp: not loaded".to_string())
    }
}

impl Loaded<'_> {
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
    /// The device is where llama.cpp puts the layers when it is asked to offload all of them:
    /// the GPUs it was built for and finds, else the CPU.
    fn describe(&mut self) -> Result<Description, String> {
        let (dtype, n_ctx_train) = self.file.header()?;
        let gpus: Vec<String> = llama_cpp_2::list_llama_ggml_backend_devices()
            .into_iter()
            .filter(|d| matches!(d.device_type, LlamaBackendDeviceType::Gpu | LlamaBackendDeviceType::IntegratedGpu))
            .map(|d| format!("{} ({})", d.backend, d.description))
            .collect();
        Ok(Description {
            library: "llama-cpp-2".into(),
            version: env!("CAPRI_LLAMA_CPP_2").into(),
            build: format!("llama.cpp {}", env!("CAPRI_LLAMA_CPP")),
            device: if gpus.is_empty() { "cpu".into() } else { gpus.join(", ") },
            dtype,
            n_ctx: Some(u64::from(if self.n_ctx == 0 { n_ctx_train } else { self.n_ctx })),
        })
    }

    /// A prompt that does not fit the context, and a reply that runs out of it, are the case's
    /// failure. The Python capri stops the whole run on both, with llama-cpp-python's error.
    fn generate(&mut self, prompt: &str) -> Result<Generation, Failure> {
        let max_new = self.settings.max_new;
        let this = self.load().map_err(Failure::Engine)?;
        let ids = tokenize(this.model, prompt);
        if ids.is_empty() {
            return Err(Failure::Case("the prompt has no tokens".into()));
        }
        let n_ctx = this.ctx.n_ctx() as usize;
        if ids.len() > n_ctx {
            return Err(Failure::Case(format!("the prompt has {} tokens and the context holds {n_ctx}", ids.len())));
        }
        let started = Instant::now();
        // `Llama.reset` and the start of `Llama.eval`: forget the last prompt. Python removes
        // positions 0 on of every sequence (`seq_rm(-1, 0, -1)`), which this llama.cpp refuses
        // for a model with recurrent state such as LFM3; clearing the memory is the same request.
        this.ctx.clear_kv_cache();
        this.eval(&ids, 0).map_err(Failure::Case)?;
        let (mut out, mut p_call, mut call_margin) = (Vec::new(), Vec::new(), Vec::new());
        // `_greedy`.
        for _ in 0..max_new {
            // The last position's logits, straight from the context.
            let logits = this.ctx.get_logits_ith(-1);
            p_call.push(this.call_id.and_then(|id| probability(logits, id)));
            call_margin.push(this.call_id.and_then(|id| margin(logits, id)));
            let token = arg_max(logits);
            out.push(token);
            if this.stop_ids.contains(&token) {
                break;
            }
            if ids.len() + out.len() > n_ctx {
                return Err(Failure::Case(format!("the reply ran out of context after {} tokens: the prompt has {} and the context holds {n_ctx}", out.len(), ids.len())));
            }
            this.eval(&[token], ids.len() + out.len() - 1).map_err(Failure::Case)?;
        }
        let seconds = started.elapsed().as_secs_f64();
        let stopped = out.last().is_some_and(|t| this.stop_ids.contains(t));
        let kept: Vec<LlamaToken> = out.iter().copied().filter(|t| !this.stop_ids.contains(t)).collect();
        Ok(Generation {
            pieces: out.iter().map(|t| this.decode(&[*t])).collect(),
            p_call,
            call_margin,
            text: this.decode(&kept),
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

/// The logit of one token minus the largest logit of any other token. `None` when that is not a
/// number (a logit is infinite or missing).
fn margin(logits: &[f32], LlamaToken(id): LlamaToken) -> Option<f64> {
    let at = usize::try_from(id).ok()?;
    let other = logits.iter().enumerate().filter(|(i, _)| *i != at).map(|(_, l)| *l).fold(f32::NEG_INFINITY, f32::max);
    Some(f64::from(*logits.get(at)?) - f64::from(other)).filter(|m| m.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_margin_is_positive_exactly_when_the_token_is_the_arg_max() {
        let logits = [0.5_f32, 2.0, -1.0, 2.0, 1.5];
        // A lone largest logit: chosen, and ahead by the gap to the runner-up.
        assert_eq!(margin(&[0.5, 3.0, -1.0], LlamaToken(1)), Some(2.5));
        assert_eq!(arg_max(&[0.5, 3.0, -1.0]), LlamaToken(1));
        // Not chosen: behind the largest by the gap.
        assert_eq!(margin(&logits, LlamaToken(4)), Some(-0.5));
        // A tie for the largest is zero from both sides; the lower id is the one chosen.
        assert_eq!(margin(&logits, LlamaToken(1)), Some(0.0));
        assert_eq!(margin(&logits, LlamaToken(3)), Some(0.0));
        assert_eq!(arg_max(&logits), LlamaToken(1));
        // No such token, and a margin that is not a number.
        assert_eq!(margin(&logits, LlamaToken(9)), None);
        assert_eq!(margin(&[f32::NEG_INFINITY, 1.0], LlamaToken(0)), None);
    }

    #[test]
    fn a_file_type_is_named_as_llama_cpp_names_it() {
        assert_eq!(file_type_name(15), "Q4_K_M");
        assert_eq!(file_type_name(1), "F16");
        assert_eq!(file_type_name(0), "F32");
        assert_eq!(file_type_name(999), "file type 999");
    }
}
