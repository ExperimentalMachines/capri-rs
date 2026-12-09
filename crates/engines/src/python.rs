//! The Python half as a child process: it renders prompts with the reference's chat template and
//! runs the unquantised reference. The protocol is in `docs/engines.md`; the script is
//! `python/capri_ref.py`, compiled into this crate and written out before it is started.
use crate::Engine;
use capri_core::model::Case;
use capri_core::run::{Generation, Settings};
use serde_json::Value;
use std::path::Path;

/// The script the child runs.
pub const SCRIPT: &str = include_str!("../../../python/capri_ref.py");

/// What the reference's tokenizer says about itself.
pub struct Info {
    /// The chat template's source, in which the call opener is looked for.
    pub chat_template: String,
    pub eos_token: Option<String>,
}

pub struct Python {}

/// How to start the Python half.
pub struct Start<'a> {
    /// The interpreter: one that has transformers and torch.
    pub interpreter: &'a str,
    pub reference: &'a str,
    pub template: Option<&'a Path>,
    pub template_kwargs: &'a Value,
    pub device: &'a str,
    pub dtype: &'a str,
    /// Where the script is written.
    pub work_dir: &'a Path,
}

impl Python {
    pub fn start(start: &Start) -> Result<Self, String> {
        let _ = start;
        todo!()
    }

    pub fn info(&mut self) -> Result<Info, String> {
        todo!()
    }

    /// The case's conversation and tools as the prompt every engine is given.
    pub fn render(&mut self, q: &Case) -> Result<String, String> {
        let _ = q;
        todo!()
    }

    /// The unquantised reference as an engine. The model is loaded on the first prompt.
    pub fn reference(&mut self, settings: &Settings) -> Reference<'_> {
        let _ = settings;
        todo!()
    }
}

pub struct Reference<'a> {
    #[allow(dead_code)]
    python: &'a mut Python,
}

impl Engine for Reference<'_> {
    fn generate(&mut self, prompt: &str) -> Result<Generation, String> {
        let _ = prompt;
        todo!()
    }
}
