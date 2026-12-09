//! A .gguf through llama.cpp, every layer on the GPU when there is one. Port of `capri.engines.GGUF`
//! and `_greedy`.
use crate::Engine;
use capri_core::run::{Generation, Settings};
use std::path::Path;

pub struct Gguf {}

impl Gguf {
    pub fn load(path: &Path, n_ctx: u32, settings: &Settings) -> Result<Self, String> {
        let _ = (path, n_ctx, settings);
        todo!("port engines.GGUF.__init__")
    }
}

impl Engine for Gguf {
    fn generate(&mut self, prompt: &str) -> Result<Generation, String> {
        let _ = prompt;
        todo!("port engines.GGUF.generate")
    }
}
