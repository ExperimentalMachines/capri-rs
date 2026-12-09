//! The engines capri runs prompts through. Each takes the prompt as text, tokenises it itself,
//! decodes greedily, and answers with a `Generation`; `capri_core::run::row` turns that into a row.
use capri_core::run::Generation;

pub mod cache;
#[cfg(feature = "gguf")]
pub mod gguf;
pub mod python;

pub trait Engine {
    /// Answer one prompt greedily, with the settings the engine was made with.
    fn generate(&mut self, prompt: &str) -> Result<Generation, String>;
}
