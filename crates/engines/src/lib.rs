//! The engines capri runs prompts through. Each takes the prompt as text, tokenises it itself,
//! decodes greedily, and answers with a `Generation`; `capri_core::run::row` turns that into a row.
use capri_core::run::{Description, Generation};

pub mod cache;
#[cfg(feature = "gguf")]
pub mod gguf;
pub mod python;

/// Why an engine has no `Generation` for a prompt.
#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    /// This prompt could not be answered (it does not fit the context, the library refused it).
    /// The engine takes the next prompt; the case gets a row with `error`.
    Case(String),
    /// The engine did not start or is gone. No prompt will be answered: the run stops.
    Engine(String),
}

impl Failure {
    pub fn message(self) -> String {
        match self {
            Failure::Case(message) | Failure::Engine(message) => message,
        }
    }
}

/// An engine is made without loading anything: it loads its model on the first prompt, so a run
/// whose rows are all on disk never loads one.
pub trait Engine {
    /// What will answer the prompts. Read without loading the weights, and the same before and
    /// after they are loaded: it is part of every row's cache key.
    fn describe(&mut self) -> Result<Description, String>;
    /// Answer one prompt greedily, with the settings the engine was made with.
    fn generate(&mut self, prompt: &str) -> Result<Generation, Failure>;
}
