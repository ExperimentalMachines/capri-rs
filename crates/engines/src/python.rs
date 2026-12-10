//! The Python half as a child process: it renders prompts with the reference's chat template and
//! runs the unquantised reference. The protocol is in `docs/engines.md`; the script is
//! `python/capri_ref.py`, compiled into this crate and written out before it is started.
use crate::{Engine, Failure};
use capri_core::model::Case;
use capri_core::run::{Description, Generation, Settings};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

/// The script the child runs.
pub const SCRIPT: &str = include_str!("../../../python/capri_ref.py");

/// What the reference's tokenizer says about itself.
#[derive(Debug, Deserialize)]
pub struct Info {
    /// The chat template's source, in which the call opener is looked for.
    pub chat_template: String,
    pub eos_token: Option<String>,
}

/// The running child. Dropping it stops the child.
pub struct Python {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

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
    /// Writes the script into `work_dir` and starts it. What the child prints for people (its
    /// stderr) goes to this process's stderr.
    pub fn start(start: &Start) -> Result<Self, String> {
        let script = start.work_dir.join("capri_ref.py");
        std::fs::write(&script, SCRIPT).map_err(|e| format!("{}: {e}", script.display()))?;
        let mut command = Command::new(start.interpreter);
        command.arg(&script).args(["--reference", start.reference]);
        if let Some(template) = start.template {
            command.arg("--template").arg(template);
        }
        command.args(["--template-kwargs", &start.template_kwargs.to_string(), "--device", start.device, "--dtype", start.dtype]);
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().map_err(|e| format!("{}: {e} (the interpreter for the Python half: --python)", start.interpreter))?;
        match (child.stdin.take(), child.stdout.take()) {
            (Some(stdin), Some(stdout)) => Ok(Python { child, stdin, stdout: BufReader::new(stdout) }),
            _ => Err("the Python half has no pipes".into()),
        }
    }

    /// One request, one answer: the value under `ok`, or the child's own message as the failure.
    /// The failure is the case's when the child says so (`"case": true`); a child that is gone
    /// or answers with something else is the engine's.
    fn ask<T: DeserializeOwned>(&mut self, request: Value) -> Result<T, Failure> {
        let op = request["op"].as_str().unwrap_or_default().to_string();
        let sent = writeln!(self.stdin, "{request}").and_then(|()| self.stdin.flush());
        let mut line = String::new();
        let read = self.stdout.read_line(&mut line);
        if sent.is_err() || !matches!(read, Ok(n) if n > 0) {
            // A child that has gone said why on stderr; its exit status is what is left to add.
            let status = self.child.wait().map_or_else(|e| e.to_string(), |s| s.to_string());
            return Err(Failure::Engine(format!("the Python half stopped during {op} ({status})")));
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Answer<T> {
            Ok { ok: T },
            Error {
                error: String,
                #[serde(default)]
                case: bool,
            },
        }
        match serde_json::from_str(&line) {
            Ok(Answer::Ok { ok }) => Ok(ok),
            Ok(Answer::Error { error, case: true }) => Err(Failure::Case(error)),
            Ok(Answer::Error { error, case: false }) => Err(Failure::Engine(format!("the Python half could not {op}: {error}"))),
            Err(e) => Err(Failure::Engine(format!("the Python half answered {op} with something else ({e}): {}", line.trim_end().chars().take(200).collect::<String>()))),
        }
    }

    pub fn info(&mut self) -> Result<Info, String> {
        self.ask(json!({"op": "info"})).map_err(Failure::message)
    }

    /// The case's conversation and tools as the prompt every engine is given.
    pub fn render(&mut self, q: &Case) -> Result<String, String> {
        self.ask(json!({"op": "render", "messages": q.messages, "tools": q.tools})).map_err(Failure::message)
    }

    /// The unquantised reference as an engine. The model is loaded on the first prompt.
    pub fn reference(&mut self, settings: &Settings) -> Reference<'_> {
        Reference { python: self, settings: settings.clone() }
    }
}

impl Drop for Python {
    fn drop(&mut self) {
        // The child holds nothing that needs a clean exit, and a kill also ends one that hangs.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Reference<'a> {
    python: &'a mut Python,
    settings: Settings,
}

impl Engine for Reference<'_> {
    /// transformers and torch as the child has them, the device `auto` comes to, the dtype, and
    /// the longest input the model's configuration names. The child imports torch for this and
    /// loads no weights.
    fn describe(&mut self) -> Result<Description, String> {
        self.python.ask(json!({"op": "describe"})).map_err(Failure::message)
    }

    fn generate(&mut self, prompt: &str) -> Result<Generation, Failure> {
        let Settings { max_new, call_token, stop_strings } = &self.settings;
        self.python.ask(json!({"op": "generate", "prompt": prompt, "max_new": max_new, "call_token": call_token, "stop_strings": stop_strings}))
    }
}
