//! An engine's rows on disk: `<name>.jsonl`, one row per line with the `key` of the prompt and
//! settings it answered. Port of `cli._cached_run`, split in two so that an engine is loaded only
//! when a row is missing.
use crate::{Engine, Failure};
use capri_core::model::{Case, Row, Rows};
use capri_core::run;
use serde_json::json;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// What a run asks one engine: the cases, and for each case id its prompt and the key of that
/// prompt, the settings and the engine.
#[derive(Clone, Copy)]
pub struct Asked<'a> {
    pub questions: &'a [Case],
    pub prompts: &'a HashMap<String, String>,
    pub keys: &'a HashMap<String, String>,
}

pub struct Cache<'a> {
    path: PathBuf,
    asked: Asked<'a>,
    have: Rows,
}

impl<'a> Cache<'a> {
    /// The rows in `path` that answer what is asked today. The last good line for a case wins.
    ///
    /// Divergences from Python, which stops with a traceback on both: a line that is not a row (a
    /// run killed while it wrote one) is passed over, and its case is run again; and lines end at
    /// `\n` only, where `str.splitlines` also cuts inside a reply that holds U+2028 or U+0085.
    pub fn open(path: &Path, asked: Asked<'a>) -> Result<Self, String> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let mut have = Rows::new();
        for row in text.split('\n').filter_map(|line| serde_json::from_str::<Row>(line).ok()) {
            if asked.keys.get(&row.id).is_some_and(|key| row.extra.get("key") == Some(&json!(key))) {
                have.insert(row.id.clone(), row);
            }
        }
        Ok(Cache { path: path.to_path_buf(), asked, have })
    }

    /// Whether every case has its row, so that no engine is needed.
    pub fn complete(&self) -> bool {
        self.asked.questions.iter().all(|q| self.have.contains_key(&q.id))
    }

    /// Runs the cases that have no row through the engine. Each row is appended and flushed as
    /// it lands, so a run that stops keeps what it has. A row with `error` is kept and reused like
    /// any other: to ask again, take its line out of the file.
    pub fn fill(&mut self, engine: &mut dyn Engine) -> Result<(), String> {
        let Asked { questions, prompts, keys } = self.asked;
        let missing: Vec<&Case> = questions.iter().filter(|q| !self.have.contains_key(&q.id)).collect();
        let name = self.path.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
        eprintln!("{name}: running {} rows ({} cached)", missing.len(), questions.len() - missing.len());
        let wrong = |e: std::io::Error| format!("{}: {e}", self.path.display());
        let mut file = std::fs::OpenOptions::new().create(true).read(true).append(true).open(&self.path).map_err(wrong)?;
        // A run killed while it wrote a line leaves one with no end: end it, so the next row gets its own line.
        let mut last = [b'\n'];
        if file.seek(SeekFrom::End(-1)).is_ok() {
            file.read_exact(&mut last).map_err(wrong)?;
        }
        if last != [b'\n'] {
            file.write_all(b"\n").map_err(wrong)?;
        }
        for q in missing {
            let (Some(prompt), Some(key)) = (prompts.get(&q.id), keys.get(&q.id)) else {
                return Err(format!("no prompt for case {}", q.id));
            };
            // A case the engine could not answer keeps its place as a row that says why; an
            // engine that is gone stops the run, and Python stops on both.
            let mut row = match engine.generate(prompt) {
                Ok(generation) => run::row(q, prompt, &generation),
                Err(Failure::Case(error)) => run::failed(q, error),
                Err(Failure::Engine(error)) => return Err(format!("case {}: {error}", q.id)),
            };
            row.extra.insert("key".into(), json!(key));
            let line = serde_json::to_string(&row).map_err(|e| format!("case {}: {e}", q.id))?;
            file.write_all(format!("{line}\n").as_bytes()).and_then(|()| file.flush()).map_err(wrong)?;
            let short = |s: &str, n: usize| s.chars().take(n).collect::<String>();
            if let Some(error) = &row.error {
                eprintln!("  {:<40} error: {error}", short(&q.id, 40));
            } else {
                let called = row.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(",");
                let p = row.p_call.map_or("  n/a".to_string(), |p| format!("{p:.3}"));
                eprintln!("  {:<40} {:<14} p={p} {:?}", short(&q.id, 40), if called.is_empty() { "-" } else { &called }, short(&q.question, 60));
            }
            self.have.insert(q.id.clone(), row);
        }
        Ok(())
    }

    pub fn into_rows(self) -> Rows {
        self.have
    }
}
