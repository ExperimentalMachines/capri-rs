//! The row cache: what is reused, what is run again, and what a stopped run leaves behind.
use capri_core::model::Case;
use capri_core::run::{self, Generation};
use capri_core::suites;
use capri_engines::cache::{Asked, Cache};
use capri_engines::Engine;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Answers every prompt with the same text, counts the prompts, and fails from the `fail_at`th on.
struct Fixed {
    text: &'static str,
    asked: usize,
    fail_at: usize,
}

impl Engine for Fixed {
    fn generate(&mut self, _prompt: &str) -> Result<Generation, String> {
        self.asked += 1;
        if self.asked >= self.fail_at {
            return Err("out of memory".into());
        }
        Ok(Generation { pieces: vec![self.text.into(), "<eos>".into()], p_call: vec![Some(0.25), Some(0.0)], text: self.text.into(), stopped: true, prompt_tokens: 3, seconds: 1.0 })
    }
}

fn fixed(text: &'static str) -> Fixed {
    Fixed { text, asked: 0, fail_at: usize::MAX }
}

struct Run {
    questions: Vec<Case>,
    prompts: HashMap<String, String>,
    keys: HashMap<String, String>,
}

fn asked(max_tokens: usize) -> Run {
    let questions = suites::load("search", Some(4), None, None).unwrap();
    let prompts: HashMap<String, String> = questions.iter().map(|q| (q.id.clone(), format!("<user>{}<assistant>", q.question))).collect();
    let keys = prompts.iter().map(|(id, p)| (id.clone(), run::key(p, max_tokens, Some("<tool_call>"), "float32"))).collect();
    Run { questions, prompts, keys }
}

impl Run {
    fn asked(&self) -> Asked<'_> {
        Asked { questions: &self.questions, prompts: &self.prompts, keys: &self.keys }
    }
}

fn file(test: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{test}.jsonl"));
    let _ = std::fs::remove_file(&path);
    path
}

#[test]
fn rows_are_written_once_and_reused_while_the_key_holds() {
    let path = file("reuse");
    let run = asked(384);
    let asked_first = run.asked();
    let mut engine = fixed("Paris.");
    let mut cache = Cache::open(&path, asked_first).unwrap();
    assert!(!cache.complete());
    cache.fill(&mut engine).unwrap();
    assert!(cache.complete());
    let first = cache.into_rows();
    assert_eq!(engine.asked, 4);
    assert_eq!(first[&run.questions[0].id].reply, "Paris.");
    assert_eq!(first[&run.questions[0].id].extra["key"], run.keys[&run.questions[0].id].as_str());
    let written = std::fs::read_to_string(&path).unwrap();
    assert_eq!(written.lines().count(), 4);

    // The same run again: nothing to generate, the same rows, the file untouched.
    let cache = Cache::open(&path, asked_first).unwrap();
    assert!(cache.complete());
    assert_eq!(cache.into_rows(), first);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), written);

    // Other settings: every key differs, every row is run again, and the newer line wins.
    let other = asked(1024);
    let asked_other = other.asked();
    let mut cache = Cache::open(&path, asked_other).unwrap();
    assert!(!cache.complete());
    cache.fill(&mut fixed("Rome.")).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 8);
    assert_eq!(Cache::open(&path, asked_other).unwrap().into_rows()[&other.questions[0].id].reply, "Rome.");
    assert_eq!(Cache::open(&path, asked_first).unwrap().into_rows()[&run.questions[0].id].reply, "Paris.");
}

#[test]
fn a_run_that_stops_keeps_its_rows_and_the_next_one_finishes_it() {
    let path = file("stopped");
    let run = asked(384);
    let asked = run.asked();
    let mut cache = Cache::open(&path, asked).unwrap();
    let message = cache.fill(&mut Fixed { text: "Paris.", asked: 0, fail_at: 3 }).unwrap_err();
    assert_eq!(message, format!("case {}: out of memory", run.questions[2].id));
    // Killed while it wrote the third row: half a line, with no end.
    let mut text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text.lines().count(), 2);
    text.push_str("{\"id\": \"search-");
    std::fs::write(&path, &text).unwrap();

    let mut engine = fixed("Rome.");
    let mut cache = Cache::open(&path, asked).unwrap();
    assert!(!cache.complete());
    cache.fill(&mut engine).unwrap();
    assert_eq!(engine.asked, 2);
    let rows = cache.into_rows();
    let replies: Vec<&str> = run.questions.iter().map(|q| rows[&q.id].reply.as_str()).collect();
    assert_eq!(replies, ["Paris.", "Paris.", "Rome.", "Rome."]);
    // The half line did not swallow the row after it.
    let reread = Cache::open(&path, asked).unwrap();
    assert!(reread.complete());
    assert_eq!(reread.into_rows(), rows);
}

#[test]
fn a_reply_with_a_line_separator_stays_one_line() {
    let path = file("separator");
    let run = asked(384);
    let asked = run.asked();
    Cache::open(&path, asked).unwrap().fill(&mut fixed("one\u{2028}two\u{85}three")).unwrap();
    let cache = Cache::open(&path, asked).unwrap();
    assert!(cache.complete());
    assert_eq!(cache.into_rows()[&run.questions[0].id].reply, "one\u{2028}two\u{85}three");
}
