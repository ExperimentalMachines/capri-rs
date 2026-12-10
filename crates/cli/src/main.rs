//! capri: does a quantised or exported model still decide to call its tools?
use capri_core::model::{Case, Report, Row, Rows};
use capri_core::run::{self, Description, Settings};
use capri_core::{grade, parse, report, suites};
use capri_engines::python::{Python, Start};
use capri_engines::cache::{Asked, Cache};
use capri_engines::Engine;
use clap::{Parser, Subcommand};
use indexmap::IndexMap;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "capri", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run every case through the unquantised reference and through each file, grade, and report.
    Run(RunArgs),
    /// Grade rows that engines already wrote and write report.md and report.json.
    Report(ReportArgs),
    /// Development: answer `{"fn": name, "args": [...]}` lines on stdin, one JSON value per line,
    /// so `tools/diff.py` can compare this build with the Python capri.
    #[command(hide = true)]
    Eval,
}

/// Which cases: the same flags for `run` and `report`.
#[derive(clap::Args)]
struct CaseArgs {
    /// Shipped suite, `all`, or a suite folder (repeatable; default: search)
    #[arg(long)]
    suite: Vec<String>,
    /// Your own cases .jsonl, with --tools (and optionally --prompt)
    #[arg(long)]
    cases: Option<String>,
    /// OpenAI function schema list for --cases
    #[arg(long)]
    tools: Option<PathBuf>,
    /// {"system": str, "preamble": [messages]} for --cases
    #[arg(long)]
    prompt: Option<PathBuf>,
    /// Evenly spaced subset of this many rows per suite
    #[arg(long)]
    limit: Option<usize>,
}

#[derive(clap::Args)]
struct RunArgs {
    /// HF repo or local dir of the unquantised source model; its chat template and tokenizer
    /// render every prompt. Not needed with --prompts, --no-reference-run and --call-token
    #[arg(long)]
    reference: Option<String>,
    /// .gguf to compare (repeatable)
    #[arg(long)]
    file: Vec<PathBuf>,
    #[command(flatten)]
    cases: CaseArgs,
    /// Jinja chat template file (default: the reference's)
    #[arg(long)]
    template: Option<PathBuf>,
    /// e.g. '{"enable_thinking": false}'
    #[arg(long, default_value = "{}")]
    template_kwargs: String,
    /// Token that opens a call (default: the one in the chat template)
    #[arg(long)]
    call_token: Option<String>,
    #[arg(long, default_value_t = 384)]
    max_tokens: usize,
    #[arg(long, default_value_t = 8192)]
    n_ctx: u32,
    /// Reference device: auto, cpu, mps, cuda
    #[arg(long, default_value = "auto")]
    device: String,
    /// Reference dtype
    #[arg(long, default_value = "float32")]
    dtype: String,
    /// Use the reference for the template only
    #[arg(long)]
    no_reference_run: bool,
    /// Rows the phone runner wrote, graded as engine <file stem>@phone (repeatable)
    #[arg(long, value_name = "FILE.jsonl")]
    phone: Vec<PathBuf>,
    /// The interpreter for the Python half: one that has transformers and torch
    #[arg(long, env = "CAPRI_PYTHON", default_value = "python3")]
    python: String,
    /// Prompts someone else rendered, as {"id", "prompt"} lines; with --no-reference-run and
    /// --call-token, Python is never started
    #[arg(long, value_name = "FILE.jsonl")]
    prompts: Option<PathBuf>,
    /// The engine that is the control: the same model unquantised, in the files' engine (an F16
    /// .gguf). Every other file's churn is then also read as the excess over the control's
    #[arg(long, value_name = "NAME")]
    control: Option<String>,
    #[arg(long, default_value = "capri-out")]
    out: PathBuf,
}

#[derive(clap::Args)]
struct ReportArgs {
    #[command(flatten)]
    cases: CaseArgs,
    /// An engine's rows, as NAME=FILE.jsonl (repeatable; `reference` is what the others are compared with)
    #[arg(long, value_name = "NAME=FILE")]
    rows: Vec<String>,
    /// Rows the phone runner wrote, graded as engine <file stem>@phone (repeatable)
    #[arg(long, value_name = "FILE.jsonl")]
    phone: Vec<PathBuf>,
    /// The engine that is the control: the same model unquantised, in the files' engine (an F16
    /// .gguf). Every other file's churn is then also read as the excess over the control's
    #[arg(long, value_name = "NAME")]
    control: Option<String>,
    #[arg(long, default_value = "capri-out")]
    out: PathBuf,
}

fn main() {
    let result = match Cli::parse().command {
        Command::Run(a) => run_run(a),
        Command::Report(a) => run_report(a),
        Command::Eval => run_eval(),
    };
    if let Err(message) = result {
        eprintln!("{message}");
        std::process::exit(1);
    }
}

fn load_suites(a: &CaseArgs) -> Result<IndexMap<String, Vec<Case>>, String> {
    let mut names: Vec<String> = Vec::new();
    let given = if a.suite.is_empty() && a.cases.is_none() { vec!["search".to_string()] } else { a.suite.clone() };
    for s in given {
        if s == "all" {
            names.extend(suites::shipped());
        } else {
            names.push(s);
        }
    }
    let mut by_suite = IndexMap::new();
    for n in names {
        let rows = suites::load(&n, a.limit, None, None)?;
        by_suite.insert(rows[0].suite.clone(), rows);
    }
    if let Some(cases) = &a.cases {
        let rows = suites::load(cases, a.limit, a.tools.as_deref(), a.prompt.as_deref())?;
        by_suite.insert(rows[0].suite.clone(), rows);
    }
    Ok(by_suite)
}

/// An engine's rows file: one row per line, the last line for an id wins, lines without an id are skipped.
fn read_rows(path: &Path, questions: &[Case]) -> Result<Rows, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rows = Rows::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let value: Value = serde_json::from_str(line).map_err(|e| format!("{}: {e}", path.display()))?;
        if value.get("id").is_some() {
            let row: Row = serde_json::from_value(value).map_err(|e| format!("{}: {e}", path.display()))?;
            rows.insert(row.id.clone(), row);
        }
    }
    match questions.iter().find(|q| !rows.contains_key(&q.id)) {
        Some(q) => Err(format!("{}: no row for case {}", path.display(), q.id)),
        None => Ok(rows),
    }
}

fn run_report(a: ReportArgs) -> Result<(), String> {
    let by_suite = load_suites(&a.cases)?;
    let questions: Vec<Case> = by_suite.values().flatten().cloned().collect();
    let mut results: IndexMap<String, Rows> = IndexMap::new();
    for spec in &a.rows {
        let (name, file) = spec.split_once('=').ok_or_else(|| format!("--rows {spec}: give NAME=FILE"))?;
        results.insert(name.to_string(), read_rows(Path::new(file), &questions)?);
    }
    for file in &a.phone {
        let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
        results.insert(format!("{stem}@phone"), report::phone_rows(file, &questions)?);
    }
    if results.is_empty() {
        return Err("nothing to grade: give --rows NAME=FILE or --phone FILE".into());
    }
    if let Some(control) = &a.control {
        report::check_control(control, results.keys().map(String::as_str))?;
    }
    write_report(&a.out, &report::build(&by_suite, &results, a.control.as_deref()))
}

fn write_report(out: &Path, built: &Report) -> Result<(), String> {
    let md = report::markdown(built);
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let json = serde_json::to_string_pretty(built).expect("the report is JSON");
    std::fs::write(out.join("report.json"), json).map_err(|e| e.to_string())?;
    std::fs::write(out.join("report.md"), &md).map_err(|e| e.to_string())?;
    print!("{md}");
    eprintln!("Wrote {} and {}", out.join("report.md").display(), out.join("report.json").display());
    Ok(())
}

/// `{"id", "prompt"}` lines, as `tools/py_prompts.py` writes them: one prompt for every case.
fn read_prompts(path: &Path, questions: &[Case]) -> Result<HashMap<String, String>, String> {
    #[derive(serde::Deserialize)]
    struct Line {
        id: String,
        prompt: String,
    }
    let wrong = |what: String| format!("{}: {what}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| wrong(e.to_string()))?;
    let mut prompts = HashMap::new();
    for line in text.split('\n').filter(|l| !l.trim().is_empty()) {
        let Line { id, prompt } = serde_json::from_str(line).map_err(|e| wrong(e.to_string()))?;
        prompts.insert(id, prompt);
    }
    match questions.iter().find(|q| !prompts.contains_key(&q.id)) {
        Some(q) => Err(wrong(format!("no prompt for case {}", q.id))),
        None => Ok(prompts),
    }
}

/// What a run asks every engine, before any engine is named.
struct Asking<'a> {
    out: &'a Path,
    questions: &'a [Case],
    prompts: &'a HashMap<String, String>,
    max_tokens: usize,
    call_token: Option<&'a str>,
}

impl Asking<'_> {
    /// One engine's description and rows: the rows in `<out>/<name>.jsonl` whose key is today's
    /// for this engine, and the rest from the engine, which loads its model only to answer one.
    fn rows(&self, name: &str, engine: &mut dyn Engine) -> Result<(Description, Rows), String> {
        let description = engine.describe().map_err(|e| format!("{name}: {e}"))?;
        let keys: HashMap<String, String> =
            self.prompts.iter().map(|(id, prompt)| (id.clone(), run::key(prompt, self.max_tokens, self.call_token, &description))).collect();
        let asked = Asked { questions: self.questions, prompts: self.prompts, keys: &keys };
        let mut cache = Cache::open(&self.out.join(format!("{name}.jsonl")), asked)?;
        if !cache.complete() {
            cache.fill(engine)?;
        }
        Ok((description, cache.into_rows()))
    }
}

#[cfg(feature = "gguf")]
fn gguf_rows(asking: &Asking, name: &str, file: &Path, n_ctx: u32, settings: &Settings) -> Result<(Description, Rows), String> {
    asking.rows(name, &mut capri_engines::gguf::Gguf::new(file).session(n_ctx, settings))
}

/// Without llama.cpp nothing can say which engine a file's rows on disk came from, so they are
/// not reused either: `capri report --rows` grades them.
#[cfg(not(feature = "gguf"))]
fn gguf_rows(_: &Asking, _: &str, file: &Path, _: u32, _: &Settings) -> Result<(Description, Rows), String> {
    Err(format!("{}: this capri was built without llama.cpp; build it with the `gguf` feature to run a .gguf", file.display()))
}

/// Port of `capri.cli.main`, without the flags that drive a phone.
///
/// Divergences from Python: `--reference` may be left out when Python is never started, and the
/// report then says `"reference": null`; without Python the stop strings are `run::STOP_STRINGS`
/// alone, as nothing knows the reference tokenizer's end-of-sequence token; two `--file`s with one
/// file name are refused, where Python gives the second the first one's cached rows; and the
/// `--phone` files are read before the engines run, so a bad one stops the run before the hours.
/// And beyond Python: a case an engine could not answer is a row with `error` and the run goes on,
/// where Python stops; each engine's description is in every key and in `settings.engines`; and
/// a build without llama.cpp refuses `--file` even when its rows are on disk, as it cannot say
/// which engine they came from.
fn run_run(a: RunArgs) -> Result<(), String> {
    let mut names: Vec<String> = Vec::new();
    for file in &a.file {
        let shown = file.display();
        let name = file.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("{shown}: expected .gguf"))?.to_string();
        if name.ends_with(".pte") {
            return Err(format!("{shown}: .pte files are not ported to the Rust capri yet; the Python capri runs them"));
        }
        if !name.ends_with(".gguf") {
            return Err(format!("{shown}: expected .gguf"));
        }
        if names.contains(&name) {
            return Err(format!("{shown}: two files named {name} would share one row cache; rename one"));
        }
        names.push(name);
    }
    if a.no_reference_run && a.file.is_empty() && a.phone.is_empty() {
        return Err("nothing to run: give --file or --phone, or drop --no-reference-run".into());
    }
    let by_suite = load_suites(&a.cases)?;
    let questions: Vec<Case> = by_suite.values().flatten().cloned().collect();
    let kwargs: Value = serde_json::from_str(&a.template_kwargs).map_err(|e| format!("--template-kwargs: {e}"))?;
    if !kwargs.is_object() {
        return Err("--template-kwargs: give a JSON object".into());
    }
    let template = a.template.as_ref().map(|t| std::fs::read_to_string(t).map_err(|e| format!("{}: {e}", t.display()))).transpose()?;
    let mut phones: Vec<(String, Rows)> = Vec::new();
    for file in &a.phone {
        let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
        phones.push((format!("{stem}@phone"), report::phone_rows(file, &questions)?));
    }
    if let Some(control) = &a.control {
        // Before the engines run: the names are known, and a wrong one should not cost the hours.
        let reference = (!a.no_reference_run).then_some("reference");
        report::check_control(control, reference.into_iter().chain(names.iter().map(String::as_str)).chain(phones.iter().map(|(name, _)| name.as_str())))?;
    }
    std::fs::create_dir_all(&a.out).map_err(|e| format!("{}: {e}", a.out.display()))?;

    let given_token = a.call_token.clone().filter(|t| !t.is_empty());
    let mut python = if a.prompts.is_some() && a.no_reference_run && given_token.is_some() {
        None
    } else {
        let reference = a.reference.as_deref().ok_or("--reference is needed: its tokenizer renders the prompts and names the call token")?;
        Some(Python::start(&Start { interpreter: &a.python, reference, template: a.template.as_deref(), template_kwargs: &kwargs, device: &a.device, dtype: &a.dtype, work_dir: &a.out })?)
    };
    let info = python.as_mut().map(Python::info).transpose()?;
    // The opener the template writes calls with. Vocabulary presence is not enough: LFM3 keeps
    // LFM2's <|tool_call_start|> token in its vocabulary but writes <tool_call>.
    let call_token = given_token.or_else(|| {
        let source = template.as_deref().filter(|t| !t.is_empty()).or(info.as_ref().map(|i| i.chat_template.as_str())).unwrap_or_default();
        parse::CALL_OPENERS.iter().find(|o| source.contains(**o)).map(|o| o.to_string())
    });
    let prompts = match (&a.prompts, python.as_mut()) {
        (Some(file), _) => read_prompts(file, &questions)?,
        (None, Some(python)) => questions.iter().map(|q| Ok((q.id.clone(), python.render(q)?))).collect::<Result<_, String>>()?,
        (None, None) => return Err("--prompts is needed when the Python half is not started".into()),
    };
    let eos_token = info.and_then(|i| i.eos_token);
    let settings = Settings { max_new: a.max_tokens, call_token: call_token.clone(), stop_strings: run::STOP_STRINGS.iter().map(|s| s.to_string()).chain(eos_token).collect() };

    let asking = Asking { out: &a.out, questions: &questions, prompts: &prompts, max_tokens: a.max_tokens, call_token: call_token.as_deref() };
    let mut results: IndexMap<String, Rows> = IndexMap::new();
    let mut engines = serde_json::Map::new();
    let mut ran = |name: &str, (description, rows): (Description, Rows)| {
        engines.insert(name.to_string(), json!(description));
        results.insert(name.to_string(), rows);
    };
    if let (false, Some(python)) = (a.no_reference_run, python.as_mut()) {
        ran("reference", asking.rows("reference", &mut python.reference(&settings))?);
    }
    // The reference model leaves memory before a file is loaded.
    drop(python);
    for (file, name) in a.file.iter().zip(&names) {
        ran(name, gguf_rows(&asking, name, file, a.n_ctx, &settings)?);
    }
    results.extend(phones);

    let mut built = report::build(&by_suite, &results, a.control.as_deref());
    built.settings = serde_json::Map::from_iter([
        ("reference".to_string(), json!(a.reference)),
        ("files".to_string(), json!(names)),
        ("max_tokens".to_string(), json!(a.max_tokens)),
        ("template_kwargs".to_string(), kwargs),
        ("template".to_string(), json!(a.template.as_ref().map_or("reference".to_string(), |t| t.display().to_string()))),
        ("call_token".to_string(), json!(call_token)),
        ("limit".to_string(), json!(a.cases.limit)),
        ("decoding".to_string(), json!("greedy")),
        // What ran each engine's rows. Rows read from a --phone file have no entry: nothing here ran them.
        ("engines".to_string(), Value::Object(engines)),
    ]);
    write_report(&a.out, &built)
}

fn eval(name: &str, args: &[Value]) -> Result<Value, String> {
    let text = |i: usize| args.get(i).and_then(Value::as_str).map(str::to_string).ok_or_else(|| format!("{name}: argument {i} must be a string"));
    let object = |i: usize| args.get(i).and_then(Value::as_object).cloned().ok_or_else(|| format!("{name}: argument {i} must be an object"));
    let parsed = |e: serde_json::Error| format!("{name}: {e}");
    Ok(match name {
        "parse" => {
            let t = text(0)?;
            json!({"calls": parse::parse_calls(&t), "unread": parse::unread(&t), "started": parse::started(&t)})
        }
        "plain" => json!(grade::plain(&text(0)?)),
        "normalize" => json!(grade::normalize(&text(0)?)),
        "token_f1" => json!(grade::token_f1(&text(0)?, &text(1)?)),
        "contains" => json!(grade::contains(&text(0)?, &text(1)?)),
        "correct" => {
            let aliases: Vec<String> = serde_json::from_value(args.get(1).cloned().unwrap_or_default()).map_err(parsed)?;
            json!(grade::correct(&text(0)?, &aliases))
        }
        "args_ok" => json!(grade::args_ok(&object(0)?, args.get(1).filter(|v| !v.is_null()))),
        "args_match" => json!(grade::args_match(&object(0)?, &object(1)?)),
        "grade_row" => {
            let q: Case = serde_json::from_value(args.first().cloned().unwrap_or_default()).map_err(parsed)?;
            let r: Row = serde_json::from_value(args.get(1).cloned().unwrap_or_default()).map_err(parsed)?;
            json!(grade::grade_row(&q, &r))
        }
        "suite" => {
            let limit = args.get(1).and_then(Value::as_u64).map(|n| n as usize);
            json!(suites::load(&text(0)?, limit, None, None)?)
        }
        "markdown" => {
            let r: Report = serde_json::from_value(args.first().cloned().unwrap_or_default()).map_err(parsed)?;
            json!(report::markdown(&r))
        }
        "decision_p" => {
            let pieces: Vec<String> = serde_json::from_value(args.first().cloned().unwrap_or_default()).map_err(parsed)?;
            let p: Vec<Option<f64>> = serde_json::from_value(args.get(1).cloned().unwrap_or_default()).map_err(parsed)?;
            json!(run::decision_p(&pieces, &p, args.get(2).and_then(Value::as_bool).unwrap_or(false)))
        }
        "row" => {
            let q: Case = serde_json::from_value(args.first().cloned().unwrap_or_default()).map_err(parsed)?;
            let g: run::Generation = serde_json::from_value(args.get(2).cloned().unwrap_or_default()).map_err(parsed)?;
            json!(run::row(&q, &text(1)?, &g))
        }
        _ => return Err(format!("unknown fn {name}")),
    })
}

fn run_eval() -> Result<(), String> {
    std::panic::set_hook(Box::new(|_| {}));
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let answer = match serde_json::from_str::<Value>(&line) {
            Err(e) => json!({"error": format!("bad request: {e}")}),
            Ok(request) => {
                let name = request["fn"].as_str().unwrap_or_default().to_string();
                let args = request["args"].as_array().cloned().unwrap_or_default();
                match std::panic::catch_unwind(|| eval(&name, &args)) {
                    Ok(Ok(value)) => json!({"ok": value}),
                    Ok(Err(message)) => json!({"error": message}),
                    Err(_) => json!({"error": "panic"}),
                }
            }
        };
        writeln!(out, "{answer}").map_err(|e| e.to_string())?;
    }
    Ok(())
}
