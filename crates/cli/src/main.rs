//! capri: does a quantised or exported model still decide to call its tools?
use capri_core::model::{Case, Row, Rows};
use capri_core::{grade, parse, report, suites};
use clap::{Parser, Subcommand};
use indexmap::IndexMap;
use serde_json::{json, Value};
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
    /// Grade rows that engines already wrote and write report.md and report.json.
    Report(ReportArgs),
    /// Development: answer `{"fn": name, "args": [...]}` lines on stdin, one JSON value per line,
    /// so `tools/diff.py` can compare this build with the Python capri.
    #[command(hide = true)]
    Eval,
}

#[derive(clap::Args)]
struct ReportArgs {
    /// Shipped suite, `all`, or a suite folder (repeatable; default: search)
    #[arg(long)]
    suite: Vec<String>,
    /// Your own cases .jsonl, with --tools (and optionally --prompt)
    #[arg(long)]
    cases: Option<String>,
    #[arg(long)]
    tools: Option<PathBuf>,
    #[arg(long)]
    prompt: Option<PathBuf>,
    /// Evenly spaced subset of this many rows per suite
    #[arg(long)]
    limit: Option<usize>,
    /// An engine's rows, as NAME=FILE.jsonl (repeatable; `reference` is what the others are compared with)
    #[arg(long, value_name = "NAME=FILE")]
    rows: Vec<String>,
    /// Rows the phone runner wrote, graded as engine <file stem>@phone (repeatable)
    #[arg(long, value_name = "FILE.jsonl")]
    phone: Vec<PathBuf>,
    #[arg(long, default_value = "capri-out")]
    out: PathBuf,
}

fn main() {
    let result = match Cli::parse().command {
        Command::Report(a) => run_report(a),
        Command::Eval => run_eval(),
    };
    if let Err(message) = result {
        eprintln!("{message}");
        std::process::exit(1);
    }
}

fn load_suites(a: &ReportArgs) -> Result<IndexMap<String, Vec<Case>>, String> {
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
    let by_suite = load_suites(&a)?;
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
    let built = report::build(&by_suite, &results);
    let md = report::markdown(&built);
    std::fs::create_dir_all(&a.out).map_err(|e| format!("{}: {e}", a.out.display()))?;
    let json = serde_json::to_string_pretty(&built).expect("the report is JSON");
    std::fs::write(a.out.join("report.json"), json).map_err(|e| e.to_string())?;
    std::fs::write(a.out.join("report.md"), &md).map_err(|e| e.to_string())?;
    print!("{md}");
    eprintln!("Wrote {} and {}", a.out.join("report.md").display(), a.out.join("report.json").display());
    Ok(())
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
            let r: capri_core::model::Report = serde_json::from_value(args.first().cloned().unwrap_or_default()).map_err(parsed)?;
            json!(report::markdown(&r))
        }
        "decision_p" => {
            let pieces: Vec<String> = serde_json::from_value(args.first().cloned().unwrap_or_default()).map_err(parsed)?;
            let p: Vec<Option<f64>> = serde_json::from_value(args.get(1).cloned().unwrap_or_default()).map_err(parsed)?;
            json!(capri_core::run::decision_p(&pieces, &p, args.get(2).and_then(Value::as_bool).unwrap_or(false)))
        }
        "row" => {
            let q: Case = serde_json::from_value(args.first().cloned().unwrap_or_default()).map_err(parsed)?;
            let g: capri_core::run::Generation = serde_json::from_value(args.get(2).cloned().unwrap_or_default()).map_err(parsed)?;
            json!(capri_core::run::row(&q, &text(1)?, &g))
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
