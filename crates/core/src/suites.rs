//! Suites: a folder with cases.jsonl, and optionally tools.json, prompt.json and suite.json.
//! Port of `capri/suites.py`.
//!
//! A case is one conversation, the tools offered, and the decision expected:
//!
//! ```text
//! {"id": "...", "question": "..." | "messages": [...], "tools": [...]?,
//!  "expect": "<tool name>" | ["a", "b"] | "any" | "none" | "either", "args": {"query": null}?,
//!  "pair": "<tool>"?, "answers": [...]?, "stale_risk": bool?}
//! ```
//!
//! `tools` on a case overrides the suite's tools.json. `args` names arguments the expected call
//! must carry (with a value it must contain, or null for any). `pair` marks a near miss: a case
//! that sounds like it needs that tool and does not. `answers` are gold aliases, graded only on
//! replies that answered without a call.
//!
//! Where this parts from Python, because the types or the binary leave no choice:
//! - The shipped suites are compiled in, so a shipped name is matched exactly: no `..`, and no
//!   case folding on macOS, where Python's lookup goes through a case-insensitive file system.
//! - `Case` cannot hold everything a Python dict can. A case whose `question`, `tools`, `expect`,
//!   `pair`, `args`, `stale_risk`, `answers` or claim has the wrong JSON type is an `Err` here and
//!   passes through `load` in Python. An explicit `null` reads as the key being absent for `args`,
//!   `pair` and `stale_risk`, and as `[]` for `answers`.
//! - `serde_json` reads stricter JSON than `json.loads`: no `NaN` or `Infinity`, no lone
//!   surrogates, and an integer beyond 64 bits becomes a float.
use crate::model::{Case, Expect};
use include_dir::{include_dir, Dir};
use serde_json::{json, Map, Value};
use std::path::{Component, Path, PathBuf};

static DATA: Dir<'static> = include_dir!("$CARGO_MANIFEST_DIR/../../data/suites");

/// Labels of the v0.1 question sets, and the `expect` each one became.
const OLD_LABELS: [(&str, &str); 3] = [("needs_tool", "any"), ("no_tool", "none"), ("no_target", "either")];

/// The shipped suite names, sorted.
pub fn shipped() -> Vec<String> {
    let mut names: Vec<String> = DATA.dirs().filter(|d| d.get_file(d.path().join("cases.jsonl")).is_some()).map(|d| name(d.path())).collect();
    names.sort();
    names
}

/// Where a suite's files come from.
enum Source {
    Folder(PathBuf),
    /// A folder of the compiled-in data, by its path in there.
    Shipped(String),
    /// A cases file on its own: it has no tools.json, prompt.json or suite.json beside it.
    File(PathBuf),
}

impl Source {
    /// A path that exists on disk wins over a shipped name.
    fn find(spec: &str) -> Source {
        let p = pathlib(spec);
        if p.is_dir() {
            return Source::Folder(p);
        }
        match shipped_folder(&p) {
            Some(inside) if !p.exists() => Source::Shipped(inside),
            _ => Source::File(p),
        }
    }

    fn name(&self) -> String {
        match self {
            Source::Folder(p) => name(p),
            Source::Shipped(inside) => name(Path::new(inside)),
            Source::File(p) => stem(&name(p)),
        }
    }

    /// A file of the suite as the messages print it. A shipped suite has no path on disk; Python
    /// prints the one in its install.
    fn shown(&self, file: &str) -> String {
        match self {
            Source::Folder(p) => p.join(file).display().to_string(),
            Source::Shipped(inside) => format!("shipped:{inside}/{file}"),
            Source::File(p) => p.display().to_string(),
        }
    }

    fn cases(&self) -> Result<Option<String>, String> {
        match self {
            Source::File(p) => read(p),
            _ => self.beside("cases.jsonl"),
        }
    }

    /// The text of a file in the suite's folder, or `None` when there is no such file.
    fn beside(&self, file: &str) -> Result<Option<String>, String> {
        match self {
            Source::Folder(p) => read(&p.join(file)),
            Source::Shipped(inside) => match DATA.get_file(format!("{inside}/{file}")) {
                Some(f) => f.contents_utf8().map(|t| Some(t.to_string())).ok_or_else(|| format!("{}: not UTF-8", self.shown(file))),
                None => Ok(None),
            },
            Source::File(_) => Ok(None),
        }
    }

    /// Python's `_json`: the JSON in the file, or `None` when there is no such file.
    fn json(&self, file: &str) -> Result<Option<Value>, String> {
        self.beside(file)?.map(|text| serde_json::from_str(&text).map_err(|e| format!("{}: {e}", self.shown(file)))).transpose()
    }
}

/// `spec` is a shipped suite name, a suite folder, or a cases .jsonl (then pass `tools`).
/// `Err` carries the message the Python capri exits with, or says what Python raised on.
pub fn load(spec: &str, limit: Option<usize>, tools: Option<&Path>, prompt: Option<&Path>) -> Result<Vec<Case>, String> {
    let source = Source::find(spec);
    let Some(text) = source.cases()? else {
        return Err(format!("{spec}: not a shipped suite ({}), a suite folder, or a cases file", shipped().join(", ")));
    };
    let cases_path = source.shown("cases.jsonl");
    let suite = Suite {
        name: source.name(),
        meta: source.json("suite.json")?.unwrap_or_else(|| json!({})),
        tools: match given(tools) {
            Some(path) => json_file(path)?,
            None => source.json("tools.json")?,
        }
        .filter(|tools| !tools.is_null()),
        prompt: match given(prompt) {
            Some(path) => json_file(path)?,
            None => source.json("prompt.json")?,
        }
        .unwrap_or_else(|| json!({})),
    };

    let mut rows: Vec<Value> = nonblank_lines(&text).map(serde_json::from_str).collect::<Result<_, _>>().map_err(|e| format!("{cases_path}: {e}"))?;
    // Evenly spaced, so every stratum of an ordered set is in.
    if let Some(limit) = limit.filter(|&n| n > 0 && n < rows.len()) {
        rows = (0..limit).map(|i| rows[i * rows.len() / limit].clone()).collect();
    }
    rows.into_iter().map(|r| suite.case(r, &cases_path)).collect()
}

/// What every case of a suite shares.
struct Suite {
    name: String,
    /// tools.json or `--tools`, unless it holds `null`; a case's own `tools` override it.
    tools: Option<Value>,
    /// prompt.json or `--prompt`: `system` and `preamble` go before each case's messages.
    prompt: Value,
    /// suite.json: its `claim` is the suite's claim pattern.
    meta: Value,
}

impl Suite {
    /// One line of the cases file as a case. Python reads every line and looks only at the ones
    /// `limit` keeps, so a line that is JSON and no object is an error only when it is kept.
    fn case(&self, r: Value, cases_path: &str) -> Result<Case, String> {
        let Value::Object(mut r) = r else {
            return Err(format!("{cases_path}: a case must be a JSON object, not {r}"));
        };
        let id = r.get("id").map_or("None".to_string(), py_str);
        let wrong = |what: &str| format!("{cases_path}: case {id}: {what}");

        let old = r.shift_remove("label");
        if !r.contains_key("expect") {
            let old = old.as_ref().and_then(Value::as_str);
            let expect = OLD_LABELS.iter().find(|(label, _)| Some(*label) == old).map_or(Value::Null, |(_, expect)| json!(expect));
            r.insert("expect".into(), expect);
        }
        let expect = r["expect"].clone();
        let own = r.get("tools").filter(|t| !t.is_null()).or(self.tools.as_ref()).cloned();
        // An empty tool list is a fair "no call" case (BFCL ships four): the model must not invent one.
        let own = match own {
            Some(own) if truthy(&expect) && (truthy(&own) || expect == "none") => own,
            _ => return Err(format!("{cases_path}: case {id} needs an expect and tools (on the case, tools.json or --tools)")),
        };

        let prompt = object(&self.prompt, "the prompt")?;
        let claim = object(&self.meta, "suite.json")?.get("claim").cloned().unwrap_or(Value::Null);
        let mut msgs = match r.get("messages").filter(|m| truthy(m)) {
            Some(Value::Array(msgs)) => msgs.clone(),
            Some(_) => return Err(wrong("messages must be a list")),
            None => vec![json!({"role": "user", "content": r.get("question").ok_or_else(|| wrong("needs a question or messages"))?})],
        };
        let role = |m: &Value| m.as_object().and_then(|m| m.get("role")).cloned().ok_or_else(|| wrong("every message needs a role"));
        let mut messages = if role(&msgs[0])? == "system" {
            vec![msgs.remove(0)]
        } else {
            prompt.get("system").filter(|s| truthy(s)).map(|s| json!({"role": "system", "content": s})).into_iter().collect()
        };
        match prompt.get("preamble") {
            Some(Value::Array(preamble)) => messages.extend(preamble.iter().cloned()),
            Some(_) => return Err(wrong("the prompt's preamble must be a list")),
            None => {}
        }
        let question = match r.get("question").filter(|q| truthy(q)) {
            Some(question) => question.clone(),
            None => {
                // The last user message, looking no further back than Python does.
                let mut last = None;
                for m in msgs.iter().rev() {
                    if role(m)? == "user" {
                        last = Some(m.get("content").cloned().ok_or_else(|| wrong("a user message needs content"))?);
                        break;
                    }
                }
                last.ok_or_else(|| wrong("has no user message"))?
            }
        };
        messages.extend(msgs);

        if !r.contains_key("id") {
            return Err(wrong("needs an id"));
        }
        r.insert("id".into(), json!(format!("{}/{id}", self.name)));
        r.insert("suite".into(), json!(self.name));
        r.insert("label".into(), json!(serde_json::from_value::<Expect>(expect).map_err(|e| wrong(&format!("expect: {e}")))?.label()));
        r.insert("tools".into(), own);
        r.insert("question".into(), question);
        r.insert("messages".into(), Value::Array(messages));
        r.insert("claim".into(), claim);
        if r.get("answers").is_none_or(Value::is_null) {
            r.insert("answers".into(), json!([]));
        }
        serde_json::from_value(Value::Object(r)).map_err(|e| wrong(&e.to_string()))
    }
}

fn read(path: &Path) -> Result<Option<String>, String> {
    if !path.exists() {
        return Ok(None);
    }
    std::fs::read_to_string(path).map(Some).map_err(|e| format!("{}: {e}", path.display()))
}

/// Python's `_json` on a path the caller gave: a path that does not exist is no file, not an error.
fn json_file(path: &Path) -> Result<Option<Value>, String> {
    read(path)?.map(|text| serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))).transpose()
}

/// Python takes `--tools ""` as no path.
fn given(path: Option<&Path>) -> Option<&Path> {
    path.filter(|p| !p.as_os_str().is_empty())
}

fn object<'a>(value: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    value.as_object().ok_or_else(|| format!("{what} must be a JSON object"))
}

/// `spec` as `pathlib.Path` holds it: no `.` parts, and `.` for the empty path.
fn pathlib(spec: &str) -> PathBuf {
    let p: PathBuf = Path::new(spec).components().filter(|c| *c != Component::CurDir).collect();
    if p.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        p
    }
}

/// The folder of the compiled-in data that `DATA / spec` names in Python, if there is one.
fn shipped_folder(p: &Path) -> Option<String> {
    let parts: Option<Vec<&str>> = p
        .components()
        .map(|c| match c {
            Component::Normal(part) => part.to_str(),
            _ => None,
        })
        .collect();
    let inside = parts?.join("/");
    DATA.get_dir(&inside).map(|_| inside)
}

/// `Path.name`: the last part, empty for the root and for `.`.
fn name(p: &Path) -> String {
    match p.components().next_back() {
        Some(Component::Normal(part)) => part.to_string_lossy().into_owned(),
        Some(Component::ParentDir) => "..".into(),
        _ => String::new(),
    }
}

/// `Path.stem` of a name: without its last suffix, where a leading or trailing dot starts none.
fn stem(name: &str) -> String {
    match name.rfind('.') {
        Some(i) if 0 < i && i < name.len() - 1 => name[..i].to_string(),
        _ => name.to_string(),
    }
}

/// Python's truth of a JSON value: `null`, `false`, zero and anything empty are false.
pub(crate) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `str()` of a JSON value. A list or an object prints as JSON, not as Python's `repr`.
pub(crate) fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) if n.is_f64() => py_float(n.as_f64().unwrap_or_default()),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Python's `str()` of a float: the shortest digits that read back as the same number, with an
/// exponent below 1e-4 and from 1e16 up (`1.0`, `0.5`, `1e-05`, `1e+16`).
pub(crate) fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.into();
    }
    let scientific = format!("{x:e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("`{:e}` writes an exponent");
    let exponent: i32 = exponent.parse().expect("`{:e}` writes a whole exponent");
    if (-4..16).contains(&exponent) {
        let fixed = format!("{x}");
        if fixed.contains('.') {
            fixed
        } else {
            fixed + ".0"
        }
    } else {
        format!("{mantissa}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs())
    }
}

/// Python's `str.strip()`: Unicode white space, and the four separators U+001C to U+001F.
pub(crate) fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

/// The lines of `text` that are not blank, split where `str.splitlines()` splits.
pub(crate) fn nonblank_lines(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c| matches!(c, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}')).filter(|l| !py_strip(l).is_empty())
}
