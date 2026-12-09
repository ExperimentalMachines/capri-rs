//! Tool calls out of a model's raw reply, in the formats small models emit. Port of `capri/parse.py`.
//!
//! - Hermes / Qwen3: `<tool_call>{"name": "f", "arguments": {...}}</tool_call>`
//! - LFM2 / LFM2.5 pythonic: `<|tool_call_start|>[f(a=1, b="x")]<|tool_call_end|>`
//! - Qwen3.5 / LFM3 XML parameters:
//!   `<tool_call><function=f><parameter=a>1</parameter></function></tool_call>`
//! - Gemma 4: `<|tool_call>call:f{a:1,b:<|"|>x<|"|>}<tool_call|>`
//!
//! Named formats only: a call that was started and could not be read is counted by [`unread`],
//! never guessed at.
//!
//! # How the pythonic body is read
//!
//! Python reads it with `ast.parse(body, mode="eval")`, names the call with `ast.unparse` and reads
//! the values with `ast.literal_eval`. The module `py` below is a hand-written reader of the Python
//! 3.13 expression grammar (tokens, f-strings, the tree, `unparse`, `literal_eval`), because the
//! count of unread calls depends on exactly which damaged bodies CPython still accepts, and the
//! name on exactly what `ast.unparse` prints. `tools/gen.py parse` holds the inputs that compare it
//! with CPython.
//!
//! # Where this differs from Python
//!
//! Python has no answer (it raises) when a call's arguments hold a value JSON cannot: a set,
//! bytes, a complex number, `...`, infinity or NaN, a dict key that is a tuple, a string with a
//! lone surrogate (`'\ud800'`). Here such a call is one unread call, and the other calls in the
//! reply are still read. The same holds for the other two formats when `json.loads` gives Python
//! `NaN` or `Infinity` inside the arguments.
//!
//! An integer outside `i64`/`u64` is kept exactly by Python and is the nearest `f64` here, in all
//! three formats. Keeping it exact needs `serde_json`'s `arbitrary_precision`, which breaks
//! `#[serde(flatten)]` in `model.rs`. (Past 4300 digits it is unread in both.)
//!
//! Where this reader stops before Python does, each read as "not Python" or "not JSON" (one unread
//! call) where CPython goes on:
//!
//! - 200 unary operators, `**`, `lambda` or `if`/`else` inside one another. CPython stops near
//!   its parser stack of 6000 frames.
//! - 500 binary operators and trailers (`.a`, `(...)`, `[...]`) under one another on one path of
//!   the tree: `a + a + ...`, `a.b.b...`, and the same chains grouped by brackets. CPython stops
//!   at its recursion limit, by raising.
//! - JSON nested deeper than 200 lists and objects, in all three formats. CPython's `json` stops at
//!   its recursion limit (about 1000), by raising.
//!
//! Brackets stop at 200 in both, and three levels of f-string format spec.
//!
//! No reply makes a reader panic, hang or run off the stack: every scan is one pass, and with
//! less than 16 MB of stack left the pass runs on a stack of its own (`STACK`).
//!
//! `\N{name}` takes exactly the names of CPython 3.13, which are those of Unicode 15.1. The other
//! Unicode tables come from crates on a newer Unicode, so a character assigned since 15.1 can be
//! an identifier or printable here and not there. `\0<digits>\0` inside a Gemma 4 body is read
//! with ASCII digits only.
use crate::model::Call;
use indexmap::IndexMap;
use serde_json::{Map, Number, Value};

/// The token a call opens with, per format.
pub const CALL_OPENERS: [&str; 3] = ["<|tool_call_start|>", "<tool_call>", "<|tool_call>"];

/// Every readable call in `text`.
pub fn parse_calls(text: &str) -> Vec<Call> {
    read(text).0
}

/// How many calls `text` started that could not be read: damaged, empty, or never closed.
pub fn unread(text: &str) -> usize {
    read(text).1
}

/// Whether the reply opened a call at all, readable or not.
pub fn started(text: &str) -> bool {
    CALL_OPENERS.iter().any(|o| text.contains(o))
}

/// The stack the readers are sure of. They recurse on nesting, which the limits in the module's
/// notes bound: the deepest replies they accept overflow 2 MB and fit in 4 MB in an unoptimised
/// build (`tests/parse.rs` runs them on a 2 MB thread).
const STACK: usize = 16 << 20;

/// The one pass both answers come from: the calls, and how many were started and not read.
/// On a thread with less than `STACK` left, the pass runs on a stack of its own.
fn read(text: &str) -> (Vec<Call>, usize) {
    stacker::maybe_grow(STACK, STACK, || {
        let mut calls = Vec::new();
        let mut bad = 0;
        for reader in [pythonic, tagged, gemma4] {
            reader(text, &mut calls, &mut bad);
        }
        (calls, bad)
    })
}

/// The body of every `open ... close` in `text`, as `re.findall(open + "(.*?)" + close, text, re.S)`
/// gives them. Each `open` that never closed is added to `bad` here, so a reader of a new format
/// cannot leave that count out.
fn blocks<'a>(text: &'a str, open: &str, close: &str, bad: &mut usize) -> Vec<&'a str> {
    let mut bodies = Vec::new();
    let mut at = 0;
    while let Some(i) = text[at..].find(open) {
        let start = at + i + open.len();
        let Some(len) = text[start..].find(close) else { break };
        bodies.push(&text[start..start + len]);
        at = start + len + close.len();
    }
    // `text.count(open) - len(blocks)`: a body starts at an `open` and holds any later ones.
    *bad += text.matches(open).count() - bodies.len();
    bodies
}

/// `str.isspace()`, which is also `\s` in a Python `str` pattern. Wider than `char::is_whitespace`
/// by the four separators U+001C..U+001F.
fn py_space(c: char) -> bool {
    matches!(c, '\t'..='\r' | '\x1c'..='\x1f' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

/// `str.strip()`.
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// `\w` in a Python `str` pattern: a letter or a number in any script, or `_`.
fn py_word(c: char) -> bool {
    use unicode_general_category::{get_general_category as category, GeneralCategory as G};
    c == '_'
        || c.is_ascii_alphanumeric()
        || (!c.is_ascii()
            && matches!(
                category(c),
                G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter | G::DecimalNumber | G::LetterNumber | G::OtherNumber
            ))
}

fn pythonic(text: &str, calls: &mut Vec<Call>, bad: &mut usize) {
    for body in blocks(text, "<|tool_call_start|>", "<|tool_call_end|>", bad) {
        let Ok(tree) = py::parse(py_strip(body)) else {
            *bad += 1;
            continue;
        };
        let nodes = match tree {
            py::Expr::List(elts) | py::Expr::Tuple(elts) => elts,
            other => vec![other],
        };
        if nodes.is_empty() {
            *bad += 1;
        }
        for node in &nodes {
            match py::call(node) {
                Some(call) => calls.push(call),
                None => *bad += 1,
            }
        }
    }
}

fn tagged(text: &str, calls: &mut Vec<Call>, bad: &mut usize) {
    for body in blocks(text, "<tool_call>", "</tool_call>", bad) {
        match tagged_call(py_strip(body)) {
            Some(call) => calls.push(call),
            None => *bad += 1,
        }
    }
}

/// One `<tool_call>` body: XML parameters when it names a `<function=...>`, else a JSON object.
///
/// Python always reads the XML form as a call. Here it is unread when a parameter's JSON value
/// cannot be held (`[NaN]`), which is where Python raises.
fn tagged_call(body: &str) -> Option<Call> {
    if let Some(name) = function_name(body) {
        let mut arguments = Map::new();
        for (key, raw) in parameters(body) {
            arguments.insert(key.to_string(), xml_value(py_strip(raw))?);
        }
        return Some(Call { name: name.to_string(), arguments });
    }
    let json::J::Obj(obj) = json::loads(body).ok()? else { return None };
    let json::J::Str(name) = obj.get("name")? else { return None };
    let arguments = match obj.get("arguments").or_else(|| obj.get("parameters")) {
        None => IndexMap::new(),
        Some(json::J::Obj(args)) => args.clone(),
        // Some models double-encode the arguments.
        Some(json::J::Str(encoded)) => match json::loads(encoded).ok()? {
            json::J::Obj(args) => args,
            _ => return None,
        },
        Some(_) => return None,
    };
    Some(Call { name: name.clone(), arguments: json::object(arguments)? })
}

/// The first place at or after `from` where `text` reads `tag([^>\s]+)\s*>`: the name, and where
/// the `>` ends.
///
/// One pass over `text`, where the pattern tries every `tag` afresh: a `tag` whose name runs to a
/// space with no `>` after it rules out each `tag` inside that name, which would stop at the same space.
fn tag<'a>(text: &'a str, mut from: usize, tag: &str) -> Option<(&'a str, usize)> {
    loop {
        let name = from + text[from..].find(tag)? + tag.len();
        let name_end = name + text[name..].find(|c: char| c == '>' || py_space(c))?;
        let after = text[name_end..].trim_start_matches(py_space);
        if name_end > name && after.starts_with('>') {
            return Some((&text[name..name_end], text.len() - after.len() + 1));
        }
        from = name_end;
    }
}

/// `re.search(r"<function=([^>\s]+)\s*>", body).group(1)`.
fn function_name(body: &str) -> Option<&str> {
    tag(body, 0, "<function=").map(|(name, _)| name)
}

/// `re.findall(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", body, re.S)`.
fn parameters(body: &str) -> Vec<(&str, &str)> {
    let mut found = Vec::new();
    let mut at = 0;
    while let Some((name, value)) = tag(body, at, "<parameter=") {
        let Some(len) = body[value..].find("</parameter>") else { break };
        found.push((name, &body[value..value + len]));
        at = value + len + "</parameter>".len();
    }
    found
}

/// XML parameters are strings unless the template wrote JSON (numbers, lists, objects).
/// `None` when the JSON holds a value `serde_json` cannot (Python raises there).
fn xml_value(raw: &str) -> Option<Value> {
    let number = || {
        let digits = raw.strip_prefix('-').unwrap_or(raw);
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, "0"));
        [whole, fraction].iter().all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    };
    if raw.is_empty() || raw.starts_with(['[', '{']) || ["true", "false", "null"].contains(&raw) || number() {
        if let Ok(value) = json::loads(raw) {
            return json::value(value);
        }
    }
    Some(Value::String(raw.to_string()))
}

fn gemma4(text: &str, calls: &mut Vec<Call>, bad: &mut usize) {
    // One call per <|tool_call>...<tool_call|>, so the greedy body stops at its own end.
    for chunk in blocks(text, "<|tool_call>", "<tool_call|>", bad) {
        match gemma4_call(chunk) {
            Some(call) => calls.push(call),
            None => *bad += 1,
        }
    }
}

/// What sits between `<|tool_call>` and `<tool_call|>`: `call:([^{\s]+)\{(.*)\}`.
fn gemma4_call(chunk: &str) -> Option<Call> {
    let rest = chunk.strip_prefix("call:")?;
    let name_len = rest.find(|c: char| c == '{' || py_space(c)).unwrap_or(rest.len());
    let body = &rest[name_len..];
    if name_len == 0 || !body.starts_with('{') || !body.ends_with('}') || body.len() < 2 {
        return None;
    }
    // Strings out first (as \0n\0, which no key pattern matches), then quote the bare keys, then JSON.
    const QUOTE: &str = "<|\"|>";
    let mut strings = Vec::new();
    let mut stripped = String::new();
    let mut at = 0;
    while let Some(i) = body[at..].find(QUOTE) {
        let start = at + i + QUOTE.len();
        let Some(len) = body[start..].find(QUOTE) else { break };
        stripped.push_str(&body[at..at + i]);
        stripped.push_str(&format!("\0{}\0", strings.len()));
        strings.push(&body[start..start + len]);
        at = start + len + QUOTE.len();
    }
    stripped.push_str(&body[at..]);
    let quoted = quote_bare_keys(&stripped);
    let json::J::Obj(args) = json::loads(&restore_strings(&quoted, &strings)?).ok()? else { return None };
    Some(Call { name: rest[..name_len].to_string(), arguments: json::object(args)? })
}

/// `re.sub(r"([{,]\s*)([A-Za-z_][\w.\-]*)\s*:", r'\1"\2":', body)`.
fn quote_bare_keys(body: &str) -> String {
    let chars: Vec<char> = body.chars().collect();
    let run = |from: usize, keep: &dyn Fn(char) -> bool| from + chars[from..].iter().take_while(|c| keep(**c)).count();
    let mut out = String::with_capacity(body.len() + 16);
    let mut i = 0;
    while i < chars.len() {
        if matches!(chars[i], '{' | ',') {
            let key = run(i + 1, &py_space);
            if chars.get(key).is_some_and(|c| c.is_ascii_alphabetic() || *c == '_') {
                let key_end = run(key + 1, &|c| py_word(c) || c == '.' || c == '-');
                let colon = run(key_end, &py_space);
                if chars.get(colon) == Some(&':') {
                    out.extend(&chars[i..key]);
                    out.push('"');
                    out.extend(&chars[key..key_end]);
                    out.push_str("\":");
                    i = colon + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// `re.sub(r"\0(\d+)\0", lambda i: json.dumps(strings[int(i.group(1))]), body)`.
/// `None` for a number past the strings, where Python raises `IndexError`.
fn restore_strings(body: &str, strings: &[&str]) -> Option<String> {
    let mut out = String::with_capacity(body.len());
    let mut rest = body;
    while let Some(i) = rest.find('\0') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && after[digits..].starts_with('\0') {
            let index: usize = after[..digits].parse().ok()?;
            out.push_str(&Value::String(strings.get(index)?.to_string()).to_string());
            rest = &after[digits + 1..];
        } else {
            out.push('\0');
            rest = after;
        }
    }
    out.push_str(rest);
    Some(out)
}

/// An integer as Python holds it, for JSON: exact inside `i64`/`u64`, else the nearest `f64`.
/// `None` past 4300 digits (Python raises) or past the largest `f64`.
fn int_number(negative: bool, digits: &str) -> Option<Number> {
    if digits.len() > 4300 {
        return None;
    }
    if let Ok(n) = digits.parse::<u64>() {
        if !negative {
            return Some(n.into());
        }
        if n <= i64::MAX as u64 + 1 {
            return Some((n as i128).checked_neg().and_then(|n| i64::try_from(n).ok())?.into());
        }
    }
    let nearest: f64 = digits.parse().ok()?;
    Number::from_f64(if negative { -nearest } else { nearest })
}

/// `json.loads`, as CPython's scanner reads it.
mod json {
    use super::{int_number, IndexMap, Map, Number, Value};

    /// A JSON value as Python holds it. `Unholdable` is one that `serde_json` cannot: `NaN`,
    /// `Infinity`, a float past the largest `f64`, a string with a lone surrogate.
    #[derive(Clone, Debug)]
    pub enum J {
        Null,
        Bool(bool),
        Num(Number),
        Str(String),
        Arr(Vec<J>),
        Obj(IndexMap<String, J>),
        Unholdable,
    }

    pub struct Bad;
    const MAX_DEPTH: usize = 200;

    pub fn loads(text: &str) -> Result<J, Bad> {
        let mut scanner = Scanner { s: text.as_bytes(), i: 0, depth: 0 };
        scanner.space();
        let value = scanner.value()?;
        scanner.space();
        if scanner.i == scanner.s.len() { Ok(value) } else { Err(Bad) }
    }

    pub fn value(j: J) -> Option<Value> {
        Some(match j {
            J::Null => Value::Null,
            J::Bool(b) => Value::Bool(b),
            J::Num(n) => Value::Number(n),
            J::Str(s) => Value::String(s),
            J::Arr(items) => Value::Array(items.into_iter().map(value).collect::<Option<_>>()?),
            J::Obj(items) => Value::Object(object(items)?),
            J::Unholdable => return None,
        })
    }

    pub fn object(items: IndexMap<String, J>) -> Option<Map<String, Value>> {
        items.into_iter().map(|(k, v)| Some((k, value(v)?))).collect()
    }

    struct Scanner<'a> {
        s: &'a [u8],
        i: usize,
        depth: usize,
    }

    impl Scanner<'_> {
        fn space(&mut self) {
            while matches!(self.s.get(self.i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
                self.i += 1;
            }
        }

        fn word(&mut self, word: &str, value: J) -> Result<J, Bad> {
            if self.s[self.i..].starts_with(word.as_bytes()) {
                self.i += word.len();
                Ok(value)
            } else {
                Err(Bad)
            }
        }

        fn value(&mut self) -> Result<J, Bad> {
            match self.s.get(self.i).ok_or(Bad)? {
                b'"' => {
                    self.i += 1;
                    Ok(self.string()?.map_or(J::Unholdable, J::Str))
                }
                b'{' => self.nested(Self::object),
                b'[' => self.nested(Self::array),
                b'n' => self.word("null", J::Null),
                b't' => self.word("true", J::Bool(true)),
                b'f' => self.word("false", J::Bool(false)),
                b'N' => self.word("NaN", J::Unholdable),
                b'I' => self.word("Infinity", J::Unholdable),
                b'-' if self.s[self.i..].starts_with(b"-Infinity") => self.word("-Infinity", J::Unholdable),
                _ => self.number(),
            }
        }

        fn nested(&mut self, read: fn(&mut Self) -> Result<J, Bad>) -> Result<J, Bad> {
            self.depth += 1;
            if self.depth > MAX_DEPTH {
                return Err(Bad);
            }
            self.i += 1;
            self.space();
            let value = read(self)?;
            self.depth -= 1;
            Ok(value)
        }

        fn object(&mut self) -> Result<J, Bad> {
            let mut items = IndexMap::new();
            if self.s.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(J::Obj(items));
            }
            loop {
                if self.s.get(self.i) != Some(&b'"') {
                    return Err(Bad);
                }
                self.i += 1;
                let key = self.string()?;
                self.space();
                if self.s.get(self.i) != Some(&b':') {
                    return Err(Bad);
                }
                self.i += 1;
                self.space();
                let value = self.value()?;
                // A key with a lone surrogate cannot be written: keep its place, spoil its value.
                match key {
                    Some(key) => items.insert(key, value),
                    None => items.insert("\u{fffd}".to_string(), J::Unholdable),
                };
                self.space();
                match self.s.get(self.i) {
                    Some(b'}') => {
                        self.i += 1;
                        return Ok(J::Obj(items));
                    }
                    Some(b',') => {
                        self.i += 1;
                        self.space();
                    }
                    _ => return Err(Bad),
                }
            }
        }

        fn array(&mut self) -> Result<J, Bad> {
            let mut items = Vec::new();
            if self.s.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(J::Arr(items));
            }
            loop {
                items.push(self.value()?);
                self.space();
                match self.s.get(self.i) {
                    Some(b']') => {
                        self.i += 1;
                        return Ok(J::Arr(items));
                    }
                    Some(b',') => {
                        self.i += 1;
                        self.space();
                    }
                    _ => return Err(Bad),
                }
            }
        }

        fn hex4(&self, at: usize) -> Result<u32, Bad> {
            // CPython wants one more character after the four digits.
            let digits = self.s.get(at..at + 4).filter(|_| at + 4 < self.s.len()).ok_or(Bad)?;
            digits.iter().try_fold(0, |n, d| Ok(n * 16 + (*d as char).to_digit(16).ok_or(Bad)?))
        }

        /// The string whose opening quote was just read. `None` when it holds a lone surrogate.
        fn string(&mut self) -> Result<Option<String>, Bad> {
            let mut out: Vec<u8> = Vec::new();
            let mut lone = false;
            loop {
                let c = *self.s.get(self.i).ok_or(Bad)?;
                self.i += 1;
                match c {
                    b'"' => break,
                    0..=0x1f => return Err(Bad),
                    b'\\' => {
                        let escape = *self.s.get(self.i).ok_or(Bad)?;
                        self.i += 1;
                        let c = match escape {
                            b'"' | b'\\' | b'/' => escape as char,
                            b'b' => '\x08',
                            b'f' => '\x0c',
                            b'n' => '\n',
                            b'r' => '\r',
                            b't' => '\t',
                            b'u' => {
                                let mut code = self.hex4(self.i)?;
                                self.i += 4;
                                if (0xd800..0xdc00).contains(&code) && self.s[self.i..].starts_with(b"\\u") && self.i + 6 < self.s.len() {
                                    let low = self.hex4(self.i + 2)?;
                                    if (0xdc00..0xe000).contains(&low) {
                                        code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                                        self.i += 6;
                                    }
                                }
                                char::from_u32(code).unwrap_or_else(|| {
                                    lone = true;
                                    '\u{fffd}'
                                })
                            }
                            _ => return Err(Bad),
                        };
                        out.extend(c.encode_utf8(&mut [0; 4]).bytes());
                    }
                    _ => out.push(c),
                }
            }
            // The input was a `str` and only whole escapes were replaced, so this is UTF-8.
            let text = String::from_utf8(out).map_err(|_| Bad)?;
            Ok((!lone).then_some(text))
        }

        fn number(&mut self) -> Result<J, Bad> {
            let start = self.i;
            let digits = |s: &[u8], mut i: usize| {
                while s.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                }
                i
            };
            let mut i = start + usize::from(self.s.get(start) == Some(&b'-'));
            i = match self.s.get(i) {
                Some(b'0') => i + 1,
                Some(b'1'..=b'9') => digits(self.s, i),
                _ => return Err(Bad),
            };
            let mut float = false;
            if self.s.get(i) == Some(&b'.') && self.s.get(i + 1).is_some_and(u8::is_ascii_digit) {
                float = true;
                i = digits(self.s, i + 2);
            }
            if matches!(self.s.get(i), Some(b'e' | b'E')) {
                let sign = i + 1 + usize::from(matches!(self.s.get(i + 1), Some(b'+' | b'-')));
                let end = digits(self.s, sign);
                if end > sign {
                    float = true;
                    i = end;
                }
            }
            let text = std::str::from_utf8(&self.s[start..i]).map_err(|_| Bad)?;
            self.i = i;
            let number = if float {
                text.parse::<f64>().ok().and_then(Number::from_f64)
            } else {
                let negative = text.starts_with('-');
                int_number(negative, text.trim_start_matches('-'))
            };
            Ok(number.map_or(J::Unholdable, J::Num))
        }
    }
}

/// Python 3.13 expressions: what `ast.parse(text, mode="eval")` accepts, what `ast.unparse` prints
/// for a call's name and what `ast.literal_eval` makes of its values.
mod py {
    use super::{int_number, Call, IndexMap, Map, Number, Value};
    use indexmap::map::Entry;
    use unicode_general_category::{get_general_category, GeneralCategory as G};
    use unicode_normalization::UnicodeNormalization;

    /// Not Python: `ast.parse` raises `SyntaxError`, or a later step raises.
    pub struct Bad;
    type R<T> = Result<T, Bad>;

    /// CPython's `MAXLEVEL`: how deep brackets nest before "too many nested parentheses".
    const MAX_BRACKETS: usize = 200;
    /// Nested unary operators, `**`, `lambda` and `else` branches. See the module's notes.
    const MAX_NESTING: usize = 200;
    /// Binary operators and trailers (`.a`, `(...)`, `[...]`) under one another on one path of the
    /// tree, however the brackets group them: `a + a + ...`, `a.b.b...`, `((a + a) + a) + ...`.
    const MAX_CHAIN: usize = 500;
    /// `sys.get_int_max_str_digits()`.
    const MAX_INT_DIGITS: usize = 4300;

    #[derive(Clone, Debug)]
    pub enum Const {
        None,
        True,
        False,
        Ellipsis,
        /// Decimal digits, no sign, no leading zeros.
        Int(String),
        Float(f64),
        Imaginary(f64),
        /// `None` for a string with a lone surrogate, which a Rust string cannot hold.
        Str { value: Option<String>, u_prefix: bool },
        Bytes(Vec<u8>),
    }

    #[derive(Clone, Debug)]
    pub enum FPart {
        Literal(Option<String>),
        Field(Box<Field>),
    }

    #[derive(Clone, Debug)]
    pub struct Field {
        value: Expr,
        conversion: Option<char>,
        spec: Option<Vec<FPart>>,
    }

    #[derive(Clone, Debug)]
    pub struct Generator {
        is_async: bool,
        target: Expr,
        iter: Expr,
        ifs: Vec<Expr>,
    }

    type Param = (String, Option<Expr>);

    #[derive(Clone, Debug, Default)]
    pub struct Params {
        posonly: Vec<Param>,
        args: Vec<Param>,
        vararg: Option<String>,
        kwonly: Vec<Param>,
        kwarg: Option<String>,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Comp {
        List,
        Set,
        Generator,
    }

    /// The `ast` nodes an expression can hold. Operators are kept as their source text.
    #[derive(Clone, Debug)]
    pub enum Expr {
        Name(String),
        Const(Const),
        JoinedStr(Vec<FPart>),
        Tuple(Vec<Expr>),
        List(Vec<Expr>),
        Set(Vec<Expr>),
        /// A `None` key is `**value`.
        Dict(Vec<(Option<Expr>, Expr)>),
        Starred(Box<Expr>),
        Unary(&'static str, Box<Expr>),
        Binary(Box<Expr>, &'static str, Box<Expr>),
        Bool(&'static str, Vec<Expr>),
        Compare(Box<Expr>, Vec<(&'static str, Expr)>),
        /// body, test, orelse
        IfExp(Box<[Expr; 3]>),
        Lambda(Box<Params>, Box<Expr>),
        Named(String, Box<Expr>),
        Await(Box<Expr>),
        Yield(Option<Box<Expr>>),
        YieldFrom(Box<Expr>),
        Attribute(Box<Expr>, String),
        Subscript(Box<Expr>, Box<Expr>),
        /// lower, upper, step
        Slice(Box<[Option<Expr>; 3]>),
        /// func, args, keywords; a `None` keyword is `**value`.
        Call(Box<Expr>, Vec<Expr>, Vec<(Option<String>, Expr)>),
        Comp(Comp, Box<Expr>, Vec<Generator>),
        DictComp(Box<(Expr, Expr)>, Vec<Generator>),
    }

    #[derive(Clone, Debug)]
    enum StrTok {
        Text { value: Option<String>, u_prefix: bool },
        Bytes(Vec<u8>),
        F(Vec<FPart>),
    }

    #[derive(Clone, Debug)]
    enum Tok {
        Name(String),
        Num(Const),
        Str(StrTok),
        /// An operator or a keyword.
        Op(&'static str),
        /// The `:` that starts an f-string field's format spec. No expression takes it.
        SpecColon,
        Newline,
        Eof,
    }

    const KEYWORDS: [&str; 35] = [
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif", "else",
        "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
        "return", "try", "while", "with", "yield",
    ];
    /// Longest first.
    const OPERATORS: [&str; 49] = [
        "**=", "//=", ">>=", "<<=", "...", "**", "//", ">>", "<<", "==", "!=", "<=", ">=", "<>", "->", ":=", "+=", "-=", "*=", "/=", "%=",
        "&=", "|=", "^=", "@=", "(", ")", "[", "]", "{", "}", ",", ":", ";", ".", "+", "-", "*", "/", "%", "&", "|", "^", "~", "<", ">",
        "=", "@", "!",
    ];

    /// `ast.parse(text, mode="eval").body`.
    pub fn parse(text: &str) -> R<Expr> {
        if text.contains('\0') {
            return Err(Bad);
        }
        // The tokenizer reads universal newlines and a last line that ends.
        let mut src: Vec<char> = if text.contains('\r') { text.replace("\r\n", "\n").replace('\r', "\n").chars().collect() } else { text.chars().collect() };
        if src.last() != Some(&'\n') {
            src.push('\n');
        }
        let mut p = Parser { src, pos: 0, tok_start: 0, brackets: Vec::new(), fields: Vec::new(), line_start: true, line_has_token: false, peeked: None, consumed: 0, nesting: 0, links: 0 };
        let tree = p.expressions(false)?;
        p.eat("NEWLINE")?;
        p.expect("EOF")?;
        Ok(tree)
    }

    /// The tokenizer and the parser in one: tokens are read as the grammar asks for them, because
    /// an f-string's fields are expressions the tokenizer has to hand back to the parser.
    struct Parser {
        src: Vec<char>,
        pos: usize,
        /// Where the last token read began.
        tok_start: usize,
        brackets: Vec<char>,
        /// For each open f-string field, the bracket depth just inside its `{`.
        fields: Vec<usize>,
        line_start: bool,
        line_has_token: bool,
        peeked: Option<Tok>,
        /// Tokens taken so far, to tell a bare `name` from `(name)`.
        consumed: usize,
        nesting: usize,
        /// The most links (binary operators and `.a`, `(...)`, `[...]` trailers) under one another
        /// in any expression finished since a chain last set this to zero. A chain adds its own
        /// links to what its operands hold, so the tree is never deeper than `MAX_CHAIN` links.
        links: usize,
    }

    /// One more link on a path of chained operators and trailers that already has `below`.
    fn link(below: usize) -> R<usize> {
        if below < MAX_CHAIN { Ok(below + 1) } else { Err(Bad) }
    }

    fn can_start_expression(op: &str, starred: bool) -> bool {
        matches!(op, "NAME" | "NUM" | "STR" | "(" | "[" | "{" | "-" | "+" | "~" | "not" | "lambda" | "await" | "None" | "True" | "False" | "...")
            || (starred && op == "*")
    }

    fn is_digit(s: &[char], i: usize) -> bool {
        s.get(i).is_some_and(char::is_ascii_digit)
    }

    /// CPython's `tok_decimal_tail`: digits with single underscores between them.
    fn decimal_tail(s: &[char], mut i: usize) -> R<usize> {
        loop {
            while is_digit(s, i) {
                i += 1;
            }
            if s.get(i) != Some(&'_') {
                return Ok(i);
            }
            i += 1;
            if !is_digit(s, i) {
                return Err(Bad);
            }
        }
    }

    fn starts_with(s: &[char], i: usize, word: &str) -> bool {
        word.chars().enumerate().all(|(k, c)| s.get(i + k) == Some(&c))
    }

    /// CPython's `verify_end_of_number`: a number may run into `and`, `else`, `for`, `if`, `in`,
    /// `is`, `not` or `or` (a warning there), and into no other name.
    fn end_of_number(s: &[char], i: usize) -> R<()> {
        if ["and", "else", "for", "if", "in", "is", "not", "or"].iter().any(|k| starts_with(s, i, k)) {
            return Ok(());
        }
        match s.get(i) {
            Some(c) if c.is_ascii_alphanumeric() || *c == '_' => Err(Bad),
            _ => Ok(()),
        }
    }

    /// Digits in base 2, 8 or 16 as decimal digits.
    fn to_decimal(digits: &str, radix: u32) -> String {
        if digits.len() > 20_000 {
            return "9".repeat(MAX_INT_DIGITS + 1); // too long for Python to print, whatever its value
        }
        const BASE: u64 = 1_000_000_000;
        let mut limbs: Vec<u32> = vec![0];
        for d in digits.chars().filter_map(|c| c.to_digit(radix)) {
            let mut carry = u64::from(d);
            for limb in limbs.iter_mut() {
                let v = u64::from(*limb) * u64::from(radix) + carry;
                *limb = (v % BASE) as u32;
                carry = v / BASE;
            }
            if carry > 0 {
                limbs.push(carry as u32);
            }
        }
        let mut out = limbs.last().map(u32::to_string).unwrap_or_default();
        for limb in limbs.iter().rev().skip(1) {
            out.push_str(&format!("{limb:09}"));
        }
        out
    }

    /// `\N{name}`, with exactly the names CPython 3.13 (Unicode 15.1) takes: a character's name or
    /// one of its aliases, spelled out in full in any case; never a named sequence. The two
    /// computed families are stricter still, as in CPython: `HANGUL SYLLABLE ...` and
    /// `CJK UNIFIED IDEOGRAPH-...` in capitals only, the ideograph as four or five hex digits.
    ///
    /// `unicode_names2` is asked only about a name made of capitals, digits, spaces and hyphens
    /// that starts with a letter (every Unicode name is), and its answer stands only when that
    /// character's name is the one asked for, letter for letter.
    fn named_char(name: &str) -> Option<char> {
        const IDEOGRAPH: &str = "CJK UNIFIED IDEOGRAPH-";
        if let Some(hex) = name.strip_prefix(IDEOGRAPH) {
            let exact = matches!(hex.len(), 4 | 5) && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'A'..=b'F'));
            let c = char::from_u32(u32::from_str_radix(hex, 16).ok().filter(|_| exact)?)?;
            let canonical = format!("{IDEOGRAPH}{:X}", c as u32);
            return (unicode_names2::name(c)?.to_string() == canonical).then_some(c);
        }
        let upper = name.to_ascii_uppercase();
        if let Some(c) = alias(&upper) {
            return Some(c);
        }
        // CPython compares these two prefixes as written, and the hex digits too.
        let asked = if upper.starts_with("HANGUL SYLLABLE ") || upper.starts_with(IDEOGRAPH) { name } else { &upper };
        let well_formed = asked.starts_with(|c: char| c.is_ascii_uppercase()) && asked.bytes().all(|b| matches!(b, b'A'..=b'Z' | b'0'..=b'9' | b' ' | b'-'));
        let c = unicode_names2::character(asked).filter(|_| well_formed)?;
        (unicode_names2::name(c)?.to_string() == asked).then_some(c)
    }

    /// The character an alias of Unicode 15.1's `NameAliases.txt` names, `upper` being in capitals.
    fn alias(upper: &str) -> Option<char> {
        // VS1..VS256, the variation selectors, are 256 of the aliases.
        if let Some(digits) = upper.strip_prefix("VS") {
            let canonical = !digits.starts_with('0') && digits.len() <= 3 && digits.bytes().all(|b| b.is_ascii_digit());
            return match digits.parse::<u32>().ok().filter(|_| canonical)? {
                n @ 1..=16 => char::from_u32(0xfe00 + n - 1),
                n @ 17..=256 => char::from_u32(0xe0100 + n - 17),
                _ => None,
            };
        }
        let at = ALIASES.binary_search_by(|(name, _)| name.cmp(&upper)).ok()?;
        char::from_u32(ALIASES[at].1)
    }

    /// `NameAliases.txt` of Unicode 15.1 without `VS1`..`VS256`, in byte order.
    #[rustfmt::skip]
    const ALIASES: &[(&str, u32)] = &[
        ("ACK", 0x6), ("ACKNOWLEDGE", 0x6), ("ALERT", 0x7), ("ALM", 0x61C), ("APC", 0x9F), ("APPLICATION PROGRAM COMMAND", 0x9F),
        ("ARABIC SMALL HIGH LIGATURE ALEF WITH YEH BARREE", 0x616), ("BACKSPACE", 0x8), ("BEL", 0x7), ("BOM", 0xFEFF), ("BPH", 0x82),
        ("BREAK PERMITTED HERE", 0x82), ("BS", 0x8), ("BYTE ORDER MARK", 0xFEFF), ("BYZANTINE MUSICAL SYMBOL FTHORA SKLIRON CHROMA VASIS", 0x1D0C5),
        ("CAN", 0x18), ("CANCEL", 0x18), ("CANCEL CHARACTER", 0x94), ("CARRIAGE RETURN", 0xD), ("CCH", 0x94), ("CGJ", 0x34F),
        ("CHARACTER TABULATION", 0x9), ("CHARACTER TABULATION SET", 0x88), ("CHARACTER TABULATION WITH JUSTIFICATION", 0x89),
        ("CONTROL SEQUENCE INTRODUCER", 0x9B), ("CR", 0xD), ("CSI", 0x9B), ("CUNEIFORM SIGN NU11 OVER NU11 BUR OVER BUR", 0x122D5),
        ("CUNEIFORM SIGN NU11 TENU", 0x122D4), ("DATA LINK ESCAPE", 0x10), ("DC1", 0x11), ("DC2", 0x12), ("DC3", 0x13), ("DC4", 0x14), ("DCS", 0x90),
        ("DEL", 0x7F), ("DELETE", 0x7F), ("DEVICE CONTROL FOUR", 0x14), ("DEVICE CONTROL ONE", 0x11), ("DEVICE CONTROL STRING", 0x90),
        ("DEVICE CONTROL THREE", 0x13), ("DEVICE CONTROL TWO", 0x12), ("DLE", 0x10), ("EM", 0x19), ("END OF GUARDED AREA", 0x97),
        ("END OF LINE", 0xA), ("END OF MEDIUM", 0x19), ("END OF PROTECTED AREA", 0x97), ("END OF SELECTED AREA", 0x87), ("END OF TEXT", 0x3),
        ("END OF TRANSMISSION", 0x4), ("END OF TRANSMISSION BLOCK", 0x17), ("ENQ", 0x5), ("ENQUIRY", 0x5), ("EOL", 0xA), ("EOM", 0x19), ("EOT", 0x4),
        ("EPA", 0x97), ("ESA", 0x87), ("ESC", 0x1B), ("ESCAPE", 0x1B), ("ETB", 0x17), ("ETX", 0x3), ("FF", 0xC), ("FILE SEPARATOR", 0x1C),
        ("FORM FEED", 0xC), ("FS", 0x1C), ("FSI", 0x2068), ("FVS1", 0x180B), ("FVS2", 0x180C), ("FVS3", 0x180D), ("FVS4", 0x180F),
        ("GROUP SEPARATOR", 0x1D), ("GS", 0x1D), ("HANGUL JONGSEONG SSANGYESIEUNG", 0x11EE), ("HANGUL JONGSEONG YESIEUNG-KHIEUKH", 0x11EF),
        ("HANGUL JONGSEONG YESIEUNG-KIYEOK", 0x11EC), ("HANGUL JONGSEONG YESIEUNG-SSANGKIYEOK", 0x11ED), ("HENTAIGANA LETTER E-1", 0x1B001),
        ("HIGH OCTET PRESET", 0x81), ("HOP", 0x81), ("HORIZONTAL TABULATION", 0x9), ("HORIZONTAL TABULATION SET", 0x88),
        ("HORIZONTAL TABULATION WITH JUSTIFICATION", 0x89), ("HT", 0x9), ("HTJ", 0x89), ("HTS", 0x88), ("IND", 0x84), ("INDEX", 0x84),
        ("INFORMATION SEPARATOR FOUR", 0x1C), ("INFORMATION SEPARATOR ONE", 0x1F), ("INFORMATION SEPARATOR THREE", 0x1D),
        ("INFORMATION SEPARATOR TWO", 0x1E), ("KANNADA LETTER LLLA", 0xCDE), ("LAO LETTER FO FAY", 0xE9F), ("LAO LETTER FO FON", 0xE9D),
        ("LAO LETTER LO", 0xEA5), ("LAO LETTER RO", 0xEA3), ("LATIN CAPITAL LETTER GHA", 0x1A2), ("LATIN SMALL LETTER GHA", 0x1A3),
        ("LEFTWARDS TRIANGLE-HEADED ARROW WITH DOUBLE VERTICAL STROKE", 0x2B7A), ("LF", 0xA), ("LINE FEED", 0xA), ("LINE TABULATION", 0xB),
        ("LINE TABULATION SET", 0x8A), ("LOCKING-SHIFT ONE", 0xE), ("LOCKING-SHIFT ZERO", 0xF), ("LRE", 0x202A), ("LRI", 0x2066), ("LRM", 0x200E),
        ("LRO", 0x202D), ("MEDEFAIDRIN CAPITAL LETTER H", 0x16E56), ("MEDEFAIDRIN CAPITAL LETTER NG", 0x16E57),
        ("MEDEFAIDRIN SMALL LETTER H", 0x16E76), ("MEDEFAIDRIN SMALL LETTER NG", 0x16E77), ("MESSAGE WAITING", 0x95), ("MICR DASH SYMBOL", 0x2449),
        ("MICR ON US SYMBOL", 0x2448), ("MMSP", 0x205F), ("MVS", 0x180E), ("MW", 0x95), ("MYANMAR LETTER KHAMTI LLA", 0xAA6E), ("NAK", 0x15),
        ("NBH", 0x83), ("NBSP", 0xA0), ("NEGATIVE ACKNOWLEDGE", 0x15), ("NEL", 0x85), ("NEW LINE", 0xA), ("NEXT LINE", 0x85), ("NL", 0xA),
        ("NNBSP", 0x202F), ("NO BREAK HERE", 0x83), ("NUL", 0x0), ("NULL", 0x0), ("OPERATING SYSTEM COMMAND", 0x9D), ("OSC", 0x9D), ("PAD", 0x80),
        ("PADDING CHARACTER", 0x80), ("PARTIAL LINE BACKWARD", 0x8C), ("PARTIAL LINE DOWN", 0x8B), ("PARTIAL LINE FORWARD", 0x8B),
        ("PARTIAL LINE UP", 0x8C), ("PDF", 0x202C), ("PDI", 0x2069), ("PLD", 0x8B), ("PLU", 0x8C), ("PM", 0x9E),
        ("PRESENTATION FORM FOR VERTICAL RIGHT WHITE LENTICULAR BRACKET", 0xFE18), ("PRIVACY MESSAGE", 0x9E), ("PRIVATE USE ONE", 0x91),
        ("PRIVATE USE TWO", 0x92), ("PRIVATE USE-1", 0x91), ("PRIVATE USE-2", 0x92), ("PU1", 0x91), ("PU2", 0x92), ("RECORD SEPARATOR", 0x1E),
        ("REVERSE INDEX", 0x8D), ("REVERSE LINE FEED", 0x8D), ("RI", 0x8D), ("RIGHTWARDS TRIANGLE-HEADED ARROW WITH DOUBLE VERTICAL STROKE", 0x2B7C),
        ("RLE", 0x202B), ("RLI", 0x2067), ("RLM", 0x200F), ("RLO", 0x202E), ("RS", 0x1E), ("SCI", 0x9A), ("SET TRANSMIT STATE", 0x93), ("SGC", 0x99),
        ("SHIFT IN", 0xF), ("SHIFT OUT", 0xE), ("SHY", 0xAD), ("SI", 0xF), ("SINGLE CHARACTER INTRODUCER", 0x9A),
        ("SINGLE GRAPHIC CHARACTER INTRODUCER", 0x99), ("SINGLE SHIFT THREE", 0x8F), ("SINGLE SHIFT TWO", 0x8E), ("SINGLE-SHIFT-2", 0x8E),
        ("SINGLE-SHIFT-3", 0x8F), ("SO", 0xE), ("SOH", 0x1), ("SOS", 0x98), ("SP", 0x20), ("SPA", 0x96), ("SS2", 0x8E), ("SS3", 0x8F), ("SSA", 0x86),
        ("ST", 0x9C), ("START OF GUARDED AREA", 0x96), ("START OF HEADING", 0x1), ("START OF PROTECTED AREA", 0x96), ("START OF SELECTED AREA", 0x86),
        ("START OF STRING", 0x98), ("START OF TEXT", 0x2), ("STRING TERMINATOR", 0x9C), ("STS", 0x93), ("STX", 0x2), ("SUB", 0x1A),
        ("SUBSTITUTE", 0x1A), ("SUNDANESE LETTER ARCHAIC I", 0x1BBD), ("SYN", 0x16), ("SYNCHRONOUS IDLE", 0x16),
        ("SYRIAC SUBLINEAR COLON SKEWED LEFT", 0x709), ("TAB", 0x9), ("TIBETAN MARK BKA- SHOG GI MGO RGYAN", 0xFD0), ("UNIT SEPARATOR", 0x1F),
        ("US", 0x1F), ("VERTICAL TABULATION", 0xB), ("VERTICAL TABULATION SET", 0x8A), ("VT", 0xB), ("VTS", 0x8A),
        ("WEIERSTRASS ELLIPTIC FUNCTION", 0x2118), ("WJ", 0x2060), ("YI SYLLABLE ITERATION MARK", 0xA015), ("ZWJ", 0x200D), ("ZWNBSP", 0xFEFF),
        ("ZWNJ", 0x200C), ("ZWSP", 0x200B),
    ];

    fn hex(s: &[char], i: usize, n: usize) -> R<u32> {
        let digits = s.get(i..i + n).ok_or(Bad)?;
        digits.iter().try_fold(0u32, |v, c| Ok(v * 16 + c.to_digit(16).ok_or(Bad)?))
    }

    /// One escape of a `str` or `bytes` literal that both read the same way: the value, and how
    /// many characters after the backslash it took. `None` when the escape is not a shared one.
    fn simple_escape(s: &[char], i: usize) -> R<Option<(u32, usize)>> {
        Ok(Some(match s[i] {
            '\\' | '\'' | '"' => (s[i] as u32, 1),
            'a' => (7, 1),
            'b' => (8, 1),
            'f' => (12, 1),
            'n' => (10, 1),
            'r' => (13, 1),
            't' => (9, 1),
            'v' => (11, 1),
            '0'..='7' => {
                let n = s[i..].iter().take(3).take_while(|c| ('0'..='7').contains(*c)).count();
                (s[i..i + n].iter().fold(0, |v, c| v * 8 + c.to_digit(8).unwrap_or(0)), n)
            }
            'x' => (hex(s, i + 1, 2)?, 3),
            _ => return Ok(None),
        }))
    }

    /// The body of a `str` literal with its escapes read. `Ok(None)` for a lone surrogate.
    fn decode_str(s: &[char]) -> R<Option<String>> {
        let mut out = String::new();
        let mut lone = false;
        let mut i = 0;
        while i < s.len() {
            if s[i] != '\\' {
                out.push(s[i]);
                i += 1;
                continue;
            }
            i += 1;
            if i == s.len() {
                out.push('\\'); // only before a `{` of an f-string
                break;
            }
            let (code, len) = match simple_escape(s, i)? {
                Some(read) => read,
                None => match s[i] {
                    '\n' => {
                        i += 1;
                        continue;
                    }
                    'u' => (hex(s, i + 1, 4)?, 5),
                    'U' => (hex(s, i + 1, 8)?, 9),
                    'N' => {
                        if s.get(i + 1) != Some(&'{') {
                            return Err(Bad);
                        }
                        let close = s[i..].iter().position(|c| *c == '}').ok_or(Bad)?;
                        let name: String = s[i + 2..i + close].iter().collect();
                        (named_char(&name).ok_or(Bad)? as u32, close + 1)
                    }
                    other => {
                        out.push('\\'); // an escape Python does not know stays as written
                        out.push(other);
                        i += 1;
                        continue;
                    }
                },
            };
            i += len;
            if code > 0x10ffff {
                return Err(Bad);
            }
            match char::from_u32(code) {
                Some(c) => out.push(c),
                None => lone = true,
            }
        }
        Ok((!lone).then_some(out))
    }

    /// The body of a `bytes` literal, already known to be ASCII.
    fn decode_bytes(s: &[char]) -> R<Vec<u8>> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < s.len() {
            if s[i] != '\\' || i + 1 == s.len() {
                out.push(s[i] as u8);
                i += 1;
                continue;
            }
            i += 1;
            match simple_escape(s, i)? {
                Some((code, len)) => {
                    out.push(code as u8);
                    i += len;
                }
                None => {
                    if s[i] != '\n' {
                        out.extend([b'\\', s[i] as u8]);
                    }
                    i += 1;
                }
            }
        }
        Ok(out)
    }

    /// Adjacent literal parts as one, empty ones dropped, as the parser joins them.
    fn join_parts(parts: Vec<FPart>) -> Vec<FPart> {
        let mut out: Vec<FPart> = Vec::new();
        for part in parts {
            match (out.last_mut(), part) {
                (_, FPart::Literal(Some(text))) if text.is_empty() => {}
                (Some(FPart::Literal(last)), FPart::Literal(text)) => {
                    *last = match (last.take(), text) {
                        (Some(a), Some(b)) => Some(a + &b),
                        _ => None,
                    }
                }
                (_, part) => out.push(part),
            }
        }
        out
    }

    impl Parser {
        fn at(&self, ahead: usize) -> Option<char> {
            self.src.get(self.pos + ahead).copied()
        }

        // ---- tokens ----

        /// What the next token is: an operator or keyword as written, else its kind in capitals.
        fn op(&mut self) -> R<&'static str> {
            if self.peeked.is_none() {
                self.peeked = Some(self.lex()?);
            }
            Ok(match &self.peeked {
                Some(Tok::Op(op)) => op,
                Some(Tok::Name(_)) => "NAME",
                Some(Tok::Num(_)) => "NUM",
                Some(Tok::Str(_)) => "STR",
                Some(Tok::SpecColon) => "SPEC",
                Some(Tok::Newline) => "NEWLINE",
                Some(Tok::Eof) | None => "EOF",
            })
        }

        fn next(&mut self) -> R<Tok> {
            self.op()?;
            self.consumed += 1;
            self.peeked.take().ok_or(Bad)
        }

        fn eat(&mut self, op: &str) -> R<bool> {
            let found = self.op()? == op;
            if found {
                self.next()?;
            }
            Ok(found)
        }

        fn expect(&mut self, op: &str) -> R<()> {
            if self.eat(op)? { Ok(()) } else { Err(Bad) }
        }

        fn name(&mut self) -> R<String> {
            match self.next()? {
                Tok::Name(name) => Ok(name),
                _ => Err(Bad),
            }
        }

        fn nest(&mut self) -> R<()> {
            self.nesting += 1;
            if self.nesting > MAX_NESTING { Err(Bad) } else { Ok(()) }
        }

        fn lex(&mut self) -> R<Tok> {
            loop {
                if std::mem::take(&mut self.line_start) && self.brackets.is_empty() {
                    let mut column = 0;
                    loop {
                        match self.at(0) {
                            Some(' ') => column += 1,
                            Some('\t') => column = (column / 8 + 1) * 8,
                            Some('\x0c') => column = 0,
                            _ => break,
                        }
                        self.pos += 1;
                    }
                    // An indented line that holds anything is an INDENT, which no expression has.
                    if column > 0 && !matches!(self.at(0), Some('#' | '\n') | None) {
                        return Err(Bad);
                    }
                }
                while matches!(self.at(0), Some(' ' | '\t' | '\x0c')) {
                    self.pos += 1;
                }
                self.tok_start = self.pos;
                match self.at(0) {
                    None if !self.brackets.is_empty() => return Err(Bad),
                    None if std::mem::take(&mut self.line_has_token) => return Ok(Tok::Newline),
                    None => return Ok(Tok::Eof),
                    Some('#') => {
                        while !matches!(self.at(0), Some('\n') | None) {
                            self.pos += 1;
                        }
                    }
                    Some('\n') => {
                        self.pos += 1;
                        if self.brackets.is_empty() {
                            self.line_start = true;
                            if std::mem::take(&mut self.line_has_token) {
                                return Ok(Tok::Newline);
                            }
                        }
                    }
                    Some('\\') => {
                        if self.at(1) != Some('\n') || self.at(2).is_none() {
                            return Err(Bad);
                        }
                        self.pos += 2;
                    }
                    Some(_) => break,
                }
            }
            self.line_has_token = true;
            let c = self.at(0).ok_or(Bad)?;
            if c.is_ascii_digit() || (c == '.' && is_digit(&self.src, self.pos + 1)) {
                return self.number();
            }
            if c == '"' || c == '\'' {
                return self.string("");
            }
            if c == '_' || c.is_ascii_alphabetic() || !c.is_ascii() {
                return self.word();
            }
            if c == ':' && self.fields.last() == Some(&self.brackets.len()) {
                self.pos += 1;
                return Ok(Tok::SpecColon);
            }
            let op = *OPERATORS.iter().find(|op| op.starts_with(c) && starts_with(&self.src, self.pos, op)).ok_or(Bad)?;
            self.pos += op.len();
            match op {
                "(" | "[" | "{" => {
                    if self.brackets.len() >= MAX_BRACKETS {
                        return Err(Bad);
                    }
                    self.brackets.push(c);
                }
                ")" | "]" | "}" => {
                    let open = self.brackets.pop().ok_or(Bad)?;
                    if !matches!((open, c), ('(', ')') | ('[', ']') | ('{', '}')) {
                        return Err(Bad);
                    }
                }
                _ => {}
            }
            Ok(Tok::Op(op))
        }

        fn word(&mut self) -> R<Tok> {
            let start = self.pos;
            while self.at(0).is_some_and(|c| c == '_' || c.is_ascii_alphanumeric() || !c.is_ascii()) {
                self.pos += 1;
            }
            let word: String = self.src[start..self.pos].iter().collect();
            if matches!(self.at(0), Some('"' | '\'')) && ["b", "r", "u", "f", "br", "rb", "fr", "rf"].contains(&word.to_ascii_lowercase().as_str()) {
                return self.string(&word);
            }
            if let Some(keyword) = KEYWORDS.iter().find(|k| k.as_bytes()[0] == word.as_bytes()[0] && **k == word) {
                return Ok(Tok::Op(keyword));
            }
            if word.is_ascii() {
                return Ok(Tok::Name(word));
            }
            let mut chars = word.chars();
            let first = chars.next().ok_or(Bad)?;
            if !(first == '_' || unicode_ident::is_xid_start(first)) || !chars.all(unicode_ident::is_xid_continue) {
                return Err(Bad);
            }
            Ok(Tok::Name(word.nfkc().collect()))
        }

        /// A number, as CPython's tokenizer walks it.
        fn number(&mut self) -> R<Tok> {
            let s = &self.src;
            let start = self.pos;
            let mut i = start;
            let radix = match (s[i], s.get(i + 1).map(char::to_ascii_lowercase)) {
                ('0', Some('x')) => 16,
                ('0', Some('o')) => 8,
                ('0', Some('b')) => 2,
                _ => 10,
            };
            let text = |from: usize, to: usize| s[from..to].iter().filter(|c| **c != '_').collect::<String>();
            if radix != 10 {
                i += 2;
                loop {
                    if s.get(i) == Some(&'_') {
                        i += 1;
                    }
                    if !s.get(i).is_some_and(|c| c.is_digit(radix)) {
                        return Err(Bad);
                    }
                    while s.get(i).is_some_and(|c| c.is_digit(radix)) {
                        i += 1;
                    }
                    if s.get(i) != Some(&'_') {
                        break;
                    }
                }
                if is_digit(s, i) {
                    return Err(Bad);
                }
                end_of_number(s, i)?;
                let value = to_decimal(&text(start + 2, i), radix);
                self.pos = i;
                return Ok(Tok::Num(Const::Int(value)));
            }
            let mut float = false;
            let mut old_octal = false;
            if s[i] == '0' {
                loop {
                    if s.get(i) == Some(&'_') {
                        i += 1;
                        if !is_digit(s, i) {
                            return Err(Bad);
                        }
                    }
                    if s.get(i) != Some(&'0') {
                        break;
                    }
                    i += 1;
                }
                if is_digit(s, i) {
                    old_octal = true;
                    i = decimal_tail(s, i)?;
                }
            } else if s[i] != '.' {
                i = decimal_tail(s, i)?;
            }
            if s.get(i) == Some(&'.') {
                float = true;
                i += 1;
                if is_digit(s, i) {
                    i = decimal_tail(s, i)?;
                }
            }
            let mut imaginary = false;
            let mut checked = false;
            if matches!(s.get(i), Some('e' | 'E')) {
                let mut k = i + 1;
                if matches!(s.get(k), Some('+' | '-')) {
                    k += 1;
                    if !is_digit(s, k) {
                        return Err(Bad);
                    }
                }
                if is_digit(s, k) {
                    float = true;
                    i = decimal_tail(s, k)?;
                } else if starts_with(s, i, "else") {
                    checked = true; // `1else`: the number stops before the keyword
                } else {
                    return Err(Bad);
                }
            }
            if !checked {
                if matches!(s.get(i), Some('j' | 'J')) {
                    imaginary = true;
                    i += 1;
                }
                end_of_number(s, i)?;
            }
            if old_octal && !float && !imaginary {
                return Err(Bad); // 017
            }
            let digits = text(start, i - usize::from(imaginary));
            self.pos = i;
            Ok(Tok::Num(if imaginary {
                Const::Imaginary(digits.parse().map_err(|_| Bad)?)
            } else if float {
                Const::Float(digits.parse().map_err(|_| Bad)?)
            } else if digits.len() > MAX_INT_DIGITS {
                return Err(Bad);
            } else {
                let value = digits.trim_start_matches('0');
                Const::Int(if value.is_empty() { "0" } else { value }.to_string())
            }))
        }

        /// A string literal: `self.pos` is at its opening quote, `prefix` is what stood before it.
        fn string(&mut self, prefix: &str) -> R<Tok> {
            let lower = prefix.to_ascii_lowercase();
            let (raw, bytes) = (lower.contains('r'), lower.contains('b'));
            let quote = self.at(0).ok_or(Bad)?;
            let triple = self.at(1) == Some(quote) && self.at(2) == Some(quote);
            self.pos += if triple { 3 } else { 1 };
            if lower.contains('f') {
                return Ok(Tok::Str(StrTok::F(self.fstring_parts(raw, quote, triple, false, 0)?)));
            }
            let start = self.pos;
            let end = loop {
                match self.at(0) {
                    None => return Err(Bad),
                    Some('\n') if !triple => return Err(Bad),
                    Some('\\') => self.pos += 2,
                    Some(c) if c == quote && (!triple || (self.at(1) == Some(quote) && self.at(2) == Some(quote))) => {
                        self.pos += if triple { 3 } else { 1 };
                        break self.pos - if triple { 3 } else { 1 };
                    }
                    Some(_) => self.pos += 1,
                }
            };
            let body = self.src.get(start..end).ok_or(Bad)?;
            Ok(Tok::Str(if bytes {
                if !body.iter().all(char::is_ascii) {
                    return Err(Bad);
                }
                StrTok::Bytes(if raw { body.iter().map(|c| *c as u8).collect() } else { decode_bytes(body)? })
            } else {
                let value = if raw { Some(body.iter().collect()) } else { decode_str(body)? };
                StrTok::Text { value, u_prefix: prefix == "u" }
            }))
        }

        /// The parts of an f-string up to its closing quote, or of a format spec up to the `}`
        /// (or the end of the line) that ends it. CPython's `tok_get_fstring_mode`.
        fn fstring_parts(&mut self, raw: bool, quote: char, triple: bool, spec: bool, depth: usize) -> R<Vec<FPart>> {
            let mut parts = Vec::new();
            let mut text: Vec<char> = Vec::new();
            let mut in_name = false; // inside \N{...}
            let flush = |text: &mut Vec<char>, parts: &mut Vec<FPart>| -> R<()> {
                if !text.is_empty() {
                    parts.push(FPart::Literal(if raw { Some(text.iter().collect()) } else { decode_str(text)? }));
                    text.clear();
                }
                Ok(())
            };
            loop {
                let c = self.at(0).ok_or(Bad)?;
                if c == quote && (!triple || (self.at(1) == Some(quote) && self.at(2) == Some(quote))) {
                    if spec {
                        return Err(Bad);
                    }
                    self.pos += if triple { 3 } else { 1 };
                    break;
                }
                match c {
                    '\n' if !triple && spec => break,
                    '\n' if !triple => return Err(Bad),
                    '{' if in_name => return Err(Bad),
                    '{' if !spec && self.at(1) == Some('{') => {
                        text.push('{');
                        self.pos += 2;
                    }
                    '{' => {
                        flush(&mut text, &mut parts)?;
                        self.field(raw, quote, triple, depth, &mut parts)?;
                    }
                    '}' if in_name => {
                        in_name = false;
                        text.push('}');
                        self.pos += 1;
                    }
                    '}' if spec => break,
                    '}' if self.at(1) == Some('}') => {
                        text.push('}');
                        self.pos += 2;
                    }
                    '}' => return Err(Bad),
                    '\\' => match self.at(1) {
                        None => return Err(Bad),
                        Some('{' | '}') => {
                            text.push('\\');
                            self.pos += 1;
                        }
                        Some('N') if !raw && self.at(2) == Some('{') => {
                            in_name = true;
                            text.extend(['\\', 'N', '{']);
                            self.pos += 3;
                        }
                        Some(escaped) => {
                            text.extend(['\\', escaped]);
                            self.pos += 2;
                        }
                    },
                    _ => {
                        text.push(c);
                        self.pos += 1;
                    }
                }
            }
            flush(&mut text, &mut parts)?;
            Ok(join_parts(parts))
        }

        /// One `{expression[=][!conversion][:spec]}` of an f-string; `self.pos` is at its `{`.
        fn field(&mut self, raw: bool, quote: char, triple: bool, depth: usize, parts: &mut Vec<FPart>) -> R<()> {
            // CPython's MAX_EXPR_NESTING: a spec inside a spec inside a spec is the last.
            if depth >= 3 || self.brackets.len() >= MAX_BRACKETS || self.peeked.is_some() {
                return Err(Bad);
            }
            self.pos += 1;
            self.brackets.push('{');
            self.fields.push(self.brackets.len());
            let start = self.pos;
            let value = if self.op()? == "yield" { self.yield_expr()? } else { self.star_expressions()? };
            let debug = self.eat("=")?;
            self.op()?;
            let shown: Option<String> = debug.then(|| self.src[start..self.tok_start].iter().collect());
            let mut conversion = None;
            if self.eat("!")? {
                // The conversion comes at once after the `!`.
                if self.at(0).is_some_and(|c| c.is_whitespace()) {
                    return Err(Bad);
                }
                conversion = match self.name()?.as_str() {
                    "s" => Some('s'),
                    "r" => Some('r'),
                    "a" => Some('a'),
                    _ => return Err(Bad),
                };
            }
            let mut spec = None;
            if self.op()? == "SPEC" {
                self.next()?;
                spec = Some(self.fstring_parts(raw, quote, triple, true, depth + 1)?);
            }
            self.expect("}")?;
            self.fields.pop();
            if debug {
                // `{x=}` shows its own source, then the value, with repr unless told otherwise.
                parts.push(FPart::Literal(shown));
                if conversion.is_none() && spec.is_none() {
                    conversion = Some('r');
                }
            }
            parts.push(FPart::Field(Box::new(Field { value, conversion, spec })));
            Ok(())
        }

        // ---- grammar ----

        /// `expressions` or, with `starred`, `star_expressions`: one, or a tuple.
        fn expressions(&mut self, starred: bool) -> R<Expr> {
            let first = self.star_expression(starred)?;
            if self.op()? != "," {
                return Ok(first);
            }
            let mut elts = vec![first];
            while self.eat(",")? {
                if !can_start_expression(self.op()?, starred) {
                    break;
                }
                elts.push(self.star_expression(starred)?);
            }
            Ok(Expr::Tuple(elts))
        }

        fn star_expressions(&mut self) -> R<Expr> {
            self.expressions(true)
        }

        fn star_expression(&mut self, starred: bool) -> R<Expr> {
            if starred && self.eat("*")? {
                return Ok(Expr::Starred(Box::new(self.binary(1)?)));
            }
            self.expression()
        }

        fn yield_expr(&mut self) -> R<Expr> {
            self.expect("yield")?;
            if self.eat("from")? {
                return Ok(Expr::YieldFrom(Box::new(self.expression()?)));
            }
            if can_start_expression(self.op()?, true) {
                return Ok(Expr::Yield(Some(Box::new(self.star_expressions()?))));
            }
            Ok(Expr::Yield(None))
        }

        fn expression(&mut self) -> R<Expr> {
            if self.op()? == "lambda" {
                return self.lambda();
            }
            let body = self.disjunction()?;
            if !self.eat("if")? {
                return Ok(body);
            }
            let test = self.disjunction()?;
            self.expect("else")?;
            self.nest()?;
            let orelse = self.expression()?;
            self.nesting -= 1;
            Ok(Expr::IfExp(Box::new([body, test, orelse])))
        }

        /// `named_expression`, and whether it was `name := value`.
        fn named(&mut self) -> R<(Expr, bool)> {
            let before = self.consumed;
            let target = self.expression()?;
            if self.op()? != ":=" {
                return Ok((target, false));
            }
            match target {
                Expr::Name(name) if self.consumed == before + 1 => {
                    self.next()?;
                    Ok((Expr::Named(name, Box::new(self.expression()?)), true))
                }
                _ => Err(Bad),
            }
        }

        /// `star_named_expression`, and whether it may stand where a plain expression must:
        /// not `*x`, not `name := value`.
        fn star_named(&mut self) -> R<(Expr, bool)> {
            if self.eat("*")? {
                return Ok((Expr::Starred(Box::new(self.binary(1)?)), false));
            }
            let (value, walrus) = self.named()?;
            Ok((value, !walrus))
        }

        /// The rest of a display after its first element, through `close`.
        fn rest(&mut self, first: Expr, close: &str) -> R<Vec<Expr>> {
            let mut elts = vec![first];
            while self.eat(",")? {
                if self.op()? == close {
                    break;
                }
                elts.push(self.star_named()?.0);
            }
            self.expect(close)?;
            Ok(elts)
        }

        fn disjunction(&mut self) -> R<Expr> {
            let first = self.conjunction()?;
            if self.op()? != "or" {
                return Ok(first);
            }
            let mut values = vec![first];
            while self.eat("or")? {
                values.push(self.conjunction()?);
            }
            Ok(Expr::Bool("or", values))
        }

        fn conjunction(&mut self) -> R<Expr> {
            let first = self.inversion()?;
            if self.op()? != "and" {
                return Ok(first);
            }
            let mut values = vec![first];
            while self.eat("and")? {
                values.push(self.inversion()?);
            }
            Ok(Expr::Bool("and", values))
        }

        fn inversion(&mut self) -> R<Expr> {
            if !self.eat("not")? {
                return self.comparison();
            }
            self.nest()?;
            let operand = self.inversion()?;
            self.nesting -= 1;
            Ok(Expr::Unary("not", Box::new(operand)))
        }

        fn comparison(&mut self) -> R<Expr> {
            let left = self.binary(1)?;
            let mut rest = Vec::new();
            loop {
                let op = match self.op()? {
                    "is" => {
                        self.next()?;
                        if self.eat("not")? { "is not" } else { "is" }
                    }
                    "not" => {
                        self.next()?;
                        self.expect("in")?;
                        "not in"
                    }
                    op @ ("==" | "!=" | "<" | "<=" | ">" | ">=" | "in") => {
                        self.next()?;
                        op
                    }
                    _ => break,
                };
                rest.push((op, self.binary(1)?));
            }
            Ok(if rest.is_empty() { left } else { Expr::Compare(Box::new(left), rest) })
        }

        /// `bitwise_or` down to `term`, by precedence: every level is left-associative.
        fn binary(&mut self, min: u8) -> R<Expr> {
            let before = std::mem::take(&mut self.links);
            let mut left = self.factor()?;
            let mut chain = self.links;
            loop {
                let op = self.op()?;
                let level = match op {
                    "|" => 1,
                    "^" => 2,
                    "&" => 3,
                    "<<" | ">>" => 4,
                    "+" | "-" => 5,
                    "*" | "/" | "//" | "%" | "@" => 6,
                    _ => break,
                };
                if level < min {
                    break;
                }
                self.next()?;
                self.links = 0;
                let right = self.binary(level + 1)?;
                chain = link(chain.max(self.links))?;
                left = Expr::Binary(Box::new(left), op, Box::new(right));
            }
            self.links = before.max(chain);
            Ok(left)
        }

        fn factor(&mut self) -> R<Expr> {
            let op = self.op()?;
            if matches!(op, "+" | "-" | "~") {
                self.next()?;
                self.nest()?;
                let operand = self.factor()?;
                self.nesting -= 1;
                return Ok(Expr::Unary(op, Box::new(operand)));
            }
            let base = if self.eat("await")? { Expr::Await(Box::new(self.primary()?)) } else { self.primary()? };
            if !self.eat("**")? {
                return Ok(base);
            }
            self.nest()?;
            let exponent = self.factor()?;
            self.nesting -= 1;
            Ok(Expr::Binary(Box::new(base), "**", Box::new(exponent)))
        }

        fn primary(&mut self) -> R<Expr> {
            let before = std::mem::take(&mut self.links);
            let mut value = self.atom()?;
            let mut chain = self.links;
            loop {
                let op = self.op()?;
                if !matches!(op, "." | "(" | "[") {
                    self.links = before.max(chain);
                    return Ok(value);
                }
                self.next()?;
                self.links = 0;
                value = match op {
                    "." => Expr::Attribute(Box::new(value), self.name()?),
                    "(" => {
                        let (args, keywords) = self.arguments()?;
                        Expr::Call(Box::new(value), args, keywords)
                    }
                    _ => Expr::Subscript(Box::new(value), Box::new(self.slices()?)),
                };
                chain = link(chain.max(self.links))?;
            }
        }

        /// A call's arguments, after its `(` and through its `)`.
        fn arguments(&mut self) -> R<(Vec<Expr>, Vec<(Option<String>, Expr)>)> {
            let (mut args, mut keywords) = (Vec::new(), Vec::new());
            let mut unpacked = false; // after `**x`, only keywords
            while self.op()? != ")" {
                if self.eat("**")? {
                    unpacked = true;
                    keywords.push((None, self.expression()?));
                } else if self.eat("*")? {
                    if unpacked {
                        return Err(Bad);
                    }
                    args.push(Expr::Starred(Box::new(self.expression()?)));
                } else {
                    let before = self.consumed;
                    let (value, walrus) = self.named()?;
                    let bare_name = self.consumed == before + 1;
                    match (self.op()?, value) {
                        ("=", Expr::Name(name)) if bare_name => {
                            self.next()?;
                            keywords.push((Some(name), self.expression()?));
                        }
                        ("for" | "async", value) => {
                            // A generator expression without its own brackets is the only argument.
                            if !args.is_empty() || !keywords.is_empty() {
                                return Err(Bad);
                            }
                            let generators = self.generators()?;
                            self.expect(")")?;
                            return Ok((vec![Expr::Comp(Comp::Generator, Box::new(value), generators)], keywords));
                        }
                        (_, value) => {
                            let _ = walrus;
                            if !keywords.is_empty() {
                                return Err(Bad); // positional after keyword
                            }
                            args.push(value);
                        }
                    }
                }
                if !self.eat(",")? {
                    break;
                }
            }
            self.expect(")")?;
            Ok((args, keywords))
        }

        /// A subscript, after its `[` and through its `]`.
        fn slices(&mut self) -> R<Expr> {
            let mut elts = Vec::new();
            let mut tuple = false;
            loop {
                if self.eat("*")? {
                    tuple = true;
                    elts.push(Expr::Starred(Box::new(self.expression()?)));
                } else {
                    let lower = if self.op()? == ":" { None } else { Some(self.named()?) };
                    if self.op()? == ":" {
                        if matches!(lower, Some((_, true))) {
                            return Err(Bad);
                        }
                        self.next()?;
                        let upper = if matches!(self.op()?, ":" | "," | "]") { None } else { Some(self.expression()?) };
                        let step = if self.eat(":")? && !matches!(self.op()?, "," | "]") { Some(self.expression()?) } else { None };
                        elts.push(Expr::Slice(Box::new([lower.map(|l| l.0), upper, step])));
                    } else {
                        elts.push(lower.ok_or(Bad)?.0);
                    }
                }
                if !self.eat(",")? {
                    break;
                }
                tuple = true;
                if self.op()? == "]" {
                    break;
                }
            }
            self.expect("]")?;
            Ok(if tuple { Expr::Tuple(elts) } else { elts.pop().ok_or(Bad)? })
        }

        fn lambda(&mut self) -> R<Expr> {
            self.expect("lambda")?;
            self.nest()?; // a default can be a lambda too, as the body can
            let mut p = Params::default();
            let (mut defaulted, mut star, mut slash, mut closed, mut bare_star) = (false, false, false, false, false);
            while self.op()? != ":" {
                if closed {
                    return Err(Bad);
                }
                match self.op()? {
                    "*" if !star => {
                        self.next()?;
                        star = true;
                        if self.op()? == "NAME" {
                            p.vararg = Some(self.name()?);
                        } else {
                            bare_star = true; // named parameters must follow
                        }
                    }
                    "**" if !bare_star => {
                        self.next()?;
                        p.kwarg = Some(self.name()?);
                        closed = true;
                    }
                    "/" if !slash && !star && !p.args.is_empty() => {
                        self.next()?;
                        slash = true;
                        p.posonly = std::mem::take(&mut p.args);
                    }
                    "NAME" => {
                        let name = self.name()?;
                        let default = if self.eat("=")? { Some(self.expression()?) } else { None };
                        if star {
                            bare_star = false;
                            p.kwonly.push((name, default));
                        } else {
                            if default.is_none() && defaulted {
                                return Err(Bad);
                            }
                            defaulted = default.is_some();
                            p.args.push((name, default));
                        }
                    }
                    _ => return Err(Bad),
                }
                if !self.eat(",")? {
                    break;
                }
            }
            if bare_star {
                return Err(Bad);
            }
            self.expect(":")?;
            let body = self.expression()?;
            self.nesting -= 1;
            Ok(Expr::Lambda(Box::new(p), Box::new(body)))
        }

        /// `for_if_clauses`.
        fn generators(&mut self) -> R<Vec<Generator>> {
            let mut generators = Vec::new();
            loop {
                let is_async = self.eat("async")?;
                if !self.eat("for")? {
                    return if is_async || generators.is_empty() { Err(Bad) } else { Ok(generators) };
                }
                let first = self.target()?;
                let target = if self.op()? == "," {
                    let mut elts = vec![first];
                    while self.eat(",")? {
                        if self.op()? == "in" {
                            break;
                        }
                        elts.push(self.target()?);
                    }
                    Expr::Tuple(elts)
                } else {
                    first
                };
                self.expect("in")?;
                let iter = self.disjunction()?;
                let mut ifs = Vec::new();
                while self.eat("if")? {
                    ifs.push(self.disjunction()?);
                }
                generators.push(Generator { is_async, target, iter, ifs });
            }
        }

        /// `star_target`: read as a primary, then held to what can be assigned to.
        fn target(&mut self) -> R<Expr> {
            fn assignable(e: &Expr) -> bool {
                match e {
                    Expr::Name(_) | Expr::Attribute(..) | Expr::Subscript(..) => true,
                    Expr::Tuple(elts) | Expr::List(elts) => elts.iter().all(|e| match e {
                        Expr::Starred(inner) => !matches!(**inner, Expr::Starred(_)) && assignable(inner),
                        other => assignable(other),
                    }),
                    _ => false,
                }
            }
            let starred = self.eat("*")?;
            let target = self.primary()?;
            if !assignable(&target) {
                return Err(Bad);
            }
            Ok(if starred { Expr::Starred(Box::new(target)) } else { target })
        }

        fn comprehension(&mut self, kind: Comp, elt: (Expr, bool), close: &str) -> R<Expr> {
            if matches!(elt.0, Expr::Starred(_)) {
                return Err(Bad);
            }
            let generators = self.generators()?;
            self.expect(close)?;
            Ok(Expr::Comp(kind, Box::new(elt.0), generators))
        }

        fn atom(&mut self) -> R<Expr> {
            let op = self.op()?;
            if op == "STR" {
                return self.strings();
            }
            match (op, self.next()?) {
                (_, Tok::Name(name)) => Ok(Expr::Name(name)),
                (_, Tok::Num(value)) => Ok(Expr::Const(value)),
                ("None", _) => Ok(Expr::Const(Const::None)),
                ("True", _) => Ok(Expr::Const(Const::True)),
                ("False", _) => Ok(Expr::Const(Const::False)),
                ("...", _) => Ok(Expr::Const(Const::Ellipsis)),
                ("(", _) => {
                    if self.eat(")")? {
                        return Ok(Expr::Tuple(Vec::new()));
                    }
                    if self.op()? == "yield" {
                        let value = self.yield_expr()?;
                        self.expect(")")?;
                        return Ok(value);
                    }
                    let first = self.star_named()?;
                    match self.op()? {
                        "for" | "async" => self.comprehension(Comp::Generator, first, ")"),
                        "," => Ok(Expr::Tuple(self.rest(first.0, ")")?)),
                        _ if matches!(first.0, Expr::Starred(_)) => Err(Bad),
                        _ => {
                            self.expect(")")?;
                            Ok(first.0)
                        }
                    }
                }
                ("[", _) => {
                    if self.eat("]")? {
                        return Ok(Expr::List(Vec::new()));
                    }
                    let first = self.star_named()?;
                    match self.op()? {
                        "for" | "async" => self.comprehension(Comp::List, first, "]"),
                        _ => Ok(Expr::List(self.rest(first.0, "]")?)),
                    }
                }
                ("{", _) => self.braces(),
                _ => Err(Bad),
            }
        }

        /// A dict, a set or their comprehensions, after the `{`.
        fn braces(&mut self) -> R<Expr> {
            let mut items = Vec::new();
            if self.eat("}")? {
                return Ok(Expr::Dict(items));
            }
            if self.eat("**")? {
                items.push((None, self.binary(1)?));
            } else {
                let first = self.star_named()?;
                match self.op()? {
                    ":" if first.1 => {}
                    ":" => return Err(Bad),
                    "for" | "async" => return self.comprehension(Comp::Set, first, "}"),
                    _ => return Ok(Expr::Set(self.rest(first.0, "}")?)),
                }
                self.next()?;
                let value = self.expression()?;
                if matches!(self.op()?, "for" | "async") {
                    let generators = self.generators()?;
                    self.expect("}")?;
                    return Ok(Expr::DictComp(Box::new((first.0, value)), generators));
                }
                items.push((Some(first.0), value));
            }
            while self.eat(",")? {
                if self.op()? == "}" {
                    break;
                }
                if self.eat("**")? {
                    items.push((None, self.binary(1)?));
                } else {
                    let key = self.expression()?;
                    self.expect(":")?;
                    items.push((Some(key), self.expression()?));
                }
            }
            self.expect("}")?;
            Ok(Expr::Dict(items))
        }

        /// Adjacent string literals are one: all bytes, or all text, an f-string if any is.
        fn strings(&mut self) -> R<Expr> {
            let mut tokens = Vec::new();
            while self.op()? == "STR" {
                if let Tok::Str(token) = self.next()? {
                    tokens.push(token);
                }
            }
            let bytes = tokens.iter().filter(|t| matches!(t, StrTok::Bytes(_))).count();
            if bytes == tokens.len() {
                let all = tokens.into_iter().flat_map(|t| if let StrTok::Bytes(b) = t { b } else { Vec::new() }).collect();
                return Ok(Expr::Const(Const::Bytes(all)));
            }
            if bytes > 0 {
                return Err(Bad);
            }
            let u_prefix = matches!(tokens.first(), Some(StrTok::Text { u_prefix: true, .. }));
            let formatted = tokens.iter().any(|t| matches!(t, StrTok::F(_)));
            let mut parts = Vec::new();
            for token in tokens {
                match token {
                    StrTok::Text { value, .. } => parts.push(FPart::Literal(value)),
                    StrTok::F(inner) => parts.extend(inner),
                    StrTok::Bytes(_) => {}
                }
            }
            let mut parts = join_parts(parts);
            if formatted {
                return Ok(Expr::JoinedStr(parts));
            }
            let value = match parts.pop() {
                Some(FPart::Literal(value)) => value,
                _ => Some(String::new()),
            };
            Ok(Expr::Const(Const::Str { value, u_prefix }))
        }
    }

    // ---- a call out of the tree ----

    /// What `_pythonic` makes of one element: a call to a name or an attribute, with keyword
    /// arguments only, whose values `ast.literal_eval` reads and JSON can hold. Python counts
    /// every other element as unread; where it raises instead (see the module's notes), so do we.
    pub fn call(node: &Expr) -> Option<Call> {
        let Expr::Call(func, args, keywords) = node else { return None };
        if !matches!(**func, Expr::Name(_) | Expr::Attribute(..)) || !args.is_empty() {
            return None;
        }
        // A dict keyed by `keyword.arg`: a repeated name keeps its first place and its last value,
        // and `**x` has the key None, which `json.dumps` writes as "null".
        let mut by_name: IndexMap<Option<&str>, Literal> = IndexMap::new();
        for (name, value) in keywords {
            by_name.insert(name.as_deref(), literal(value).ok()?);
        }
        let mut arguments = Map::new();
        for (name, value) in by_name {
            arguments.insert(name.unwrap_or("null").to_string(), json(value)?);
        }
        let mut name = String::new();
        unparse(func, TEST, &mut name).ok()?;
        Some(Call { name, arguments })
    }

    /// A value `ast.literal_eval` returns and `json.dumps` can write.
    enum Literal {
        None,
        Bool(bool),
        Int { negative: bool, digits: String },
        Float(f64),
        Str(String),
        /// A list or a tuple.
        Sequence(Vec<Literal>),
        Dict(Vec<(Literal, Literal)>),
    }

    /// `ast.literal_eval`, failing as well where it returns what JSON cannot hold: a set, bytes,
    /// a complex number, `...`, a dict key that is not None, a bool, a number or a string.
    fn literal(e: &Expr) -> R<Literal> {
        Ok(match e {
            Expr::Const(Const::None) => Literal::None,
            Expr::Const(Const::True) => Literal::Bool(true),
            Expr::Const(Const::False) => Literal::Bool(false),
            Expr::Const(Const::Int(digits)) => Literal::Int { negative: false, digits: digits.clone() },
            Expr::Const(Const::Float(f)) => Literal::Float(*f),
            Expr::Const(Const::Str { value: Some(s), .. }) => Literal::Str(s.clone()),
            Expr::Unary(sign @ ("+" | "-"), operand) => match &**operand {
                Expr::Const(Const::Int(digits)) => Literal::Int { negative: *sign == "-" && digits != "0", digits: digits.clone() },
                Expr::Const(Const::Float(f)) => Literal::Float(if *sign == "-" { -f } else { *f }),
                _ => return Err(Bad),
            },
            Expr::Tuple(elts) | Expr::List(elts) => Literal::Sequence(elts.iter().map(literal).collect::<R<_>>()?),
            Expr::Dict(items) => {
                // A repeated key keeps its first place and spelling, and takes the last value.
                let mut dict: IndexMap<String, (Literal, Literal)> = IndexMap::new();
                for (key, value) in items {
                    let key = literal(key.as_ref().ok_or(Bad)?)?;
                    let value = literal(value)?;
                    match dict.entry(key_identity(&key).ok_or(Bad)?) {
                        Entry::Occupied(mut same) => same.get_mut().1 = value,
                        Entry::Vacant(new) => {
                            new.insert((key, value));
                        }
                    }
                }
                Literal::Dict(dict.into_values().collect())
            }
            _ => return Err(Bad),
        })
    }

    /// What makes two dict keys the same key in Python: `1`, `1.0` and `True` are one key.
    /// `None` for a key JSON cannot write.
    fn key_identity(key: &Literal) -> Option<String> {
        Some(match key {
            Literal::None => "None".to_string(),
            Literal::Str(s) => format!("'{s}"),
            Literal::Bool(b) => u8::from(*b).to_string(),
            Literal::Int { negative, digits } => format!("{}{digits}", if *negative { "-" } else { "" }),
            Literal::Float(f) if f.fract() == 0.0 && f.is_finite() => {
                if *f == 0.0 { "0".to_string() } else { format!("{f:.0}") }
            }
            Literal::Float(f) => format!("f{f:e}"),
            Literal::Sequence(_) | Literal::Dict(_) => return None,
        })
    }

    /// What `json.dumps` writes for the value, as a `serde_json` value.
    fn json(value: Literal) -> Option<Value> {
        Some(match value {
            Literal::None => Value::Null,
            Literal::Bool(b) => Value::Bool(b),
            Literal::Int { negative, digits } => Value::Number(int_number(negative, &digits)?),
            Literal::Float(f) => Value::Number(Number::from_f64(f)?),
            Literal::Str(s) => Value::String(s),
            Literal::Sequence(items) => Value::Array(items.into_iter().map(json).collect::<Option<_>>()?),
            Literal::Dict(items) => {
                let mut map = Map::new();
                for (key, value) in items {
                    // Keys become strings the way `json.dumps` writes them.
                    let key = match key {
                        Literal::Str(s) => s,
                        Literal::None => "null".to_string(),
                        Literal::Bool(b) => b.to_string(),
                        Literal::Int { negative, digits } if digits.len() <= MAX_INT_DIGITS => format!("{}{digits}", if negative { "-" } else { "" }),
                        Literal::Float(f) if f.is_finite() => float_repr(f, true),
                        _ => return None,
                    };
                    map.insert(key, json(value)?);
                }
                Value::Object(map)
            }
        })
    }

    // ---- repr ----

    /// `repr(float)`: the shortest digits that read back, in exponent form below 1e-4 and from 1e16.
    /// A complex number's parts are written the same way without the `.0` (`dot_zero` false).
    fn float_repr(f: f64, dot_zero: bool) -> String {
        if f.is_nan() {
            return "nan".to_string();
        }
        let sign = if f.is_sign_negative() { "-" } else { "" };
        if f.is_infinite() {
            return format!("{sign}inf");
        }
        let scientific = format!("{:e}", f.abs());
        let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
        let exponent: i32 = exponent.parse().unwrap_or(0);
        let digits = mantissa.replace('.', "");
        let tail = if dot_zero { ".0" } else { "" };
        let body = if !(-4..16).contains(&exponent) {
            let fraction = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
            format!("{}{fraction}e{}{:02}", &digits[..1], if exponent < 0 { '-' } else { '+' }, exponent.abs())
        } else if exponent < 0 {
            format!("0.{}{digits}", "0".repeat((-exponent - 1) as usize))
        } else if digits.len() as i32 <= exponent + 1 {
            format!("{digits}{}{tail}", "0".repeat((exponent + 1) as usize - digits.len()))
        } else {
            format!("{}.{}", &digits[..(exponent + 1) as usize], &digits[(exponent + 1) as usize..])
        };
        format!("{sign}{body}")
    }

    /// `str.isprintable()` for one character.
    fn printable(c: char) -> bool {
        c == ' '
            || !matches!(
                get_general_category(c),
                G::Control | G::Format | G::Surrogate | G::PrivateUse | G::Unassigned | G::LineSeparator | G::ParagraphSeparator | G::SpaceSeparator
            )
    }

    /// What `repr` and the `unicode_escape` codec write for a character they do not show as it is.
    fn escape(c: char, out: &mut String) {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }

    /// `repr(str)`.
    fn str_repr(s: &str) -> String {
        let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
        let mut out = String::from(quote);
        for c in s.chars() {
            if c == quote {
                out.push('\\');
                out.push(c);
            } else if c == '\\' || !printable(c) {
                escape(c, &mut out);
            } else {
                out.push(c);
            }
        }
        out.push(quote);
        out
    }

    /// `repr(bytes)`.
    fn bytes_repr(bytes: &[u8]) -> String {
        let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') { '"' } else { '\'' };
        let mut out = format!("b{quote}");
        for &b in bytes {
            if b as char == quote {
                out.push('\\');
                out.push(quote);
            } else if b == b'\\' || !(0x20..0x7f).contains(&b) {
                escape(b as char, &mut out);
            } else {
                out.push(b as char);
            }
        }
        out.push(quote);
        out
    }

    // ---- ast.unparse ----

    // `ast._Precedence`: a node is wrapped in brackets when its parent asks for more than it has.
    const NAMED_EXPR: u8 = 1;
    const TUPLE: u8 = 2;
    const YIELD: u8 = 3;
    const TEST: u8 = 4;
    const OR: u8 = 5;
    const AND: u8 = 6;
    const NOT: u8 = 7;
    const CMP: u8 = 8;
    const EXPR: u8 = 9;
    const ARITH: u8 = 13;
    const TERM: u8 = 14;
    const FACTOR: u8 = 15;
    const POWER: u8 = 16;
    const AWAIT: u8 = 17;
    const ATOM: u8 = 18;

    fn wrapped(wrap: bool, out: &mut String, body: impl FnOnce(&mut String) -> R<()>) -> R<()> {
        if wrap {
            out.push('(');
        }
        body(out)?;
        if wrap {
            out.push(')');
        }
        Ok(())
    }

    fn separated<T>(items: &[T], out: &mut String, mut write: impl FnMut(&T, &mut String) -> R<()>) -> R<()> {
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write(item, out)?;
        }
        Ok(())
    }

    /// `items_view`: a single item keeps its trailing comma.
    fn tuple_items(elts: &[Expr], out: &mut String) -> R<()> {
        separated(elts, out, |e, out| unparse(e, TEST, out))?;
        if elts.len() == 1 {
            out.push(',');
        }
        Ok(())
    }

    fn generators(generators: &[Generator], out: &mut String) -> R<()> {
        for g in generators {
            out.push_str(if g.is_async { " async for " } else { " for " });
            unparse(&g.target, TUPLE, out)?;
            out.push_str(" in ");
            unparse(&g.iter, OR, out)?;
            for test in &g.ifs {
                out.push_str(" if ");
                unparse(test, OR, out)?;
            }
        }
        Ok(())
    }

    fn params(p: &Params, out: &mut String) -> R<()> {
        let mut first = true;
        let mut comma = |out: &mut String| {
            if !std::mem::take(&mut first) {
                out.push_str(", ");
            }
        };
        let positional = p.posonly.iter().chain(&p.args);
        for (index, (name, default)) in positional.enumerate() {
            comma(out);
            out.push_str(name);
            if let Some(default) = default {
                out.push('=');
                unparse(default, TEST, out)?;
            }
            if index + 1 == p.posonly.len() {
                out.push_str(", /");
            }
        }
        if p.vararg.is_some() || !p.kwonly.is_empty() {
            comma(out);
            out.push('*');
            out.push_str(p.vararg.as_deref().unwrap_or(""));
        }
        for (name, default) in &p.kwonly {
            out.push_str(", ");
            out.push_str(name);
            if let Some(default) = default {
                out.push('=');
                unparse(default, TEST, out)?;
            }
        }
        if let Some(kwarg) = &p.kwarg {
            comma(out);
            out.push_str("**");
            out.push_str(kwarg);
        }
        Ok(())
    }

    fn constant(c: &Const, out: &mut String) -> R<()> {
        match c {
            Const::None => out.push_str("None"),
            Const::True => out.push_str("True"),
            Const::False => out.push_str("False"),
            Const::Ellipsis => out.push_str("..."),
            Const::Int(digits) if digits.len() > MAX_INT_DIGITS => return Err(Bad),
            Const::Int(digits) => out.push_str(digits),
            // An infinity is written as a literal that overflows to it.
            Const::Float(f) => out.push_str(&float_repr(*f, true).replace("inf", "1e309")),
            Const::Imaginary(f) => out.push_str(&(float_repr(*f, false).replace("inf", "1e309") + "j")),
            Const::Str { value, u_prefix } => {
                if *u_prefix {
                    out.push('u');
                }
                out.push_str(&str_repr(value.as_deref().ok_or(Bad)?));
            }
            Const::Bytes(bytes) => out.push_str(&bytes_repr(bytes)),
        }
        Ok(())
    }

    /// `ast.unparse` of an expression whose parent set `level` for it.
    fn unparse(e: &Expr, level: u8, out: &mut String) -> R<()> {
        match e {
            Expr::Name(name) => out.push_str(name),
            Expr::Const(c) => constant(c, out)?,
            Expr::JoinedStr(parts) => joined_str(parts, out)?,
            Expr::Tuple(elts) => wrapped(elts.is_empty() || level > TUPLE, out, |out| tuple_items(elts, out))?,
            Expr::List(elts) => {
                out.push('[');
                separated(elts, out, |e, out| unparse(e, TEST, out))?;
                out.push(']');
            }
            Expr::Set(elts) => {
                out.push('{');
                separated(elts, out, |e, out| unparse(e, TEST, out))?;
                out.push('}');
            }
            Expr::Dict(items) => {
                out.push('{');
                separated(items, out, |(key, value), out| match key {
                    None => {
                        out.push_str("**");
                        unparse(value, EXPR, out)
                    }
                    Some(key) => {
                        unparse(key, TEST, out)?;
                        out.push_str(": ");
                        unparse(value, TEST, out)
                    }
                })?;
                out.push('}');
            }
            Expr::Starred(value) => {
                out.push('*');
                unparse(value, EXPR, out)?;
            }
            Expr::Unary(op, operand) => {
                let own = if *op == "not" { NOT } else { FACTOR };
                wrapped(level > own, out, |out| {
                    out.push_str(op);
                    if own == NOT {
                        out.push(' ');
                    }
                    unparse(operand, own, out)
                })?;
            }
            Expr::Binary(left, op, right) => {
                let own = match *op {
                    "|" => EXPR,
                    "^" => EXPR + 1,
                    "&" => EXPR + 2,
                    "<<" | ">>" => EXPR + 3,
                    "+" | "-" => ARITH,
                    "**" => POWER,
                    _ => TERM,
                };
                let (left_level, right_level) = if *op == "**" { (own + 1, own) } else { (own, own + 1) };
                wrapped(level > own, out, |out| {
                    unparse(left, left_level, out)?;
                    out.push_str(&format!(" {op} "));
                    unparse(right, right_level, out)
                })?;
            }
            Expr::Bool(op, values) => {
                let own = if *op == "or" { OR } else { AND };
                wrapped(level > own, out, |out| {
                    // Each value is asked for one level more than the one before it.
                    for (i, value) in values.iter().enumerate() {
                        if i > 0 {
                            out.push_str(&format!(" {op} "));
                        }
                        unparse(value, (own as usize + 1 + i).min(ATOM as usize) as u8, out)?;
                    }
                    Ok(())
                })?;
            }
            Expr::Compare(left, rest) => wrapped(level > CMP, out, |out| {
                unparse(left, CMP + 1, out)?;
                for (op, right) in rest {
                    out.push_str(&format!(" {op} "));
                    unparse(right, CMP + 1, out)?;
                }
                Ok(())
            })?,
            Expr::IfExp(parts) => wrapped(level > TEST, out, |out| {
                unparse(&parts[0], TEST + 1, out)?;
                out.push_str(" if ");
                unparse(&parts[1], TEST + 1, out)?;
                out.push_str(" else ");
                unparse(&parts[2], TEST, out)
            })?,
            Expr::Lambda(p, body) => wrapped(level > TEST, out, |out| {
                out.push_str("lambda");
                let mut written = String::new();
                params(p, &mut written)?;
                if !written.is_empty() {
                    out.push(' ');
                    out.push_str(&written);
                }
                out.push_str(": ");
                unparse(body, TEST, out)
            })?,
            Expr::Named(name, value) => wrapped(level > NAMED_EXPR, out, |out| {
                out.push_str(name);
                out.push_str(" := ");
                unparse(value, ATOM, out)
            })?,
            Expr::Await(value) => wrapped(level > AWAIT, out, |out| {
                out.push_str("await ");
                unparse(value, ATOM, out)
            })?,
            Expr::Yield(value) => wrapped(level > YIELD, out, |out| {
                out.push_str("yield");
                match value {
                    Some(value) => {
                        out.push(' ');
                        unparse(value, ATOM, out)
                    }
                    None => Ok(()),
                }
            })?,
            Expr::YieldFrom(value) => wrapped(level > YIELD, out, |out| {
                out.push_str("yield from ");
                unparse(value, ATOM, out)
            })?,
            Expr::Attribute(value, attr) => {
                unparse(value, ATOM, out)?;
                // `3.real` would not parse: an int (a bool is one) keeps a space before the dot.
                if matches!(**value, Expr::Const(Const::Int(_) | Const::True | Const::False)) {
                    out.push(' ');
                }
                out.push('.');
                out.push_str(attr);
            }
            Expr::Subscript(value, slice) => {
                unparse(value, ATOM, out)?;
                out.push('[');
                match &**slice {
                    Expr::Tuple(elts) if !elts.is_empty() => tuple_items(elts, out)?,
                    other => unparse(other, TEST, out)?,
                }
                out.push(']');
            }
            Expr::Slice(parts) => {
                if let Some(lower) = &parts[0] {
                    unparse(lower, TEST, out)?;
                }
                out.push(':');
                if let Some(upper) = &parts[1] {
                    unparse(upper, TEST, out)?;
                }
                if let Some(step) = &parts[2] {
                    out.push(':');
                    unparse(step, TEST, out)?;
                }
            }
            Expr::Call(func, args, keywords) => {
                unparse(func, ATOM, out)?;
                out.push('(');
                separated(args, out, |e, out| unparse(e, TEST, out))?;
                if !args.is_empty() && !keywords.is_empty() {
                    out.push_str(", ");
                }
                separated(keywords, out, |(name, value), out| {
                    match name {
                        Some(name) => out.push_str(&format!("{name}=")),
                        None => out.push_str("**"),
                    }
                    unparse(value, TEST, out)
                })?;
                out.push(')');
            }
            Expr::Comp(kind, elt, gens) => {
                let (open, close) = match kind {
                    Comp::List => ('[', ']'),
                    Comp::Set => ('{', '}'),
                    Comp::Generator => ('(', ')'),
                };
                out.push(open);
                unparse(elt, TEST, out)?;
                generators(gens, out)?;
                out.push(close);
            }
            Expr::DictComp(pair, gens) => {
                out.push('{');
                unparse(&pair.0, TEST, out)?;
                out.push_str(": ");
                unparse(&pair.1, TEST, out)?;
                generators(gens, out)?;
                out.push('}');
            }
        }
        Ok(())
    }

    // ---- ast.unparse of an f-string ----

    const QUOTES: [&str; 4] = ["'", "\"", "\"\"\"", "'''"];

    /// `_write_fstring_inner`: one part as it is written between the quotes, before the quotes are chosen.
    fn fstring_inner(part: &FPart, in_spec: bool, out: &mut String) -> R<()> {
        match part {
            FPart::Literal(text) => {
                let mut text = text.as_deref().ok_or(Bad)?.replace('{', "{{").replace('}', "}}");
                if in_spec {
                    text = text.replace('\\', "\\\\").replace('\'', "\\'").replace('"', "\\\"").replace('\n', "\\n");
                }
                out.push_str(&text);
            }
            FPart::Field(field) => {
                let mut value = String::new();
                unparse(&field.value, OR, &mut value)?;
                out.push('{');
                if value.starts_with('{') {
                    out.push(' '); // `{ {` so it is not read as an escaped brace
                }
                out.push_str(&value);
                if let Some(conversion) = field.conversion {
                    out.push('!');
                    out.push(conversion);
                }
                if let Some(spec) = &field.spec {
                    out.push(':');
                    for part in spec {
                        fstring_inner(part, true, out)?;
                    }
                }
                out.push('}');
            }
        }
        Ok(())
    }

    /// `_str_literal_helper` with `escape_special_whitespace=True`: the text escaped, and the
    /// quotes it can sit between.
    fn str_literal(text: &str, quotes: &[&'static str]) -> (String, Vec<&'static str>) {
        let mut escaped = String::new();
        for c in text.chars() {
            if c == '\\' || !printable(c) {
                escape(c, &mut escaped);
            } else {
                escaped.push(c);
            }
        }
        let mut possible: Vec<&'static str> = quotes.iter().copied().filter(|q| !escaped.contains(q)).collect();
        if possible.is_empty() {
            let repr = str_repr(text);
            let quote = quotes.iter().copied().find(|q| q.starts_with(&repr[..1])).unwrap_or(if repr.starts_with('"') { "\"" } else { "'" });
            return (repr[1..repr.len() - 1].to_string(), vec![quote]);
        }
        if let Some(last) = escaped.chars().last() {
            // Prefer a quote that does not end the text.
            possible.sort_by_key(|q| q.starts_with(last));
            if possible[0].starts_with(last) {
                escaped.insert(escaped.len() - last.len_utf8(), '\\');
            }
        }
        (escaped, possible)
    }

    /// `visit_JoinedStr`.
    fn joined_str(parts: &[FPart], out: &mut String) -> R<()> {
        let mut written = Vec::new();
        for part in parts {
            let mut text = String::new();
            fstring_inner(part, false, &mut text)?;
            written.push((text, matches!(part, FPart::Literal(_))));
        }
        let mut quotes: Vec<&'static str> = QUOTES.to_vec();
        let mut chosen = Vec::new();
        let mut fallback = false;
        for (text, is_literal) in &written {
            if *is_literal {
                let (text, possible) = str_literal(text, &quotes);
                if !possible.iter().any(|q| quotes.contains(q)) {
                    fallback = true;
                    break;
                }
                quotes = possible;
                chosen.push(text);
            } else {
                if text.contains('\n') {
                    quotes.retain(|q| q.len() == 3);
                }
                let fitting: Vec<&'static str> = quotes.iter().copied().filter(|q| !text.contains(q)).collect();
                if !fitting.is_empty() {
                    quotes = fitting;
                }
                chosen.push(text.clone());
            }
        }
        if fallback {
            // No quote suits every part: repr each literal for single quotes, inside triple ones.
            quotes = vec!["'''"];
            chosen = written
                .iter()
                .map(|(text, is_literal)| if *is_literal { str_repr(&format!("\"{text}")).trim_start_matches("'\"").trim_end_matches('\'').to_string() } else { text.clone() })
                .collect();
        }
        let quote = quotes.first().ok_or(Bad)?;
        out.push_str(&format!("f{quote}{}{quote}", chosen.concat()));
        Ok(())
    }
}
