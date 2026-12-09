//! Tool calls out of a model's raw reply, in the formats small models emit. Port of `capri/parse.py`.
//!
//! - Hermes / Qwen3: `<tool_call>{"name": "f", "arguments": {...}}</tool_call>`
//! - LFM2 / LFM2.5 pythonic: `<|tool_call_start|>[f(a=1, b="x")]<|tool_call_end|>`
//! - Qwen3.5 / LFM3 XML parameters: `<tool_call><function=f><parameter=a>1</parameter></function></tool_call>`
//! - Gemma 4: `<|tool_call>call:f{a:1,b:<|"|>x<|"|>}<tool_call|>` (bare keys, strings in `<|"|>`)
//!
//! Named formats only. A call that was started and could not be read is counted as unread, not
//! silently dropped or silently accepted.
//!
//! # Where this parts from Python
//!
//! Python has no answer where it raises (`tools/py_eval.py` says `python raised`). The rule here
//! is one rule: **a call whose name or arguments Python could not write as JSON is one unread
//! call**, and the rest of the reply is read as usual. That covers, in the pythonic format, a set,
//! bytes, a complex number, `...`, an infinite float, a dict key that is not a string, number,
//! bool or None, and an integer of more than 4300 digits; and in the JSON formats `NaN`,
//! `Infinity`, an out-of-range float and an integer of more than 4300 digits. Each place that
//! decides says so. The other divergences:
//!
//! - A lone surrogate (`"\ud800"`) is a string in Python and cannot be one in Rust: the pythonic
//!   call that holds it is unread, and a JSON body that holds it does not decode.
//! - An integer outside `i64`/`u64` is exact in Python. Here it is whatever `serde_json` makes of
//!   its digits: exact when the workspace turns on `arbitrary_precision`, a float otherwise.
//! - Nesting: Python reads brackets 200 deep and this does too, but expressions nested more than
//!   [`py::NEST`] deep without brackets, or chaining more than [`py::CHAIN`] operators and
//!   trailers, are a syntax error here (Python parses some of them and runs out of stack on the
//!   rest). JSON nested more than [`json::DEPTH`] deep does not decode.
//! - `\N{...}`, identifiers and `repr` use the Unicode tables of the `unicode_names2`,
//!   `unicode-ident` and `regex` crates, not the ones in the Python that ran the reference.
//! - Gemma 4: a NUL-delimited number in the reply (`\0` digits `\0`) is replaced as Python
//!   replaces it only when its digits are ASCII.
use crate::model::Call;
use regex::Regex;
use serde_json::{Map, Number, Value};
use std::sync::LazyLock;

/// The token a call opens with, per format.
pub const CALL_OPENERS: [&str; 3] = ["<|tool_call_start|>", "<tool_call>", "<|tool_call>"];

/// What Python's `\s` and `str.strip()` call whitespace, as the inside of a character class.
/// Rust's `char::is_whitespace` leaves out U+001C..U+001F.
const SPACE: &str = r"\t-\r\x1c-\x20\x{85}\x{a0}\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}";

fn pattern(p: &str) -> Regex {
    Regex::new(&p.replace("SPACE", SPACE)).expect("a fixed pattern")
}

static FUNCTION: LazyLock<Regex> = LazyLock::new(|| pattern(r"<function=([^>SPACE]+)[SPACE]*>"));
static PARAMETER: LazyLock<Regex> = LazyLock::new(|| pattern(r"(?s)<parameter=([^>SPACE]+)[SPACE]*>(.*?)</parameter>"));
/// Python's `\w` is a letter or a number in any script, or `_`.
static BARE_KEY: LazyLock<Regex> = LazyLock::new(|| pattern(r"([{,][SPACE]*)([A-Za-z_][\p{L}\p{N}_.\-]*)[SPACE]*:"));
static PLACEHOLDER: LazyLock<Regex> = LazyLock::new(|| pattern(r"\x00([0-9]+)\x00"));
/// What `str.isprintable()` rejects, but for the space.
static UNPRINTABLE: LazyLock<Regex> = LazyLock::new(|| pattern(r"[\p{C}\p{Z}]"));

/// Every readable call in `text`.
pub fn parse_calls(text: &str) -> Vec<Call> {
    read(text).0
}

/// How many calls `text` started that could not be read: damaged, empty, or never closed.
pub fn unread(text: &str) -> usize {
    read(text).1
}

/// The readable calls and the count of unread ones, in one pass.
pub fn read(text: &str) -> (Vec<Call>, usize) {
    let (mut calls, mut bad) = (Vec::new(), 0);
    pythonic(text, &mut calls, &mut bad);
    tagged(text, &mut calls, &mut bad);
    gemma4(text, &mut calls, &mut bad);
    (calls, bad)
}

/// Whether the reply opened a call at all, readable or not.
pub fn started(text: &str) -> bool {
    CALL_OPENERS.iter().any(|o| text.contains(o))
}

fn is_space(c: char) -> bool {
    matches!(c, '\t'..='\r' | '\x1c'..=' ' | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// What `re.findall(open + "(.*?)" + close, text, re.S)` returns: each body between an opener and
/// the first closer after it.
fn blocks<'a>(text: &'a str, open: &str, close: &str) -> Vec<&'a str> {
    let (mut found, mut at) = (Vec::new(), 0);
    while let Some(i) = text[at..].find(open) {
        let start = at + i + open.len();
        let Some(len) = text[start..].find(close) else { break };
        found.push(&text[start..start + len]);
        at = start + len + close.len();
    }
    found
}

/// The bodies, and how many openers never closed.
fn opened<'a>(text: &'a str, open: &str, close: &str, bad: &mut usize) -> Vec<&'a str> {
    let found = blocks(text, open, close);
    *bad += text.matches(open).count() - found.len();
    found
}

fn pythonic(text: &str, calls: &mut Vec<Call>, bad: &mut usize) {
    for body in opened(text, "<|tool_call_start|>", "<|tool_call_end|>", bad) {
        let Some(tree) = py::parse(strip(body)) else {
            *bad += 1;
            continue;
        };
        let nodes = match tree {
            py::E::List(nodes) | py::E::Tuple(nodes) => nodes,
            node => vec![node],
        };
        *bad += usize::from(nodes.is_empty());
        for node in &nodes {
            match py::call(node) {
                Some(call) => calls.push(call),
                None => *bad += 1,
            }
        }
    }
}

fn tagged(text: &str, calls: &mut Vec<Call>, bad: &mut usize) {
    for body in opened(text, "<tool_call>", "</tool_call>", bad) {
        let body = strip(body);
        let call = match FUNCTION.captures(body) {
            Some(function) => PARAMETER
                .captures_iter(body)
                .map(|p| Some((p[1].to_string(), xml_value(strip(&p[2]))?)))
                .collect::<Option<Map<String, Value>>>()
                .map(|arguments| Call { name: function[1].to_string(), arguments }),
            None => json::loads(body).and_then(|object| hermes(&object)),
        };
        match call {
            Some(call) => calls.push(call),
            None => *bad += 1,
        }
    }
}

/// `{"name": str, "arguments" | "parameters": {...}}`; some models double-encode the arguments.
fn hermes(object: &json::J) -> Option<Call> {
    let json::J::Str(name) = object.get("name")? else { return None };
    let decoded;
    let arguments = match object.get("arguments").or_else(|| object.get("parameters")) {
        None => return Some(Call { name: name.clone(), arguments: Map::new() }),
        Some(json::J::Str(encoded)) => {
            decoded = json::loads(encoded)?;
            &decoded
        }
        Some(arguments) => arguments,
    };
    match (arguments, arguments.to_value()?) {
        (json::J::Obj(_), Value::Object(arguments)) => Some(Call { name: name.clone(), arguments }),
        _ => None,
    }
}

/// XML parameters are strings unless the template wrote JSON (numbers, lists, objects). None
/// where Python reads a value JSON cannot hold (`[NaN]`): the call is unread.
fn xml_value(raw: &str) -> Option<Value> {
    let number = || {
        let digits = raw.strip_prefix('-').unwrap_or(raw);
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, "0"));
        [whole, fraction].iter().all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    };
    if raw.is_empty() || raw.starts_with(['[', '{']) || matches!(raw, "true" | "false" | "null") || number() {
        if let Some(value) = json::loads(raw) {
            return value.to_value();
        }
    }
    Some(Value::String(raw.to_string()))
}

fn gemma4(text: &str, calls: &mut Vec<Call>, bad: &mut usize) {
    for inner in opened(text, "<|tool_call>", "<tool_call|>", bad) {
        match gemma4_call(inner) {
            Some(call) => calls.push(call),
            None => *bad += 1,
        }
    }
}

/// `call:NAME{BODY}`: strings out first (as `\0n\0`, which no key pattern matches), then quote
/// the bare keys, then JSON.
fn gemma4_call(inner: &str) -> Option<Call> {
    let rest = inner.strip_prefix("call:")?;
    let brace = rest.find(|c: char| c == '{' || is_space(c)).filter(|&i| i > 0 && rest[i..].starts_with('{'))?;
    let body = rest[brace + 1..].strip_suffix('}')?;
    let body = format!("{{{body}}}");
    let (mut strings, mut masked, mut at) = (Vec::new(), String::new(), 0);
    const QUOTE: &str = "<|\"|>";
    while let Some(i) = body[at..].find(QUOTE) {
        let start = at + i + QUOTE.len();
        let Some(len) = body[start..].find(QUOTE) else { break };
        masked += &body[at..at + i];
        masked += &format!("\0{}\0", strings.len());
        strings.push(&body[start..start + len]);
        at = start + len + QUOTE.len();
    }
    masked += &body[at..];
    let keyed = BARE_KEY.replace_all(&masked, "${1}\"${2}\":");
    let (mut json, mut at) = (String::new(), 0);
    for m in PLACEHOLDER.captures_iter(&keyed) {
        let whole = m.get(0).expect("group 0");
        json += &keyed[at..whole.start()];
        // Python raises IndexError on a number that names no string: unread.
        let string = m[1].parse::<usize>().ok().and_then(|n| strings.get(n))?;
        json += &Value::String(string.to_string()).to_string();
        at = whole.end();
    }
    json += &keyed[at..];
    match json::loads(&json)?.to_value()? {
        Value::Object(arguments) => Some(Call { name: rest[..brace].to_string(), arguments }),
        _ => None,
    }
}

/// `repr(float)`: the shortest digits that round-trip, as `1.0`, `0.0001`, `1e-05`, `1e+16`.
fn float_repr(x: f64) -> String {
    if !x.is_finite() {
        return if x.is_nan() { "nan" } else if x > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let scientific = format!("{:e}", x.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("{:e} writes an exponent");
    let exponent: i32 = exponent.parse().expect("{:e} writes a whole exponent");
    let digits = mantissa.replace('.', "");
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if !(-4..16).contains(&exponent) {
        let point = if digits.len() > 1 { "." } else { "" };
        let mark = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{}{point}{}e{mark}{:02}", &digits[..1], &digits[1..], exponent.abs());
    }
    if exponent < 0 {
        return format!("{sign}0.{}{digits}", "0".repeat((-exponent - 1) as usize));
    }
    let whole = exponent as usize + 1;
    if digits.len() <= whole {
        return format!("{sign}{digits}{}.0", "0".repeat(whole - digits.len()));
    }
    format!("{sign}{}.{}", &digits[..whole], &digits[whole..])
}

/// A Python int as JSON. Python refuses to print more than 4300 digits (unread). Outside
/// `i64`/`u64` the number is what `serde_json` reads from the digits.
fn int_value(negative: bool, digits: &str) -> Option<Value> {
    if digits.len() > 4300 {
        return None;
    }
    let text = if negative && digits != "0" { format!("-{digits}") } else { digits.to_string() };
    if let Ok(n) = text.parse::<i64>() {
        return Some(n.into());
    }
    if let Ok(n) = text.parse::<u64>() {
        return Some(n.into());
    }
    serde_json::from_str(&text).ok()
}

/// What Python's `json.loads` reads, which is more than JSON: `NaN`, `Infinity`, integers of any
/// size, duplicate keys (the last wins).
mod json {
    use super::{int_value, Map, Number, Value};

    /// Python raises RecursionError somewhere past this; here deeper input does not decode.
    pub const DEPTH: usize = 1000;

    pub enum J {
        Null,
        Bool(bool),
        Int(bool, String),
        Float(f64),
        Str(String),
        Arr(Vec<J>),
        Obj(Vec<(String, J)>),
    }

    impl J {
        pub fn get(&self, key: &str) -> Option<&J> {
            match self {
                J::Obj(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }

        /// None where `json.dumps(allow_nan=False)` raises: a float that is not finite.
        pub fn to_value(&self) -> Option<Value> {
            Some(match self {
                J::Null => Value::Null,
                J::Bool(b) => Value::Bool(*b),
                J::Int(negative, digits) => int_value(*negative, digits)?,
                J::Float(x) => Number::from_f64(*x)?.into(),
                J::Str(s) => Value::String(s.clone()),
                J::Arr(items) => Value::Array(items.iter().map(J::to_value).collect::<Option<_>>()?),
                J::Obj(items) => Value::Object(items.iter().map(|(k, v)| Some((k.clone(), v.to_value()?))).collect::<Option<Map<_, _>>>()?),
            })
        }
    }

    /// None where Python raises JSONDecodeError, and where it reads what Rust cannot hold: a lone
    /// surrogate, an integer of more than 4300 digits (ValueError in Python), nesting past DEPTH.
    pub fn loads(text: &str) -> Option<J> {
        let mut d = Decoder { b: text.as_bytes(), text, i: 0, depth: 0 };
        d.space();
        let value = d.value()?;
        d.space();
        (d.i == d.b.len()).then_some(value)
    }

    struct Decoder<'a> {
        b: &'a [u8],
        text: &'a str,
        i: usize,
        depth: usize,
    }

    impl Decoder<'_> {
        fn space(&mut self) {
            while matches!(self.b.get(self.i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
                self.i += 1;
            }
        }

        fn eat(&mut self, word: &str) -> bool {
            let found = self.b[self.i..].starts_with(word.as_bytes());
            self.i += if found { word.len() } else { 0 };
            found
        }

        fn value(&mut self) -> Option<J> {
            self.depth += 1;
            if self.depth > DEPTH {
                return None;
            }
            let value = match *self.b.get(self.i)? {
                b'"' => J::Str(self.string()?),
                b'{' => self.object()?,
                b'[' => self.array()?,
                _ if self.eat("null") => J::Null,
                _ if self.eat("true") => J::Bool(true),
                _ if self.eat("false") => J::Bool(false),
                _ if self.eat("NaN") => J::Float(f64::NAN),
                _ if self.eat("Infinity") => J::Float(f64::INFINITY),
                _ if self.eat("-Infinity") => J::Float(f64::NEG_INFINITY),
                _ => self.number()?,
            };
            self.depth -= 1;
            Some(value)
        }

        fn object(&mut self) -> Option<J> {
            let mut items: Vec<(String, J)> = Vec::new();
            self.i += 1;
            self.space();
            if self.eat("}") {
                return Some(J::Obj(items));
            }
            loop {
                if self.b.get(self.i) != Some(&b'"') {
                    return None;
                }
                let key = self.string()?;
                self.space();
                if !self.eat(":") {
                    return None;
                }
                self.space();
                let value = self.value()?;
                match items.iter_mut().find(|(k, _)| *k == key) {
                    Some(item) => item.1 = value,
                    None => items.push((key, value)),
                }
                self.space();
                if self.eat("}") {
                    return Some(J::Obj(items));
                }
                if !self.eat(",") {
                    return None;
                }
                self.space();
            }
        }

        fn array(&mut self) -> Option<J> {
            let mut items = Vec::new();
            self.i += 1;
            self.space();
            if self.eat("]") {
                return Some(J::Arr(items));
            }
            loop {
                items.push(self.value()?);
                self.space();
                if self.eat("]") {
                    return Some(J::Arr(items));
                }
                if !self.eat(",") {
                    return None;
                }
                self.space();
            }
        }

        fn digits(&mut self) -> usize {
            let start = self.i;
            while self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                self.i += 1;
            }
            self.i - start
        }

        fn number(&mut self) -> Option<J> {
            let start = self.i;
            let negative = self.eat("-");
            if !self.eat("0") && self.digits() == 0 {
                return None;
            }
            let whole = self.i;
            if self.b.get(self.i) == Some(&b'.') && self.b.get(self.i + 1).is_some_and(u8::is_ascii_digit) {
                self.i += 1;
                self.digits();
            }
            if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
                let mark = self.i;
                self.i += 1;
                if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                    self.i += 1;
                }
                if self.digits() == 0 {
                    self.i = mark;
                }
            }
            if self.i > whole {
                return self.text[start..self.i].parse().ok().map(J::Float);
            }
            let digits = &self.text[start + usize::from(negative)..whole];
            (digits.len() <= 4300).then(|| J::Int(negative, digits.to_string()))
        }

        fn hex4(&mut self) -> Option<u32> {
            let digits = self.text.get(self.i..self.i + 4).filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()))?;
            self.i += 4;
            u32::from_str_radix(digits, 16).ok()
        }

        fn string(&mut self) -> Option<String> {
            let mut out = String::new();
            self.i += 1;
            loop {
                let start = self.i;
                while !matches!(*self.b.get(self.i)?, b'"' | b'\\' | 0..=0x1f) {
                    self.i += 1;
                }
                out += &self.text[start..self.i];
                self.i += 1;
                match self.b[self.i - 1] {
                    b'"' => return Some(out),
                    b'\\' => {}
                    _ => return None,
                }
                self.i += 1;
                out.push(match *self.b.get(self.i - 1)? {
                    b'"' => '"',
                    b'\\' => '\\',
                    b'/' => '/',
                    b'b' => '\x08',
                    b'f' => '\x0c',
                    b'n' => '\n',
                    b'r' => '\r',
                    b't' => '\t',
                    b'u' => {
                        let mut code = self.hex4()?;
                        if (0xd800..0xdc00).contains(&code) && self.eat("\\u") {
                            let low = self.hex4()?;
                            // A high surrogate and anything but a low one are two lone code points in Python.
                            code = if (0xdc00..0xe000).contains(&low) { 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00) } else { 0xd800 };
                        }
                        char::from_u32(code)?
                    }
                    _ => return None,
                });
            }
        }
    }
}

/// Python expressions, as much of them as `_pythonic` needs: whether the text is one valid
/// expression (`ast.parse(mode="eval")`), its tree, the literal value of a subtree
/// (`ast.literal_eval`) and the source of a callee (`ast.unparse`), all as CPython 3.13 has them.
///
/// Hand-written, scannerless recursive descent over the 3.13 expression grammar. Rejected:
/// `rustpython-parser` and ruff's parser (their own grammar versions and error rules, so the
/// valid/invalid line differs from CPython's in ways this crate could not fix, and neither has
/// `literal_eval` or `unparse`); `tree-sitter-python` (recovers from errors, so it cannot say
/// "invalid"); embedding CPython (the port would still need Python); and reading only
/// `[name(key=literal)]` (Python counts one unread call per element of a valid list and one for
/// an invalid body, so validity of every other element decides the count).
mod py {
    use super::{float_repr, int_value, Call, Map, Number, Value, UNPRINTABLE};
    use unicode_normalization::UnicodeNormalization;

    /// Expressions nested deeper than this without brackets are a syntax error here.
    pub const NEST: usize = 1000;
    /// More operators and trailers than this in one body are a syntax error here.
    pub const CHAIN: usize = 1000;
    /// CPython's tokenizer stops at 200 open brackets.
    const BRACKETS: usize = 200;

    /// Err is Python's SyntaxError.
    type R<T> = Result<T, ()>;

    const KEYWORDS: [&str; 35] = [
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif", "else", "except",
        "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
        "while", "with", "yield",
    ];

    pub enum C {
        None,
        True,
        False,
        Ellipsis,
        /// Decimal digits; None when Python refuses to print them (more than 4300).
        Int(Option<String>),
        Float(f64),
        Imaginary(f64),
        /// `lossy`: the literal held a lone surrogate, which is U+FFFD here.
        Str { s: String, u: bool, lossy: bool },
        Bytes(Vec<u8>),
    }

    /// A piece of an f-string.
    pub enum F {
        Text(String),
        Field { value: Box<E>, conversion: Option<char>, spec: Option<Vec<F>> },
    }

    type Param = (String, Option<E>);

    #[derive(Default)]
    pub struct Params {
        positional_only: Vec<Param>,
        plain: Vec<Param>,
        star: bool,
        var_positional: Option<String>,
        keyword_only: Vec<Param>,
        var_keyword: Option<String>,
    }

    pub struct For {
        is_async: bool,
        target: E,
        iter: E,
        ifs: Vec<E>,
    }

    pub enum E {
        Name(String),
        Constant(C),
        JoinedStr(Vec<F>),
        Tuple(Vec<E>),
        List(Vec<E>),
        Set(Vec<E>),
        /// A key of None is `**value`.
        Dict(Vec<(Option<E>, E)>),
        /// The brackets, the element, the clauses.
        Comprehension(&'static str, Box<E>, Vec<For>),
        DictComp(Box<(E, E)>, Vec<For>),
        BoolOp(&'static str, Vec<E>),
        BinOp(Box<E>, &'static str, Box<E>),
        UnaryOp(&'static str, Box<E>),
        Compare(Box<E>, Vec<(&'static str, E)>),
        IfExp(Box<[E; 3]>),
        Lambda(Box<Params>, Box<E>),
        NamedExpr(Box<E>, Box<E>),
        Await(Box<E>),
        Yield(Option<Box<E>>),
        YieldFrom(Box<E>),
        /// The callee, the positional arguments, the keywords (a name of None is `**value`).
        Call(Box<E>, Vec<E>, Vec<(Option<String>, E)>),
        Attribute(Box<E>, String),
        Subscript(Box<E>, Box<E>),
        Starred(Box<E>),
        Slice(Box<[Option<E>; 3]>),
    }

    /// The tree of `ast.parse(body, mode="eval").body`, or None for a SyntaxError.
    pub fn parse(body: &str) -> Option<E> {
        if body.contains('\0') {
            return None;
        }
        let s: Vec<char> = body.replace("\r\n", "\n").replace('\r', "\n").chars().collect();
        let mut p = P { s, pos: 0, brackets: 0, nest: 0, chain: 0, field: false };
        p.eval().ok()
    }

    struct P {
        s: Vec<char>,
        pos: usize,
        /// Open brackets: a newline is whitespace inside them.
        brackets: usize,
        nest: usize,
        chain: usize,
        /// At the top of an f-string replacement field, where `:`, `!` and `=` end the expression.
        field: bool,
    }

    fn word_char(c: char) -> bool {
        c.is_ascii_alphanumeric() || c == '_' || c as u32 >= 0x80
    }

    fn string_prefix(word: &str) -> bool {
        matches!(word.to_ascii_lowercase().as_str(), "r" | "u" | "b" | "f" | "br" | "rb" | "fr" | "rf")
    }

    impl P {
        fn cur(&self) -> Option<char> {
            self.s.get(self.pos).copied()
        }

        fn at(&self, n: usize) -> Option<char> {
            self.s.get(self.pos + n).copied()
        }

        fn looking(&self, t: &str) -> bool {
            t.chars().enumerate().all(|(i, c)| self.at(i) == Some(c))
        }

        fn text(&self, from: usize, to: usize) -> String {
            self.s[from..to].iter().collect()
        }

        /// Whitespace, comments, backslash-newline, and newlines inside brackets.
        fn skip(&mut self) -> R<()> {
            loop {
                match self.cur() {
                    Some(' ' | '\t' | '\x0c') => self.pos += 1,
                    Some('\n') if self.brackets > 0 => self.pos += 1,
                    Some('#') => {
                        while !matches!(self.cur(), None | Some('\n')) {
                            self.pos += 1;
                        }
                    }
                    Some('\\') if self.at(1) == Some('\n') && self.at(2).is_some() => self.pos += 2,
                    Some('\\') => return Err(()),
                    _ => return Ok(()),
                }
            }
        }

        fn peek(&mut self) -> R<Option<char>> {
            self.skip()?;
            Ok(self.cur())
        }

        /// Eat `t` if it is next.
        fn tok(&mut self, t: &str) -> R<bool> {
            self.skip()?;
            let found = self.looking(t);
            self.pos += if found { t.chars().count() } else { 0 };
            Ok(found)
        }

        /// Eat `t` if it is next and is not the start of a longer operator.
        fn op(&mut self, t: &str, longer: &str) -> R<bool> {
            self.skip()?;
            let found = self.looking(t) && !self.at(t.len()).is_some_and(|c| longer.contains(c));
            self.pos += if found { t.len() } else { 0 };
            Ok(found)
        }

        fn expect(&mut self, t: &str) -> R<()> {
            if self.tok(t)? { Ok(()) } else { Err(()) }
        }

        fn colon(&mut self) -> R<bool> {
            self.op(":", "=")
        }

        fn open(&mut self) -> R<bool> {
            self.brackets += 1;
            if self.brackets > BRACKETS {
                return Err(());
            }
            Ok(std::mem::replace(&mut self.field, false))
        }

        fn close(&mut self, t: &str, field: bool) -> R<()> {
            self.expect(t)?;
            self.brackets -= 1;
            self.field = field;
            Ok(())
        }

        fn link(&mut self) -> R<()> {
            self.chain += 1;
            if self.chain > CHAIN { Err(()) } else { Ok(()) }
        }

        fn deeper<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
            self.nest += 1;
            if self.nest > NEST {
                return Err(());
            }
            let out = f(self);
            self.nest -= 1;
            out
        }

        /// The word at the cursor (letters, digits, `_`, anything not ASCII), if one starts here.
        fn word(&mut self) -> R<Option<String>> {
            self.skip()?;
            if !self.cur().is_some_and(|c| word_char(c) && !c.is_ascii_digit()) {
                return Ok(None);
            }
            let end = (self.pos..self.s.len()).find(|&i| !word_char(self.s[i])).unwrap_or(self.s.len());
            Ok(Some(self.text(self.pos, end)))
        }

        fn peek_kw(&mut self, kw: &str) -> R<bool> {
            Ok(self.word()?.as_deref() == Some(kw))
        }

        fn kw(&mut self, kw: &str) -> R<bool> {
            let found = self.peek_kw(kw)?;
            self.pos += if found { kw.len() } else { 0 };
            Ok(found)
        }

        /// Eat a NAME: a word that is not a keyword and not the prefix of a string. NFKC, as
        /// Python normalises identifiers.
        fn ident(&mut self) -> R<Option<String>> {
            let Some(word) = self.word()? else { return Ok(None) };
            let len = word.chars().count();
            if KEYWORDS.contains(&word.as_str()) || (matches!(self.at(len), Some('"' | '\'')) && string_prefix(&word)) {
                return Ok(None);
            }
            self.pos += len;
            if word.is_ascii() {
                return Ok(Some(word));
            }
            let mut chars = word.chars();
            let first = chars.next().expect("a word has a first character");
            if !(first == '_' || unicode_ident::is_xid_start(first)) || !chars.all(unicode_ident::is_xid_continue) {
                return Err(());
            }
            Ok(Some(word.nfkc().collect()))
        }

        fn name(&mut self) -> R<String> {
            self.ident()?.ok_or(())
        }

        /// `eval_input: expressions NEWLINE* ENDMARKER`, after any blank and comment lines.
        fn eval(&mut self) -> R<E> {
            loop {
                let mut column = 0;
                while let Some(c @ (' ' | '\t' | '\x0c')) = self.cur() {
                    column = match c {
                        ' ' => column + 1,
                        '\t' => (column / 8 + 1) * 8,
                        _ => 0,
                    };
                    self.pos += 1;
                }
                match self.cur() {
                    Some('#') => self.skip()?,
                    Some('\n') => self.pos += 1,
                    _ if column > 0 => return Err(()),
                    _ => break,
                }
            }
            let tree = self.expressions(false, "\n")?;
            loop {
                match self.peek()? {
                    None => return Ok(tree),
                    Some('\n') => self.pos += 1,
                    Some(_) => return Err(()),
                }
            }
        }

        /// `expressions` or `star_expressions`: one expression, or a tuple when a comma follows.
        /// `ends` are the characters that may follow a trailing comma.
        fn expressions(&mut self, star: bool, ends: &str) -> R<E> {
            let first = if star { self.star_expression()? } else { self.expression()? };
            if !self.tok(",")? {
                return Ok(first);
            }
            let mut items = vec![first];
            while !self.peek()?.is_none_or(|c| ends.contains(c)) {
                items.push(if star { self.star_expression()? } else { self.expression()? });
                if !self.tok(",")? {
                    break;
                }
            }
            Ok(E::Tuple(items))
        }

        fn star_expression(&mut self) -> R<E> {
            if self.op("*", "*")? {
                return Ok(E::Starred(Box::new(self.binary(0)?)));
            }
            self.expression()
        }

        fn star_named_expression(&mut self) -> R<E> {
            if self.op("*", "*")? {
                return Ok(E::Starred(Box::new(self.binary(0)?)));
            }
            self.named_expression()
        }

        /// `NAME ':=' expression | expression !':='`
        fn named_expression(&mut self) -> R<E> {
            let start = self.pos;
            if let Some(name) = self.ident()? {
                if self.tok(":=")? {
                    return Ok(E::NamedExpr(Box::new(E::Name(name)), Box::new(self.expression()?)));
                }
            }
            self.pos = start;
            let e = self.expression()?;
            if self.tok(":=")? { Err(()) } else { Ok(e) }
        }

        fn expression(&mut self) -> R<E> {
            self.deeper(|p| {
                if p.kw("lambda")? {
                    return p.lambda();
                }
                let body = p.disjunction()?;
                if !p.kw("if")? {
                    return Ok(body);
                }
                let test = p.disjunction()?;
                if !p.kw("else")? {
                    return Err(());
                }
                Ok(E::IfExp(Box::new([body, test, p.expression()?])))
            })
        }

        fn lambda(&mut self) -> R<E> {
            let mut params = Params::default();
            let (mut defaulted, mut slashed, mut bare_star, mut any) = (false, false, false, false);
            while !self.colon()? {
                if params.var_keyword.is_some() {
                    return Err(());
                }
                if self.tok("**")? {
                    params.var_keyword = Some(self.name()?);
                } else if self.tok("*")? {
                    if params.star {
                        return Err(());
                    }
                    params.star = true;
                    params.var_positional = self.ident()?;
                    bare_star = params.var_positional.is_none();
                } else if self.tok("/")? {
                    if slashed || params.star || !any {
                        return Err(());
                    }
                    slashed = true;
                    params.positional_only = std::mem::take(&mut params.plain);
                } else {
                    let name = self.name()?;
                    let default = if self.op("=", "=")? { Some(self.expression()?) } else { None };
                    if params.star {
                        bare_star = false;
                        params.keyword_only.push((name, default));
                    } else {
                        if default.is_none() && defaulted {
                            return Err(());
                        }
                        defaulted = default.is_some();
                        params.plain.push((name, default));
                    }
                }
                any = true;
                if !self.tok(",")? {
                    if !self.colon()? {
                        return Err(());
                    }
                    break;
                }
            }
            // A bare `*` needs a named parameter after it; at the top of an f-string field the
            // colon starts the format spec, so the lambda has no body.
            if bare_star || self.field {
                return Err(());
            }
            Ok(E::Lambda(Box::new(params), Box::new(self.expression()?)))
        }

        fn disjunction(&mut self) -> R<E> {
            let first = self.conjunction()?;
            let mut values = vec![first];
            while self.kw("or")? {
                values.push(self.conjunction()?);
            }
            Ok(if values.len() == 1 { values.remove(0) } else { E::BoolOp("or", values) })
        }

        fn conjunction(&mut self) -> R<E> {
            let first = self.inversion()?;
            let mut values = vec![first];
            while self.kw("and")? {
                values.push(self.inversion()?);
            }
            Ok(if values.len() == 1 { values.remove(0) } else { E::BoolOp("and", values) })
        }

        fn inversion(&mut self) -> R<E> {
            if self.kw("not")? {
                return self.deeper(|p| Ok(E::UnaryOp("not", Box::new(p.inversion()?))));
            }
            let left = self.binary(0)?;
            let mut rest = Vec::new();
            loop {
                let op = if self.tok("==")? {
                    "=="
                } else if self.tok("!=")? {
                    "!="
                } else if self.tok("<=")? {
                    "<="
                } else if self.tok(">=")? {
                    ">="
                } else if self.op("<", "<")? {
                    "<"
                } else if self.op(">", ">")? {
                    ">"
                } else if self.kw("in")? {
                    "in"
                } else if self.kw("not")? {
                    if !self.kw("in")? {
                        return Err(());
                    }
                    "not in"
                } else if self.kw("is")? {
                    if self.kw("not")? { "is not" } else { "is" }
                } else {
                    break;
                };
                rest.push((op, self.binary(0)?));
            }
            Ok(if rest.is_empty() { left } else { E::Compare(Box::new(left), rest) })
        }

        /// `|`, `^`, `&`, shifts, sums and terms, each left-associative, loosest first.
        fn binary(&mut self, level: usize) -> R<E> {
            const LEVELS: [&[(&str, &str)]; 6] =
                [&[("|", "")], &[("^", "")], &[("&", "")], &[("<<", ""), (">>", "")], &[("+", ""), ("-", "")], &[("*", "*"), ("//", ""), ("/", ""), ("%", ""), ("@", "")]];
            if level == LEVELS.len() {
                return self.factor();
            }
            let mut left = self.binary(level + 1)?;
            'more: loop {
                for &(op, longer) in LEVELS[level] {
                    if self.op(op, longer)? {
                        self.link()?;
                        left = E::BinOp(Box::new(left), op, Box::new(self.binary(level + 1)?));
                        continue 'more;
                    }
                }
                return Ok(left);
            }
        }

        fn factor(&mut self) -> R<E> {
            for op in ["+", "-", "~"] {
                if self.tok(op)? {
                    return self.deeper(|p| Ok(E::UnaryOp(op, Box::new(p.factor()?))));
                }
            }
            let awaited = self.kw("await")?;
            let mut e = self.primary()?;
            if awaited {
                e = E::Await(Box::new(e));
            }
            if self.tok("**")? {
                e = self.deeper(|p| Ok(E::BinOp(Box::new(e), "**", Box::new(p.factor()?))))?;
            }
            Ok(e)
        }

        fn primary(&mut self) -> R<E> {
            let mut e = self.atom()?;
            loop {
                if self.op(".", ".0123456789")? {
                    e = E::Attribute(Box::new(e), self.name()?);
                } else if self.tok("(")? {
                    let field = self.open()?;
                    let (positional, keywords) = self.arguments()?;
                    self.close(")", field)?;
                    e = E::Call(Box::new(e), positional, keywords);
                } else if self.tok("[")? {
                    let field = self.open()?;
                    let slice = self.slices()?;
                    self.close("]", field)?;
                    e = E::Subscript(Box::new(e), Box::new(slice));
                } else {
                    return Ok(e);
                }
                self.link()?;
            }
        }

        fn arguments(&mut self) -> R<(Vec<E>, Vec<(Option<String>, E)>)> {
            let (mut positional, mut keywords) = (Vec::new(), Vec::new());
            let mut unpacked = false;
            while self.peek()? != Some(')') {
                if self.tok("**")? {
                    keywords.push((None, self.expression()?));
                    unpacked = true;
                } else if self.tok("*")? {
                    if unpacked {
                        return Err(());
                    }
                    positional.push(E::Starred(Box::new(self.expression()?)));
                } else {
                    let start = self.pos;
                    let name = self.ident()?;
                    if name.is_some() && self.op("=", "=")? {
                        keywords.push((name, self.expression()?));
                    } else if !keywords.is_empty() {
                        return Err(());
                    } else {
                        self.pos = start;
                        let e = self.named_expression()?;
                        if self.peek_kw("for")? || self.peek_kw("async")? {
                            // A bare generator expression is the only argument.
                            if !positional.is_empty() {
                                return Err(());
                            }
                            return Ok((vec![E::Comprehension("()", Box::new(e), self.clauses()?)], keywords));
                        }
                        positional.push(e);
                    }
                }
                if !self.tok(",")? {
                    break;
                }
            }
            Ok((positional, keywords))
        }

        fn slices(&mut self) -> R<E> {
            let (mut items, mut tuple) = (Vec::new(), false);
            loop {
                if self.op("*", "*")? {
                    items.push(E::Starred(Box::new(self.expression()?)));
                    tuple = true;
                } else {
                    items.push(self.slice()?);
                }
                if !self.tok(",")? {
                    break;
                }
                tuple = true;
                if self.peek()? == Some(']') {
                    break;
                }
            }
            Ok(if tuple { E::Tuple(items) } else { items.remove(0) })
        }

        /// `[expression] ':' [expression] [':' [expression]] | named_expression`
        fn slice(&mut self) -> R<E> {
            let mut parts = [None, None, None];
            if !self.colon()? {
                let e = self.named_expression()?;
                if matches!(e, E::NamedExpr(..)) || !self.colon()? {
                    return Ok(e);
                }
                parts[0] = Some(e);
            }
            for i in 1..3 {
                if !matches!(self.peek()?, Some(',' | ']' | ':')) {
                    parts[i] = Some(self.expression()?);
                }
                if i == 2 || !self.colon()? {
                    break;
                }
            }
            Ok(E::Slice(Box::new(parts)))
        }

        /// `for_if_clauses`, with the target read as an expression and then checked, as CPython
        /// did before its PEG parser.
        fn clauses(&mut self) -> R<Vec<For>> {
            let mut clauses = Vec::new();
            loop {
                let is_async = self.kw("async")?;
                if !self.kw("for")? {
                    return if is_async || clauses.is_empty() { Err(()) } else { Ok(clauses) };
                }
                let (mut targets, mut tuple) = (Vec::new(), false);
                loop {
                    let target = if self.op("*", "*")? { E::Starred(Box::new(self.binary(0)?)) } else { self.binary(0)? };
                    if !assignable(&target) {
                        return Err(());
                    }
                    targets.push(target);
                    if !self.tok(",")? {
                        break;
                    }
                    tuple = true;
                    if self.peek_kw("in")? {
                        break;
                    }
                }
                if !self.kw("in")? {
                    return Err(());
                }
                let target = if tuple { E::Tuple(targets) } else { targets.remove(0) };
                let iter = self.disjunction()?;
                let mut ifs = Vec::new();
                while self.kw("if")? {
                    ifs.push(self.disjunction()?);
                }
                clauses.push(For { is_async, target, iter, ifs });
            }
        }

        fn atom(&mut self) -> R<E> {
            let Some(c) = self.peek()? else { return Err(()) };
            match c {
                '(' => {
                    self.pos += 1;
                    let field = self.open()?;
                    let e = self.parenthesised()?;
                    self.close(")", field)?;
                    Ok(e)
                }
                '[' => {
                    self.pos += 1;
                    let field = self.open()?;
                    let e = if self.peek()? == Some(']') {
                        E::List(Vec::new())
                    } else {
                        let first = self.star_named_expression()?;
                        if self.peek_kw("for")? || self.peek_kw("async")? {
                            if matches!(first, E::Starred(_)) {
                                return Err(());
                            }
                            E::Comprehension("[]", Box::new(first), self.clauses()?)
                        } else {
                            E::List(self.rest(first, ']')?)
                        }
                    };
                    self.close("]", field)?;
                    Ok(e)
                }
                '{' => {
                    self.pos += 1;
                    let field = self.open()?;
                    let e = self.braced()?;
                    self.close("}", field)?;
                    Ok(e)
                }
                '0'..='9' => self.number(),
                '.' if self.at(1).is_some_and(|d| d.is_ascii_digit()) => self.number(),
                '.' if self.looking("...") => {
                    self.pos += 3;
                    Ok(E::Constant(C::Ellipsis))
                }
                '"' | '\'' => self.strings(),
                _ => {
                    let Some(word) = self.word()? else { return Err(()) };
                    if matches!(self.at(word.chars().count()), Some('"' | '\'')) && string_prefix(&word) {
                        return self.strings();
                    }
                    let constant = match word.as_str() {
                        "None" => C::None,
                        "True" => C::True,
                        "False" => C::False,
                        _ => return Ok(E::Name(self.name()?)),
                    };
                    self.pos += word.len();
                    Ok(E::Constant(constant))
                }
            }
        }

        /// The other items of a list, tuple or set after its first, up to the closing bracket.
        fn rest(&mut self, first: E, close: char) -> R<Vec<E>> {
            let mut items = vec![first];
            while self.tok(",")? && self.peek()? != Some(close) {
                items.push(self.star_named_expression()?);
            }
            Ok(items)
        }

        /// After `(`: a tuple, a group, a generator expression or a yield.
        fn parenthesised(&mut self) -> R<E> {
            if self.peek()? == Some(')') {
                return Ok(E::Tuple(Vec::new()));
            }
            if self.kw("yield")? {
                return self.yielded(")");
            }
            let first = self.star_named_expression()?;
            let starred = matches!(first, E::Starred(_));
            if self.peek_kw("for")? || self.peek_kw("async")? {
                return if starred { Err(()) } else { Ok(E::Comprehension("()", Box::new(first), self.clauses()?)) };
            }
            if self.peek()? == Some(',') {
                return Ok(E::Tuple(self.rest(first, ')')?));
            }
            if starred { Err(()) } else { Ok(first) }
        }

        /// After `yield`.
        fn yielded(&mut self, ends: &str) -> R<E> {
            if self.kw("from")? {
                return Ok(E::YieldFrom(Box::new(self.expression()?)));
            }
            if self.peek()?.is_none_or(|c| ends.contains(c)) {
                return Ok(E::Yield(None));
            }
            Ok(E::Yield(Some(Box::new(self.expressions(true, ends)?))))
        }

        /// After `{`: a dict, a set, or a comprehension of either.
        fn braced(&mut self) -> R<E> {
            if self.peek()? == Some('}') {
                return Ok(E::Dict(Vec::new()));
            }
            let mut pairs = Vec::new();
            if self.tok("**")? {
                pairs.push((None, self.binary(0)?));
            } else {
                let first = self.star_named_expression()?;
                if matches!(first, E::Starred(_) | E::NamedExpr(..)) || !self.colon()? {
                    if self.peek_kw("for")? || self.peek_kw("async")? {
                        return if matches!(first, E::Starred(_)) { Err(()) } else { Ok(E::Comprehension("{}", Box::new(first), self.clauses()?)) };
                    }
                    return Ok(E::Set(self.rest(first, '}')?));
                }
                let value = self.expression()?;
                if self.peek_kw("for")? || self.peek_kw("async")? {
                    return Ok(E::DictComp(Box::new((first, value)), self.clauses()?));
                }
                pairs.push((Some(first), value));
            }
            while self.tok(",")? && self.peek()? != Some('}') {
                if self.tok("**")? {
                    pairs.push((None, self.binary(0)?));
                } else {
                    let key = self.expression()?;
                    if !self.colon()? {
                        return Err(());
                    }
                    pairs.push((Some(key), self.expression()?));
                }
            }
            Ok(E::Dict(pairs))
        }

        fn digits(&mut self, radix: u32) -> bool {
            let start = self.pos;
            while self.cur().is_some_and(|c| c.is_digit(radix)) {
                self.pos += 1;
            }
            self.pos > start
        }

        /// CPython's `tok_decimal_tail`: digits, with single underscores between them.
        fn decimal_tail(&mut self) -> R<()> {
            loop {
                self.digits(10);
                if self.cur() != Some('_') {
                    return Ok(());
                }
                self.pos += 1;
                if !self.cur().is_some_and(|c| c.is_ascii_digit()) {
                    return Err(());
                }
            }
        }

        /// CPython's `verify_end_of_number`: a keyword may follow a number directly, a name may not.
        fn end_of_number(&self) -> R<()> {
            let keyword = ["and", "else", "for", "if", "in", "is", "or", "not"].iter().any(|k| self.looking(k));
            if !keyword && self.cur().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') { Err(()) } else { Ok(()) }
        }

        fn number(&mut self) -> R<E> {
            let start = self.pos;
            let radix = match (self.cur(), self.at(1).map(|c| c.to_ascii_lowercase())) {
                (Some('0'), Some('x')) => 16,
                (Some('0'), Some('o')) => 8,
                (Some('0'), Some('b')) => 2,
                _ => 10,
            };
            if radix != 10 {
                self.pos += 2;
                loop {
                    if self.cur() == Some('_') {
                        self.pos += 1;
                    }
                    if !self.digits(radix) {
                        return Err(());
                    }
                    if self.cur() != Some('_') {
                        break;
                    }
                }
                self.end_of_number()?;
                let digits = self.text(start + 2, self.pos).replace('_', "");
                return Ok(E::Constant(C::Int(to_decimal(&digits, radix))));
            }
            let mut float = false;
            let mut leading_zero = false;
            if self.cur() == Some('0') {
                self.pos += 1;
                loop {
                    if self.cur() == Some('_') {
                        self.pos += 1;
                        if !self.cur().is_some_and(|c| c.is_ascii_digit()) {
                            return Err(());
                        }
                    }
                    if self.cur() != Some('0') {
                        break;
                    }
                    self.pos += 1;
                }
                if self.cur().is_some_and(|c| c.is_ascii_digit()) {
                    leading_zero = true;
                    self.decimal_tail()?;
                }
            } else if self.cur() != Some('.') {
                self.decimal_tail()?;
            }
            if self.cur() == Some('.') {
                float = true;
                self.pos += 1;
                if self.cur().is_some_and(|c| c.is_ascii_digit()) {
                    self.decimal_tail()?;
                }
            }
            let mut imaginary = false;
            if matches!(self.cur(), Some('e' | 'E')) {
                let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
                if digit(self.at(1)) || (matches!(self.at(1), Some('+' | '-')) && digit(self.at(2))) {
                    float = true;
                    self.pos += 2;
                    self.decimal_tail()?;
                } else if matches!(self.at(1), Some('+' | '-')) {
                    return Err(());
                }
            }
            if matches!(self.cur(), Some('j' | 'J')) {
                imaginary = true;
                self.pos += 1;
            }
            let text = self.text(start, self.pos - usize::from(imaginary)).replace('_', "");
            self.end_of_number()?;
            if imaginary || float {
                let x: f64 = text.parse().map_err(|_| ())?;
                return Ok(E::Constant(if imaginary { C::Imaginary(x) } else { C::Float(x) }));
            }
            // `012` is an error; `00` is zero. More than 4300 digits is a SyntaxError.
            if leading_zero || text.len() > 4300 {
                return Err(());
            }
            let digits = text.trim_start_matches('0');
            Ok(E::Constant(C::Int(Some(if digits.is_empty() { "0" } else { digits }.to_string()))))
        }

        /// One or more adjacent string literals, joined as Python joins them.
        fn strings(&mut self) -> R<E> {
            let (mut pieces, mut bytes, mut text, mut any_f, mut u, mut lossy) = (Vec::new(), Vec::new(), 0, false, false, false);
            loop {
                let prefix = match self.word()? {
                    Some(word) if matches!(self.at(word.chars().count()), Some('"' | '\'')) && string_prefix(&word) => word.to_ascii_lowercase(),
                    None if matches!(self.cur(), Some('"' | '\'')) => String::new(),
                    _ => break,
                };
                self.pos += prefix.len();
                let quote = self.cur().expect("a quote");
                let triple = self.at(1) == Some(quote) && self.at(2) == Some(quote);
                self.pos += if triple { 3 } else { 1 };
                let raw = prefix.contains('r');
                if prefix.contains('f') {
                    any_f = true;
                    pieces.extend(self.fstring(quote, triple, raw, false)?);
                    text += 1;
                    continue;
                }
                let mut body = Vec::new();
                loop {
                    let c = self.cur().ok_or(())?;
                    self.pos += 1;
                    if c == '\\' {
                        body.extend([c, self.cur().ok_or(())?]);
                        self.pos += 1;
                    } else if c == quote && (!triple || self.looking(&String::from_iter([quote, quote]))) {
                        self.pos += if triple { 2 } else { 0 };
                        break;
                    } else if c == '\n' && !triple {
                        return Err(());
                    } else {
                        body.push(c);
                    }
                }
                if prefix.contains('b') {
                    if !body.iter().all(char::is_ascii) {
                        return Err(());
                    }
                    let decoded = if raw { body.iter().collect() } else { unescape(&body, true)?.0 };
                    bytes.extend(decoded.chars().map(|c| c as u8));
                    bytes.push(0);
                    bytes.pop();
                    if text > 0 {
                        return Err(());
                    }
                    text = usize::MAX;
                    continue;
                }
                if text == usize::MAX {
                    return Err(());
                }
                u |= text == 0 && prefix == "u";
                text += 1;
                let (decoded, surrogate) = if raw { (body.iter().collect(), false) } else { unescape(&body, false)? };
                lossy |= surrogate;
                pieces.push(F::Text(decoded));
            }
            if text == usize::MAX {
                return Ok(E::Constant(C::Bytes(bytes)));
            }
            // Adjacent text joins; an f-string anywhere makes the whole a JoinedStr.
            let mut joined: Vec<F> = Vec::new();
            for piece in pieces {
                match (joined.last_mut(), piece) {
                    (_, F::Text(t)) if t.is_empty() => {}
                    (Some(F::Text(last)), F::Text(t)) => last.push_str(&t),
                    (_, piece) => joined.push(piece),
                }
            }
            if any_f {
                return Ok(E::JoinedStr(joined));
            }
            let s = match joined.pop() {
                Some(F::Text(s)) => s,
                _ => String::new(),
            };
            Ok(E::Constant(C::Str { s, u, lossy }))
        }

        /// The inside of an f-string (PEP 701) up to its closing quote, or of a format spec up
        /// to the `}` that ends its field.
        fn fstring(&mut self, quote: char, triple: bool, raw: bool, spec: bool) -> R<Vec<F>> {
            let (mut pieces, mut text) = (Vec::new(), Vec::new());
            let closing = String::from_iter(std::iter::repeat_n(quote, if triple { 3 } else { 1 }));
            loop {
                let c = self.cur().ok_or(())?;
                let end = if spec { c == '}' } else { self.looking(&closing) };
                let field = c == '{' && (spec || self.at(1) != Some('{'));
                if end || field {
                    let decoded: String = if raw { text.iter().collect() } else { unescape(&text, false)?.0 };
                    if !decoded.is_empty() {
                        pieces.push(F::Text(decoded));
                    }
                    text.clear();
                    if end {
                        self.pos += if spec { 0 } else { closing.len() };
                        return Ok(pieces);
                    }
                    self.pos += 1;
                    pieces.extend(self.replacement_field(quote, triple, raw)?);
                    continue;
                }
                self.pos += 1;
                match c {
                    '\n' if !triple => return Err(()),
                    _ if spec && self.pos > 0 && self.s[self.pos - 1..].starts_with(&closing.chars().collect::<Vec<_>>()) => return Err(()),
                    '\\' => {
                        let next = self.cur().ok_or(())?;
                        if !raw && next == 'N' && self.at(1) == Some('{') {
                            text.push(c);
                            while self.cur() != Some('}') {
                                text.push(self.cur().ok_or(())?);
                                self.pos += 1;
                            }
                        } else if next == '{' || next == '}' {
                            // A backslash before a brace is a backslash; the brace is still a brace.
                            text.extend(if raw { "\\" } else { "\\\\" }.chars());
                        } else {
                            text.extend([c, next]);
                            self.pos += 1;
                        }
                    }
                    '{' => {
                        text.push(c);
                        self.pos += 1;
                    }
                    '}' if self.cur() == Some('}') => {
                        text.push(c);
                        self.pos += 1;
                    }
                    '}' => return Err(()),
                    _ => text.push(c),
                }
            }
        }

        /// After the `{` of a replacement field: the expression, `=`, `!r`, `:spec`, `}`.
        fn replacement_field(&mut self, quote: char, triple: bool, raw: bool) -> R<Vec<F>> {
            let start = self.pos;
            self.brackets += 1;
            if self.brackets > BRACKETS {
                return Err(());
            }
            let outer = std::mem::replace(&mut self.field, true);
            let value = if self.kw("yield")? { self.yielded("}!:=")? } else { self.expressions(true, "}!:=")? };
            let mut pieces = Vec::new();
            let debug = self.op("=", "=")?;
            if debug {
                self.skip()?;
                pieces.push(F::Text(self.text(start, self.pos)));
            }
            let mut conversion = None;
            if self.tok("!")? {
                conversion = self.cur().filter(|c| "sra".contains(*c) && !self.at(1).is_some_and(word_char));
                if conversion.is_none() {
                    return Err(());
                }
                self.pos += 1;
            }
            let mut spec = None;
            if self.tok(":")? {
                spec = Some(self.fstring(quote, triple, raw, true)?);
            }
            self.expect("}")?;
            self.brackets -= 1;
            self.field = outer;
            if debug && conversion.is_none() && spec.is_none() {
                conversion = Some('r');
            }
            pieces.push(F::Field { value: Box::new(value), conversion, spec });
            Ok(pieces)
        }
    }

    /// A numeral in base 2, 8 or 16 as decimal digits; None past the 4300 Python will print.
    fn to_decimal(digits: &str, radix: u32) -> Option<String> {
        if digits.len() > 14400 {
            return None;
        }
        let mut limbs: Vec<u32> = vec![0];
        for d in digits.chars() {
            let mut carry = d.to_digit(radix).expect("a digit of the radix");
            for limb in &mut limbs {
                let v = *limb * radix + carry;
                *limb = v % 1_000_000;
                carry = v / 1_000_000;
            }
            if carry > 0 {
                limbs.push(carry);
            }
        }
        let mut out = limbs.pop().expect("one limb").to_string();
        for limb in limbs.iter().rev() {
            out += &format!("{limb:06}");
        }
        (out.len() <= 4300).then_some(out)
    }

    /// A string or bytes literal's escapes. The flag is set when a `\u` or `\U` escape named a
    /// lone surrogate, which is U+FFFD in the result.
    fn unescape(body: &[char], bytes: bool) -> R<(String, bool)> {
        let (mut out, mut lossy, mut i) = (String::new(), false, 0);
        let hex = |from: usize, len: usize| -> R<u32> {
            let digits: String = body.get(from..from + len).ok_or(())?.iter().collect();
            if !digits.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(());
            }
            u32::from_str_radix(&digits, 16).map_err(|_| ())
        };
        while i < body.len() {
            let c = body[i];
            i += 1;
            if c != '\\' {
                out.push(c);
                continue;
            }
            let e = body[i];
            i += 1;
            let code = match e {
                '\n' => continue,
                '\\' | '\'' | '"' => e as u32,
                'a' => 7,
                'b' => 8,
                'f' => 12,
                'n' => 10,
                'r' => 13,
                't' => 9,
                'v' => 11,
                '0'..='7' => {
                    let mut value = e.to_digit(8).expect("octal");
                    for _ in 0..2 {
                        let Some(d) = body.get(i).and_then(|d| d.to_digit(8)) else { break };
                        value = value * 8 + d;
                        i += 1;
                    }
                    if bytes { value & 0xff } else { value }
                }
                'x' => {
                    i += 2;
                    hex(i - 2, 2)?
                }
                'u' if !bytes => {
                    i += 4;
                    hex(i - 4, 4)?
                }
                'U' if !bytes => {
                    i += 8;
                    hex(i - 8, 8)?
                }
                'N' if !bytes => {
                    let end = (i..body.len()).find(|&j| body[j] == '}').ok_or(())?;
                    if body[i] != '{' {
                        return Err(());
                    }
                    let name: String = body[i + 1..end].iter().collect();
                    i = end + 1;
                    unicode_names2::character(&name).ok_or(())? as u32
                }
                _ => {
                    out.push('\\');
                    e as u32
                }
            };
            match char::from_u32(code) {
                Some(c) => out.push(c),
                None if code <= 0xdfff => {
                    lossy = true;
                    out.push('\u{fffd}');
                }
                None => return Err(()),
            }
        }
        Ok((out, lossy))
    }

    /// What a `for` may assign to.
    fn assignable(e: &E) -> bool {
        match e {
            E::Name(_) | E::Attribute(..) | E::Subscript(..) => true,
            E::Starred(inner) => !matches!(**inner, E::Starred(_)) && assignable(inner),
            E::Tuple(items) | E::List(items) => items.iter().all(assignable),
            _ => false,
        }
    }

    /// The call `node` is, if it is one `_pythonic` reads: a plain or dotted callee, keyword
    /// arguments only, every value a literal. None is one unread call.
    pub fn call(node: &E) -> Option<Call> {
        let E::Call(callee, positional, keywords) = node else { return None };
        if !matches!(**callee, E::Name(_) | E::Attribute(..)) || !positional.is_empty() {
            return None;
        }
        // Python builds a dict keyed by name (None for `**`), then json.dumps writes None as "null".
        let mut dict: Vec<(Option<&str>, Value)> = Vec::new();
        for (name, e) in keywords {
            let v = literal(e)?;
            match dict.iter_mut().find(|(k, _)| *k == name.as_deref()) {
                Some(item) => item.1 = v,
                None => dict.push((name.as_deref(), v)),
            }
        }
        let arguments: Map<String, Value> = dict.into_iter().map(|(k, v)| (k.unwrap_or("null").to_string(), v)).collect();
        Some(Call { name: unparse(callee)?, arguments })
    }

    /// A dict key before `json.dumps` turns it into a string: Python keeps `1`, `1.0` and `True`
    /// as one key, the first one written.
    enum Key {
        None,
        Str(String),
        /// Negative, the digits, and what json.dumps writes (`true` for True).
        Int(bool, String, String),
        Float(f64),
    }

    impl Key {
        fn same(&self, other: &Key) -> bool {
            let whole = |x: f64, negative: bool, digits: &str| x.is_finite() && x.fract() == 0.0 && format!("{:.0}", x.abs()) == digits && (x < 0.0) == negative;
            match (self, other) {
                (Key::None, Key::None) => true,
                (Key::Str(a), Key::Str(b)) => a == b,
                (Key::Int(n, a, _), Key::Int(m, b, _)) => n == m && a == b,
                (Key::Float(a), Key::Float(b)) => a == b,
                (Key::Int(n, a, _), Key::Float(x)) | (Key::Float(x), Key::Int(n, a, _)) => whole(*x, *n, a),
                _ => false,
            }
        }
    }

    /// `+` or `-` on a number, as `ast.literal_eval` allows it.
    fn signed(e: &E) -> (bool, &E) {
        match e {
            E::UnaryOp(op @ ("+" | "-"), operand) if matches!(**operand, E::Constant(C::Int(_) | C::Float(_))) => (*op == "-", operand),
            _ => (false, e),
        }
    }

    /// None where Python raises: a key that does not hash (TypeError), or that json.dumps
    /// refuses (a tuple, bytes, a complex number, infinity).
    fn key(e: &E) -> Option<Key> {
        let (negative, e) = signed(e);
        let E::Constant(c) = e else { return None };
        Some(match c {
            C::None => Key::None,
            C::True => Key::Int(false, "1".into(), "true".into()),
            C::False => Key::Int(false, "0".into(), "false".into()),
            C::Int(digits) => {
                let digits = digits.as_ref()?;
                let negative = negative && digits != "0";
                Key::Int(negative, digits.clone(), format!("{}{digits}", if negative { "-" } else { "" }))
            }
            C::Float(x) if x.is_finite() => Key::Float(if negative { -x } else { *x }),
            C::Str { s, lossy: false, .. } => Key::Str(s.clone()),
            _ => return None,
        })
    }

    /// `ast.literal_eval`, then what `json.dumps` writes for the value. None where literal_eval
    /// raises ValueError (not a literal: unread in Python too) and where Python has no answer
    /// because json.dumps raises: a set, bytes, a complex number, `...`, an infinite float, a
    /// lone surrogate, an integer of more than 4300 digits. Those are unread here.
    fn literal(e: &E) -> Option<Value> {
        let (negative, e) = signed(e);
        Some(match e {
            E::Constant(c) => match c {
                C::None => Value::Null,
                C::True => Value::Bool(true),
                C::False => Value::Bool(false),
                C::Int(digits) => int_value(negative, digits.as_ref()?)?,
                C::Float(x) => Number::from_f64(if negative { -x } else { *x })?.into(),
                C::Str { s, lossy: false, .. } => Value::String(s.clone()),
                _ => return None,
            },
            E::Tuple(items) | E::List(items) => Value::Array(items.iter().map(literal).collect::<Option<_>>()?),
            E::Dict(pairs) => {
                let mut dict: Vec<(Key, Value)> = Vec::new();
                for (k, v) in pairs {
                    let (k, v) = (key(k.as_ref()?)?, literal(v)?);
                    match dict.iter_mut().find(|(other, _)| other.same(&k)) {
                        Some(item) => item.1 = v,
                        None => dict.push((k, v)),
                    }
                }
                let mut object = Map::new();
                for (k, v) in dict {
                    let text = match k {
                        Key::None => "null".to_string(),
                        Key::Str(s) => s,
                        Key::Int(_, _, text) => text,
                        Key::Float(x) => float_repr(x),
                    };
                    object.insert(text, v);
                }
                Value::Object(object)
            }
            _ => return None,
        })
    }

    // `ast._Precedence`.
    const NAMED: u8 = 1;
    const TUPLE: u8 = 2;
    const YIELD: u8 = 3;
    const TEST: u8 = 4;
    const OR: u8 = 5;
    const AND: u8 = 6;
    const NOT: u8 = 7;
    const CMP: u8 = 8;
    const EXPR: u8 = 9;
    const FACTOR: u8 = 15;
    const POWER: u8 = 16;
    const AWAIT: u8 = 17;
    const ATOM: u8 = 18;

    const QUOTES: [&str; 4] = ["'", "\"", "\"\"\"", "'''"];

    /// `ast.unparse(e)`. None where Python raises: an integer it will not print.
    fn unparse(e: &E) -> Option<String> {
        let mut u = Unparser { out: String::new(), failed: false };
        u.write(e, TEST);
        (!u.failed).then_some(u.out)
    }

    fn printable(c: char) -> bool {
        c == ' ' || !UNPRINTABLE.is_match(c.encode_utf8(&mut [0; 4]))
    }

    /// One character as `repr` and the `unicode_escape` codec write it when they escape it.
    fn escaped(c: char) -> String {
        match c {
            '\\' => "\\\\".to_string(),
            '\n' => "\\n".to_string(),
            '\r' => "\\r".to_string(),
            '\t' => "\\t".to_string(),
            c if (c as u32) < 0x100 => format!("\\x{:02x}", c as u32),
            c if (c as u32) < 0x10000 => format!("\\u{:04x}", c as u32),
            c => format!("\\U{:08x}", c as u32),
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
                out += &escaped(c);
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
            let c = b as char;
            if c == quote {
                out.push('\\');
                out.push(c);
            } else if c == '\\' || !(' '..='~').contains(&c) {
                out += &escaped(c);
            } else {
                out.push(c);
            }
        }
        out.push(quote);
        out
    }

    /// `_Unparser._str_literal_helper`: the text of a string literal with as few escapes as
    /// possible, and the quotes that can hold it.
    fn str_literal(string: &str, quotes: &[&'static str], escape_whitespace: bool) -> (String, Vec<&'static str>) {
        let mut text = String::new();
        for c in string.chars() {
            if (!escape_whitespace && (c == '\n' || c == '\t')) || (c != '\\' && printable(c)) {
                text.push(c);
            } else {
                text += &escaped(c);
            }
        }
        let mut possible: Vec<&'static str> = quotes.iter().copied().filter(|q| (q.len() == 3 || !text.contains('\n')) && !text.contains(q)).collect();
        if possible.is_empty() {
            let repr = str_repr(string);
            let quote = quotes.iter().copied().find(|q| q.starts_with(&repr[..1])).unwrap_or(if repr.starts_with('"') { "\"" } else { "'" });
            return (repr[1..repr.len() - 1].to_string(), vec![quote]);
        }
        if let Some(last) = text.chars().last() {
            possible.sort_by_key(|q| q.starts_with(last));
            if possible[0].starts_with(last) {
                text.insert(text.len() - 1, '\\');
            }
        }
        (text, possible)
    }

    struct Unparser {
        out: String,
        failed: bool,
    }

    impl Unparser {
        fn sub(&mut self, f: impl FnOnce(&mut Unparser)) -> String {
            let mut u = Unparser { out: String::new(), failed: false };
            f(&mut u);
            self.failed |= u.failed;
            u.out
        }

        fn parens(&mut self, needed: bool, f: impl FnOnce(&mut Unparser)) {
            self.out += if needed { "(" } else { "" };
            f(self);
            self.out += if needed { ")" } else { "" };
        }

        fn list(&mut self, items: &[E], precedence: u8) {
            for (i, item) in items.iter().enumerate() {
                self.out += if i > 0 { ", " } else { "" };
                self.write(item, precedence);
            }
        }

        /// `items_view`: a single item gets a trailing comma.
        fn items(&mut self, items: &[E]) {
            self.list(items, TEST);
            self.out += if items.len() == 1 { "," } else { "" };
        }

        fn constant(&mut self, c: &C) {
            let float = |x: f64| float_repr(x).replace("inf", "1e309");
            self.out += &match c {
                C::None => "None".to_string(),
                C::True => "True".to_string(),
                C::False => "False".to_string(),
                C::Ellipsis => "...".to_string(),
                C::Int(Some(digits)) => digits.clone(),
                C::Int(None) => {
                    self.failed = true;
                    String::new()
                }
                C::Float(x) => float(*x),
                C::Imaginary(x) => {
                    let real = float(*x);
                    format!("{}j", real.strip_suffix(".0").unwrap_or(&real))
                }
                C::Str { s, u, .. } => format!("{}{}", if *u { "u" } else { "" }, str_repr(s)),
                C::Bytes(bytes) => bytes_repr(bytes),
            };
        }

        fn clauses(&mut self, clauses: &[For]) {
            for clause in clauses {
                self.out += if clause.is_async { " async for " } else { " for " };
                self.write(&clause.target, TUPLE);
                self.out += " in ";
                self.write(&clause.iter, OR);
                for test in &clause.ifs {
                    self.out += " if ";
                    self.write(test, OR);
                }
            }
        }

        fn param(&mut self, first: &mut bool, prefix: &str, name: &str, default: Option<&E>) {
            self.out += if *first { "" } else { ", " };
            *first = false;
            self.out += prefix;
            self.out += name;
            if let Some(default) = default {
                self.out += "=";
                self.write(default, TEST);
            }
        }

        fn params(&mut self, p: &Params) {
            let mut first = true;
            for (i, (name, default)) in p.positional_only.iter().chain(&p.plain).enumerate() {
                self.param(&mut first, "", name, default.as_ref());
                self.out += if i + 1 == p.positional_only.len() { ", /" } else { "" };
            }
            if p.star {
                self.param(&mut first, "*", p.var_positional.as_deref().unwrap_or(""), None);
            }
            for (name, default) in &p.keyword_only {
                self.param(&mut first, "", name, default.as_ref());
            }
            if let Some(name) = &p.var_keyword {
                self.param(&mut first, "**", name, None);
            }
        }

        /// `_write_fstring_inner`.
        fn fstring_inner(&mut self, piece: &F, in_spec: bool) {
            match piece {
                F::Text(text) => {
                    let mut text = text.replace('{', "{{").replace('}', "}}");
                    if in_spec {
                        text = text.replace('\\', "\\\\").replace('\'', "\\'").replace('"', "\\\"").replace('\n', "\\n");
                    }
                    self.out += &text;
                }
                F::Field { value, conversion, spec } => {
                    let inner = self.sub(|u| u.write(value, OR));
                    self.out += if inner.starts_with('{') { "{ " } else { "{" };
                    self.out += &inner;
                    if let Some(c) = conversion {
                        self.out.push('!');
                        self.out.push(*c);
                    }
                    if let Some(spec) = spec {
                        self.out += ":";
                        for piece in spec {
                            self.fstring_inner(piece, true);
                        }
                    }
                    self.out += "}";
                }
            }
        }

        /// `visit_JoinedStr`.
        fn joined(&mut self, pieces: &[F]) {
            let parts: Vec<(String, bool)> = pieces.iter().map(|p| (self.sub(|u| u.fstring_inner(p, false)), matches!(p, F::Text(_)))).collect();
            let mut quotes: Vec<&'static str> = QUOTES.to_vec();
            let mut written = Vec::new();
            let mut fallback = false;
            for (value, is_text) in &parts {
                if *is_text {
                    let (value, possible) = str_literal(value, &quotes, true);
                    if !possible.iter().any(|q| quotes.contains(q)) {
                        fallback = true;
                        break;
                    }
                    quotes = possible;
                    written.push(value);
                } else {
                    if value.contains('\n') {
                        quotes.retain(|q| q.len() == 3);
                    }
                    let unused: Vec<&'static str> = quotes.iter().copied().filter(|q| !value.contains(q)).collect();
                    if !unused.is_empty() {
                        quotes = unused;
                    }
                    written.push(value.clone());
                }
            }
            if fallback {
                // No quote works for every part: repr, in triple single quotes.
                quotes = vec!["'''"];
                written = parts
                    .iter()
                    .map(|(value, is_text)| if *is_text { str_repr(&format!("\"{value}")).trim_start_matches("'\"").strip_suffix('\'').unwrap_or_default().to_string() } else { value.clone() })
                    .collect();
            }
            let quote = quotes.first().copied().unwrap_or("'");
            self.out += &format!("f{quote}{}{quote}", written.concat());
        }

        /// `_Unparser.traverse`, with the precedence the parent set for this node (`TEST` when
        /// it set none).
        fn write(&mut self, e: &E, precedence: u8) {
            match e {
                E::Name(name) => self.out += name,
                E::Constant(c) => self.constant(c),
                E::JoinedStr(pieces) => self.joined(pieces),
                E::Tuple(items) => self.parens(items.is_empty() || precedence > TUPLE, |u| u.items(items)),
                E::List(items) => {
                    self.out += "[";
                    self.list(items, TEST);
                    self.out += "]";
                }
                E::Set(items) => {
                    self.out += "{";
                    self.list(items, TEST);
                    self.out += "}";
                }
                E::Dict(pairs) => {
                    self.out += "{";
                    for (i, (key, value)) in pairs.iter().enumerate() {
                        self.out += if i > 0 { ", " } else { "" };
                        match key {
                            Some(key) => {
                                self.write(key, TEST);
                                self.out += ": ";
                                self.write(value, TEST);
                            }
                            None => {
                                self.out += "**";
                                self.write(value, EXPR);
                            }
                        }
                    }
                    self.out += "}";
                }
                E::Comprehension(brackets, element, clauses) => {
                    self.out += &brackets[..1];
                    self.write(element, TEST);
                    self.clauses(clauses);
                    self.out += &brackets[1..];
                }
                E::DictComp(pair, clauses) => {
                    self.out += "{";
                    self.write(&pair.0, TEST);
                    self.out += ": ";
                    self.write(&pair.1, TEST);
                    self.clauses(clauses);
                    self.out += "}";
                }
                E::BoolOp(op, values) => {
                    let mine = if *op == "or" { OR } else { AND };
                    self.parens(precedence > mine, |u| {
                        for (i, value) in values.iter().enumerate() {
                            if i > 0 {
                                u.out += &format!(" {op} ");
                            }
                            u.write(value, (mine as usize + 1 + i).min(ATOM as usize) as u8);
                        }
                    });
                }
                E::BinOp(left, op, right) => {
                    let mine = match *op {
                        "|" => EXPR,
                        "^" => 10,
                        "&" => 11,
                        "<<" | ">>" => 12,
                        "+" | "-" => 13,
                        "**" => POWER,
                        _ => 14,
                    };
                    let (l, r) = if *op == "**" { (mine + 1, mine) } else { (mine, mine + 1) };
                    self.parens(precedence > mine, |u| {
                        u.write(left, l);
                        u.out += &format!(" {op} ");
                        u.write(right, r);
                    });
                }
                E::UnaryOp(op, operand) => {
                    let mine = if *op == "not" { NOT } else { FACTOR };
                    self.parens(precedence > mine, |u| {
                        u.out += op;
                        u.out += if mine == NOT { " " } else { "" };
                        u.write(operand, mine);
                    });
                }
                E::Compare(left, rest) => self.parens(precedence > CMP, |u| {
                    u.write(left, EXPR);
                    for (op, right) in rest {
                        u.out += &format!(" {op} ");
                        u.write(right, EXPR);
                    }
                }),
                E::IfExp(parts) => self.parens(precedence > TEST, |u| {
                    u.write(&parts[0], OR);
                    u.out += " if ";
                    u.write(&parts[1], OR);
                    u.out += " else ";
                    u.write(&parts[2], TEST);
                }),
                E::Lambda(params, body) => self.parens(precedence > TEST, |u| {
                    let params = u.sub(|u| u.params(params));
                    u.out += "lambda";
                    if !params.is_empty() {
                        u.out += " ";
                        u.out += &params;
                    }
                    u.out += ": ";
                    u.write(body, TEST);
                }),
                E::NamedExpr(target, value) => self.parens(precedence > NAMED, |u| {
                    u.write(target, ATOM);
                    u.out += " := ";
                    u.write(value, ATOM);
                }),
                E::Await(value) => self.parens(precedence > AWAIT, |u| {
                    u.out += "await ";
                    u.write(value, ATOM);
                }),
                E::Yield(value) => self.parens(precedence > YIELD, |u| {
                    u.out += "yield";
                    if let Some(value) = value {
                        u.out += " ";
                        u.write(value, ATOM);
                    }
                }),
                E::YieldFrom(value) => self.parens(precedence > YIELD, |u| {
                    u.out += "yield from ";
                    u.write(value, ATOM);
                }),
                E::Call(callee, positional, keywords) => {
                    self.write(callee, ATOM);
                    self.out += "(";
                    self.list(positional, TEST);
                    for (i, (name, value)) in keywords.iter().enumerate() {
                        self.out += if i > 0 || !positional.is_empty() { ", " } else { "" };
                        match name {
                            Some(name) => self.out += &format!("{name}="),
                            None => self.out += "**",
                        }
                        self.write(value, TEST);
                    }
                    self.out += ")";
                }
                E::Attribute(value, name) => {
                    self.write(value, ATOM);
                    // `1.real` is not an attribute of 1; True and False are ints to Python.
                    self.out += if matches!(**value, E::Constant(C::Int(_) | C::True | C::False)) { " ." } else { "." };
                    self.out += name;
                }
                E::Subscript(value, slice) => {
                    self.write(value, ATOM);
                    self.out += "[";
                    match &**slice {
                        E::Tuple(items) if !items.is_empty() => self.items(items),
                        slice => self.write(slice, TEST),
                    }
                    self.out += "]";
                }
                E::Starred(value) => {
                    self.out += "*";
                    self.write(value, EXPR);
                }
                E::Slice(parts) => {
                    if let Some(lower) = &parts[0] {
                        self.write(lower, TEST);
                    }
                    self.out += ":";
                    if let Some(upper) = &parts[1] {
                        self.write(upper, TEST);
                    }
                    if let Some(step) = &parts[2] {
                        self.out += ":";
                        self.write(step, TEST);
                    }
                }
            }
        }
    }
}
