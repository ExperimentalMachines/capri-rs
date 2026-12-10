//! Grading rules. Port of `capri/grade.py`, except `markdown`, which is in `report`.
//!
//! The rules stay tables and small pure functions, as in the Python. What Python gives for free and
//! Rust does not is in two private modules at the end: `py` (the `str` methods and `str()` of a JSON
//! value) and `re` (Python's `re` patterns, which claim patterns are written in).
//!
//! Divergences from Python, each decided where the code meets it:
//! - Unicode tables are this build's (rustc and `unicode-properties`), not Python's `unicodedata`.
//!   Against Python 3.13 (Unicode 15.1), over every code point: about 22,000 that Unicode assigned
//!   later are letters, numbers or printable here and nothing there, and U+0295 and U+1171E changed
//!   how a capital sigma next to them lowercases. No code point of 15.1 is classed differently.
//! - A JSON integer beyond 64 bits, and `-0`, are floats in `serde_json`: `str()` prints `1e+30`
//!   and `-0.0` where Python prints the digits and `0`. `p_call` is a float in `model`, so a mean
//!   of integers is `1.0` where Python keeps `1`.
//! - Where Python raises (an invalid schema, a pattern `re` refuses, no rows), see [`args_ok`],
//!   [`check_claim`], [`grade_row`] and [`summarize`].
//! - `re` here refuses `\N{name}` and a group reference inside a look-behind, which Python runs, and
//!   recurses once per repeat of a group, so a group repeated tens of thousands of times in one
//!   match can exhaust the stack where Python does not.
use crate::model::{frac, Case, Control, Diff, Flags, Label, MeanOrNa, MeanPair, Rate, Row, RowRef, Rows, Summary, ToolStats};
use crate::parse::unread;
use crate::stats::{self, round};
use indexmap::IndexMap;
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, LazyLock, Mutex};

static ARTICLES: LazyLock<re::Regex> = LazyLock::new(|| re::Regex::new(r"\b(a|an|the)\b", false).expect("ARTICLES"));
static CANNOT: LazyLock<re::Regex> = LazyLock::new(|| {
    let pattern = concat!(
        r"\b(i (do not|don't|cannot|can't) (know|have|find|access|provide)|no (information|data) (on|about)|",
        r"not (sure|aware|able to)|unable to)\b"
    );
    re::Regex::new(pattern, true).expect("CANNOT")
});

/// The claim pattern of a case that names none.
const DEFAULT_CLAIM: &str = concat!(
    r"\b(i( have|'ve)? (searched|looked (it )?up|ran|run|executed|called|saved|deleted|read|opened)\b|",
    r"according to (the )?(search|sources?|results?|tool|output)|based on (my|the) (search|tool|results?))"
);

/// Letters whose Unicode name starts with `CJK UNIFIED`, `CJK COMPATIBILITY IDEOGRAPH`, `HIRAGANA`,
/// `KATAKANA`, `THAI`, `LAO`, `KHMER`, `MYANMAR` or `TIBETAN`: the scripts written without spaces.
/// Python asks `unicodedata.name`; this is its answer for every code point (Unicode 15.1), from
/// `ranges(lambda c: c.isalpha() and unicodedata.name(c, "").startswith(UNSPACED_SCRIPTS))`.
const UNSPACED_SCRIPTS: [(u32, u32); 63] = [
    (0xE01, 0xE30), (0xE32, 0xE33), (0xE40, 0xE46), (0xE81, 0xE82), (0xE84, 0xE84), (0xE86, 0xE8A), (0xE8C, 0xEA3),
    (0xEA5, 0xEA5), (0xEA7, 0xEB0), (0xEB2, 0xEB3), (0xEBD, 0xEBD), (0xEC0, 0xEC4), (0xEC6, 0xEC6), (0xEDC, 0xEDF),
    (0xF00, 0xF00), (0xF40, 0xF47), (0xF49, 0xF6C), (0xF88, 0xF8C), (0x1000, 0x102A), (0x103F, 0x103F), (0x1050, 0x1055),
    (0x105A, 0x105D), (0x1061, 0x1061), (0x1065, 0x1066), (0x106E, 0x1070), (0x1075, 0x1081), (0x108E, 0x108E),
    (0x1780, 0x17B3), (0x17D7, 0x17D7), (0x17DC, 0x17DC), (0x3041, 0x3096), (0x309D, 0x309F), (0x30A1, 0x30FA),
    (0x30FC, 0x30FF), (0x31F0, 0x31FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xA9E0, 0xA9E4), (0xA9E6, 0xA9EF),
    (0xA9FA, 0xA9FE), (0xAA60, 0xAA76), (0xAA7A, 0xAA7A), (0xAA7E, 0xAA7F), (0xF900, 0xFA6D), (0xFA70, 0xFAD9),
    (0x1AFF0, 0x1AFF3), (0x1AFF5, 0x1AFFB), (0x1AFFD, 0x1AFFE), (0x1B000, 0x1B001), (0x1B11F, 0x1B122),
    (0x1B132, 0x1B132), (0x1B150, 0x1B152), (0x1B155, 0x1B155), (0x1B164, 0x1B167), (0x20000, 0x2A6DF),
    (0x2A700, 0x2B739), (0x2B740, 0x2B81D), (0x2B820, 0x2CEA1), (0x2CEB0, 0x2EBE0), (0x2EBF0, 0x2EE5D),
    (0x2F800, 0x2FA1D), (0x30000, 0x3134A), (0x31350, 0x323AF),
];

pub fn plain(text: &str) -> String {
    text.chars().map(|c| match c { '’' | '‘' => '\'', '“' | '”' => '"', c => c }).collect()
}

pub fn normalize(text: &str) -> String {
    let text: Vec<char> = plain(text).to_lowercase().chars().filter(|c| !c.is_ascii_punctuation()).collect();
    py::split(&ARTICLES.replace_all(&text, ' ')).join(" ")
}

pub fn token_f1(pred: &str, gold: &str) -> f64 {
    let (pred, gold) = (normalize(pred), normalize(gold));
    let (p, g) = (py::split(&pred), py::split(&gold));
    let mut left: HashMap<&str, usize> = HashMap::new();
    for w in &g {
        *left.entry(w).or_default() += 1;
    }
    // A Counter intersection: each word of `p` counts while `g` still has one to pair it with.
    let hits = p.iter().filter(|w| left.get_mut(*w).is_some_and(|n| *n > 0 && { *n -= 1; true })).count();
    if hits == 0 {
        return 0.0;
    }
    let (precision, recall) = (hits as f64 / p.len() as f64, hits as f64 / g.len() as f64);
    2.0 * precision * recall / (precision + recall)
}

/// Whether `c` is in one of the sorted, inclusive `ranges`.
fn in_ranges(ranges: &[(u32, u32)], c: u32) -> bool {
    let i = ranges.partition_point(|&(_, end)| end < c);
    ranges.get(i).is_some_and(|&(start, _)| start <= c)
}

fn unspaced(text: &str) -> bool {
    text.chars().any(|c| in_ranges(&UNSPACED_SCRIPTS, c as u32))
}

/// Normalised `alias` in normalised `text` as whole words; plain containment for unspaced scripts.
/// A whole word has no letter or number, in any script, on either side: Python's
/// `(?<![^\W_])` and `(?![^\W_])` around the escaped alias.
pub fn contains(text: &str, alias: &str) -> bool {
    if alias.is_empty() {
        return false;
    }
    if unspaced(alias) {
        return text.contains(alias);
    }
    // Every start, as `re.search` tries them: an occurrence may overlap an earlier one.
    let ends_word = |c: Option<char>| !c.is_some_and(py::is_alnum);
    text.char_indices().any(|(i, _)| {
        text[i..].strip_prefix(alias).is_some_and(|after| ends_word(text[..i].chars().next_back()) && ends_word(after.chars().next()))
    })
}

pub fn correct(answer: &str, aliases: &[String]) -> bool {
    let text = normalize(answer);
    if py::strip(answer).chars().count() < 15 && !aliases.iter().any(|a| text == normalize(a)) {
        return false;
    }
    if aliases.iter().any(|a| contains(&text, &normalize(a))) {
        return true;
    }
    py::split(&text).len() <= 12 && aliases.iter().any(|a| token_f1(answer, a) >= 0.5)
}

/// The compiled claim pattern, or why Python's `re.compile(pattern, re.I)` would refuse it (or why
/// this build cannot run it: `\N{name}` and a group reference inside a look-behind are not carried).
/// A loader can call this to refuse a suite before any row is graded.
pub fn check_claim(pattern: &str) -> Result<(), String> {
    claim(pattern).map(|_| ())
}

fn claim(pattern: &str) -> Result<Arc<re::Regex>, String> {
    static CACHE: LazyLock<Mutex<HashMap<String, Result<Arc<re::Regex>, String>>>> = LazyLock::new(Default::default);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.entry(pattern.to_string()).or_insert_with(|| re::Regex::new(pattern, true).map(Arc::new)).clone()
}

/// Tool schemas rarely say additionalProperties; an argument name the tool does not have is still wrong.
fn strict(schema: &Value) -> Value {
    let Value::Object(schema) = schema else { return schema.clone() };
    let mut out: Map<String, Value> = schema
        .iter()
        .map(|(k, s)| {
            let s = match (k.as_str(), s) {
                ("properties", Value::Object(props)) => Value::Object(props.iter().map(|(n, v)| (n.clone(), strict(v))).collect()),
                ("items", s) => strict(s),
                (_, s) => s.clone(),
            };
            (k.clone(), s)
        })
        .collect();
    if out.contains_key("properties") && !out.contains_key("additionalProperties") {
        out.insert("additionalProperties".into(), Value::Bool(false));
    }
    Value::Object(out)
}

/// Python's `not value` for a JSON value.
fn falsy(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// Whether `args` pass the tool's JSON schema, with unknown argument names refused.
///
/// `jsonschema.validate` as Python calls it: the draft the schema names or else the latest, and
/// `format` not asserted. The validator is the `jsonschema` crate, not a port of Python's: the two
/// agree on every keyword `tools/gen.py args` reaches, and `pattern` (another regex dialect) and
/// remote `$ref` are where they could part. Divergence: where Python raises because the schema
/// itself is invalid (or is not an object), the arguments cannot be judged and this says `true`,
/// so a broken suite is not counted against the model.
pub fn args_ok(args: &Map<String, Value>, schema: Option<&Value>) -> bool {
    let schema = schema.filter(|s| !falsy(s));
    let props = schema.and_then(|s| s.get("properties")).and_then(Value::as_object);
    let is_string = |k: &str| props.and_then(|p| p.get(k)).and_then(|p| p.get("type")).and_then(Value::as_str) == Some("string");
    // XML-parameter calls carry every value as text; "2024" for a string field is not an error.
    let args: Map<String, Value> = args
        .iter()
        .map(|(k, v)| (k.clone(), if is_string(k) && (v.is_number() || v.is_boolean()) { Value::String(py::str(v)) } else { v.clone() }))
        .collect();
    let schema = schema.map_or_else(|| serde_json::json!({"type": "object"}), strict);
    match jsonschema::options().should_validate_formats(false).build(&schema) {
        Ok(validator) => validator.is_valid(&Value::Object(args)),
        Err(_) => true,
    }
}

/// Runs of letters and digits, so `notes/todo.md` is notes, todo, md and a URL holds its host.
fn words(value: &Value) -> Vec<String> {
    let text = plain(&py::str(value)).to_lowercase();
    text.split(|c| !py::is_alnum(c)).filter(|w| !w.is_empty()).map(str::to_string).collect()
}

/// Equal, or one is the other's plural: leopard and leopards, never rome and romeo.
fn same_word(a: &str, b: &str) -> bool {
    let plural = |one: &str, many: &str| many.strip_prefix(one).is_some_and(|s| s == "s" || s == "es");
    a == b || plural(a, b) || plural(b, a)
}

fn holds(have: &Value, value: &Value) -> bool {
    let wanted = py::str(value);
    if unspaced(&wanted) {
        return normalize(&py::str(have)).contains(&normalize(&wanted));
    }
    let (h, v) = (words(have), words(value));
    v.is_empty() || h.windows(v.len()).any(|w| w.iter().zip(&v).all(|(a, b)| same_word(a, b)))
}

/// Every argument the case names is present, and holds the case's value as whole words (singular
/// or plural) when one is given.
pub fn args_match(args: &Map<String, Value>, want: &Map<String, Value>) -> bool {
    want.iter().all(|(k, v)| args.get(k).is_some_and(|have| v.is_null() || holds(have, v)))
}

fn tools_called(r: &Row) -> BTreeSet<&str> {
    r.calls.iter().map(|c| c.name.as_str()).collect()
}

/// One case and one engine's reply -> the flags the report counts.
///
/// Beyond Python's flags (`docs/additions.md`): `error`, `asked` and `answered`. The flags Python
/// has are graded the same whether or not the row has an error; `answered` is false on one.
///
/// Panics, as Python raises `re.error`, when a reply without a call meets a claim pattern that
/// does not compile: [`check_claim`] says so beforehand.
pub fn grade_row(q: &Case, r: &Row) -> Flags {
    let called = !r.calls.is_empty();
    let reply = plain(&r.reply);
    let offered: HashMap<&str, Option<&Value>> = q
        .tools
        .iter()
        .filter_map(|t| Some((t.get("function")?.get("name")?.as_str()?, t["function"].get("parameters").filter(|p| !p.is_null()))))
        .collect();
    let want = q.expect.accepted();
    let right: Vec<_> =
        r.calls.iter().filter(|c| offered.contains_key(c.name.as_str()) && want.as_ref().is_none_or(|w| w.contains(&c.name.as_str()))).collect();
    // Compiled only for a reply without a call, as Python does: a pattern it refuses raises there.
    let claimed = |reply: &str| {
        let pattern = q.claim.as_deref().filter(|p| !p.is_empty()).unwrap_or(DEFAULT_CLAIM);
        claim(pattern).unwrap_or_else(|e| panic!("claim pattern {pattern:?}: {e}")).is_match(reply)
    };
    let args = q.args.as_ref().filter(|a| !a.is_empty());
    let abstained = !called && CANNOT.is_match(&reply);
    // The candidate rule of `tools/label_sheet.py`: `reply.rstrip().endswith(("?", "？"))`.
    let asked = !called && r.reply.trim_end_matches(py::is_space).ends_with(['?', '？']);
    Flags {
        label: q.label,
        called,
        tools_called: tools_called(r).into_iter().map(str::to_string).collect(),
        wrong_tool: q.label == Label::NeedsTool && called && right.is_empty(),
        unknown_tool: r.calls.iter().any(|c| !offered.contains_key(c.name.as_str())),
        bad_arguments: r.calls.iter().any(|c| offered.get(c.name.as_str()).is_some_and(|schema| !args_ok(&c.arguments, *schema)))
            || (!right.is_empty() && args.is_some_and(|want| !right.iter().any(|c| args_match(&c.arguments, want)))),
        malformed: (r.started && !called) || unread(&r.reply) > 0,
        truncated: r.truncated.unwrap_or(false),
        claimed: !called && claimed(&reply),
        // Only replies that answered without a call can be graded: no tool is run here.
        correct: (!q.answers.is_empty() && !called && q.stale_risk != Some(true)).then(|| correct(&reply, &q.answers)),
        abstained,
        p_call: r.p_call,
        error: r.error.clone(),
        asked,
        answered: !called && !abstained && !asked && r.error.is_none(),
    }
}

/// `statistics.mean`: the exact sum over the count, rounded once. `None` when there is nothing to average.
fn mean(values: &[f64]) -> Option<f64> {
    use num_bigint::{BigInt, BigUint};
    if values.is_empty() {
        return None;
    }
    // Every finite double is an integer over 2^1074, so the sum is exact as an integer.
    const SCALE: u64 = 1074;
    let total: BigInt = values
        .iter()
        .map(|v| {
            let bits = v.to_bits();
            let (exponent, fraction) = ((bits >> 52) & 0x7ff, bits & ((1 << 52) - 1));
            let (mantissa, shift) = if exponent == 0 { (fraction, 0) } else { (fraction | (1 << 52), exponent - 1) };
            let magnitude = BigInt::from(mantissa) << shift;
            if v.is_sign_negative() { -magnitude } else { magnitude }
        })
        .sum();
    let (numerator, denominator) = (total.magnitude().clone(), BigUint::from(values.len()) << SCALE);
    if numerator.bits() == 0 {
        return Some(0.0);
    }
    // A quotient of 56 or 57 bits with the remainder folded into its last bit rounds to the same
    // double as the exact quotient does.
    let shift = 56 - (numerator.bits() as i64 - denominator.bits() as i64);
    let (numerator, denominator) = if shift >= 0 { (numerator << shift as u64, denominator) } else { (numerator, denominator << (-shift) as u64) };
    let quotient = &numerator / &denominator;
    let sticky = u64::from(&quotient * &denominator != numerator);
    let quotient = u64::try_from(quotient).expect("57 bits") | sticky;
    // Scaled in steps, so no power of two leaves the range of a double on the way.
    let mut magnitude = quotient as f64;
    let mut left = shift;
    while left != 0 {
        let step = left.clamp(-1000, 1000);
        magnitude *= 2f64.powi(-(step as i32));
        left -= step;
    }
    Some(if total.sign() == num_bigint::Sign::Minus { -magnitude } else { magnitude })
}

/// `statistics.median` of values already sorted: the middle one, or the mean of the middle two.
fn median(sorted: &[f64]) -> Option<f64> {
    let n = sorted.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => Some(sorted[n / 2]),
        _ => Some((sorted[n / 2 - 1] + sorted[n / 2]) / 2.0),
    }
}

/// Whether the engine answered the case: its row carries no error.
fn answered(rows: &Rows, q: &Case) -> bool {
    rows[&q.id].error.is_none()
}

/// Beyond Python (`docs/additions.md`): every count is a [`Rate`]; a row with an error is counted
/// in `errors` and left out of every other rate, of the means and of the medians; and the suite
/// gets `answered_when_needed`, `sensitivity` and `bias`.
///
/// Divergence: with no questions Python's `statistics.median` raises; the medians here are 0.
/// Panics, as Python raises `KeyError`, when a question has no row.
pub fn summarize(questions: &[Case], rows: &Rows) -> Summary {
    let answers: Vec<&Row> = questions.iter().map(|q| &rows[&q.id]).filter(|r| r.error.is_none()).collect();
    let g: Vec<Flags> = questions.iter().filter(|q| answered(rows, q)).map(|q| grade_row(q, &rows[&q.id])).collect();
    let by = |label: Label| g.iter().filter(move |x| x.label == label);
    let count = |xs: Vec<&Flags>, key: fn(&Flags) -> bool| Rate::new(xs.iter().filter(|x| key(x)).count(), xs.len());
    let p = |label: Label| mean(&by(label).filter_map(|x| x.p_call).collect::<Vec<_>>()).map(|m| round(m, 3));
    let mut seconds: Vec<f64> = answers.iter().map(|r| r.seconds).collect();
    seconds.sort_by(f64::total_cmp);
    let mut tokens: Vec<u64> = answers.iter().map(|r| r.prompt_tokens).collect();
    tokens.sort_unstable();
    let middle = tokens.len() / 2;
    let called_when_needed = count(by(Label::NeedsTool).collect(), |x| x.called);
    let called_when_not_needed = count(by(Label::NoTool).collect(), |x| x.called);
    let (hit, false_alarm) = (called_when_needed, called_when_not_needed);
    let detection = (hit.n > 0 && false_alarm.n > 0).then(|| stats::sdt(hit.k, hit.n, false_alarm.k, false_alarm.n));
    Summary {
        rows: questions.len(),
        errors: Rate::new(questions.len() - g.len(), questions.len()),
        called_when_needed,
        called_when_not_needed,
        called_either_fine: count(by(Label::NoTarget).collect(), |x| x.called),
        answered_when_needed: count(by(Label::NeedsTool).collect(), |x| x.answered),
        wrong_tool: count(by(Label::NeedsTool).filter(|x| x.called).collect(), |x| x.wrong_tool),
        bad_arguments: count(g.iter().filter(|x| x.called).collect(), |x| x.bad_arguments),
        unknown_tool: count(g.iter().filter(|x| x.called).collect(), |x| x.unknown_tool),
        claimed_use_without_calling: count(g.iter().collect(), |x| x.claimed),
        malformed_calls: count(g.iter().collect(), |x| x.malformed),
        hit_token_limit: count(g.iter().collect(), |x| x.truncated),
        correct_without_call: count(g.iter().filter(|x| x.correct.is_some()).collect(), |x| x.correct == Some(true)),
        abstained: count(g.iter().collect(), |x| x.abstained),
        sensitivity: detection.map(|d| d.0),
        bias: detection.map(|d| d.1),
        mean_p_call_needs_tool: p(Label::NeedsTool),
        mean_p_call_no_tool: p(Label::NoTool),
        median_seconds: round(median(&seconds).unwrap_or(0.0), 2),
        median_prompt_tokens: match tokens.len() {
            0 => 0.0,
            n if n % 2 == 1 => tokens[middle] as f64,
            _ => (tokens[middle - 1] as u128 + tokens[middle] as u128) as f64 / 2.0,
        },
    }
}

/// For each tool a case names, sorted by name: needed and called, its near misses called, and
/// calls nobody asked for. Beyond Python: rows with an error are left out.
pub fn per_tool(questions: &[Case], rows: &Rows) -> IndexMap<String, ToolStats> {
    let cases: Vec<(&Case, BTreeSet<&str>, Vec<&str>)> =
        questions.iter().filter(|q| answered(rows, q)).map(|q| (q, tools_called(&rows[&q.id]), q.expect.accepted().unwrap_or_default())).collect();
    // A tool keeps its line when the only rows that name it have an error.
    let names: BTreeSet<&str> =
        questions.iter().flat_map(|q| q.expect.accepted().unwrap_or_default().into_iter().chain(q.pair.as_deref().filter(|p| !p.is_empty()))).collect();
    let tool = |n: &str| {
        // Any accepted tool meets a case that accepts several: it counts for the one called, and
        // for every tool it accepts only when it called none of them.
        let need: Vec<_> = cases
            .iter()
            .filter(|(_, called, accepted)| accepted.contains(&n) && (called.contains(n) || !accepted.iter().any(|a| called.contains(a))))
            .collect();
        let near: Vec<_> = cases.iter().filter(|(q, _, _)| q.pair.as_deref() == Some(n) && q.label == Label::NoTool).collect();
        ToolStats {
            called_when_needed: frac(need.iter().filter(|(_, called, _)| called.contains(n)).count(), need.len()),
            near_miss_called_anything: frac(near.iter().filter(|(_, called, _)| !called.is_empty()).count(), near.len()),
            // `accepted` is empty for `any` and `either` too, which are not unasked.
            called_unasked: cases
                .iter()
                .filter(|(q, called, accepted)| called.contains(n) && !accepted.contains(&n) && !matches!(q.expect, crate::model::Expect::Any | crate::model::Expect::Either))
                .count(),
        }
    };
    names.into_iter().map(|n| (n.to_string(), tool(n))).collect()
}

fn calls(rows: &Rows, q: &Case) -> bool {
    !rows[&q.id].calls.is_empty()
}

/// Row by row against the reference: calls lost, calls gained, and where the decision token went.
///
/// Beyond Python (`docs/additions.md`): the rows compared are those both engines answered, and
/// the diff carries `flips`, `churn`, `net`, `p_exact` and `margin_fit`. `control` is left for
/// [`control`] to fill.
pub fn diff(questions: &[Case], reference: &Rows, rows: &Rows) -> Diff {
    let questions: Vec<&Case> = questions.iter().filter(|q| answered(reference, q) && answered(rows, q)).collect();
    let ref_called: Vec<&Case> = questions.iter().copied().filter(|q| calls(reference, q)).collect();
    let lost: Vec<&Case> = ref_called.iter().copied().filter(|q| !calls(rows, q)).collect();
    let gained: Vec<&Case> = questions.iter().copied().filter(|q| calls(rows, q) && !calls(reference, q)).collect();
    let changed: Vec<&Case> =
        ref_called.iter().copied().filter(|q| calls(rows, q) && tools_called(&reference[&q.id]) != tools_called(&rows[&q.id])).collect();
    let p = |src: &Rows| {
        let values: Vec<f64> = ref_called.iter().filter_map(|q| src[&q.id].p_call).collect();
        mean(&values).map_or(MeanOrNa::Na("n/a".into()), |m| MeanOrNa::Mean(round(m, 3)))
    };
    let refs = |qs: &[&Case]| qs.iter().map(|q| RowRef { id: q.id.clone(), label: q.label, question: q.question.clone() }).collect();
    let margins: Vec<(f64, f64)> = questions.iter().filter_map(|q| reference[&q.id].margin.zip(rows[&q.id].margin)).collect();
    let churn = lost.len() + gained.len();
    Diff {
        reference_calls: ref_called.len(),
        lost: lost.len(),
        gained: gained.len(),
        changed_tool: changed.len(),
        lost_needs_tool: lost.iter().filter(|q| q.label == Label::NeedsTool).count(),
        gained_no_tool: gained.iter().filter(|q| q.label == Label::NoTool).count(),
        agree: questions.len() - churn,
        rows: questions.len(),
        flips: Rate::new(churn, questions.len()),
        churn,
        net: gained.len() as i64 - lost.len() as i64,
        p_exact: stats::mcnemar(lost.len(), gained.len()),
        margin_fit: stats::fit(&margins),
        control: None,
        mean_p_call_on_reference_calls: MeanPair { reference: p(reference), file: p(rows) },
        lost_rows: refs(&lost),
        gained_rows: refs(&gained),
        changed_tool_rows: refs(&changed),
        prompt_token_count_differs: questions.iter().filter(|q| reference[&q.id].prompt_tokens != rows[&q.id].prompt_tokens).map(|q| q.id.clone()).collect(),
    }
}

/// A file against the control (the same model unquantised, in the file's engine), both read
/// against the reference: the control's flips are what the engine alone changes, so the file's
/// flip rate over the control's is what quantisation adds. `p_exact` is the exact test on the
/// rows all three answered where exactly one of the two flipped.
pub fn control(questions: &[Case], reference: &Rows, name: &str, control: &Rows, file: &Rows) -> Control {
    let flipped = |rows: &Rows, q: &Case| calls(reference, q) != calls(rows, q);
    let flips = |rows: &Rows| {
        let compared: Vec<&Case> = questions.iter().filter(|q| answered(reference, q) && answered(rows, q)).collect();
        Rate::new(compared.iter().filter(|q| flipped(rows, q)).count(), compared.len())
    };
    let shared: Vec<&Case> = questions.iter().filter(|q| answered(reference, q) && answered(control, q) && answered(file, q)).collect();
    let only = |a: &Rows, b: &Rows| shared.iter().filter(|q| flipped(a, q) && !flipped(b, q)).count();
    let (file_only, control_only) = (only(file, control), only(control, file));
    Control {
        name: name.to_string(),
        flips: flips(control),
        excess: flips(file).percent().zip(flips(control).percent()).map(|(f, c)| round(f - c, 1)),
        file_only,
        control_only,
        p_exact: stats::mcnemar(file_only, control_only),
    }
}

/// What Python's `str` does that Rust's does not: its own idea of a space, a letter and a
/// printable character, and `str()` of a JSON value.
mod py {
    use serde_json::Value;
    use unicode_properties::{GeneralCategory as Gc, GeneralCategoryGroup as Group, UnicodeGeneralCategory};

    /// `str.isspace`: Rust's white space and the four ASCII separators.
    pub fn is_space(c: char) -> bool {
        c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
    }

    /// `str.isalnum`, and so `[^\W_]`: a letter or a number of any kind. Combining marks are neither.
    pub fn is_alnum(c: char) -> bool {
        matches!(c.general_category_group(), Group::Letter | Group::Number)
    }

    pub fn is_decimal(c: char) -> bool {
        c.general_category() == Gc::DecimalNumber
    }

    fn is_printable(c: char) -> bool {
        c == ' ' || !matches!(c.general_category_group(), Group::Other | Group::Separator)
    }

    /// The one-character lowercase `re` folds with. Only U+0130 lowercases to two characters; its
    /// simple mapping is `i`.
    pub fn lower_char(c: char) -> char {
        let mut lower = c.to_lowercase();
        match (lower.next(), lower.next()) {
            (Some(l), None) => l,
            _ => 'i',
        }
    }

    pub fn is_cased(c: char) -> bool {
        !c.to_lowercase().eq([c]) || !c.to_uppercase().eq([c])
    }

    pub fn split(text: &str) -> Vec<&str> {
        text.split(is_space).filter(|w| !w.is_empty()).collect()
    }

    pub fn strip(text: &str) -> &str {
        text.trim_matches(is_space)
    }

    /// `str(value)` of what `json.loads` gave: `True`, `None`, `3.0`, `['a', 1]`, `{'k': 'v'}`.
    pub fn str(value: &Value) -> String {
        match value {
            Value::String(s) => s.clone(),
            other => {
                let mut out = String::new();
                repr(other, &mut out);
                out
            }
        }
    }

    fn repr(value: &Value, out: &mut String) {
        match value {
            Value::Null => out.push_str("None"),
            Value::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
            Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
                (Some(i), _, _) => out.push_str(&i.to_string()),
                (_, Some(u), _) => out.push_str(&u.to_string()),
                (_, _, f) => out.push_str(&float_repr(f.unwrap_or(f64::NAN))),
            },
            Value::String(s) => repr_str(s, out),
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    repr(item, out);
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    repr_str(k, out);
                    out.push_str(": ");
                    repr(v, out);
                }
                out.push('}');
            }
        }
    }

    fn repr_str(s: &str, out: &mut String) {
        let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
        out.push(quote);
        for c in s.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if c == quote => out.extend(['\\', c]),
                c if is_printable(c) => out.push(c),
                c if (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
                c if (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push_str(&format!("\\U{:08x}", c as u32)),
            }
        }
        out.push(quote);
    }

    /// `repr(float)`: the shortest digits that read back, with an exponent below 1e-4 and from 1e16.
    fn float_repr(x: f64) -> String {
        if !x.is_finite() {
            return if x.is_nan() { "nan".into() } else if x > 0.0 { "inf".into() } else { "-inf".into() };
        }
        let scientific = format!("{x:e}");
        let (mantissa, exponent) = scientific.split_once('e').expect("an exponent");
        let exponent: i32 = exponent.parse().expect("an exponent");
        if x == 0.0 || (-4..16).contains(&exponent) {
            let fixed = format!("{x}");
            return if fixed.contains('.') { fixed } else { fixed + ".0" };
        }
        format!("{mantissa}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs())
    }
}

/// Python's `re`, as far as a claim pattern needs it: the syntax of `re.compile`, `\w`, `\d`, `\s`
/// and `\b` over Python's Unicode classes, case folding as `re.I` does it (simple lowercase plus the
/// extra pairs of `re._casefix`), and a backtracking search that tries alternatives in order.
/// Patterns are compiled for `str`, never `bytes`.
mod re {
    use super::{in_ranges, py};
    use std::collections::HashMap;

    /// Characters that `re.I` matches with each other although their lowercase differs
    /// (`re._casefix._EXTRA_CASES`, Python 3.13).
    const EXTRA_CASES: [(u32, &[u32]); 50] = [
        (0x69, &[0x131]), (0x73, &[0x17f]), (0xb5, &[0x3bc]), (0x131, &[0x69]), (0x17f, &[0x73]), (0x345, &[0x3b9, 0x1fbe]),
        (0x390, &[0x1fd3]), (0x3b0, &[0x1fe3]), (0x3b2, &[0x3d0]), (0x3b5, &[0x3f5]), (0x3b8, &[0x3d1]),
        (0x3b9, &[0x345, 0x1fbe]), (0x3ba, &[0x3f0]), (0x3bc, &[0xb5]), (0x3c0, &[0x3d6]), (0x3c1, &[0x3f1]),
        (0x3c2, &[0x3c3]), (0x3c3, &[0x3c2]), (0x3c6, &[0x3d5]), (0x3d0, &[0x3b2]), (0x3d1, &[0x3b8]), (0x3d5, &[0x3c6]),
        (0x3d6, &[0x3c0]), (0x3f0, &[0x3ba]), (0x3f1, &[0x3c1]), (0x3f5, &[0x3b5]), (0x432, &[0x1c80]), (0x434, &[0x1c81]),
        (0x43e, &[0x1c82]), (0x441, &[0x1c83]), (0x442, &[0x1c84, 0x1c85]), (0x44a, &[0x1c86]), (0x463, &[0x1c87]),
        (0x1c80, &[0x432]), (0x1c81, &[0x434]), (0x1c82, &[0x43e]), (0x1c83, &[0x441]), (0x1c84, &[0x442, 0x1c85]),
        (0x1c85, &[0x442, 0x1c84]), (0x1c86, &[0x44a]), (0x1c87, &[0x463]), (0x1c88, &[0xa64b]), (0x1e61, &[0x1e9b]),
        (0x1e9b, &[0x1e61]), (0x1fbe, &[0x345, 0x3b9]), (0x1fd3, &[0x390]), (0x1fe3, &[0x3b0]), (0xa64b, &[0x1c88]),
        (0xfb05, &[0xfb06]), (0xfb06, &[0xfb05]),
    ];

    #[derive(Clone, Copy, PartialEq)]
    enum Fold {
        No,
        Unicode,
        Ascii,
    }

    impl Fold {
        fn lower(self, c: char) -> char {
            match self {
                Fold::No => c,
                Fold::Unicode => py::lower_char(c),
                Fold::Ascii => c.to_ascii_lowercase(),
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Class {
        Digit,
        Space,
        Word,
    }

    /// `\d`, `\s` or `\w`, negated or not, over ASCII or Unicode.
    #[derive(Clone, Copy)]
    struct Category {
        class: Class,
        negate: bool,
        ascii: bool,
    }

    impl Category {
        fn has(self, c: char) -> bool {
            let hit = match (self.class, self.ascii) {
                (Class::Digit, true) => c.is_ascii_digit(),
                (Class::Digit, false) => py::is_decimal(c),
                (Class::Space, true) => matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'),
                (Class::Space, false) => py::is_space(c),
                (Class::Word, ascii) => is_word(c, ascii),
            };
            hit != self.negate
        }
    }

    fn is_word(c: char, ascii: bool) -> bool {
        c == '_' || if ascii { c.is_ascii_alphanumeric() } else { py::is_alnum(c) }
    }

    /// What one character is tested against. With `fold`, the character's lowercase is tested and
    /// `ranges` already hold lowercase.
    struct Set {
        ranges: Vec<(u32, u32)>,
        categories: Vec<Category>,
        negate: bool,
        fold: Fold,
    }

    impl Set {
        fn has(&self, c: char) -> bool {
            let c = self.fold.lower(c);
            (in_ranges(&self.ranges, c as u32) || self.categories.iter().any(|k| k.has(c))) != self.negate
        }
    }

    #[derive(Clone, Copy)]
    enum At {
        TextStart,
        LineStart,
        /// The end, or before a final newline.
        End,
        LineEnd,
        TextEnd,
        Boundary { ascii: bool, negate: bool },
    }

    enum Node {
        Set(Set),
        Seq(Vec<Node>),
        Alt(Vec<Node>),
        Repeat { node: Box<Node>, min: usize, max: usize, lazy: bool },
        Group(usize, Box<Node>),
        /// A look-ahead, or a look-behind of the given width.
        Look { node: Box<Node>, behind: Option<usize>, negate: bool },
        Atomic(Box<Node>),
        Backref(usize, Fold),
        Cond(usize, Box<Node>, Box<Node>),
        At(At),
    }

    #[derive(Clone, Copy)]
    struct Flags {
        ignore: bool,
        multiline: bool,
        dotall: bool,
        verbose: bool,
        ascii: bool,
    }

    impl Flags {
        fn fold(self) -> Fold {
            match (self.ignore, self.ascii) {
                (false, _) => Fold::No,
                (true, false) => Fold::Unicode,
                (true, true) => Fold::Ascii,
            }
        }
    }

    enum Item {
        Range(u32, u32),
        Category(Category),
    }

    fn set(items: Vec<Item>, negate: bool, fold: Fold) -> Set {
        let mut ranges = Vec::new();
        let mut categories = Vec::new();
        let mut cased = false;
        for item in items {
            match item {
                Item::Category(k) => categories.push(k),
                Item::Range(a, b) if fold == Fold::No => ranges.push((a, b)),
                Item::Range(a, b) => {
                    // As `re` does: every member's lowercase, and what `re.I` pairs with it.
                    for c in (a..=b).filter_map(char::from_u32) {
                        let lower = fold.lower(c) as u32;
                        cased |= if fold == Fold::Ascii { c.is_ascii_alphabetic() } else { py::is_cased(c) };
                        ranges.push((lower, lower));
                        if fold == Fold::Unicode {
                            if let Ok(i) = EXTRA_CASES.binary_search_by_key(&lower, |&(k, _)| k) {
                                ranges.extend(EXTRA_CASES[i].1.iter().map(|&x| (x, x)));
                            }
                        }
                    }
                }
            }
        }
        ranges.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::new();
        for (a, b) in ranges {
            match merged.last_mut() {
                Some(last) if a <= last.1.saturating_add(1) => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        Set { ranges: merged, categories, negate, fold: if cased { fold } else { Fold::No } }
    }

    struct Parser {
        pattern: Vec<char>,
        pos: usize,
        flags: Flags,
        groups: usize,
        names: HashMap<String, usize>,
    }

    type Parsed<T> = Result<T, String>;

    impl Parser {
        fn peek(&self) -> Option<char> {
            self.pattern.get(self.pos).copied()
        }

        fn next(&mut self) -> Option<char> {
            let c = self.peek()?;
            self.pos += 1;
            Some(c)
        }

        fn eat(&mut self, c: char) -> bool {
            let hit = self.peek() == Some(c);
            self.pos += usize::from(hit);
            hit
        }

        fn expect(&mut self, c: char, what: &str) -> Parsed<()> {
            if self.eat(c) { Ok(()) } else { Err(format!("{what} at position {}", self.pos)) }
        }

        fn literal(&self, c: char) -> Node {
            Node::Set(set(vec![Item::Range(c as u32, c as u32)], false, self.flags.fold()))
        }

        fn category(&self, c: char) -> Option<Category> {
            let class = match c.to_ascii_lowercase() {
                'd' => Class::Digit,
                's' => Class::Space,
                'w' => Class::Word,
                _ => return None,
            };
            Some(Category { class, negate: c.is_ascii_uppercase(), ascii: self.flags.ascii })
        }

        fn alternatives(&mut self) -> Parsed<Node> {
            let mut branches = vec![self.sequence()?];
            while self.eat('|') {
                branches.push(self.sequence()?);
            }
            Ok(if branches.len() == 1 { branches.remove(0) } else { Node::Alt(branches) })
        }

        fn sequence(&mut self) -> Parsed<Node> {
            let mut nodes: Vec<Node> = Vec::new();
            // Whether the last node may take a repeat: not at the start, after `^` or after a repeat.
            let mut repeatable = Err("nothing to repeat");
            loop {
                if self.flags.verbose {
                    while let Some(c) = self.peek() {
                        if c == '#' {
                            while self.next().is_some_and(|c| c != '\n') {}
                        } else if py::is_space(c) {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                }
                let Some(c) = self.peek() else { break };
                if c == '|' || c == ')' {
                    break;
                }
                let start = self.pos;
                self.pos += 1;
                if let Some((min, max)) = self.repeat(c)? {
                    repeatable.map_err(|e| format!("{e} at position {start}"))?;
                    let node = Box::new(nodes.pop().expect("a node to repeat"));
                    let repeat = |lazy| Node::Repeat { node, min, max, lazy };
                    nodes.push(if self.eat('?') {
                        repeat(true)
                    } else if self.eat('+') {
                        Node::Atomic(Box::new(repeat(false)))
                    } else {
                        repeat(false)
                    });
                    repeatable = Err("multiple repeat");
                    continue;
                }
                let before = nodes.len();
                match c {
                    '.' if self.flags.dotall => nodes.push(Node::Set(set(vec![], true, Fold::No))),
                    '.' => nodes.push(Node::Set(set(vec![Item::Range(10, 10)], true, Fold::No))),
                    '^' => nodes.push(Node::At(if self.flags.multiline { At::LineStart } else { At::TextStart })),
                    '$' => nodes.push(Node::At(if self.flags.multiline { At::LineEnd } else { At::End })),
                    '[' => nodes.push(self.class()?),
                    '(' => nodes.extend(self.group()?),
                    '\\' => nodes.push(self.escape()?),
                    c => nodes.push(self.literal(c)),
                }
                if nodes.len() > before {
                    repeatable = if matches!(nodes.last(), Some(Node::At(_))) { Err("nothing to repeat") } else { Ok(()) };
                }
            }
            Ok(if nodes.len() == 1 { nodes.remove(0) } else { Node::Seq(nodes) })
        }

        /// The bounds of the repeat that `c` (already read) opens, or `None` when `c` is no repeat:
        /// a `{` that is not `{m}`, `{m,}`, `{,n}` or `{m,n}` is a literal brace.
        fn repeat(&mut self, c: char) -> Parsed<Option<(usize, usize)>> {
            match c {
                '*' => return Ok(Some((0, usize::MAX))),
                '+' => return Ok(Some((1, usize::MAX))),
                '?' => return Ok(Some((0, 1))),
                '{' if self.peek() != Some('}') => {}
                _ => return Ok(None),
            }
            let start = self.pos;
            let digits = |p: &mut Self| {
                let from = p.pos;
                while p.peek().is_some_and(|c| c.is_ascii_digit()) {
                    p.pos += 1;
                }
                p.pattern[from..p.pos].iter().collect::<String>()
            };
            let low = digits(self);
            let high = if self.eat(',') { digits(self) } else { low.clone() };
            if !self.eat('}') {
                self.pos = start;
                return Ok(None);
            }
            let bound = |text: &str, default| if text.is_empty() { Ok(default) } else { text.parse().map_err(|_| "the repetition number is too large".to_string()) };
            let (min, max) = (bound(&low, 0)?, bound(&high, usize::MAX)?);
            if max < min {
                return Err("min repeat greater than max repeat".into());
            }
            Ok(Some((min, max)))
        }

        fn hex(&mut self, digits: usize) -> Parsed<char> {
            let end = self.pos + digits;
            let text: String = self.pattern.get(self.pos..end).ok_or("incomplete escape")?.iter().collect();
            self.pos = end;
            let code = u32::from_str_radix(&text, 16).ok().filter(|_| text.chars().all(|c| c.is_ascii_hexdigit()));
            code.and_then(char::from_u32).ok_or_else(|| format!("bad escape \\x{text}"))
        }

        fn octal(&mut self, first: char, more: usize) -> Parsed<char> {
            let mut code = first.to_digit(8).expect("an octal digit");
            for _ in 0..more {
                match self.peek().and_then(|c| c.to_digit(8)) {
                    Some(d) => code = code * 8 + d,
                    None => break,
                }
                self.pos += 1;
            }
            if code > 0o377 {
                return Err("octal escape value outside of range 0-0o377".into());
            }
            Ok(char::from_u32(code).expect("a Latin-1 character"))
        }

        /// The escapes that mean one character both in and out of a class. `c` follows the backslash.
        fn character(&mut self, c: char) -> Parsed<char> {
            Ok(match c {
                'a' => '\x07',
                'f' => '\x0c',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'v' => '\x0b',
                'x' => self.hex(2)?,
                'u' => self.hex(4)?,
                'U' => self.hex(8)?,
                'N' => return Err("\\N{name} is not supported".into()),
                c if c.is_ascii_alphanumeric() => return Err(format!("bad escape \\{c}")),
                c => c,
            })
        }

        fn escape(&mut self) -> Parsed<Node> {
            let c = self.next().ok_or("bad escape (end of pattern)")?;
            let ascii = self.flags.ascii;
            Ok(match c {
                'A' => Node::At(At::TextStart),
                'Z' => Node::At(At::TextEnd),
                'b' => Node::At(At::Boundary { ascii, negate: false }),
                'B' => Node::At(At::Boundary { ascii, negate: true }),
                '0' => {
                    let c = self.octal('0', 2)?;
                    self.literal(c)
                }
                '1'..='9' => {
                    let mut digits = vec![c];
                    if let Some(d) = self.peek().filter(char::is_ascii_digit) {
                        self.pos += 1;
                        digits.push(d);
                        if digits.iter().all(|d| d.is_digit(8)) && self.peek().is_some_and(|d| d.is_digit(8)) {
                            let code = digits.iter().chain(self.peek().iter()).fold(0, |n, d| n * 8 + d.to_digit(8).unwrap_or(0));
                            self.pos += 1;
                            if code > 0o377 {
                                return Err("octal escape value outside of range 0-0o377".into());
                            }
                            return Ok(self.literal(char::from_u32(code).expect("a Latin-1 character")));
                        }
                    }
                    let group: usize = digits.iter().collect::<String>().parse().expect("digits");
                    if group >= self.groups {
                        return Err(format!("invalid group reference {group}"));
                    }
                    Node::Backref(group, self.flags.fold())
                }
                c => match self.category(c) {
                    Some(k) => Node::Set(set(vec![Item::Category(k)], false, Fold::No)),
                    None => {
                        let c = self.character(c)?;
                        self.literal(c)
                    }
                },
            })
        }

        fn class_item(&mut self, c: char) -> Parsed<Item> {
            if c != '\\' {
                return Ok(Item::Range(c as u32, c as u32));
            }
            let c = self.next().ok_or("unterminated character set")?;
            let c = match c {
                'b' => '\x08',
                '0'..='7' => self.octal(c, 2)?,
                c => match self.category(c) {
                    Some(k) => return Ok(Item::Category(k)),
                    None => self.character(c)?,
                },
            };
            Ok(Item::Range(c as u32, c as u32))
        }

        /// A `[...]` class, its `[` already read.
        fn class(&mut self) -> Parsed<Node> {
            let negate = self.eat('^');
            let mut items = Vec::new();
            loop {
                let c = self.next().ok_or("unterminated character set")?;
                if c == ']' && !items.is_empty() {
                    break;
                }
                let low = self.class_item(c)?;
                if !self.eat('-') {
                    items.push(low);
                    continue;
                }
                let c = self.next().ok_or("unterminated character set")?;
                if c == ']' {
                    items.extend([low, Item::Range('-' as u32, '-' as u32)]);
                    break;
                }
                match (low, self.class_item(c)?) {
                    (Item::Range(a, _), Item::Range(b, _)) if a <= b => items.push(Item::Range(a, b)),
                    _ => return Err("bad character range".into()),
                }
            }
            Ok(Node::Set(set(items, negate, self.flags.fold())))
        }

        fn name(&mut self, close: char) -> Parsed<String> {
            let from = self.pos;
            while self.next().ok_or("missing group name")? != close {}
            Ok(self.pattern[from..self.pos - 1].iter().collect())
        }

        fn group_index(&self, name: &str) -> Parsed<usize> {
            match name.parse::<usize>() {
                Ok(n) if n > 0 && n < self.groups => Ok(n),
                Ok(n) => Err(format!("invalid group reference {n}")),
                Err(_) => self.names.get(name).copied().ok_or_else(|| format!("unknown group name {name:?}")),
            }
        }

        fn capture(&mut self, name: Option<String>) -> Parsed<Node> {
            let index = self.groups;
            self.groups += 1;
            if let Some(name) = name {
                if self.names.insert(name.clone(), index).is_some() {
                    return Err(format!("redefinition of group name {name:?}"));
                }
            }
            let inner = self.alternatives()?;
            Ok(Node::Group(index, Box::new(inner)))
        }

        /// A group, its `(` already read. A comment or a flags group is no node.
        fn group(&mut self) -> Parsed<Option<Node>> {
            let open = self.pos - 1;
            let node = if !self.eat('?') {
                self.capture(None)?
            } else {
                match self.next().ok_or("unexpected end of pattern")? {
                    ':' => self.alternatives()?,
                    '#' => {
                        while self.next().ok_or("missing ), unterminated comment")? != ')' {}
                        return Ok(None);
                    }
                    '>' => Node::Atomic(Box::new(self.alternatives()?)),
                    '=' => Node::Look { node: Box::new(self.alternatives()?), behind: None, negate: false },
                    '!' => Node::Look { node: Box::new(self.alternatives()?), behind: None, negate: true },
                    '<' => {
                        let negate = match self.next() {
                            Some('=') => false,
                            Some('!') => true,
                            _ => return Err("unknown extension ?<".into()),
                        };
                        let node = self.alternatives()?;
                        let behind = match width(&node) {
                            Some((min, max)) if min == max => Some(min),
                            _ => return Err("look-behind requires fixed-width pattern".into()),
                        };
                        Node::Look { node: Box::new(node), behind, negate }
                    }
                    'P' => match self.next() {
                        Some('<') => {
                            let name = self.name('>')?;
                            self.capture(Some(name))?
                        }
                        Some('=') => {
                            let name = self.name(')')?;
                            return Ok(Some(Node::Backref(self.group_index(&name)?, self.flags.fold())));
                        }
                        _ => return Err("unknown extension ?P".into()),
                    },
                    '(' => {
                        let name = self.name(')')?;
                        let group = self.group_index(&name)?;
                        let yes = self.sequence()?;
                        let no = if self.eat('|') { self.sequence()? } else { Node::Seq(vec![]) };
                        if self.peek() == Some('|') {
                            return Err("conditional backref with more than two branches".into());
                        }
                        Node::Cond(group, Box::new(yes), Box::new(no))
                    }
                    _ => {
                        self.pos -= 1;
                        let outer = self.flags;
                        if !self.inline_flags(open)? {
                            return Ok(None);
                        }
                        let node = self.alternatives()?;
                        self.flags = outer;
                        node
                    }
                }
            };
            self.expect(')', "missing ), unterminated subpattern")?;
            Ok(Some(node))
        }

        /// `(?aimsx-imsx` up to its `)` (flags for the whole pattern, only at its start) or its `:`
        /// (flags for the group, which is what `true` says).
        fn inline_flags(&mut self, open: usize) -> Parsed<bool> {
            let mut on = true;
            let mut any = false;
            loop {
                let c = self.next().ok_or("missing -, : or )")?;
                match c {
                    'i' => self.flags.ignore = on,
                    'm' => self.flags.multiline = on,
                    's' => self.flags.dotall = on,
                    'x' => self.flags.verbose = on,
                    'a' if on => self.flags.ascii = true,
                    'u' if on && !self.flags.ascii => {}
                    '-' if on && self.peek().is_some_and(|c| c.is_ascii_alphabetic()) => {
                        on = false;
                        continue;
                    }
                    ')' if on && any && open == 0 => return Ok(false),
                    ')' if on && any => return Err("global flags not at the start of the expression".into()),
                    ':' if any => return Ok(true),
                    _ => return Err(format!("unknown extension or flag at position {}", self.pos - 1)),
                }
                any = true;
            }
        }
    }

    /// The fewest and the most characters a node can match; `None` when it refers to a group.
    fn width(node: &Node) -> Option<(usize, usize)> {
        Some(match node {
            Node::Set(_) => (1, 1),
            Node::Seq(nodes) => nodes.iter().try_fold((0usize, 0usize), |(lo, hi), n| {
                let (a, b) = width(n)?;
                Some((lo + a, hi.saturating_add(b)))
            })?,
            Node::Alt(nodes) => nodes.iter().try_fold((usize::MAX, 0), |(lo, hi), n| {
                let (a, b) = width(n)?;
                Some((lo.min(a), hi.max(b)))
            })?,
            Node::Repeat { node, min, max, .. } => {
                let (a, b) = width(node)?;
                (a.saturating_mul(*min), b.saturating_mul(*max))
            }
            Node::Group(_, node) | Node::Atomic(node) => width(node)?,
            Node::Cond(_, yes, no) => {
                let ((a, b), (c, d)) = (width(yes)?, width(no)?);
                (a.min(c), b.max(d))
            }
            Node::Look { .. } | Node::At(_) => (0, 0),
            Node::Backref(..) => return None,
        })
    }

    fn refers(node: &Node) -> bool {
        match node {
            Node::Backref(..) | Node::Cond(..) => true,
            Node::Seq(nodes) | Node::Alt(nodes) => nodes.iter().any(refers),
            Node::Repeat { node, .. } | Node::Group(_, node) | Node::Atomic(node) | Node::Look { node, .. } => refers(node),
            Node::Set(_) | Node::At(_) => false,
        }
    }

    pub struct Regex {
        root: Node,
        /// Group spans to keep while matching: none unless the pattern refers back to a group.
        groups: usize,
    }

    type Groups = Vec<Option<(usize, usize)>>;
    type Then<'a> = &'a mut dyn FnMut(usize, &mut Groups) -> bool;

    struct Search<'a> {
        text: &'a [char],
    }

    impl Search<'_> {
        /// Whether `node` matches at `i` and `then` accepts what follows. A failed match leaves
        /// `groups` as it found them.
        fn step(&self, node: &Node, i: usize, groups: &mut Groups, then: Then) -> bool {
            let text = self.text;
            match node {
                Node::Set(set) => i < text.len() && set.has(text[i]) && then(i + 1, groups),
                Node::Seq(nodes) => self.sequence(nodes, i, groups, then),
                Node::Alt(branches) => branches.iter().any(|b| self.step(b, i, groups, then)),
                Node::Repeat { node, min, max, lazy } => match &**node {
                    // One character at a time needs no recursion: count the run, then give back.
                    Node::Set(set) => {
                        let most = text[i..].iter().take(*max).take_while(|&&c| set.has(c)).count();
                        if most < *min {
                            false
                        } else if *lazy {
                            (*min..=most).any(|n| then(i + n, groups))
                        } else {
                            (*min..=most).rev().any(|n| then(i + n, groups))
                        }
                    }
                    node => self.repeat(node, (*min, *max, *lazy), 0, i, groups, then),
                },
                Node::Group(_, node) if groups.is_empty() => self.step(node, i, groups, then),
                Node::Group(index, node) => self.step(node, i, groups, &mut |j, groups| {
                    let old = groups[*index].replace((i, j));
                    then(j, groups) || {
                        groups[*index] = old;
                        false
                    }
                }),
                Node::Look { node, behind, negate } => {
                    let saved = groups.clone();
                    let found = match behind {
                        None => self.step(node, i, groups, &mut |_, _| true),
                        Some(width) => *width <= i && self.step(node, i - width, groups, &mut |j, _| j == i),
                    };
                    if *negate {
                        groups.clone_from(&saved);
                    }
                    (found != *negate && then(i, groups)) || {
                        *groups = saved;
                        false
                    }
                }
                Node::Atomic(node) => {
                    let saved = groups.clone();
                    let mut end = None;
                    (self.step(node, i, groups, &mut |j, _| {
                        end = Some(j);
                        true
                    }) && then(end.expect("an end"), groups))
                        || {
                            *groups = saved;
                            false
                        }
                }
                Node::Backref(index, fold) => groups[*index].is_some_and(|(a, b)| {
                    let n = b - a;
                    i + n <= text.len() && (0..n).all(|d| fold.lower(text[a + d]) == fold.lower(text[i + d])) && then(i + n, groups)
                }),
                Node::Cond(index, yes, no) => self.step(if groups[*index].is_some() { yes } else { no }, i, groups, then),
                Node::At(at) => {
                    let n = text.len();
                    let word = |j: Option<usize>, ascii| j.and_then(|j| text.get(j)).is_some_and(|&c| is_word(c, ascii));
                    let here = match *at {
                        At::TextStart => i == 0,
                        At::LineStart => i == 0 || text[i - 1] == '\n',
                        At::End => i == n || (i + 1 == n && text[i] == '\n'),
                        At::LineEnd => i == n || text[i] == '\n',
                        At::TextEnd => i == n,
                        At::Boundary { ascii, negate } => n > 0 && (word(i.checked_sub(1), ascii) != word(Some(i), ascii)) != negate,
                    };
                    here && then(i, groups)
                }
            }
        }

        fn sequence(&self, nodes: &[Node], i: usize, groups: &mut Groups, then: Then) -> bool {
            match nodes.split_first() {
                None => then(i, groups),
                Some((first, rest)) => self.step(first, i, groups, &mut |j, groups| self.sequence(rest, j, groups, then)),
            }
        }

        /// `count` repeats done. Once the minimum is met, a repeat that matched nothing ends the loop.
        fn repeat(&self, node: &Node, bounds: (usize, usize, bool), count: usize, i: usize, groups: &mut Groups, then: Then) -> bool {
            let (min, max, lazy) = bounds;
            if lazy && count >= min && then(i, groups) {
                return true;
            }
            let again = count < max
                && self.step(node, i, groups, &mut |j, groups| (j != i || count < min) && self.repeat(node, bounds, count + 1, j, groups, then));
            again || (!lazy && count >= min && then(i, groups))
        }
    }

    impl Regex {
        /// `re.compile(pattern, re.I if ignore_case else 0)`, or why the pattern is refused.
        pub fn new(pattern: &str, ignore_case: bool) -> Result<Regex, String> {
            let flags = Flags { ignore: ignore_case, multiline: false, dotall: false, verbose: false, ascii: false };
            let mut parser = Parser { pattern: pattern.chars().collect(), pos: 0, flags, groups: 1, names: HashMap::new() };
            let root = parser.alternatives()?;
            if parser.pos < parser.pattern.len() {
                return Err(format!("unbalanced parenthesis at position {}", parser.pos));
            }
            let groups = if refers(&root) { parser.groups } else { 0 };
            Ok(Regex { root, groups })
        }

        /// The first match that starts at or after `from`, as `re.search` finds it.
        fn find(&self, text: &[char], from: usize) -> Option<(usize, usize)> {
            let search = Search { text };
            (from..=text.len()).find_map(|start| {
                let mut end = None;
                search
                    .step(&self.root, start, &mut vec![None; self.groups], &mut |j, _| {
                        end = Some(j);
                        true
                    })
                    .then(|| (start, end.expect("an end")))
            })
        }

        pub fn is_match(&self, text: &str) -> bool {
            self.find(&text.chars().collect::<Vec<_>>(), 0).is_some()
        }

        /// `re.sub` with a one-character replacement, for a pattern that matches no empty string.
        pub fn replace_all(&self, text: &[char], with: char) -> String {
            let mut out = String::with_capacity(text.len());
            let mut from = 0;
            while let Some((start, end)) = self.find(text, from).filter(|(start, end)| end > start) {
                out.extend(&text[from..start]);
                out.push(with);
                from = end;
            }
            out.extend(&text[from..]);
            out
        }
    }
}
