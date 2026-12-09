//! `parse` against the Python capri's `tests/test_parse.py`, the differences found since, and
//! proof that no reply makes a reader panic, hang or run off the stack.
use capri_core::parse::{parse_calls, started, unread};
use serde_json::{json, Value};
use std::time::Duration;

fn calls(text: &str) -> Value {
    json!(parse_calls(text))
}

fn q() -> Value {
    json!([{"name": "web_search", "arguments": {"query": "Manila weather"}}])
}

fn names(text: &str) -> Vec<String> {
    parse_calls(text).into_iter().map(|c| c.name).collect()
}

fn pythonic(body: &str) -> String {
    format!("<|tool_call_start|>{body}<|tool_call_end|>")
}

// ---- tests/test_parse.py ----

#[test]
fn hermes_json() {
    assert_eq!(calls("<tool_call>\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"Manila weather\"}}\n</tool_call>"), q());
}

#[test]
fn hermes_parameters_key_and_string_arguments() {
    assert_eq!(calls(r#"<tool_call>{"name": "web_search", "parameters": {"query": "Manila weather"}}</tool_call>"#), q());
    assert_eq!(calls(r#"<tool_call>{"name": "web_search", "arguments": "{\"query\": \"Manila weather\"}"}</tool_call>"#), q());
}

#[test]
fn two_hermes_calls() {
    let two = "<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"b\", \"arguments\": {\"x\": 1}}</tool_call>";
    assert_eq!(names(two), ["a", "b"]);
}

#[test]
fn lfm_pythonic() {
    assert_eq!(calls(r#"<|tool_call_start|>[web_search(query="Manila weather")]<|tool_call_end|>"#), q());
    let two = "<|tool_call_start|>[a(n=1, f=2.5, ok=True), b(xs=['p', 'q'])]<|tool_call_end|>Checking.";
    assert_eq!(calls(two), json!([{"name": "a", "arguments": {"n": 1, "f": 2.5, "ok": true}}, {"name": "b", "arguments": {"xs": ["p", "q"]}}]));
}

#[test]
fn dotted_names() {
    assert_eq!(calls("<|tool_call_start|>[math.sum(xs=[1, 2])]<|tool_call_end|>"), json!([{"name": "math.sum", "arguments": {"xs": [1, 2]}}]));
}

#[test]
fn xml_parameters_qwen35_and_lfm3() {
    let xml = "<tool_call>\n<function=web_search>\n<parameter=query>\nManila weather\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(calls(xml), q());
    let typed = "<tool_call><function=f><parameter=n>3</parameter><parameter=xs>[1, 2]</parameter></function></tool_call>";
    assert_eq!(calls(typed), json!([{"name": "f", "arguments": {"n": 3, "xs": [1, 2]}}]));
}

#[test]
fn prose_is_not_a_call() {
    for text in ["Rome is the capital of Lazio.", r#"Here is JSON: {"name": "web_search"}"#, "web_search(query='x')"] {
        assert!(parse_calls(text).is_empty() && !started(text), "{text}");
    }
}

#[test]
fn damaged_calls_are_started_but_not_read() {
    for text in [
        "<|tool_call_start|>[web_search(query=\"Manila]<|tool_call_end|>",
        "<|tool_call_start|>[web_search(query=\"Manila weather\")", // cut off before the end marker
        "<tool_call>\n{\"name\": \"web_search\", \"arguments\": {\"query\": </tool_call>",
        "<|tool_call_start|>[web_search(f(x))]<|tool_call_end|>", // not a literal, not run
    ] {
        assert!(started(text) && parse_calls(text).is_empty(), "{text}");
    }
}

#[test]
fn gemma4() {
    assert_eq!(calls(r#"<|tool_call>call:web_search{query:<|"|>Manila weather<|"|>}<tool_call|>"#), q());
    let typed = r#"<|tool_call>call:f{n:3,ok:true,xs:[1,<|"|>a, b: c<|"|>],o:{<|"|>k<|"|>:null}}<tool_call|>"#;
    assert_eq!(calls(typed), json!([{"name": "f", "arguments": {"n": 3, "ok": true, "xs": [1, "a, b: c"], "o": {"k": null}}}]));
    assert_eq!(names("<|tool_call>call:a{}<tool_call|><|tool_call>call:b{x:1}<tool_call|>"), ["a", "b"]);
    assert!(started("<|tool_call>call:web_search{query:") && parse_calls("<|tool_call>call:web_search{query:").is_empty());
}

#[test]
fn unread_counts_what_was_started_and_not_read() {
    let good = r#"<tool_call>{"name": "web_search", "arguments": {"query": "Manila weather"}}</tool_call>"#;
    assert!(unread(good) == 0 && unread("No call here.") == 0);
    let broken = format!("{good}<tool_call>{{broken}}</tool_call>");
    assert!(calls(&broken) == q() && unread(&broken) == 1);
    assert_eq!(unread(&format!(r#"{good}<tool_call>{{"name": "web_search", "arguments": {{"query": "#)), 1); // never closed
    assert_eq!(unread(r#"<|tool_call_start|>[web_search(query="a"), web_search("b")]<|tool_call_end|>"#), 1); // positional
    assert_eq!(unread("<|tool_call_start|>[]<|tool_call_end|>"), 1);
    assert_eq!(unread("<|tool_call>call:a{}<tool_call|><|tool_call>call:b{x:"), 1);
}

// ---- one test per difference from Python that was found and fixed ----

/// `unicode_names2::character` subtracts one from the position of a leading hyphen.
#[test]
fn a_character_name_that_starts_with_a_hyphen_is_no_name() {
    for name in ["-", "-1", "-A", "- ", "--"] {
        let text = pythonic(&format!("f(a='\\N{{{name}}}')"));
        assert!(parse_calls(&text).is_empty() && unread(&text) == 1, "{name}");
    }
}

fn named(name: &str) -> Option<String> {
    let found = parse_calls(&pythonic(&format!("f(a='\\N{{{name}}}')")));
    found.first().map(|call| call.arguments["a"].as_str().unwrap().to_string())
}

/// Python wants the whole name, in any case; UAX44-LM2 loose matching is not Python's.
#[test]
fn character_names_are_spelled_out_in_full() {
    for name in ["LATIN SMALL LETTER A", "latin small letter a", "Latin Small Letter A"] {
        assert_eq!(named(name).as_deref(), Some("a"), "{name}");
    }
    assert_eq!(named("TIBETAN LETTER -A").as_deref(), Some("\u{f60}"));
    assert_eq!(named("TIBETAN LETTER A").as_deref(), Some("\u{f68}"));
    assert_eq!(named("HANGUL JUNGSEONG O-E").as_deref(), Some("\u{1180}"));
    assert_eq!(named("HANGUL JUNGSEONG OE").as_deref(), Some("\u{116c}"));
    for name in ["LATINSMALLLETTERA", "LATIN_SMALL_LETTER_A", " LATIN SMALL LETTER A", "LATIN SMALL LETTER A ", "LATIN  SMALL LETTER A", "LATIN-SMALL LETTER A", "TIBETAN LETTER-A", "HANGUL JUNGSEONG O E", "", "É", "nope"] {
        assert_eq!(named(name), None, "{name}");
    }
}

#[test]
fn character_aliases_are_names_and_named_sequences_are_not() {
    for (name, c) in [("LINE FEED", "\n"), ("LF", "\n"), ("lf", "\n"), ("NUL", "\0"), ("ALERT", "\x07"), ("BYTE ORDER MARK", "\u{feff}"), ("VS1", "\u{fe00}"), ("VS16", "\u{fe0f}"), ("vs17", "\u{e0100}"), ("VS256", "\u{e01ef}")] {
        assert_eq!(named(name).as_deref(), Some(c), "{name}");
    }
    assert_eq!(named("BELL").as_deref(), Some("\u{1f514}")); // the name of U+1F514, not the alias of U+0007
    for name in ["LINEFEED", "LINE_FEED", "VS0", "VS01", "VS257", "VS", "VS 1", "KEYCAP NUMBER SIGN", "LATIN SMALL LETTER I WITH MACRON AND GRAVE"] {
        assert_eq!(named(name), None, "{name}");
    }
}

/// CPython compares `HANGUL SYLLABLE ` and `CJK UNIFIED IDEOGRAPH-` as written, and has no names
/// for Tangut ideographs.
#[test]
fn computed_character_names_are_in_capitals() {
    for (name, c) in [("CJK UNIFIED IDEOGRAPH-4E00", "\u{4e00}"), ("CJK UNIFIED IDEOGRAPH-04E00", "\u{4e00}"), ("CJK UNIFIED IDEOGRAPH-20000", "\u{20000}"), ("HANGUL SYLLABLE GA", "\u{ac00}"), ("HANGUL SYLLABLE A", "\u{c544}")] {
        assert_eq!(named(name).as_deref(), Some(c), "{name}");
    }
    let refused = [
        "cjk unified ideograph-4e00",
        "CJK UNIFIED IDEOGRAPH-4e00",
        "Cjk Unified Ideograph-4E00",
        "CJK UNIFIED IDEOGRAPH-4E0",
        "CJK UNIFIED IDEOGRAPH-020000",
        "CJK UNIFIED IDEOGRAPH-2B73A",
        "CJK UNIFIED IDEOGRAPH-",
        "hangul syllable ga",
        "HANGUL SYLLABLE ga",
        "HANGUL SYLLABLE ",
        "HANGUL SYLLABLE G",
        "TANGUT IDEOGRAPH-17000",
    ];
    for name in refused {
        assert_eq!(named(name), None, "{name}");
    }
}

/// CPython 3.13 names the characters of Unicode 15.1 and none assigned since.
#[test]
fn character_names_are_those_of_unicode_15_1() {
    assert_eq!(named("IDEOGRAPHIC DESCRIPTION CHARACTER SURROUND FROM RIGHT").as_deref(), Some("\u{2ffc}")); // 15.1
    assert_eq!(named("CYRILLIC CAPITAL LETTER TJE"), None); // 16.0
    assert_eq!(named("CJK UNIFIED IDEOGRAPH-2EBF0").as_deref(), Some("\u{2ebf0}")); // 15.1, Extension I
    assert_eq!(named("CJK UNIFIED IDEOGRAPH-323B0"), None); // 17.0, Extension J
}

/// A repeated dict key or keyword keeps its first place and takes its last value.
#[test]
fn repeated_keys_keep_their_place_and_take_the_last_value() {
    assert_eq!(calls(&pythonic("f(a=1, b=2, a=3)")), json!([{"name": "f", "arguments": {"a": 3, "b": 2}}]));
    assert_eq!(calls(&pythonic("f(a={1: 'a', 2: 'x', 1.0: 'b', True: 'c'})")), json!([{"name": "f", "arguments": {"a": {"1": "c", "2": "x"}}}]));
    assert_eq!(json!(parse_calls(&pythonic("f(b=2, a=3, b=1)"))[0].arguments.keys().collect::<Vec<_>>()), json!(["b", "a"]));
}

/// The XML form's tags are found in one pass, and found where the patterns find them.
#[test]
fn xml_tags_are_found_where_the_patterns_find_them() {
    let odd = "<tool_call><function=<function=g ><function=f>\n<parameter=<parameter=a\t>1</parameter><parameter=>2</parameter><parameter=b >x</parameter><parameter=c>3</function></tool_call>";
    assert_eq!(calls(odd), json!([{"name": "<function=g", "arguments": {"<parameter=a": 1, "b": "x"}}]));
    let spaced = "<tool_call><function=a b><function=f><parameter=k v><parameter=n>1</parameter></function></tool_call>";
    assert_eq!(calls(spaced), json!([{"name": "f", "arguments": {"n": 1}}]));
}

// ---- no reply may panic, hang or run off the stack ----

/// The time this thread has run. The wall's clock would also count the tests running beside it.
fn cpu_time() -> Duration {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `time` is a valid place for the one `timespec` the call writes.
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) }, 0);
    Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
}

/// Each reply through all three readers on a thread with a 2 MB stack: no panic, and done in
/// under two seconds of that thread's time. `parse_calls` is the whole pass; `unread` is the
/// same pass again.
fn survives(replies: Vec<(String, String)>) {
    for (what, reply) in replies {
        let pass = move || {
            let begun = cpu_time();
            (parse_calls(&reply).len(), started(&reply), cpu_time() - begun)
        };
        let answer = std::thread::Builder::new().stack_size(2 << 20).spawn(pass).unwrap().join();
        let Ok((_, _, took)) = answer else { panic!("{what}: panicked") };
        assert!(took < Duration::from_secs(2), "{what}: took {took:?}");
    }
}

/// The long inputs need only reach each reader once.
fn in_each_reader(what: &str, body: &str) -> Vec<(String, String)> {
    let all = in_every_reader(what, body);
    all.into_iter().filter(|(what, _)| ["pythonic value", "json value", "xml value", "gemma4 value"].iter().any(|reader| what.ends_with(reader))).collect()
}

/// `body` where each reader reads a value, and as the whole of each reader's block.
fn in_every_reader(what: &str, body: &str) -> Vec<(String, String)> {
    let wrapped = [
        ("pythonic", format!("<|tool_call_start|>{body}<|tool_call_end|>")),
        ("pythonic value", format!("<|tool_call_start|>[f(a={body})]<|tool_call_end|>")),
        ("pythonic name", format!("<|tool_call_start|>[({body}).g(a=1)]<|tool_call_end|>")),
        ("json", format!("<tool_call>{body}</tool_call>")),
        ("json value", format!("<tool_call>{{\"name\": \"f\", \"arguments\": {{\"a\": {body}}}}}</tool_call>")),
        ("xml value", format!("<tool_call><function=f><parameter=a>{body}</parameter></function></tool_call>")),
        ("gemma4", format!("<|tool_call>call:f{{{body}}}<tool_call|>")),
        ("gemma4 value", format!("<|tool_call>call:f{{a:{body}}}<tool_call|>")),
        ("never closed", format!("<|tool_call_start|>{body}<tool_call>{body}<|tool_call>call:f{{{body}")),
    ];
    wrapped.into_iter().map(|(reader, reply)| (format!("{what}, {reader}"), reply)).collect()
}

/// Depths around each limit of the reader, and one far past them all.
const DEPTHS: [usize; 3] = [200, 201, 100_000];
const LONG: usize = 100_000;

fn deep(what: &str, open: &str, middle: &str, close: &str) -> Vec<(String, String)> {
    DEPTHS.iter().flat_map(|n| in_every_reader(&format!("{what} x {n}"), &format!("{}{middle}{}", open.repeat(*n), close.repeat(*n)))).collect()
}

#[test]
fn deep_brackets() {
    for (open, close) in [("(", ")"), ("[", "]"), ("{", "}"), ("[(", ")]"), ("{1: ", "}"), ("{\"a\": ", "}"), ("{\"a\": [", "]}"), ("f(a=", ")"), ("a[", "]"), ("(", ""), ("[", ""), ("{", ""), ("", ")"), ("", "]"), ("", "}")] {
        survives(deep(&format!("{open} {close}"), open, "1", close));
    }
}

#[test]
fn deep_operators() {
    for open in ["-", "+", "~", "- +", "not ", "not -", "await ", "*", "**", "lambda: ", "lambda a=", "a if b else ", "a ** ", "a ** -", "a := ", "yield ", "a for a in "] {
        survives(deep(open, open, "a", ""));
    }
}

/// The deepest trees the reader accepts: brackets and operators nested in turn, then named and read.
#[test]
fn deep_brackets_and_operators_together() {
    for (open, close) in [("(-", ")"), ("[-", "]"), ("(not ", ")"), ("(lambda: ", ")"), ("(a if b else ", ")"), ("(a ** ", ")"), ("{a: lambda: -", "}"), ("f(a=-", ")"), ("(-(", "))"), ("a[lambda: ", "]")] {
        survives(deep(&format!("{open} {close}"), open, "1", close));
    }
}

/// A chain whose first operand is a bracketed chain is one tree, as deep as all of them together.
#[test]
fn chains_through_brackets() {
    for link in [" + a", ".b", "[0]", "(a=1)", " * a | a"] {
        for (brackets, links) in [(1, 499), (2, 250), (200, 2), (200, 499)] {
            let body = format!("{}a{}", "(".repeat(brackets), format!("{})", link.repeat(links)).repeat(brackets));
            survives(in_every_reader(&format!("{brackets} brackets of a{link} x {links}"), &body));
        }
    }
}

#[test]
fn long_chains() {
    for link in [".b", "()", "[0]", "(a=1)", ".b()[0]", " + a", " * a", " | a", " < a", " and a", " or a", " if a else a", " 'a'", " f'{a}'", ", a", " = a", " is not a", " in a", " for a in a", " if a"] {
        survives([500, 501].iter().flat_map(|n| in_every_reader(&format!("a{link} x {n}"), &format!("a{}", link.repeat(*n)))).collect());
        survives(in_each_reader(&format!("a{link} x {LONG}"), &format!("a{}", link.repeat(LONG))));
    }
}

#[test]
fn deep_and_long_f_strings() {
    let quotes = ["'", "\"", "\'\'\'", "\"\"\""];
    for n in DEPTHS {
        let nested: String = (0..n).map(|i| format!("f{}{{", quotes[i % 4])).collect::<String>() + "a" + &(0..n).rev().map(|i| format!("}}{}", quotes[i % 4])).collect::<String>();
        survives(in_every_reader(&format!("nested f-strings x {n}"), &nested));
        survives(deep("f'{", "f'{", "a", "}'"));
        survives(in_every_reader(&format!("nested format specs x {n}"), &format!("f'{}a{}'", "{a:".repeat(n), "}".repeat(n))));
        survives(in_every_reader(&format!("open fields x {n}"), &format!("f'{}", "{".repeat(n))));
    }
    for field in ["{a}", "{a!r:>{w}}", "{{", "{a=}", "\\N{DIGIT ONE}", "\\N{-}", "{'a'}", "{a:{b}}"] {
        survives(in_each_reader(&format!("f-string of {field} x {LONG}"), &format!("f'{}'", field.repeat(LONG))));
    }
}

#[test]
fn two_hundred_thousand_items() {
    survives(in_every_reader("[1, ...] x 200000", &format!("[{}]", "1, ".repeat(200_000))));
    survives(in_every_reader("a or a ... x 200000", &format!("{}a", "a or ".repeat(200_000))));
}

/// 50,000 calls in one list are as many tokens as a flat list of 350,000 items.
#[test]
fn a_long_list_of_calls() {
    let calls = "f(a=1), ".repeat(LONG / 2);
    survives(in_each_reader("[f(a=1), ...] x 50000", &format!("[{calls}]")));
    survives(vec![("f(a=1), ... x 50000".to_string(), pythonic(&calls))]);
}

#[test]
fn long_flat_lists() {
    for (open, item, close) in [("[", "1, ", "]"), ("[", "\"a\", ", "\"a\"]"), ("(", "a, ", ")"), ("{", "1: 2, ", "}"), ("{", "\"a\": 1, ", "\"a\": 1}"), ("{", "a: 1, ", "a: 1}"), ("{", "1, ", "}"), ("f(", "a=1, ", ")"), ("f(", "a, ", ")"), ("lambda ", "a, ", ": 0"), ("", "a or ", "a"), ("", "[", ""), ("", "9", ""), ("0x", "f", ""), ("1.", "9", ""), ("'", "\\x41", "'"), ("b'", "\\x41", "'"), ("", "\n", ""), ("", "# c\n", ""), ("", "\\\n", ""), ("", "\u{a0}", ""), ("", "é", "")] {
        survives(in_each_reader(&format!("{open}{item}...{close} x {LONG}"), &format!("{open}{}{close}", item.repeat(LONG))));
    }
}

/// What each reader looks for, opened or repeated without end.
#[test]
fn long_runs_of_markers() {
    let markers = [
        "<|tool_call_start|>",
        "<|tool_call_end|>",
        "<tool_call>",
        "</tool_call>",
        "<|tool_call>",
        "<tool_call|>",
        "<|tool_call_start|><|tool_call_end|>",
        "<tool_call></tool_call>",
        "<|tool_call><tool_call|>",
        "<|tool_call>call:f{}<tool_call|>",
        "<|tool_call_start|>f()<|tool_call_end|>",
        "<tool_call>{\"name\": \"f\"}</tool_call>",
    ];
    for marker in markers {
        survives(vec![(format!("{marker} x {LONG}"), marker.repeat(LONG))]);
    }
    for piece in ["<function=", "<function=f ", "<parameter=", "<parameter=a ", "<parameter=a>", "<parameter=a>1</parameter>", "<|\"|>", "<|\"|>a", "{a:", ",a :", "a.-", "\x001\0", " "] {
        for end in ["", " x"] {
            let body = piece.repeat(LONG) + end;
            let replies = [format!("<tool_call>{body}</tool_call>"), format!("<tool_call><function=f>{body}</tool_call>"), format!("<|tool_call>call:f{{{body}}}<tool_call|>"), format!("<|tool_call>call:{body}<tool_call|>")];
            survives(replies.into_iter().map(|reply| (format!("{piece} x {LONG} then {end:?}"), reply)).collect());
        }
    }
}
