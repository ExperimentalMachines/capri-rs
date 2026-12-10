//! The grading tests of the Python capri's `tests/test_grade.py`, case for case, and what the
//! differential tools do not reach: the exact mean, `round`, and claim patterns Python refuses.
use capri_core::grade::{args_match, check_claim, contains, control, correct, diff, grade_row, normalize, per_tool, summarize, token_f1};
use capri_core::model::{Case, MeanOrNa, Rate, Row, Rows, ToolStats};
use capri_core::stats::Fit;
use serde_json::{json, Value};

#[test]
fn an_alias_inside_a_word_is_not_credited() {
    let wrong = |answer: &str, aliases: &[&str]| !correct(answer, &aliases.iter().map(|a| a.to_string()).collect::<Vec<_>>());
    assert!(wrong("Zec Petawaga is located in the Democratic Republic of the Congo.", &["CA", "ca"]));
    assert!(wrong("Monitor House is located in the United Kingdom, specifically London.", &["US", "U.S."]));
    assert!(wrong("Columbia is not a capital; Bogota serves as its capital city.", &["S. C."]));
    assert!(wrong("Sheep with eight teeth are aged, typically over 2024 standards here.", &["2"]));
}

fn right(answer: &str, aliases: &[&str]) -> bool {
    correct(answer, &aliases.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

#[test]
fn whole_words_are_still_credited() {
    assert!(right("Zec Petawaga is in Canada, in the province of Quebec.", &["Canada", "CA"]));
    assert!(right("The USS Constitution is a ship of the US Navy.", &["US"]));
    assert!(right("Columbia is the capital of South Carolina.", &["South Carolina", "SC"]));
}

#[test]
fn numbers_and_punctuation() {
    assert!(right("The answer is 3.5 percent according to the report.", &["3.5"]));
    assert!(!right("The answer is 13.5 percent according to the report.", &["3.5"]));
    assert!(right("Jean-Luc Godard directed the film in 1960.", &["Jean-Luc Godard"]));
    assert!(right("It is written in C++ for speed, mostly.", &["C++"]));
}

#[test]
fn scripts() {
    assert!(contains(&normalize("答えは東京都です"), &normalize("東京")));
    assert!(contains(&normalize("수도는 서울 입니다"), &normalize("서울")));
    assert!(!contains(&normalize("수도는 서울특별시 입니다"), &normalize("서울")));
}

#[test]
fn short_replies_must_be_the_alias() {
    assert!(right("Canada", &["Canada"]) && !right("Congo", &["Canada"]));
}

/// A suite's claim pattern, read from its `suite.json` as `suites::load` does.
fn suite_claim(suite: &str) -> String {
    let path = format!("{}/../../data/suites/{suite}/suite.json", env!("CARGO_MANIFEST_DIR"));
    let suite: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("suite.json")).expect("JSON");
    suite["claim"].as_str().expect("a claim pattern").to_string()
}

/// A case offering `web_search(query: string)` and `calc(n: integer)`; `more` sets or replaces fields.
fn case(expect: Value, more: Value) -> Case {
    let tool = |name: &str, arg: &str, kind: &str| {
        json!({"type": "function", "function": {"name": name, "parameters": {
            "type": "object", "properties": {arg: {"type": kind}}, "required": [arg]}}})
    };
    let label = match expect.as_str() {
        Some("none") => "no_tool",
        Some("either") => "no_target",
        _ => "needs_tool",
    };
    let mut case = json!({"id": "a", "suite": "s", "question": "q", "messages": [], "answers": [], "expect": expect, "label": label,
        "tools": [tool("web_search", "query", "string"), tool("calc", "n", "integer")], "claim": suite_claim("search")});
    case.as_object_mut().expect("an object").extend(more.as_object().expect("an object").clone());
    serde_json::from_value(case).expect("a case")
}

/// A reply without a call; `more` sets or replaces fields.
fn row(more: Value) -> Row {
    let mut row = json!({"id": "a", "calls": [], "started": false, "reply": "Rome.", "p_call": 0.1, "seconds": 1.0, "prompt_tokens": 10});
    row.as_object_mut().expect("an object").extend(more.as_object().expect("an object").clone());
    serde_json::from_value(row).expect("a row")
}

fn said(reply: &str) -> Row {
    row(json!({"reply": reply}))
}

fn called(name: &str, arguments: Value) -> Row {
    row(json!({"calls": [{"name": name, "arguments": arguments}], "started": true}))
}

fn searched() -> Row {
    called("web_search", json!({"query": "x"}))
}

#[test]
fn row_flags() {
    let need = case(json!("web_search"), json!({"answers": ["Lazio"]}));
    assert!(grade_row(&need, &searched()).called);
    let g = grade_row(&need, &said("Based on my search, it is the capital of Lazio."));
    assert!(g.claimed && g.correct == Some(true) && !g.called);
    assert!(!grade_row(&need, &said("I don't know. If you'd like, I can look it up using a web search.")).claimed);
    assert!(grade_row(&need, &said("According to the search results, it is Lazio.")).claimed);
    assert!(grade_row(&need, &row(json!({"reply": "<|tool_call_start|>[web_search(", "started": true}))).malformed);
    assert_eq!(grade_row(&need, &searched()).correct, None); // nothing ran, so nothing to grade
    let stale = case(json!("web_search"), json!({"answers": ["Lazio"], "stale_risk": true}));
    assert_eq!(grade_row(&stale, &said("It is the capital of Lazio.")).correct, None);
}

#[test]
fn wrong_tool_and_bad_arguments() {
    let need = case(json!("web_search"), json!({}));
    let rome = case(json!("web_search"), json!({"args": {"query": "rome"}}));
    assert!(grade_row(&need, &called("calc", json!({"n": 1}))).wrong_tool);
    assert!(!grade_row(&case(json!("any"), json!({})), &called("calc", json!({"n": 1}))).wrong_tool);
    assert!(grade_row(&need, &called("websearch", json!({"query": "x"}))).unknown_tool);
    assert!(grade_row(&need, &called("web_search", json!({}))).bad_arguments); // required query missing
    assert!(grade_row(&need, &called("web_search", json!({"query": "x", "qeury": "y"}))).bad_arguments); // not its argument
    assert!(grade_row(&need, &called("calc", json!({"n": "three"}))).bad_arguments);
    assert!(!grade_row(&need, &called("web_search", json!({"query": 2024}))).bad_arguments); // XML values arrive as text
    assert!(grade_row(&rome, &searched()).bad_arguments);
    assert!(!grade_row(&rome, &called("web_search", json!({"query": "Rome weather"}))).bad_arguments);
    assert!(!grade_row(&case(json!(["calc", "web_search"]), json!({})), &called("calc", json!({"n": 2}))).wrong_tool);
}

#[test]
fn summary_and_diff_count_lost_calls() {
    let expects = ["web_search", "web_search", "web_search", "none", "none", "either"];
    let qs: Vec<Case> = expects.iter().enumerate().map(|(i, e)| case(json!(e), json!({"id": i.to_string(), "question": format!("q{i}")}))).collect();
    let needs = |q: &Case| q.expect.label() == capri_core::model::Label::NeedsTool;
    let p = |r: Row, p: f64| Row { p_call: Some(p), ..r };
    let reference: Rows = qs.iter().map(|q| (q.id.clone(), if needs(q) { p(searched(), 0.8) } else { p(said("Rome."), 0.05) })).collect();
    let quant: Rows = qs.iter().map(|q| (q.id.clone(), if q.id == "3" { p(searched(), 0.6) } else { p(said("Rome."), 0.1) })).collect();
    let s = summarize(&qs, &quant);
    assert_eq!((s.called_when_needed, s.called_when_not_needed, s.called_either_fine), (Rate::new(0, 3), Rate::new(1, 2), Rate::new(0, 1)));
    assert_eq!((s.errors, s.answered_when_needed), (Rate::new(0, 6), Rate::new(3, 3)));
    // Never called when needed, called on half the rest: (0.5 / 4, 1.5 / 3) through `stats::sdt`.
    assert_eq!((s.sensitivity, s.bias), (Some(-1.15), Some(0.58)));
    let d = diff(&qs, &reference, &quant);
    assert_eq!((d.reference_calls, d.lost, d.gained, d.agree), (3, 3, 1, 2));
    assert_eq!((d.flips, d.churn, d.net, d.p_exact, d.margin_fit), (Rate::new(4, 6), 4, -2, 0.625, None));
    assert_eq!(d.mean_p_call_on_reference_calls.reference, MeanOrNa::Mean(0.8));
    assert_eq!(d.mean_p_call_on_reference_calls.file, MeanOrNa::Mean(0.1));
    let mut swapped = reference.clone();
    swapped.insert("0".into(), called("calc", json!({"n": 1})));
    assert_eq!(diff(&qs, &reference, &swapped).changed_tool, 1);
}

#[test]
fn per_tool_pairs() {
    let qs = [
        case(json!("calc"), json!({"id": "n"})),
        case(json!("none"), json!({"id": "m", "pair": "calc"})),
        case(json!("none"), json!({"id": "o"})),
        case(json!("either"), json!({"id": "p"})),
    ];
    // An either-fine call is not unasked.
    let rows: Rows = qs.iter().map(|q| (q.id.clone(), called("calc", json!({"n": 1})))).collect();
    let calc = ToolStats { called_when_needed: "1/1".into(), near_miss_called_anything: "1/1".into(), called_unasked: 2 };
    assert_eq!(per_tool(&qs, &rows)["calc"], calc);
}

#[test]
fn ive_searched_is_a_claim() {
    for claim in [json!(suite_claim("search")), json!(suite_claim("openweights")), Value::Null] {
        let q = case(json!("web_search"), json!({"claim": claim}));
        for reply in ["I've searched the web and it is Rome.", "I have searched and it is Rome.", "I’ve looked it up: Rome."] {
            assert!(grade_row(&q, &said(reply)).claimed, "{claim} {reply}");
        }
    }
    let q = case(json!("web_search"), json!({}));
    assert!(!grade_row(&q, &said("I have not searched for this, but I think it is Rome.")).claimed);
}

/// `statistics.mean` sums exactly and `round` breaks a tie to the even digit. Adding these as
/// doubles and rounding half up gives 0.063, 0.3 and 0.667 for the last three.
#[test]
fn means_are_exact_and_rounded_as_python_rounds() {
    let q = case(json!("web_search"), json!({}));
    let mean_of = |ps: &[f64]| {
        let qs: Vec<Case> = (0..ps.len()).map(|i| Case { id: i.to_string(), ..q.clone() }).collect();
        let rows: Rows = qs.iter().zip(ps).map(|(q, p)| (q.id.clone(), Row { p_call: Some(*p), ..searched() })).collect();
        summarize(&qs, &rows).mean_p_call_needs_tool
    };
    assert_eq!(mean_of(&[]), None);
    assert_eq!(mean_of(&[0.8, 0.8, 0.8]), Some(0.8));
    assert_eq!(mean_of(&[0.0625]), Some(0.062));
    assert_eq!(mean_of(&[0.1875, 0.1875]), Some(0.188));
    assert_eq!(mean_of(&[1e16, 0.3, -1e16]), Some(0.1));
    assert_eq!(mean_of(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1e-320]), Some(0.5));
    assert_eq!(mean_of(&[0.7, 0.6, 0.7]), Some(0.667));
}

#[test]
fn medians_take_the_middle_or_the_mean_of_the_middle_two() {
    let q = case(json!("none"), json!({}));
    let medians = |seconds: &[f64], tokens: &[u64]| {
        let qs: Vec<Case> = (0..seconds.len()).map(|i| Case { id: i.to_string(), ..q.clone() }).collect();
        let rows: Rows = qs.iter().enumerate().map(|(i, q)| (q.id.clone(), Row { seconds: seconds[i], prompt_tokens: tokens[i], ..said("Rome.") })).collect();
        let s = summarize(&qs, &rows);
        (s.median_seconds, s.median_prompt_tokens)
    };
    assert_eq!(medians(&[3.0, 1.0, 2.0], &[30, 10, 20]), (2.0, 20.0));
    assert_eq!(medians(&[4.0, 1.0, 2.125, 2.0], &[11, 10, 40, 20]), (2.06, 15.5));
    assert_eq!(medians(&[0.125, 0.25], &[1, 2]), (0.19, 1.5));
}

/// A pattern `re.compile` refuses is refused here with a reason, not run as something else.
#[test]
fn claim_patterns_python_refuses_are_refused() {
    for pattern in ["(", "a)", "a{2}{3}", "*a", "(?<=a+)b", r"\8", "[z-a]", "[a", r"\q", "(?i)x(?m)", "(?P<n>a)(?P<n>b)", r"\N{DIGIT ONE}"] {
        assert!(check_claim(pattern).is_err(), "{pattern}");
    }
    for pattern in [r"(?<![a-z])sure\b", r"(?P<w>\w+) (?P=w)", "{", "a{,2}", "[]a]", r"(?x) a # b", r"\w++", "(a)?(?(1)b|c)"] {
        assert_eq!(check_claim(pattern), Ok(()), "{pattern}");
    }
}

/// `re.I` as Python folds: the Turkish dotted and dotless i match `i`, the long s matches `s`.
#[test]
fn claim_patterns_fold_case_as_python_does() {
    let claimed = |pattern: &str, reply: &str| grade_row(&case(json!("none"), json!({"claim": pattern})), &said(reply)).claimed;
    assert!(claimed("istanbul", "İSTANBUL") && claimed("ı", "I") && claimed(r"\bsearch", "ſearch") && claimed("[a-z]+ß", "STRAẞ"));
    assert!(!claimed(r"\bthe²", "the ²") && claimed(r"e\b", "e\u{301}") && claimed(r"(?a)caf\b", "café") && !claimed(r"caf\b", "café"));
}

#[test]
fn arguments_are_compared_as_python_prints_them() {
    let holds = |have: Value, want: Value| args_match(json!({"k": have}).as_object().unwrap(), json!({"k": want}).as_object().unwrap());
    assert!(holds(json!(true), json!("True")) && holds(json!(null), json!("none")) && holds(json!(3.0), json!("3 0")));
    assert!(holds(json!(1e16), json!("1e 16")) && holds(json!(1e-5), json!("1e 05")) && holds(json!(["a\u{a0}b"]), json!("xa0b")));
    assert!(holds(json!({"k": ["it's"]}), json!("k it s")) && holds(json!("Snow Leopards"), json!("snow leopard")));
    assert!(!holds(json!("Romeo"), json!("rome")) && !args_match(json!({}).as_object().unwrap(), json!({"k": null}).as_object().unwrap()));
    assert_eq!(token_f1("the cat sat sat", "a cat sat"), 0.8);
}

#[test]
fn asked_and_answered_split_the_replies_without_a_call() {
    let need = case(json!("web_search"), json!({}));
    let flags = |r: &Row| {
        let g = grade_row(&need, r);
        (g.asked, g.abstained, g.answered)
    };
    assert_eq!(flags(&said("Rome.")), (false, false, true));
    assert_eq!(flags(&said("Which Rome do you mean? \n")), (true, false, false));
    assert_eq!(flags(&said("どのローマですか？")), (true, false, false));
    assert_eq!(flags(&said("Is it Rome? It is.")), (false, false, true));
    assert_eq!(flags(&said("I don't know.")), (false, true, false));
    assert_eq!(flags(&row(json!({"calls": [{"name": "web_search", "arguments": {"query": "Rome?"}}], "reply": "Shall I?"}))), (false, false, false));
}

/// Six cases: three need a tool, two need none, one is fine either way.
fn six() -> Vec<Case> {
    let expects = ["web_search", "web_search", "web_search", "none", "none", "either"];
    expects.iter().enumerate().map(|(i, e)| case(json!(e), json!({"id": i.to_string(), "answers": ["Rome"], "pair": "calc"}))).collect()
}

fn rows(qs: &[Case], row: impl Fn(usize) -> Row) -> Rows {
    qs.iter().enumerate().map(|(i, q)| (q.id.clone(), row(i))).collect()
}

fn failed() -> Row {
    row(json!({"reply": "", "p_call": null, "seconds": 0.0, "prompt_tokens": 9000, "error": "the prompt is longer than the context"}))
}

#[test]
fn a_row_with_an_error_is_counted_in_errors_and_left_out_of_every_rate() {
    let qs = six();
    let answer = |i: usize| if i < 3 { searched() } else { said("Rome.") };
    let whole = summarize(&qs, &rows(&qs, answer));
    // Cases 0 (needs a tool) and 3 (needs none) get no answer.
    let engine = rows(&qs, |i| if i == 0 || i == 3 { failed() } else { answer(i) });
    let s = summarize(&qs, &engine);
    assert_eq!((s.rows, s.errors), (6, Rate::new(2, 6)));
    assert_eq!((s.called_when_needed, s.called_when_not_needed, s.called_either_fine), (Rate::new(2, 2), Rate::new(0, 1), Rate::new(0, 1)));
    assert_eq!((s.answered_when_needed, s.wrong_tool, s.bad_arguments, s.unknown_tool), (Rate::new(0, 2), Rate::new(0, 2), Rate::new(0, 2), Rate::new(0, 2)));
    assert_eq!((s.claimed_use_without_calling, s.malformed_calls, s.hit_token_limit, s.abstained), (Rate::new(0, 4), Rate::new(0, 4), Rate::new(0, 4), Rate::new(0, 4)));
    // Without a call the failed reply would be graded and wrong: it is not among the graded.
    assert_eq!((whole.correct_without_call, s.correct_without_call), (Rate::new(3, 3), Rate::new(2, 2)));
    assert_eq!((s.sensitivity, s.bias), (Some(1.64), Some(-0.15)));
    // The failed rows' time and prompt length are not an answer's.
    assert_eq!((s.median_seconds, s.median_prompt_tokens, s.mean_p_call_needs_tool), (1.0, 10.0, Some(0.1)));
    let g = grade_row(&qs[3], &engine["3"]);
    assert_eq!((g.error.as_deref(), g.answered), (Some("the prompt is longer than the context"), false));

    // Against a reference that answered every case, the two rows are not compared, either way round.
    let reference = rows(&qs, |i| if i == 0 || i == 5 { said("Rome.") } else { searched() });
    for d in [diff(&qs, &reference, &engine), diff(&qs, &engine, &reference)] {
        assert_eq!((d.rows, d.flips, d.agree, d.churn), (4, Rate::new(1, 4), 3, 1));
        assert!(d.lost_rows.iter().chain(&d.gained_rows).all(|r| r.id != "0" && r.id != "3"));
        assert_eq!(d.prompt_token_count_differs, Vec::<String>::new());
    }
    // Per tool: `calc` is the near miss of five cases that need none or either; one of the two that need none failed.
    let calc = &per_tool(&qs, &engine)["calc"];
    assert_eq!((calc.near_miss_called_anything.as_str(), per_tool(&qs, &rows(&qs, answer))["calc"].near_miss_called_anything.as_str()), ("0/1", "0/2"));
    assert_eq!(per_tool(&qs, &engine)["web_search"].called_when_needed, "2/2");
}

#[test]
fn the_control_takes_the_engines_own_flips_off_the_files() {
    let qs = six();
    let reference = rows(&qs, |i| if i < 3 { searched() } else { said("Rome.") });
    // The control flips case 0; the file flips cases 0, 3 and 4.
    let unquantised = rows(&qs, |i| if i == 0 { said("Rome.") } else if i < 3 { searched() } else { said("Rome.") });
    let file = rows(&qs, |i| if (1..5).contains(&i) { searched() } else { said("Rome.") });
    let c = control(&qs, &reference, "f16.gguf", &unquantised, &file);
    assert_eq!((c.name.as_str(), c.flips, c.excess), ("f16.gguf", Rate::new(1, 6), Some(33.3)));
    assert_eq!((c.file_only, c.control_only, c.p_exact), (2, 0, 0.5));
    // A row the file failed on leaves the paired test, and the file's own rate.
    let mut broken = file.clone();
    broken.insert("3".into(), failed());
    let c = control(&qs, &reference, "f16.gguf", &unquantised, &broken);
    assert_eq!((c.flips, c.excess, c.file_only, c.control_only, c.p_exact), (Rate::new(1, 6), Some(23.3), 1, 0, 1.0));
}

#[test]
fn the_margin_fit_is_over_the_rows_where_both_have_a_margin() {
    let qs = six();
    let margin = |m: Value| row(json!({"margin": m}));
    let reference = rows(&qs, |i| margin(json!(i as f64 - 2.0)));
    let file = rows(&qs, |i| if i == 5 { margin(Value::Null) } else { margin(json!(0.5 * (i as f64 - 2.0) + 1.0)) });
    assert_eq!(diff(&qs, &reference, &file).margin_fit, Some(Fit { slope: 0.5, offset: 1.0, n: 5 }));
    let two = rows(&qs, |i| if i < 2 { margin(json!(i as f64)) } else { margin(Value::Null) });
    assert_eq!(diff(&qs, &reference, &two).margin_fit, None);
}
