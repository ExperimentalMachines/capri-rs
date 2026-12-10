//! `stats` against `tools/py_stats.py`: the expected values in `data/stats.json` are Python's,
//! written by `tools/stats_cases.py`. They hold the edges: no rows, none or all of them, as many
//! lost as gained, fewer than 3 pairs, an x that does not vary.
use capri_core::model::Rate;
use capri_core::stats::{fit, inv_norm_cdf, mcnemar, round, sdt, wilson, Fit};
use serde::de::DeserializeOwned;
use serde_json::Value;

/// The cases of one function, as `(arguments, Python's answer)`.
fn cases<A: DeserializeOwned, T: DeserializeOwned>(name: &str) -> Vec<(A, T)> {
    let all: Value = serde_json::from_str(include_str!("data/stats.json")).unwrap();
    let cases: Vec<(A, T)> = serde_json::from_value(all[name].clone()).unwrap();
    assert!(cases.len() >= 20, "{name}: {} cases", cases.len());
    cases
}

#[test]
fn wilson_is_pythons() {
    let cases = cases::<(usize, usize), (Option<f64>, Option<f64>)>("wilson");
    for ((k, n), want) in &cases {
        assert_eq!(wilson(*k, *n).unzip(), *want, "wilson({k}, {n})");
    }
    let edge = |k, n| cases.iter().any(|(args, _)| *args == (k, n));
    assert!(edge(0, 0) && edge(0, 40) && edge(40, 40));
    assert_eq!(wilson(0, 0), None);
    assert_eq!(wilson(0, 40), Some((0.0, 0.088)));
    assert_eq!(wilson(40, 40), Some((0.912, 1.0)));
}

#[test]
fn the_exact_test_is_pythons() {
    let cases = cases::<(usize, usize), f64>("mcnemar");
    for ((lost, gained), want) in &cases {
        assert_eq!(mcnemar(*lost, *gained), *want, "mcnemar({lost}, {gained})");
    }
    assert!(cases.iter().filter(|((lost, gained), _)| lost == gained).count() >= 3);
    assert_eq!(mcnemar(0, 0), 1.0);
    assert_eq!(mcnemar(5, 5), 1.0);
    // 2 · C(6, 0) / 2⁶ is 0.03125 exactly: the tie goes to the even digit, as Python's `round` sends it.
    assert_eq!(mcnemar(0, 6), 0.0312);
}

#[test]
fn sensitivity_and_bias_are_pythons() {
    for ((hits, needs, false_alarms, no_tool), want) in cases::<(usize, usize, usize, usize), (f64, f64)>("sdt") {
        assert_eq!(sdt(hits, needs, false_alarms, no_tool), want, "sdt({hits}, {needs}, {false_alarms}, {no_tool})");
    }
    // Calling on every row that needs a tool and on none that does not is still a finite number.
    assert_eq!(sdt(17, 17, 0, 17), (3.83, 0.0));
    assert_eq!(sdt(8, 16, 8, 16), (0.0, 0.0));
}

/// To 15 digits, not to the bit: CPython's C build of the same polynomials fuses each multiply
/// and add on arm64 and not on x86, so its last bit is the platform's. `sdt` rounds to two places.
#[test]
fn the_inverse_normal_cdf_is_pythons() {
    for (p, want) in cases::<f64, f64>("z") {
        let got = inv_norm_cdf(p);
        assert!((got - want).abs() <= 1e-15 * want.abs(), "inv_norm_cdf({p:e}): {got} against {want}");
    }
}

#[test]
fn the_fit_is_pythons() {
    let cases = cases::<Vec<(f64, f64)>, Option<(f64, f64, usize)>>("fit");
    for (pairs, want) in &cases {
        let want = want.map(|(slope, offset, n)| Fit { slope, offset, n });
        assert_eq!(fit(pairs), want, "fit({pairs:?})");
    }
    let none = |wanted: fn(&[(f64, f64)]) -> bool| cases.iter().any(|(pairs, want)| wanted(pairs) && want.is_none());
    assert!(none(|pairs| pairs.len() < 3) && none(|pairs| pairs.len() >= 3 && pairs.iter().all(|p| p.0 == pairs[0].0)));
    assert_eq!(fit(&[(1.0, 2.0), (2.0, 3.0)]), None);
    assert_eq!(fit(&[(2.0, 1.0), (2.0, 5.0), (2.0, 9.0)]), None);
    assert_eq!(fit(&[(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]), Some(Fit { slope: 1.0, offset: 0.0, n: 3 }));
    // A sum that overflows has no line JSON can hold.
    assert_eq!(fit(&[(1e200, 1e200), (-1e200, -1e200), (0.0, 0.0)]), None);
}

#[test]
fn a_rate_prints_its_count_and_its_interval() {
    assert_eq!(Rate::new(74, 75).to_string(), "74/75 (93–100%)");
    assert_eq!(Rate::new(0, 40).to_string(), "0/40 (0–9%)");
    assert_eq!(Rate::new(0, 0).to_string(), "n/a");
    assert_eq!(serde_json::to_value(Rate::new(0, 0)).unwrap(), serde_json::json!({"k": 0, "n": 0, "lo": null, "hi": null}));
    assert_eq!(serde_json::to_value(Rate::new(3, 40)).unwrap(), serde_json::json!({"k": 3, "n": 40, "lo": 0.026, "hi": 0.199}));
    assert_eq!(round(0.03125, 4), 0.0312);
}
