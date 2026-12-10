//! The report's statistics: small pure functions, each the formula `docs/additions.md` names.
//! `tools/py_stats.py` holds the same formulas in Python; `tests/stats.rs` checks one against the other.
use num_bigint::BigUint;
use serde::{Deserialize, Serialize};

/// The 97.5th percentile of the standard normal: the z of a two-sided 95% interval.
pub const Z95: f64 = 1.959963984540054;

/// `round(x, places)` as Python rounds: the nearest decimal to the exact value, ties to even.
pub fn round(x: f64, places: usize) -> f64 {
    format!("{x:.places$}").parse().expect("a rounded float")
}

/// The 95% Wilson score interval of `k` out of `n`, as fractions rounded to three places.
/// `None` when `n` is 0.
///
/// With p = k / n and z = [`Z95`]:
/// centre = (p + z² / 2n) / (1 + z² / n), half = z · √(p(1 − p) / n + z² / 4n²) / (1 + z² / n),
/// and the interval is centre ± half, cut to [0, 1].
pub fn wilson(k: usize, n: usize) -> Option<(f64, f64)> {
    if n == 0 {
        return None;
    }
    let (z, n) = (Z95, n as f64);
    let (p, d) = (k as f64 / n, 1.0 + z * z / n);
    let centre = (p + z * z / (2.0 * n)) / d;
    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / d;
    Some((round((centre - half).max(0.0), 3), round((centre + half).min(1.0), 3)))
}

/// The exact two-sided McNemar test on the rows that changed: how likely a split at least as
/// uneven as `lost` against `gained` is when a changed row is as likely to lose a call as to gain one.
///
/// min(1, 2 · Σ_{i ≤ min(lost, gained)} C(n, i) / 2ⁿ) with n = lost + gained, 1 when n is 0,
/// rounded to four places. The sum is exact, so a tie at the fifth place (1/32) rounds as Python's does.
pub fn mcnemar(lost: usize, gained: usize) -> f64 {
    let n = lost + gained;
    if n == 0 {
        return 1.0;
    }
    let (mut term, mut tail) = (BigUint::from(1u8), BigUint::ZERO);
    for i in 0..=lost.min(gained) {
        tail += &term;
        term = term * (n - i) / (i + 1);
    }
    // 2 · tail / 2ⁿ: the leading 64 bits of the tail, the rest folded into the last one, scaled.
    let drop = tail.bits().saturating_sub(64);
    let sticky = u64::from(tail.trailing_zeros().is_some_and(|zeros| zeros < drop));
    let lead = u64::try_from(&tail >> drop).expect("64 bits") | sticky;
    let exponent = drop as i64 + 1 - n as i64;
    // Under 2⁻¹⁰⁰⁰ the answer is 0 at four places, and the power would leave the range of a double.
    let p = if exponent < -1000 { 0.0 } else { lead as f64 * 2f64.powi(exponent as i32) };
    round(p.min(1.0), 4)
}

/// Sensitivity and bias (signal detection) with the log-linear correction, so a rate of 0 or 1
/// stays finite: how well calling tells rows that need a tool from rows that need none, and
/// which way the engine leans.
///
/// With H = (hits + 0.5) / (needs + 1) and F = (false alarms + 0.5) / (no-tool + 1):
/// sensitivity = Z(H) − Z(F) and bias = −(Z(H) + Z(F)) / 2, Z the inverse normal CDF, both
/// rounded to two places. Negative bias leans towards calling.
pub fn sdt(hits: usize, needs: usize, false_alarms: usize, no_tool: usize) -> (f64, f64) {
    let h = inv_norm_cdf((hits as f64 + 0.5) / (needs as f64 + 1.0));
    let f = inv_norm_cdf((false_alarms as f64 + 0.5) / (no_tool as f64 + 1.0));
    (round(h - f, 2), round(-(h + f) / 2.0, 2))
}

/// A least-squares line.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fit {
    pub slope: f64,
    pub offset: f64,
    pub n: usize,
}

/// Least squares of y on x: slope = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)², offset = ȳ − slope · x̄, both
/// rounded to three places. `None` under 3 pairs or when x does not vary.
///
/// Divergence from `py_stats.fit`: `None` too when a sum overflows, where Python answers with an
/// infinity or a NaN that JSON cannot hold.
pub fn fit(pairs: &[(f64, f64)]) -> Option<Fit> {
    let n = pairs.len();
    if n < 3 {
        return None;
    }
    let (mx, my) = (py_sum(pairs.iter().map(|p| p.0)) / n as f64, py_sum(pairs.iter().map(|p| p.1)) / n as f64);
    let sxx = py_sum(pairs.iter().map(|(x, _)| (x - mx) * (x - mx)));
    if sxx == 0.0 {
        return None;
    }
    let slope = py_sum(pairs.iter().map(|(x, y)| (x - mx) * (y - my))) / sxx;
    let offset = my - slope * mx;
    (slope.is_finite() && offset.is_finite()).then(|| Fit { slope: round(slope, 3), offset: round(offset, 3), n })
}

/// Python's `sum` of floats (3.12 on): Neumaier's compensated summation.
fn py_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut total, mut lost) = (0.0f64, 0.0f64);
    for x in values {
        let t = total + x;
        lost += if total.abs() >= x.abs() { (total - t) + x } else { (x - t) + total };
        total = t;
    }
    if lost != 0.0 && lost.is_finite() { total + lost } else { total }
}

/// The inverse of the standard normal CDF, as Python's `NormalDist().inv_cdf` computes it:
/// Wichura's algorithm AS241 (1988), good to about 16 digits. `p` is strictly between 0 and 1.
/// The last bit can differ from CPython's, whose C build fuses multiply and add where the
/// processor can.
pub fn inv_norm_cdf(p: f64) -> f64 {
    let horner = |coefficients: &[f64], r: f64| coefficients.iter().fold(0.0, |acc, c| acc * r + c);
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return horner(&CENTRE.0, r) * q / horner(&CENTRE.1, r);
    }
    let r = (-(if q <= 0.0 { p } else { 1.0 - p }).ln()).sqrt();
    let x = if r <= 5.0 { horner(&TAIL.0, r - 1.6) / horner(&TAIL.1, r - 1.6) } else { horner(&FAR_TAIL.0, r - 5.0) / horner(&FAR_TAIL.1, r - 5.0) };
    if q < 0.0 { -x } else { x }
}

/// AS241's coefficients, numerator and denominator, highest power first.
type Rational = ([f64; 8], [f64; 8]);

const CENTRE: Rational = (
    [
        2.509_080_928_730_122_672_7e3,
        3.343_057_558_358_812_810_5e4,
        6.726_577_092_700_870_085_3e4,
        4.592_195_393_154_987_145_7e4,
        1.373_169_376_550_946_112_5e4,
        1.971_590_950_306_551_442_7e3,
        1.331_416_678_917_843_774_5e2,
        3.387_132_872_796_366_608_0e0,
    ],
    [
        5.226_495_278_852_854_561_0e3,
        2.872_908_573_572_194_267_4e4,
        3.930_789_580_009_271_061_0e4,
        2.121_379_430_158_659_586_7e4,
        5.394_196_021_424_751_107_7e3,
        6.871_870_074_920_579_083_0e2,
        4.231_333_070_160_091_125_2e1,
        1.0,
    ],
);

const TAIL: Rational = (
    [
        7.745_450_142_783_414_076_40e-4,
        2.272_384_498_926_918_458_33e-2,
        2.417_807_251_774_506_117_70e-1,
        1.270_458_252_452_368_382_58e0,
        3.647_848_324_763_204_605_04e0,
        5.769_497_221_460_691_405_50e0,
        4.630_337_846_156_545_295_90e0,
        1.423_437_110_749_683_577_34e0,
    ],
    [
        1.050_750_071_644_416_843_24e-9,
        5.475_938_084_995_344_946_00e-4,
        1.519_866_656_361_645_719_66e-2,
        1.481_039_764_274_800_745_90e-1,
        6.897_673_349_851_000_045_50e-1,
        1.676_384_830_183_803_849_40e0,
        2.053_191_626_637_758_821_87e0,
        1.0,
    ],
);

const FAR_TAIL: Rational = (
    [
        2.010_334_399_292_288_132_65e-7,
        2.711_555_568_743_487_578_15e-5,
        1.242_660_947_388_078_438_60e-3,
        2.653_218_952_657_612_309_30e-2,
        2.965_605_718_285_048_912_30e-1,
        1.784_826_539_917_291_335_80e0,
        5.463_784_911_164_114_369_90e0,
        6.657_904_643_501_103_777_20e0,
    ],
    [
        2.044_263_103_389_939_785_64e-15,
        1.421_511_758_316_445_888_70e-7,
        1.846_318_317_510_054_681_80e-5,
        7.868_691_311_456_132_591_00e-4,
        1.487_536_129_085_061_485_25e-2,
        1.369_298_809_227_358_053_10e-1,
        5.998_322_065_558_879_376_90e-1,
        1.0,
    ],
);
