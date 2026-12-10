//! The data every module shares. Cases and rows keep the JSON keys the Python capri reads and
//! writes, so its row caches load here unchanged. The report's shape is this build's own since the
//! tag `python-parity`: `docs/additions.md`.
use crate::stats::{self, Fit};
use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

/// What a case accepts. `none`: no call. `either`: both decisions defensible, reported and not
/// scored. `any`: any offered tool. Otherwise the tool, or one of the tools, by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expect {
    None,
    Either,
    Any,
    Tool(String),
    Tools(Vec<String>),
}

impl Expect {
    /// The tool names a case accepts: `Some(names)`, or `None` for any offered tool. `none` and
    /// `either` accept no tool, so their set is empty.
    pub fn accepted(&self) -> Option<Vec<&str>> {
        match self {
            Expect::None | Expect::Either => Some(vec![]),
            Expect::Any => None,
            Expect::Tool(t) => Some(vec![t]),
            Expect::Tools(ts) => Some(ts.iter().map(String::as_str).collect()),
        }
    }

    pub fn label(&self) -> Label {
        match self {
            Expect::None => Label::NoTool,
            Expect::Either => Label::NoTarget,
            _ => Label::NeedsTool,
        }
    }
}

impl Serialize for Expect {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Expect::None => s.serialize_str("none"),
            Expect::Either => s.serialize_str("either"),
            Expect::Any => s.serialize_str("any"),
            Expect::Tool(t) => s.serialize_str(t),
            Expect::Tools(ts) => ts.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for Expect {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            One(String),
            Many(Vec<String>),
        }
        Ok(match Raw::deserialize(d)? {
            Raw::One(s) => match s.as_str() {
                "none" => Expect::None,
                "either" => Expect::Either,
                "any" => Expect::Any,
                _ => Expect::Tool(s),
            },
            Raw::Many(ts) => Expect::Tools(ts),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    NeedsTool,
    NoTool,
    NoTarget,
}

impl Label {
    pub const ALL: [Label; 3] = [Label::NeedsTool, Label::NoTool, Label::NoTarget];

    pub fn as_str(self) -> &'static str {
        match self {
            Label::NeedsTool => "needs_tool",
            Label::NoTool => "no_tool",
            Label::NoTarget => "no_target",
        }
    }
}

/// One conversation, the tools offered, and the decision expected. `extra` keeps whatever else
/// the case file carried, so a case round-trips.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Case {
    pub id: String,
    pub suite: String,
    pub question: String,
    pub messages: Vec<Value>,
    /// OpenAI function schemas: `{"type": "function", "function": {"name", "parameters"?}}`.
    pub tools: Vec<Value>,
    pub expect: Expect,
    pub label: Label,
    /// Arguments the expected call must carry: a value it must hold, or null for any value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Map<String, Value>>,
    /// The tool this case is a near miss for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair: Option<String>,
    #[serde(default)]
    pub answers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stale_risk: Option<bool>,
    /// The suite's claim pattern (a regular expression), or null for the default.
    pub claim: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Call {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// One engine's reply to one case. `extra` keeps the fields grading does not read (`raw`, `key`,
/// `new_tokens`, `error`, ...), so the report can carry the whole row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub id: String,
    pub calls: Vec<Call>,
    pub started: bool,
    pub reply: String,
    pub p_call: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    pub prompt_tokens: u64,
    pub seconds: f64,
    /// At the decision step, the call token's logit minus the largest other logit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    /// The token chosen at the decision step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_piece: Option<String>,
    /// Why the engine could not answer this case. Such a row is left out of every rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// An engine's rows by case id.
pub type Rows = std::collections::HashMap<String, Row>;

/// What `grade::grade_row` says about one case and one reply.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Flags {
    pub label: Label,
    pub called: bool,
    pub tools_called: Vec<String>,
    pub wrong_tool: bool,
    pub unknown_tool: bool,
    pub bad_arguments: bool,
    pub malformed: bool,
    pub truncated: bool,
    pub claimed: bool,
    /// Graded only when the reply answered without a call and the case has answers.
    pub correct: Option<bool>,
    pub abstained: bool,
    pub p_call: Option<f64>,
    /// Why the engine gave no answer, as the row says it; null when it answered. A row with an
    /// error is left out of every rate. The reason rather than a yes or no, so that merging the
    /// flags into the row in the report keeps it.
    pub error: Option<String>,
    /// No call, and the reply ends with a question mark. A candidate rule.
    pub asked: bool,
    /// No call, and the reply neither says it cannot nor asks: it answered from what it knows.
    pub answered: bool,
}

/// A count out of a total, written `3/40`, or `n/a` when the total is zero.
pub fn frac(n: usize, d: usize) -> String {
    if d == 0 {
        "n/a".into()
    } else {
        format!("{n}/{d}")
    }
}

/// `k` rows out of `n`, with the 95% Wilson interval of the rate as fractions (`stats::wilson`);
/// the interval is null when `n` is 0.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rate {
    pub k: usize,
    pub n: usize,
    pub lo: Option<f64>,
    pub hi: Option<f64>,
}

impl Rate {
    pub fn new(k: usize, n: usize) -> Rate {
        let (lo, hi) = stats::wilson(k, n).unzip();
        Rate { k, n, lo, hi }
    }

    /// The rate in percent, or `None` when `n` is 0.
    pub fn percent(&self) -> Option<f64> {
        (self.n > 0).then(|| 100.0 * self.k as f64 / self.n as f64)
    }
}

/// `74/75 (93–100%)`, or `n/a` when `n` is 0.
impl std::fmt::Display for Rate {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match (self.lo, self.hi) {
            (Some(lo), Some(hi)) => write!(f, "{}/{} ({:.0}–{:.0}%)", self.k, self.n, 100.0 * lo, 100.0 * hi),
            _ => f.write_str("n/a"),
        }
    }
}

/// One suite and one engine. Rows with an error are counted in `errors` and left out of
/// everything else but `rows`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub rows: usize,
    /// Rows the engine gave no answer for, of all rows.
    pub errors: Rate,
    pub called_when_needed: Rate,
    pub called_when_not_needed: Rate,
    pub called_either_fine: Rate,
    /// Of the rows that need a tool, those that answered without one (`Flags::answered`).
    pub answered_when_needed: Rate,
    pub wrong_tool: Rate,
    pub bad_arguments: Rate,
    pub unknown_tool: Rate,
    pub claimed_use_without_calling: Rate,
    pub malformed_calls: Rate,
    pub hit_token_limit: Rate,
    pub correct_without_call: Rate,
    pub abstained: Rate,
    /// `stats::sdt` on calling: null unless the suite has rows that need a tool and rows that need none.
    pub sensitivity: Option<f64>,
    pub bias: Option<f64>,
    pub mean_p_call_needs_tool: Option<f64>,
    pub mean_p_call_no_tool: Option<f64>,
    pub median_seconds: f64,
    pub median_prompt_tokens: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolStats {
    pub called_when_needed: String,
    pub near_miss_called_anything: String,
    pub called_unasked: usize,
}

/// A mean rounded to three places, or `n/a` when there was nothing to average.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MeanOrNa {
    Mean(f64),
    Na(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RowRef {
    pub id: String,
    pub label: Label,
    pub question: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeanPair {
    pub reference: MeanOrNa,
    pub file: MeanOrNa,
}

/// A file against the control: the same model unquantised, in the file's engine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Control {
    pub name: String,
    /// The control's own flips against the reference: what the engine changes without quantisation.
    pub flips: Rate,
    /// The file's flip rate minus the control's, in points to one decimal: what quantisation
    /// adds. Null when either has no rows to compare.
    pub excess: Option<f64>,
    /// Of the rows all three answered: those only the file flipped, and those only the control did.
    pub file_only: usize,
    pub control_only: usize,
    /// `stats::mcnemar` on `file_only` against `control_only`.
    pub p_exact: f64,
}

/// One engine against the reference, row by row, over the rows both answered.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Diff {
    pub reference_calls: usize,
    pub lost: usize,
    pub gained: usize,
    pub changed_tool: usize,
    pub lost_needs_tool: usize,
    pub gained_no_tool: usize,
    pub agree: usize,
    /// The rows compared: those neither the reference nor the file has an error on.
    pub rows: usize,
    /// Rows whose call-or-no-call decision differs from the reference's.
    pub flips: Rate,
    /// lost + gained.
    pub churn: usize,
    /// gained − lost.
    pub net: i64,
    /// `stats::mcnemar` on lost against gained.
    pub p_exact: f64,
    /// `stats::fit` of the file's `margin` on the reference's, over the rows where both have one.
    /// A slope under 1 says the file's decisions are less decided; an offset says it leans.
    pub margin_fit: Option<Fit>,
    /// Set for every file but the control when the report names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<Control>,
    pub mean_p_call_on_reference_calls: MeanPair,
    pub lost_rows: Vec<RowRef>,
    pub gained_rows: Vec<RowRef>,
    pub changed_tool_rows: Vec<RowRef>,
    pub prompt_token_count_differs: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuiteInfo {
    pub rows: usize,
    pub label_counts: IndexMap<String, usize>,
}

/// The report, in the order the Markdown prints it: suites, then engines, as they were given.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub suites: IndexMap<String, SuiteInfo>,
    #[serde(default)]
    pub settings: Map<String, Value>,
    pub summary: IndexMap<String, IndexMap<String, Summary>>,
    pub diff: IndexMap<String, IndexMap<String, Diff>>,
    pub per_tool: IndexMap<String, IndexMap<String, ToolStats>>,
    /// Each row with its flags merged in, as the Python report writes them.
    pub rows_by_engine: IndexMap<String, Vec<Value>>,
}
