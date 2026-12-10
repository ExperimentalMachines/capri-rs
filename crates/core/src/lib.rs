//! Everything capri does that is not running a model: load the cases, read the calls out of a
//! reply, grade each row, and write the report. Ported from the Python capri, whose output on the
//! saved runs is the reference (`tests/golden`, `tools/diff.py`).
pub mod grade;
pub mod model;
pub mod parse;
pub mod report;
pub mod run;
pub mod stats;
pub mod suites;
