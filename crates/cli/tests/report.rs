//! `capri report` on every saved run writes the report saved beside its rows, and `--control`.
//!
//! When the report changes on purpose: `cargo build && tools/make_golden.py`, then read
//! `git diff tests/golden` before committing it.
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn golden(run: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden").join(run)
}

/// `capri report` with a run's `args.json`, its paths made absolute, and `more`.
fn report(run: &Path, more: &[&str], out: &Path) -> Output {
    let args: Vec<String> = serde_json::from_str(&std::fs::read_to_string(run.join("args.json")).unwrap()).unwrap();
    let rows = format!("{}/rows/", run.display());
    let args = args.iter().map(|a| if a.starts_with("rows/") { a.replacen("rows/", &rows, 1) } else { a.replacen("=rows/", &format!("={rows}"), 1) });
    let _ = std::fs::remove_dir_all(out);
    Command::new(env!("CARGO_BIN_EXE_capri")).arg("report").args(args).args(more).arg("--out").arg(out).output().unwrap()
}

fn json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn each_saved_run_gives_its_saved_report() {
    let mut runs: Vec<PathBuf> = std::fs::read_dir(golden("")).unwrap().map(|e| e.unwrap().path()).filter(|p| p.join("args.json").exists()).collect();
    runs.sort();
    assert!(runs.len() >= 4, "found {} saved runs", runs.len());
    for run in runs {
        let name = run.file_name().unwrap().to_str().unwrap();
        let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("golden").join(name);
        let done = report(&run, &[], &out);
        assert!(done.status.success(), "{name}: {}", String::from_utf8_lossy(&done.stderr));
        let stale = "the report changed: run tools/make_golden.py and read the diff";
        assert!(std::fs::read_to_string(out.join("report.md")).unwrap() == std::fs::read_to_string(run.join("report.md")).unwrap(), "{name}/report.md: {stale}");
        assert!(json(&out.join("report.json")) == json(&run.join("report.json")), "{name}/report.json: {stale}");
    }
}

#[test]
fn a_control_is_one_of_the_files() {
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("control");
    let (gguf, pte) = ("LFM3-1.7B-Q4_K_M.gguf", "lfm_3_1_7b_xnnpack_8da4w.pte");
    let done = report(&golden("lfm3-40"), &["--control", pte], &out);
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    let built = json(&out.join("report.json"));
    // The file flips 3 of 40 rows and the control 1 of 40; they share none.
    let control = &built["diff"]["search"][gguf]["control"];
    assert_eq!((control["name"].as_str(), &control["flips"]["k"], &control["excess"]), (Some(pte), &Value::from(1), &Value::from(5.0)));
    assert_eq!((&control["file_only"], &control["control_only"], &control["p_exact"]), (&Value::from(3), &Value::from(1), &Value::from(0.625)));
    assert!(built["diff"]["search"][pte].get("control").is_none());
    let md = String::from_utf8(done.stdout).unwrap();
    assert!(md.contains(&format!("  - Quantisation effect: +5.0 points of churn over the control `{pte}`, whose own churn is 1/40 (0–13%).")), "{md}");

    for (name, says) in [("f16.gguf", "no engine of that name; the engines are LFM3-1.7B-Q4_K_M.gguf, lfm_3_1_7b_xnnpack_8da4w.pte"), ("reference", "the control is a file")] {
        let refused = report(&golden("lfm3-40"), &["--control", name], &out);
        let message = String::from_utf8_lossy(&refused.stderr).to_string();
        assert!(!refused.status.success() && message.contains(says), "{message}");
    }
}
