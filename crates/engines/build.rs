//! Which llama-cpp-2 and which llama.cpp this build carries, for `gguf::Session::describe`:
//! the crate's version and commit from Cargo.lock, and the llama.cpp commit from the checkout
//! cargo built it from. Neither is something the libraries say at run time.
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock");
    println!("cargo:rerun-if-changed={}", lock.display());
    let text = std::fs::read_to_string(&lock).unwrap_or_default();
    // [[package]] name = "llama-cpp-2", then its version and source lines.
    let package = text.split("[[package]]").find(|p| p.contains("name = \"llama-cpp-2\"")).unwrap_or_default();
    let field = |name: &str| package.lines().find_map(|l| l.strip_prefix(&format!("{name} = \""))).map(|v| v.trim_end_matches('"').to_string());
    let version = field("version").unwrap_or_else(|| "unknown".into());
    // A git source ends in `#<commit>`.
    let commit = field("source").and_then(|s| s.rsplit_once('#').map(|(_, c)| c.to_string()));
    let llama_cpp = commit.as_deref().and_then(llama_cpp_commit).unwrap_or_else(|| "unknown".into());
    let version = match &commit {
        Some(c) => format!("{version} ({})", &c[..c.len().min(8)]),
        None => version,
    };
    println!("cargo:rustc-env=CAPRI_LLAMA_CPP_2={version}");
    println!("cargo:rustc-env=CAPRI_LLAMA_CPP={llama_cpp}");
}

/// The commit of the llama.cpp submodule in cargo's checkout of llama-cpp-rs at `commit`.
fn llama_cpp_commit(commit: &str) -> Option<String> {
    let home = std::env::var_os("CARGO_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")))?;
    let short = commit.get(..7)?;
    for repo in std::fs::read_dir(home.join("git/checkouts")).ok()?.flatten() {
        if !repo.file_name().to_string_lossy().starts_with("llama-cpp-rs-") {
            continue;
        }
        let source = repo.path().join(short).join("llama-cpp-sys-2/llama.cpp");
        let out = Command::new("git").arg("-C").arg(&source).args(["rev-parse", "HEAD"]).output().ok()?;
        let head = String::from_utf8_lossy(&out.stdout).trim().to_string();
        // A folder that is no git checkout answers with the commit of whatever is around it, or nothing.
        let inside = Command::new("git").arg("-C").arg(&source).args(["rev-parse", "--show-toplevel"]).output().ok()?;
        if out.status.success() && head.len() == 40 && std::fs::canonicalize(String::from_utf8_lossy(&inside.stdout).trim()).ok() == std::fs::canonicalize(&source).ok() {
            return Some(head);
        }
    }
    None
}
