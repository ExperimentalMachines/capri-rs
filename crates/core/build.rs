//! `include_dir!` makes cargo watch the suite files it read, not their folders. Without this, a new
//! suite or a new file in one stays out of the binary until something else changes.
fn main() {
    println!("cargo:rerun-if-changed=../../data/suites");
}
