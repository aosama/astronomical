//! Unified multi-mode test fixture executable for `astronomical-inference-worker`.
//!
//! Dispatches `astronomical-inference-worker-scripted-worker` and
//! `astronomical-inference-worker-stubborn-eof-worker` from one compiled binary
//! via `--fixture-mode` or `argv[0]` symlink name.

use std::path::Path;

mod scripted_worker;
mod stubborn_eof_worker;

fn main() {
    let mode_name = resolve_fixture_mode_name();
    match mode_name.as_str() {
        "astronomical-inference-worker-scripted-worker" => {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("the scripted-worker fixture runtime should initialize");
            runtime.block_on(scripted_worker::run());
        }
        "astronomical-inference-worker-stubborn-eof-worker" => {
            stubborn_eof_worker::run();
        }
        unknown_mode => {
            panic!("unknown astronomical-inference-worker-test-fixture mode: {unknown_mode}");
        }
    }
}

fn resolve_fixture_mode_name() -> String {
    let arguments: Vec<String> = std::env::args().collect();
    for argument_pair in arguments.windows(2) {
        if argument_pair[0] == "--fixture-mode" {
            return argument_pair[1].clone();
        }
    }
    arguments
        .first()
        .and_then(|program_path| Path::new(program_path).file_stem())
        .and_then(|stem| stem.to_str())
        .unwrap_or("astronomical-inference-worker-test-fixture")
        .to_owned()
}
