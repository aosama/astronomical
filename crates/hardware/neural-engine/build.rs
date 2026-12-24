//! Compiles the Objective-C Core ML bridge and links the Apple frameworks it
//! needs.
//!
//! The bridge is Objective-C rather than Swift because Core ML's full
//! Objective-C surface (compute plans, IOSurface-backed multi-arrays,
//! prediction options) is reachable from plain `clang` through the `cc`
//! crate, so the crate builds with Cargo alone: no Swift package, no Xcode
//! project, no extra toolchain step.

fn main() {
    println!("cargo:rerun-if-changed=native/core_ml_common.h");
    println!("cargo:rerun-if-changed=native/core_ml_common.m");
    println!("cargo:rerun-if-changed=native/core_ml_graph_internal.h");
    println!("cargo:rerun-if-changed=native/core_ml_graph_bridge.m");
    println!("cargo:rerun-if-changed=native/core_ml_state_and_placement.m");
    println!("cargo:rerun-if-changed=native/metal_ternary_lm_head.h");
    println!("cargo:rerun-if-changed=native/metal_ternary_lm_head.m");
    println!("cargo:rerun-if-changed=native/metal_ternary_lm_head.metal");
    println!("cargo:rerun-if-changed=native/system_wired_memory.c");
    println!("cargo:rerun-if-changed=native/core_ml_unavailable.c");
    // Core ML exists only on macOS. Elsewhere the crate links a bridge that
    // reports Core ML as unavailable, so its API and callers stay the same.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        compile_core_ml_bridge();
    } else {
        cc::Build::new()
            .file("native/core_ml_unavailable.c")
            .warnings_into_errors(true)
            .compile("astronomical_core_ml_bridge");
    }
}

fn compile_core_ml_bridge() {
    cc::Build::new()
        .file("native/core_ml_common.m")
        .file("native/core_ml_graph_bridge.m")
        .file("native/core_ml_state_and_placement.m")
        .file("native/metal_ternary_lm_head.m")
        .file("native/system_wired_memory.c")
        .flag("-fobjc-arc")
        .flag("-fmodules")
        // The worker links this bridge and supports macOS 14.0, so anything
        // newer stays weak: MLComputePlan (14.4) is guarded at run time, and an
        // ML Program this OS cannot compile fails its load instead of the
        // worker failing to launch.
        .flag("-mmacosx-version-min=14.0")
        .warnings_into_errors(true)
        .compile("astronomical_core_ml_bridge");
    for framework in ["CoreML", "Foundation", "CoreVideo", "IOSurface", "Metal"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    link_clang_runtime();
}

/// `@available` compiles to a call into clang's own runtime
/// (`__isPlatformVersionAtLeast`), which rustc does not link: a release test
/// binary that keeps the bridge failed to link without it. The runtime sits
/// beside the compiler `cc` already picked, so ask that compiler where.
fn link_clang_runtime() {
    let compiler = cc::Build::new().get_compiler();
    let runtime_directory_query = std::process::Command::new(compiler.path())
        .arg("--print-runtime-dir")
        .output();
    let Ok(runtime_directory_output) = runtime_directory_query else {
        println!("cargo:warning=the C compiler did not say where its runtime is");
        return;
    };
    let runtime_directory = String::from_utf8_lossy(&runtime_directory_output.stdout);
    println!(
        "cargo:rustc-link-search=native={}",
        runtime_directory.trim()
    );
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
}
