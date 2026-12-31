//! Compiles the Objective-C Core ML bridge and the weak-linked macOS 27+ Swift
//! CoreAI bridge, linking the Apple frameworks they require.
//!
//! Core ML uses Objective-C through `cc` so macOS 14+ APIs compile directly
//! with `clang`. Apple's `CoreAI.framework` (macOS 27+) is Swift-only, so when
//! the active macOS SDK provides `CoreAI.framework` and `swiftc`, this build
//! script compiles `native/core_ai_bridge.swift` targeting `macosx14.0` with
//! `@_weakLinked import CoreAI`. `swiftc` embeds `LC_LINKER_OPTION`
//! (`-weak_framework CoreAI` and weak Swift overlay dylibs) directly in the
//! Mach-O object archive, so every downstream binary launches cleanly on
//! macOS 14–26 while unlocking native `CoreAI` ahead-of-time `.aimodelc` and
//! persistent `AIModelCache` execution on macOS 27+.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=native/core_ml_common.h");
    println!("cargo:rerun-if-changed=native/core_ml_common.m");
    println!("cargo:rerun-if-changed=native/core_ml_graph_internal.h");
    println!("cargo:rerun-if-changed=native/core_ml_graph_bridge.m");
    println!("cargo:rerun-if-changed=native/core_ml_state_and_placement.m");
    println!("cargo:rerun-if-changed=native/core_ml_tiled_pipeline.m");
    println!("cargo:rerun-if-changed=native/metal_ternary_lm_head.h");
    println!("cargo:rerun-if-changed=native/metal_ternary_lm_head.m");
    println!("cargo:rerun-if-changed=native/metal_ternary_lm_head.metal");
    println!("cargo:rerun-if-changed=native/system_wired_memory.c");
    println!("cargo:rerun-if-changed=native/core_ml_unavailable.c");
    println!("cargo:rerun-if-changed=native/core_ai_bridge.swift");
    println!("cargo:rerun-if-changed=native/core_ai_unavailable.c");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        compile_core_ml_bridge();
        compile_core_ai_bridge_macos();
    } else {
        cc::Build::new()
            .file("native/core_ml_unavailable.c")
            .warnings_into_errors(true)
            .compile("astronomical_core_ml_bridge");
        compile_core_ai_unavailable_stub();
    }
}

fn compile_core_ml_bridge() {
    cc::Build::new()
        .file("native/core_ml_common.m")
        .file("native/core_ml_graph_bridge.m")
        .file("native/core_ml_state_and_placement.m")
        .file("native/core_ml_tiled_pipeline.m")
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

fn compile_core_ai_bridge_macos() {
    let Some((sdk_path, swiftc_path)) = probe_core_ai_sdk_and_swiftc() else {
        compile_core_ai_unavailable_stub();
        return;
    };
    let out_directory = PathBuf::from(std::env::var("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let object_path = out_directory.join("core_ai_bridge.o");
    let archive_path = out_directory.join("libastronomical_core_ai_bridge.a");
    let swift_target = swift_deployment_target();

    let compile_status = Command::new(&swiftc_path)
        .args([
            "-warnings-as-errors",
            "-parse-as-library",
            "-O",
            "-emit-object",
            "-sdk",
            &sdk_path.to_string_lossy(),
            "-target",
            &swift_target,
            "native/core_ai_bridge.swift",
            "-o",
            &object_path.to_string_lossy(),
        ])
        .status();
    assert!(
        compile_status.is_ok_and(|status| status.success()),
        "swiftc failed to compile native/core_ai_bridge.swift"
    );

    if archive_path.exists() {
        let _ = std::fs::remove_file(&archive_path);
    }
    let archive_status = Command::new("ar")
        .arg("crs")
        .arg(&archive_path)
        .arg(&object_path)
        .status();
    assert!(
        archive_status.is_ok_and(|status| status.success()),
        "ar failed to archive libastronomical_core_ai_bridge.a"
    );

    println!("cargo:rustc-link-search=native={}", out_directory.display());
    // Link against the macOS SDK's `/usr/lib/swift` TBDs rather than the
    // toolchain's `usr/lib/swift/macosx` back-deployment dylibs: on macOS 14+,
    // `/usr/lib/swift/libswift_Concurrency.dylib` lives in the OS dyld shared
    // cache, whereas the toolchain copy uses `@rpath/libswift_Concurrency.dylib`
    // and would fail to launch standalone Rust binaries without an rpath entry.
    let sdk_swift_lib = sdk_path.join("usr/lib/swift");
    if sdk_swift_lib.is_dir() {
        stage_system_swift_concurrency_tbd(&sdk_swift_lib, &out_directory);
        println!("cargo:rustc-link-search=native={}", sdk_swift_lib.display());
    }
    println!("cargo:rustc-link-lib=static=astronomical_core_ai_bridge");
}

/// Strips `$ld$previous$@rpath/libswift_Concurrency.dylib` from a staged copy of
/// the SDK's `libswift_Concurrency.tbd` in `out_directory` so `ld` records
/// `/usr/lib/swift/libswift_Concurrency.dylib` (in macOS 14+'s dyld shared
/// cache) instead of `@rpath/libswift_Concurrency.dylib`, which standalone Cargo
/// binaries and test executables do not embed an `LC_RPATH` for.
fn stage_system_swift_concurrency_tbd(sdk_swift_lib: &Path, out_directory: &Path) {
    let source_tbd = sdk_swift_lib.join("libswift_Concurrency.tbd");
    let Ok(contents) = std::fs::read_to_string(source_tbd) else {
        return;
    };
    let filtered = contents
        .replace(
            "'$ld$previous$@rpath/libswift_Concurrency.dylib$$1$10.9$12.0$$',",
            "",
        )
        .replace(
            "'$ld$previous$@rpath/libswift_Concurrency.dylib$$6$13.1$15.0$$',",
            "",
        );
    let _ = std::fs::write(out_directory.join("libswift_Concurrency.tbd"), filtered);
}

fn compile_core_ai_unavailable_stub() {
    cc::Build::new()
        .file("native/core_ai_unavailable.c")
        .warnings_into_errors(true)
        .compile("astronomical_core_ai_bridge");
}

fn probe_core_ai_sdk_and_swiftc() -> Option<(PathBuf, PathBuf)> {
    let sdk_output = Command::new("xcrun").arg("--show-sdk-path").output().ok()?;
    if !sdk_output.status.success() {
        return None;
    }
    let sdk_path = PathBuf::from(String::from_utf8_lossy(&sdk_output.stdout).trim());
    if !sdk_path
        .join("System/Library/Frameworks/CoreAI.framework")
        .exists()
    {
        return None;
    }
    let swiftc_output = Command::new("xcrun")
        .args(["--find", "swiftc"])
        .output()
        .ok()?;
    if !swiftc_output.status.success() {
        return None;
    }
    let swiftc_path = PathBuf::from(String::from_utf8_lossy(&swiftc_output.stdout).trim());
    swiftc_path.is_file().then_some((sdk_path, swiftc_path))
}

fn swift_deployment_target() -> String {
    let cargo_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| "aarch64".into());
    let swift_arch = match cargo_arch.as_str() {
        "aarch64" => "arm64",
        other => other,
    };
    format!("{swift_arch}-apple-macosx14.0")
}

/// `@available` compiles to a call into clang's own runtime
/// (`__isPlatformVersionAtLeast`), which rustc does not link: a release test
/// binary that keeps the bridge failed to link without it. The runtime sits
/// beside the compiler `cc` already picked, so ask that compiler where.
fn link_clang_runtime() {
    let compiler = cc::Build::new().get_compiler();
    let runtime_directory_query = Command::new(compiler.path())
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
