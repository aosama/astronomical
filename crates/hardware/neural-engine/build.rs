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
//!
//! When `ASTRONOMICAL_NEURAL_ENGINE_BRIDGE_CACHE_DIR` is set (used by CI),
//! the compiled static archives are keyed by a SHA-256 digest of every bridge
//! source file, compiler/SDK version output, and target settings so CI skips
//! the ~20s Objective-C (`-fmodules`) and Swift compilation when unchanged.

use std::path::{Path, PathBuf};
use std::process::Command;

const BRIDGE_CACHE_ENV_VAR: &str = "ASTRONOMICAL_NEURAL_ENGINE_BRIDGE_CACHE_DIR";
const BRIDGE_CACHE_SCHEMA_TAG: &[u8] = b"astronomical-neural-engine-bridge-v1\0";
const CORE_ML_BRIDGE_ARCHIVE: &str = "libastronomical_core_ml_bridge.a";
const CORE_AI_BRIDGE_ARCHIVE: &str = "libastronomical_core_ai_bridge.a";

const NATIVE_BRIDGE_SOURCES: &[&str] = &[
    "native/core_ml_common.h",
    "native/core_ml_common.m",
    "native/core_ml_graph_internal.h",
    "native/core_ml_graph_bridge.m",
    "native/core_ml_state_and_placement.m",
    "native/core_ml_tiled_pipeline.m",
    "native/metal_ternary_lm_head.h",
    "native/metal_ternary_lm_head.m",
    "native/metal_ternary_lm_head.metal",
    "native/system_wired_memory.c",
    "native/core_ml_unavailable.c",
    "native/core_ai_bridge.swift",
    "native/core_ai_unavailable.c",
];

fn main() {
    for source_path in NATIVE_BRIDGE_SOURCES {
        println!("cargo:rerun-if-changed={source_path}");
    }
    println!("cargo:rerun-if-env-changed={BRIDGE_CACHE_ENV_VAR}");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        build_macos_bridges();
    } else {
        cc::Build::new()
            .file("native/core_ml_unavailable.c")
            .warnings_into_errors(true)
            .compile("astronomical_core_ml_bridge");
        compile_core_ai_unavailable_stub();
    }
}

fn build_macos_bridges() {
    let out_directory = PathBuf::from(std::env::var("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let c_compiler = cc::Build::new().get_compiler();
    let core_ai_probe = probe_core_ai_sdk_and_swiftc();
    let cache_entry_directory = resolve_bridge_cache_entry(&c_compiler, core_ai_probe.as_ref());

    if let Some(ref entry_directory) = cache_entry_directory
        && restore_cached_archives(entry_directory, &out_directory)
    {
        println!("cargo:rustc-link-search=native={}", out_directory.display());
        println!("cargo:rustc-link-lib=static=astronomical_core_ml_bridge");
        emit_core_ml_framework_and_runtime_links(&c_compiler);
        emit_core_ai_bridge_links(core_ai_probe.as_ref(), &out_directory);
        return;
    }

    compile_core_ml_bridge(&c_compiler);
    compile_core_ai_bridge_macos(core_ai_probe.as_ref(), &out_directory);

    if let Some(ref entry_directory) = cache_entry_directory {
        store_cached_archives(&out_directory, entry_directory);
    }
}

fn compile_core_ml_bridge(c_compiler: &cc::Tool) {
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
    emit_core_ml_framework_and_runtime_links(c_compiler);
}

fn emit_core_ml_framework_and_runtime_links(c_compiler: &cc::Tool) {
    for framework in ["CoreML", "Foundation", "CoreVideo", "IOSurface", "Metal"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    link_clang_runtime(c_compiler);
}

fn compile_core_ai_bridge_macos(core_ai_probe: Option<&(PathBuf, PathBuf)>, out_directory: &Path) {
    let Some((sdk_path, swiftc_path)) = core_ai_probe else {
        compile_core_ai_unavailable_stub();
        return;
    };
    let object_path = out_directory.join("core_ai_bridge.o");
    let archive_path = out_directory.join(CORE_AI_BRIDGE_ARCHIVE);
    let swift_target = swift_deployment_target();

    let compile_status = Command::new(swiftc_path)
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

    emit_core_ai_bridge_links(core_ai_probe, out_directory);
}

fn emit_core_ai_bridge_links(core_ai_probe: Option<&(PathBuf, PathBuf)>, out_directory: &Path) {
    println!("cargo:rustc-link-search=native={}", out_directory.display());
    if let Some((sdk_path, _)) = core_ai_probe {
        // Link against the macOS SDK's `/usr/lib/swift` TBDs rather than the
        // toolchain's `usr/lib/swift/macosx` back-deployment dylibs: on macOS 14+,
        // `/usr/lib/swift/libswift_Concurrency.dylib` lives in the OS dyld shared
        // cache, whereas the toolchain copy uses `@rpath/libswift_Concurrency.dylib`
        // and would fail to launch standalone Rust binaries without an rpath entry.
        let sdk_swift_lib = sdk_path.join("usr/lib/swift");
        if sdk_swift_lib.is_dir() {
            stage_system_swift_concurrency_tbd(&sdk_swift_lib, out_directory);
            println!("cargo:rustc-link-search=native={}", sdk_swift_lib.display());
        }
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
fn link_clang_runtime(c_compiler: &cc::Tool) {
    let runtime_directory_query = Command::new(c_compiler.path())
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

fn resolve_bridge_cache_entry(
    c_compiler: &cc::Tool,
    core_ai_probe: Option<&(PathBuf, PathBuf)>,
) -> Option<PathBuf> {
    let cache_root = std::env::var_os(BRIDGE_CACHE_ENV_VAR)?;
    if cache_root.is_empty() {
        return None;
    }
    let manifest_directory = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").ok()?);
    let mut digest_input = Vec::new();
    digest_input.extend_from_slice(BRIDGE_CACHE_SCHEMA_TAG);
    append_file_bytes(&mut digest_input, &manifest_directory, "build.rs")?;
    for source_path in NATIVE_BRIDGE_SOURCES {
        append_file_bytes(&mut digest_input, &manifest_directory, source_path)?;
    }
    for env_key in [
        "TARGET",
        "HOST",
        "OPT_LEVEL",
        "PROFILE",
        "DEBUG",
        "CARGO_CFG_TARGET_ARCH",
    ] {
        digest_input.extend_from_slice(env_key.as_bytes());
        digest_input.push(b'=');
        digest_input.extend_from_slice(std::env::var(env_key).unwrap_or_default().as_bytes());
        digest_input.push(0);
    }
    // Hash toolchain version outputs instead of Xcode bundle paths so runner
    // image aliases (`Xcode_27.2.app` vs `Xcode_27.2.0.app`) share one entry.
    append_command_stdout(&mut digest_input, c_compiler.path(), &["--version"])?;
    append_command_stdout(
        &mut digest_input,
        Path::new("xcrun"),
        &["--sdk", "macosx", "--show-sdk-version"],
    )?;
    append_command_stdout(
        &mut digest_input,
        Path::new("xcrun"),
        &["--sdk", "macosx", "--show-sdk-build-version"],
    )?;
    digest_input.push(u8::from(core_ai_probe.is_some()));
    if let Some((_, swiftc_path)) = core_ai_probe {
        append_command_stdout(&mut digest_input, swiftc_path, &["--version"])?;
    }
    Some(PathBuf::from(cache_root).join(sha256_hex(&digest_input)))
}

fn append_file_bytes(
    digest_input: &mut Vec<u8>,
    manifest_directory: &Path,
    relative_path: &str,
) -> Option<()> {
    let file_bytes = std::fs::read(manifest_directory.join(relative_path)).ok()?;
    digest_input.extend_from_slice(relative_path.as_bytes());
    digest_input.push(0);
    digest_input.extend_from_slice(&(file_bytes.len() as u64).to_le_bytes());
    digest_input.extend_from_slice(&file_bytes);
    Some(())
}

fn append_command_stdout(
    digest_input: &mut Vec<u8>,
    program: &Path,
    arguments: &[&str],
) -> Option<()> {
    let command_output = Command::new(program).args(arguments).output().ok()?;
    if !command_output.status.success() {
        return None;
    }
    digest_input.extend_from_slice(&command_output.stdout);
    digest_input.push(0);
    Some(())
}

fn restore_cached_archives(entry_directory: &Path, out_directory: &Path) -> bool {
    for archive_name in [CORE_ML_BRIDGE_ARCHIVE, CORE_AI_BRIDGE_ARCHIVE] {
        let cached_path = entry_directory.join(archive_name);
        let is_non_empty = cached_path
            .metadata()
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0);
        if !is_non_empty {
            return false;
        }
        if std::fs::copy(&cached_path, out_directory.join(archive_name)).is_err() {
            return false;
        }
    }
    true
}

fn store_cached_archives(out_directory: &Path, entry_directory: &Path) {
    if std::fs::create_dir_all(entry_directory).is_err() {
        return;
    }
    let process_id = std::process::id();
    for archive_name in [CORE_ML_BRIDGE_ARCHIVE, CORE_AI_BRIDGE_ARCHIVE] {
        let built_path = out_directory.join(archive_name);
        let temp_path = entry_directory.join(format!("{archive_name}.tmp.{process_id}"));
        let target_path = entry_directory.join(archive_name);
        if std::fs::copy(&built_path, &temp_path).is_ok() {
            let _ = std::fs::rename(&temp_path, &target_path);
        } else {
            let _ = std::fs::remove_file(&temp_path);
        }
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 digest so caching stays zero-dependency and
/// never touches `Cargo.lock` or `RUST_DEPENDENCY_NOTICES`.
fn sha256_hex(input_bytes: &[u8]) -> String {
    const INITIAL_HASH: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const ROUND_CONSTANTS: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut padded_bytes = Vec::with_capacity(input_bytes.len() + 72);
    padded_bytes.extend_from_slice(input_bytes);
    padded_bytes.push(0x80);
    while padded_bytes.len() % 64 != 56 {
        padded_bytes.push(0);
    }
    padded_bytes.extend_from_slice(&((input_bytes.len() as u64) * 8).to_be_bytes());
    let mut state = INITIAL_HASH;
    for chunk in padded_bytes.as_chunks::<64>().0 {
        let mut schedule = [0u32; 64];
        for (schedule_slot, word_bytes) in schedule[..16].iter_mut().zip(chunk.as_chunks::<4>().0) {
            *schedule_slot = u32::from_be_bytes(*word_bytes);
        }
        for word_index in 16..64 {
            let s0 = schedule[word_index - 15].rotate_right(7)
                ^ schedule[word_index - 15].rotate_right(18)
                ^ (schedule[word_index - 15] >> 3);
            let s1 = schedule[word_index - 2].rotate_right(17)
                ^ schedule[word_index - 2].rotate_right(19)
                ^ (schedule[word_index - 2] >> 10);
            schedule[word_index] = schedule[word_index - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[word_index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for round_index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let mix_one = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ROUND_CONSTANTS[round_index])
                .wrapping_add(schedule[round_index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let mix_two = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(mix_one);
            d = c;
            c = b;
            b = a;
            a = mix_one.wrapping_add(mix_two);
        }
        for (slot, delta) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut hex_digest = String::with_capacity(64);
    for word in state {
        use std::fmt::Write;
        let _ = write!(&mut hex_digest, "{word:08x}");
    }
    hex_digest
}
