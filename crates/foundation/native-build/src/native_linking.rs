//! Linker and runtime-resource metadata for a published native store entry.
//!
//! Keeping this separate from native compilation makes the Cargo owner small.
//! The link lines themselves are composed in `native_link_directives`, where
//! each platform's line is tested without a native build; this module checks
//! the store entry's products and prints those lines.
//!
//! On macOS the line is the two static archives, the C++ runtime, the six
//! Apple frameworks and the Clang compiler-rt archive. On Linux it is the two
//! static archives, the libraries MLX's configure chose (read from MLX's
//! installed `MLXTargets.cmake`), and the GNU C++ runtime.
//!
//! # The Metallib trust chain (macOS)
//!
//! The build-produced Metallib is hashed here at build time and injected as
//! three compile-time environment values
//! (`ASTRONOMICAL_MLX_METALLIB_{PATH,SIZE_BYTES,SHA256}`). The runtime's
//! validation (`src/mlx_runtime/metallib.rs`) compares every candidate at
//! process start against those values — a closed loop: the bytes the build
//! produced are the only bytes the process will load.
//!
//! The same function also copies the Metallib beside the cargo target
//! profile directory (see [`publish_metallib_beside_cargo_target`]) so an
//! unpackaged `cargo run` resolves a kernel archive without an environment
//! override.

use std::{
    env,
    error::Error,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    process::Command,
};

use sha2::{Digest, Sha256};

use crate::loader_folder_guidance::{
    LOADER_CONFIGURATION_FILE, LOADER_CONFIGURATION_FOLDER, configured_loader_folders,
    unregistered_folder_warnings,
};
use crate::native_host_platform::NativeTargetPlatform;
use crate::native_link_directives::{
    NativeLinkDirectives, linux_cuda_link_directives, linux_link_directives,
    macos_link_directive_lines,
};
use crate::native_store::NativeBuildArtifacts;

/// Emits every `cargo:` directive needed to link and run against a store entry.
///
/// # Errors
///
/// Fails when any required product is missing from the published entry (a
/// corrupt store that slipped past validation) or, on macOS, when the Clang
/// runtime directory cannot be resolved.
pub fn configure_rust_linking(
    native_build_artifacts: &NativeBuildArtifacts,
    native_target_platform: NativeTargetPlatform,
) -> Result<(), Box<dyn Error>> {
    let native_library_directory = native_build_artifacts.native_library_directory();
    require_file(
        &native_build_artifacts.mlx_library_path(),
        "MLX static library",
    )?;
    require_file(
        &native_library_directory.join("libmlxc.a"),
        "MLX C static library",
    )?;
    configure_platform_rust_linking(
        native_build_artifacts,
        native_target_platform,
        &native_library_directory,
    )?;
    if let Some(memory_contract_probe_path) = native_build_artifacts.memory_contract_probe_path() {
        println!(
            "cargo:rustc-env=ASTRONOMICAL_MLX_MEMORY_CONTRACT_PROBE={}",
            memory_contract_probe_path.display()
        );
    }
    Ok(())
}

/// Emits the link of the platform's own recipe.
fn configure_platform_rust_linking(
    native_build_artifacts: &NativeBuildArtifacts,
    native_target_platform: NativeTargetPlatform,
    native_library_directory: &Path,
) -> Result<(), Box<dyn Error>> {
    match native_target_platform {
        NativeTargetPlatform::MacOs => {
            configure_macos_rust_linking(native_build_artifacts, native_library_directory)
        }
        NativeTargetPlatform::Linux => {
            configure_linux_rust_linking(native_build_artifacts, native_library_directory)
        }
        NativeTargetPlatform::LinuxCuda => {
            configure_linux_cuda_rust_linking(native_build_artifacts, native_library_directory)
        }
    }
}

/// Links the Metal build and hands the runtime its verified Metallib.
fn configure_macos_rust_linking(
    native_build_artifacts: &NativeBuildArtifacts,
    native_library_directory: &Path,
) -> Result<(), Box<dyn Error>> {
    let metallib_path = native_build_artifacts.metallib_path();
    require_file(&metallib_path, "MLX AOT metallib")?;
    let metallib_size_bytes = metallib_path.metadata()?.len();
    let metallib_sha256_hex = sha256_file_hex(&metallib_path)?;
    publish_metallib_beside_cargo_target(&metallib_path)?;

    let clang_runtime_directory = discover_clang_runtime_directory()?;
    require_file(
        &clang_runtime_directory.join("libclang_rt.osx.a"),
        "Clang macOS runtime archive",
    )?;
    for cargo_directive_line in
        macos_link_directive_lines(native_library_directory, &clang_runtime_directory)
    {
        println!("{cargo_directive_line}");
    }
    println!(
        "cargo:rustc-env=ASTRONOMICAL_MLX_METALLIB_PATH={}",
        metallib_path.display()
    );
    println!("cargo:rustc-env=ASTRONOMICAL_MLX_METALLIB_SIZE_BYTES={metallib_size_bytes}");
    println!("cargo:rustc-env=ASTRONOMICAL_MLX_METALLIB_SHA256={metallib_sha256_hex}");
    Ok(())
}

/// Links the CPU build against the libraries MLX was configured with, as its
/// installed CMake package records them. There is no Metallib on Linux, so no
/// Metallib values are emitted.
fn configure_linux_rust_linking(
    native_build_artifacts: &NativeBuildArtifacts,
    native_library_directory: &Path,
) -> Result<(), Box<dyn Error>> {
    let mlx_targets_path = native_build_artifacts.mlx_targets_path();
    require_file(&mlx_targets_path, "MLX CMake package targets")?;
    let mlx_targets_text = fs::read_to_string(&mlx_targets_path)?;
    emit_linux_link_directives(&linux_link_directives(
        native_library_directory,
        &mlx_targets_text,
    ))
}

/// Links the CUDA build: the CPU build's line plus the CUDA and cuDNN
/// libraries the native build resolved, and hands the runtime the two header
/// folders MLX's run-time CUDA compiler needs, as compile-time values
/// (`ASTRONOMICAL_MLX_CUDA_JIT_HEADERS_DIRECTORY` and
/// `ASTRONOMICAL_MLX_CUDA_TOOLKIT_INCLUDE_DIRECTORY`), which the runtime
/// passes to MLX at start-up. It also publishes the CUDA toolkit and library
/// folders as build metadata for the MLX performance profiler.
fn configure_linux_cuda_rust_linking(
    native_build_artifacts: &NativeBuildArtifacts,
    native_library_directory: &Path,
) -> Result<(), Box<dyn Error>> {
    let mlx_targets_path = native_build_artifacts.mlx_targets_path();
    require_file(&mlx_targets_path, "MLX CMake package targets")?;
    let cuda_link_libraries_path = native_build_artifacts.cuda_link_libraries_path();
    require_file(&cuda_link_libraries_path, "CUDA link libraries")?;
    let toolkit_include_directory_path =
        native_build_artifacts.cuda_toolkit_include_directory_path();
    require_file(
        &toolkit_include_directory_path,
        "CUDA toolkit include directory",
    )?;
    let cuda_jit_headers_directory = native_build_artifacts.cuda_jit_headers_directory();
    if !cuda_jit_headers_directory.is_dir() {
        return Err(format!(
            "missing MLX's run-time CUDA compiler headers at {}",
            cuda_jit_headers_directory.display()
        )
        .into());
    }
    let cuda_link_libraries_text = fs::read_to_string(&cuda_link_libraries_path)?;
    emit_linux_link_directives(&linux_cuda_link_directives(
        native_library_directory,
        &fs::read_to_string(&mlx_targets_path)?,
        &cuda_link_libraries_text,
    ))?;
    println!(
        "cargo:rustc-env=ASTRONOMICAL_MLX_CUDA_JIT_HEADERS_DIRECTORY={}",
        cuda_jit_headers_directory.display()
    );
    publish_cuda_folders(&toolkit_include_directory_path, &cuda_link_libraries_text)
}

/// Publishes the CUDA toolkit's folders. The include folder reaches the
/// runtime as a compile-time value. Both folders go out as build metadata
/// too: through the `links` key of runtime-integration they reach the MLX
/// performance profiler's build script as DEP_ASTRONOMICAL_MLX_RUNTIME_*
/// variables, and a rustc-env value cannot reach another crate's build script.
fn publish_cuda_folders(
    toolkit_include_directory_path: &Path,
    cuda_link_libraries_text: &str,
) -> Result<(), Box<dyn Error>> {
    let cuda_toolkit_include_directory = fs::read_to_string(toolkit_include_directory_path)?
        .trim()
        .to_owned();
    println!(
        "cargo:rustc-env=ASTRONOMICAL_MLX_CUDA_TOOLKIT_INCLUDE_DIRECTORY={cuda_toolkit_include_directory}"
    );
    let cuda_library_directory = cuda_runtime_library_directory(cuda_link_libraries_text)?;
    println!("cargo:cuda_toolkit_include_directory={cuda_toolkit_include_directory}");
    println!(
        "cargo:cuda_library_directory={}",
        cuda_library_directory.display()
    );
    Ok(())
}

/// The folder the CUDA runtime library is in, read from the recorded list of
/// CUDA link libraries. CUPTI ships beside the runtime, so the profiler takes
/// its library from here rather than guessing a toolkit layout.
fn cuda_runtime_library_directory(
    cuda_link_libraries_text: &str,
) -> Result<PathBuf, Box<dyn Error>> {
    for linked_library_line in cuda_link_libraries_text.lines() {
        let linked_library_path = Path::new(linked_library_line.trim());
        if linked_library_path
            .file_name()
            .is_some_and(|file_name| file_name == "libcudart.so")
        {
            return linked_library_path
                .parent()
                .map(Path::to_path_buf)
                .ok_or_else(|| "the CUDA runtime library has no folder".into());
        }
    }
    Err("the CUDA link libraries list names no libcudart.so".into())
}

/// Prints a Linux link line, refusing one whose recorded library files have
/// gone since the entry was built.
fn emit_linux_link_directives(
    link_directives: &NativeLinkDirectives,
) -> Result<(), Box<dyn Error>> {
    // The store entry is keyed by the BLAS search settings, not by the
    // library files themselves; a file removed since the entry was built
    // would otherwise surface as an obscure linker error.
    for linked_library_file in &link_directives.linked_library_files {
        if !linked_library_file.is_file() {
            return Err(format!(
                "the native runtime was configured against {}, which no longer exists; reinstall it or point CMake at another BLAS so a new native runtime is built",
                linked_library_file.display()
            )
            .into());
        }
    }
    for warning_message in &link_directives.warning_messages {
        println!("cargo:warning={warning_message}");
    }
    emit_loader_folder_warnings(&link_directives.run_path_directories);
    for cargo_directive_line in &link_directives.cargo_directive_lines {
        println!("{cargo_directive_line}");
    }
    Ok(())
}

/// Warns about each run-path folder the loader is not configured to search.
/// Cargo replays a build script's warnings until the script runs again, so
/// the loader configuration is a rerun trigger: registering the folder makes
/// the warning go away on the next build.
fn emit_loader_folder_warnings(run_path_directories: &[PathBuf]) {
    if run_path_directories.is_empty() {
        return;
    }
    println!("cargo:rerun-if-changed={LOADER_CONFIGURATION_FILE}");
    println!("cargo:rerun-if-changed={LOADER_CONFIGURATION_FOLDER}");
    let loader_folders = configured_loader_folders(&read_loader_configuration_texts());
    for folder_warning in unregistered_folder_warnings(run_path_directories, &loader_folders) {
        println!("cargo:warning={folder_warning}");
    }
}

/// The main loader file and every `.conf` drop-in; a file that cannot be
/// read lists no folders, which at worst leaves a warning standing.
fn read_loader_configuration_texts() -> Vec<String> {
    let mut configuration_file_paths = vec![PathBuf::from(LOADER_CONFIGURATION_FILE)];
    if let Ok(drop_in_entries) = fs::read_dir(LOADER_CONFIGURATION_FOLDER) {
        for drop_in_entry in drop_in_entries.flatten() {
            let drop_in_path = drop_in_entry.path();
            if drop_in_path.extension().is_some_and(is_conf_extension) {
                configuration_file_paths.push(drop_in_path);
            }
        }
    }
    let mut configuration_texts = Vec::new();
    for configuration_file_path in configuration_file_paths {
        if let Ok(configuration_text) = fs::read_to_string(&configuration_file_path) {
            configuration_texts.push(configuration_text);
        }
    }
    configuration_texts
}

fn is_conf_extension(file_extension: &std::ffi::OsStr) -> bool {
    file_extension == "conf"
}

/// Locates the Clang runtime archive directory through the active toolchain.
fn discover_clang_runtime_directory() -> Result<PathBuf, Box<dyn Error>> {
    let clang_runtime_output = Command::new("xcrun")
        .args(["clang", "--print-runtime-dir"])
        .output()?;
    if !clang_runtime_output.status.success() {
        return Err("xcrun clang could not report its runtime directory".into());
    }
    let clang_runtime_text = String::from_utf8(clang_runtime_output.stdout)?;
    let clang_runtime_directory = PathBuf::from(clang_runtime_text.trim());
    if !clang_runtime_directory.is_absolute() {
        return Err("xcrun clang reported a non-absolute runtime directory".into());
    }
    Ok(clang_runtime_directory)
}

fn require_file(file_path: &Path, description: &str) -> Result<(), Box<dyn Error>> {
    if !file_path.is_file() {
        return Err(format!("missing {description} at {}", file_path.display()).into());
    }
    Ok(())
}

/// Streams a file through SHA-256 with a fixed buffer; the Metallib is tens
/// of megabytes and must not be slurped whole to be hashed.
fn sha256_file_hex(file_path: &Path) -> Result<String, Box<dyn Error>> {
    let mut source_file = File::open(file_path)?;
    let mut digest = Sha256::new();
    let mut digest_buffer = [0_u8; 64 * 1024];
    loop {
        let bytes_read = source_file.read(&mut digest_buffer)?;
        if bytes_read == 0 {
            break;
        }
        digest.update(&digest_buffer[..bytes_read]);
    }
    Ok(digest
        .finalize()
        .iter()
        .map(|digest_byte| format!("{digest_byte:02x}"))
        .collect())
}

/// Publishes the build-produced metallib beside the cargo target directory.
///
/// An unpackaged worker resolves its bundled metallib at `../Resources` relative
/// to its own directory, and a cargo-built worker lives under
/// `<target>/<profile>/`, so `OUT_DIR` (`<target>/<profile>/build/<pkg>-<hash>`)
/// up two directories is the profile directory that owns the executable. The
/// `~/Library/Caches` folder that stores the compile-time fallback is routinely
/// purged by third-party cleanup tools (issue #521); the cargo target directory
/// is workspace-local and survives those purges, so the packaged-app resolution
/// chain keeps working for unpackaged cargo runs without an environment
/// override.
fn publish_metallib_beside_cargo_target(metallib_path: &Path) -> Result<(), Box<dyn Error>> {
    let Some(out_directory) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        return Err("cargo did not report OUT_DIR for the native build".into());
    };
    let Some(profile_directory) = out_directory
        .parent()
        .and_then(|package_build_directory| package_build_directory.parent())
        .and_then(|build_directory| build_directory.parent())
    else {
        return Err(format!(
            "OUT_DIR is not inside a cargo profile directory: {}",
            out_directory.display()
        )
        .into());
    };
    let published_metallib_path = profile_directory
        .join("../Resources/share/mlx/mlx.metallib")
        .components()
        .collect::<PathBuf>();
    if let Some(published_parent_directory) = published_metallib_path.parent() {
        fs::create_dir_all(published_parent_directory)?;
    }
    // Write-then-rename keeps concurrent cargo invocations from observing a
    // partially written metallib.
    let staged_metallib_path = published_metallib_path.with_extension("metallib.staged");
    fs::copy(metallib_path, &staged_metallib_path)?;
    fs::rename(&staged_metallib_path, &published_metallib_path)?;
    Ok(())
}

#[cfg(test)]
#[path = "native_linking_tests.rs"]
mod native_linking_tests;
