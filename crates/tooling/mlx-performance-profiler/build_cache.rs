//! Content-addressed machine-wide static-archive cache for the pinned MLX
//! performance profiler library.
//!
//! # Why cache outside Cargo's `target/`
//!
//! `build.rs` compiles 129 immutable C++20 `-O2` sources from digest-verified
//! release archives against the pinned MLX headers. Because the archive is
//! always compiled at `-O2` regardless of the active Rust profile (`dev`,
//! `test`, `release`, `app-dev`) or rustc/clippy flags, rebuilding it into
//! every distinct Cargo `OUT_DIR` hash wastes ~8-10s (and previously ~89s
//! single-threaded) on every feature-world or flag switch.
//!
//! Caching `libastronomical_mlx_performance_profiler.a` under the machine's
//! native dependency cache directory keyed by every compiler, header, archive,
//! and source input lets Cargo profile switches, clippy invocations, and git
//! worktrees reuse the verified static archive in milliseconds while any pin,
//! patch, toolchain, or source-list change produces a new identity and
//! compiles cleanly.

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use native_build::NativeRuntimeBuildInputs;
use sha2::{Digest, Sha256};

const CACHE_SUBDIRECTORY: &str = "mlx-performance-profiler/v1";
const ARCHIVE_FILE_NAME: &str = "libastronomical_mlx_performance_profiler.a";
const COMPLETION_MARKER_FILE_NAME: &str = "complete";
const ARCHIVE_LIBRARY_NAME: &str = "astronomical_mlx_performance_profiler";
const CACHE_SCHEMA_VERSION: &str = "1";

/// Compiler environment variables that affect C++ compilation or stdlib linking.
const COMPILER_ENVIRONMENT_VARIABLES: [&str; 6] = [
    "CXX",
    "CXXFLAGS",
    "CPPFLAGS",
    "DEVELOPER_DIR",
    "SDKROOT",
    "CXXSTDLIB",
];

/// Every input that determines the bytes of the compiled profiler archive.
pub(crate) struct ProfilerCacheIdentityInputs<'inputs> {
    pub(crate) target_triple: &'inputs str,
    pub(crate) target_operating_system: &'inputs str,
    pub(crate) backend_label: &'inputs str,
    pub(crate) platform_scope_token: &'inputs str,
    pub(crate) profiler_archive_sha256: &'inputs str,
    pub(crate) backend_archive_sha256: &'inputs str,
    pub(crate) mlx_source_identity: &'inputs str,
    pub(crate) library_sources: &'inputs [&'static str],
    pub(crate) consumer_definitions: &'inputs [&'static str],
    pub(crate) graph_view_assets: &'inputs [(&'static str, &'static str)],
}

/// Resolved machine-wide cache root and 64-hex identity for one build.
pub(crate) struct ProfilerArchiveCache {
    cache_root: PathBuf,
    identity: String,
    target_triple: String,
    target_operating_system: String,
}

impl ProfilerArchiveCache {
    /// Resolves the machine cache root and computes the content-addressed
    /// build identity, emitting `cargo:rerun-if-env-changed` for every
    /// compiler override that enters the hash.
    pub(crate) fn resolve(
        inputs: &ProfilerCacheIdentityInputs<'_>,
    ) -> Result<Self, Box<dyn Error>> {
        let native_build_inputs = NativeRuntimeBuildInputs::from_environment();
        let dependencies_directory = native_build_inputs
            .astro_native_build_cache_dependencies_directory()
            .ok_or("no native dependency directory: set HOME")?;
        let cache_root = dependencies_directory.join(CACHE_SUBDIRECTORY);
        let identity = compute_identity(inputs)?;
        Ok(Self {
            cache_root,
            identity,
            target_triple: inputs.target_triple.to_owned(),
            target_operating_system: inputs.target_operating_system.to_owned(),
        })
    }

    pub(crate) fn entry_directory(&self) -> PathBuf {
        self.cache_root.join("entries").join(&self.identity)
    }

    /// Reuses a validated cached archive if present, emitting the exact linker
    /// directives `cc::Build::compile` would emit. Corrupt or symlinked
    /// entries are removed cleanly so the caller rebuilds them.
    pub(crate) fn try_reuse_and_emit_links(
        &self,
        extra_link_directory: Option<&Path>,
    ) -> Result<bool, Box<dyn Error>> {
        let entry_directory = self.entry_directory();
        if !entry_directory.exists() {
            return Ok(false);
        }
        if !is_valid_cached_entry(&entry_directory, &self.identity) {
            eprintln!(
                "[mlx-performance-profiler-cache] status=corrupt identity={}",
                self.identity
            );
            remove_path_without_following_symlinks(&entry_directory)?;
            return Ok(false);
        }
        eprintln!(
            "[mlx-performance-profiler-cache] status=reused identity={}",
            self.identity
        );
        self.emit_link_directives(&entry_directory, extra_link_directory);
        Ok(true)
    }

    /// Publishes the freshly built archive from `output_directory` into the
    /// machine cache atomically via a unique staging folder + rename.
    pub(crate) fn publish_from_output_directory(
        &self,
        output_directory: &Path,
    ) -> Result<(), Box<dyn Error>> {
        let built_archive_path = output_directory.join(ARCHIVE_FILE_NAME);
        let archive_sha256 = sha256_file_hex(&built_archive_path)?;
        let entries_directory = self.cache_root.join("entries");
        let staging_root = self.cache_root.join("staging");
        fs::create_dir_all(&entries_directory)?;
        fs::create_dir_all(&staging_root)?;

        let staging_directory = unique_staging_directory(&staging_root, &self.identity)?;
        let publish_outcome = write_and_rename_entry(
            &built_archive_path,
            &archive_sha256,
            &self.identity,
            &staging_directory,
            &self.entry_directory(),
        );
        if staging_directory.exists() {
            let _ = fs::remove_dir_all(&staging_directory);
        }
        publish_outcome
    }

    fn emit_link_directives(&self, library_directory: &Path, extra_link_directory: Option<&Path>) {
        println!(
            "cargo:rustc-link-search=native={}",
            library_directory.display()
        );
        println!("cargo:rustc-link-lib=static={ARCHIVE_LIBRARY_NAME}");
        let cpp_stdlib = resolved_cpp_stdlib(&self.target_triple, &self.target_operating_system);
        if !cpp_stdlib.is_empty() {
            println!("cargo:rustc-link-lib={cpp_stdlib}");
        }
        if let Some(extra_link_directory) = extra_link_directory {
            println!(
                "cargo:rustc-link-search=native={}",
                extra_link_directory.display()
            );
            println!("cargo:rustc-link-lib=cupti");
        }
    }
}

/// Computes the 64-hex SHA-256 identity from every input affecting the archive.
fn compute_identity(inputs: &ProfilerCacheIdentityInputs<'_>) -> Result<String, Box<dyn Error>> {
    let mut hasher = Sha256::new();
    hash_field(&mut hasher, "schema", CACHE_SCHEMA_VERSION);
    hash_field(&mut hasher, "target", inputs.target_triple);
    hash_field(&mut hasher, "backend", inputs.backend_label);
    hash_field(&mut hasher, "platform_scope", inputs.platform_scope_token);
    hash_field(
        &mut hasher,
        "profiler_sha256",
        inputs.profiler_archive_sha256,
    );
    hash_field(&mut hasher, "backend_sha256", inputs.backend_archive_sha256);
    hash_field(&mut hasher, "mlx_source_id", inputs.mlx_source_identity);
    hash_compiler_identity(&mut hasher, inputs.target_triple)?;
    for source_name in inputs.library_sources {
        hash_field(&mut hasher, "src", source_name);
    }
    for definition in inputs.consumer_definitions {
        hash_field(&mut hasher, "def", definition);
    }
    for (asset_function, asset_file) in inputs.graph_view_assets {
        hash_field(&mut hasher, "asset_fn", asset_function);
        hash_field(&mut hasher, "asset_file", asset_file);
    }
    Ok(lowercase_hex(&hasher.finalize()))
}

fn hash_compiler_identity(hasher: &mut Sha256, target_triple: &str) -> Result<(), Box<dyn Error>> {
    let compiler = cc::Build::new().cpp(true).try_get_compiler()?;
    let compiler_path = compiler.path().to_string_lossy();
    hash_field(hasher, "compiler_path", &compiler_path);
    let version_output = Command::new(compiler.path()).arg("--version").output()?;
    let version_text = String::from_utf8_lossy(&version_output.stdout);
    hash_field(hasher, "compiler_version", version_text.trim());
    let target_env_suffix = target_triple.replace('-', "_");
    for base_name in COMPILER_ENVIRONMENT_VARIABLES {
        hash_env_var(hasher, base_name);
        hash_env_var(hasher, &format!("{base_name}_{target_triple}"));
        hash_env_var(hasher, &format!("{base_name}_{target_env_suffix}"));
    }
    Ok(())
}

fn hash_env_var(hasher: &mut Sha256, variable_name: &str) {
    println!("cargo:rerun-if-env-changed={variable_name}");
    if let Ok(variable_value) = env::var(variable_name) {
        hash_field(hasher, variable_name, &variable_value);
    }
}

fn hash_field(hasher: &mut Sha256, field_name: &str, field_value: &str) {
    hasher.update(field_name.as_bytes());
    hasher.update(b"=");
    hasher.update((field_value.len() as u64).to_le_bytes());
    hasher.update(field_value.as_bytes());
    hasher.update(b"\n");
}

fn resolved_cpp_stdlib(target_triple: &str, target_operating_system: &str) -> String {
    let target_env_suffix = target_triple.replace('-', "_");
    for variable_name in [
        format!("CXXSTDLIB_{target_triple}"),
        format!("CXXSTDLIB_{target_env_suffix}"),
        "CXXSTDLIB".to_owned(),
    ] {
        if let Ok(explicit_stdlib) = env::var(&variable_name) {
            return explicit_stdlib;
        }
    }
    if target_operating_system == "macos" {
        "c++".to_owned()
    } else {
        "stdc++".to_owned()
    }
}

fn is_valid_cached_entry(entry_directory: &Path, expected_identity: &str) -> bool {
    let Ok(directory_metadata) = fs::symlink_metadata(entry_directory) else {
        return false;
    };
    if !directory_metadata.is_dir() || directory_metadata.file_type().is_symlink() {
        return false;
    }
    let marker_path = entry_directory.join(COMPLETION_MARKER_FILE_NAME);
    let archive_path = entry_directory.join(ARCHIVE_FILE_NAME);
    let (Ok(marker_metadata), Ok(archive_metadata)) = (
        fs::symlink_metadata(&marker_path),
        fs::symlink_metadata(&archive_path),
    ) else {
        return false;
    };
    if !marker_metadata.is_file()
        || marker_metadata.file_type().is_symlink()
        || !archive_metadata.is_file()
        || archive_metadata.file_type().is_symlink()
    {
        return false;
    }
    let Ok(marker_text) = fs::read_to_string(&marker_path) else {
        return false;
    };
    let Some(recorded_identity) = marker_field(&marker_text, "identity") else {
        return false;
    };
    let Some(recorded_archive_sha256) = marker_field(&marker_text, "archive_sha256") else {
        return false;
    };
    if recorded_identity != expected_identity {
        return false;
    }
    sha256_file_hex(&archive_path)
        .is_ok_and(|actual_sha256| actual_sha256 == recorded_archive_sha256)
}

fn marker_field<'marker>(marker_text: &'marker str, key: &str) -> Option<&'marker str> {
    let prefix = format!("{key}=");
    marker_text
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
}

fn unique_staging_directory(
    staging_root: &Path,
    identity: &str,
) -> Result<PathBuf, Box<dyn Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let staging_directory = staging_root.join(format!("{identity}.{}.{nonce}", std::process::id()));
    fs::create_dir(&staging_directory)?;
    Ok(staging_directory)
}

fn write_and_rename_entry(
    built_archive_path: &Path,
    archive_sha256: &str,
    identity: &str,
    staging_directory: &Path,
    entry_directory: &Path,
) -> Result<(), Box<dyn Error>> {
    fs::copy(
        built_archive_path,
        staging_directory.join(ARCHIVE_FILE_NAME),
    )?;
    let marker_contents = format!("identity={identity}\narchive_sha256={archive_sha256}\n");
    fs::write(
        staging_directory.join(COMPLETION_MARKER_FILE_NAME),
        marker_contents,
    )?;
    match fs::rename(staging_directory, entry_directory) {
        Ok(()) => {
            eprintln!("[mlx-performance-profiler-cache] status=published identity={identity}");
            Ok(())
        }
        Err(_) if is_valid_cached_entry(entry_directory, identity) => Ok(()),
        Err(rename_error) => Err(rename_error.into()),
    }
}

fn sha256_file_hex(file_path: &Path) -> Result<String, Box<dyn Error>> {
    let file_bytes = fs::read(file_path)?;
    Ok(lowercase_hex(&Sha256::digest(&file_bytes)))
}

fn lowercase_hex(bytes: &[u8]) -> String {
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push_str(&format!("{byte:02x}"));
    }
    encoded
}

fn remove_path_without_following_symlinks(path: &Path) -> Result<(), Box<dyn Error>> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.is_dir() && !metadata.file_type().is_symlink() {
        fs::remove_dir_all(path)?;
    } else {
        fs::remove_file(path)?;
    }
    Ok(())
}
