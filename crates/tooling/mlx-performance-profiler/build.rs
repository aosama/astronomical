//! Compiles the pinned MLX performance profiler against the patched MLX
//! sources.
//!
//! The profiler reads MLX's graph and its GPU's work (Metal command buffers on
//! macOS, CUPTI on Linux with CUDA) through MLX's own C++ headers, so it has
//! to be compiled against the very headers the linked MLX image was built
//! from: the provisioned extraction of the pinned archives with this
//! repository's patches applied. It is compiled
//! here, with `cc`, from its digest-verified release archive, and not built
//! with its own CMake, so it never links a second MLX and an edit to a pin
//! or a patch recompiles it against the new tree.

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use native_build::{
    ASTRO_NATIVE_BUILD_CACHE_DEPENDENCIES_VARIABLE, NativeRuntimeBuildInputs,
    pinned_mlx_macos_deployment_target, provisioned_mlx_sources, workspace_root_above,
};
use sha2::{Digest, Sha256};

mod build_cache;
mod build_sources;

use build_cache::{ProfilerArchiveCache, ProfilerCacheIdentityInputs};
use build_sources::{
    CUDA_BACKEND_SOURCES, CUDA_CONSUMER_DEFINITIONS, GRAPH_VIEW_ASSETS, METAL_BACKEND_SOURCES,
    METAL_CONSUMER_DEFINITIONS, PORTABLE_LIBRARY_SOURCES,
};

const DIRECT_MLX_FEATURE_VARIABLE: &str = "CARGO_FEATURE_DIRECT_MLX";
const TARGET_OPERATING_SYSTEM_VARIABLE: &str = "CARGO_CFG_TARGET_OS";
/// The cfg the crate's Rust code tests to pick the compiled profiler over
/// `native_unavailable`. It is build-script output and not a feature because
/// only this script knows which GPU backend the MLX image was built with.
const NATIVE_PROFILER_CFG: &str = "astro_mlx_performance_profiler_native";
/// The CUDA folders runtime-integration publishes through its `links` key. Its
/// build script reads them from the native build's records, so this script
/// never guesses a toolkit layout.
const CUDA_TOOLKIT_INCLUDE_DIRECTORY_VARIABLE: &str =
    "DEP_ASTRONOMICAL_MLX_RUNTIME_CUDA_TOOLKIT_INCLUDE_DIRECTORY";
const CUDA_LIBRARY_DIRECTORY_VARIABLE: &str = "DEP_ASTRONOMICAL_MLX_RUNTIME_CUDA_LIBRARY_DIRECTORY";
const PINS_DIRECTORY: &str = "third-party/pins";
const PROFILER_ARCHIVE_VARIABLES: PinnedArchiveVariables = PinnedArchiveVariables {
    file_name: "ASTRONOMICAL_MLX_PERFORMANCE_PROFILER_SOURCE_ARCHIVE_FILE_NAME",
    sha256: "ASTRONOMICAL_MLX_PERFORMANCE_PROFILER_SOURCE_ARCHIVE_SHA256",
};
const METAL_CPP_ARCHIVE_VARIABLES: PinnedArchiveVariables = PinnedArchiveVariables {
    file_name: "ASTRONOMICAL_METAL_CPP_SOURCE_ARCHIVE_FILE_NAME",
    sha256: "ASTRONOMICAL_METAL_CPP_SOURCE_ARCHIVE_SHA256",
};
/// The pinned fmt archive, which MLX's CUDA headers include.
const FMT_ARCHIVE_VARIABLES: PinnedArchiveVariables = PinnedArchiveVariables {
    file_name: "ASTRONOMICAL_FMT_SOURCE_ARCHIVE_FILE_NAME",
    sha256: "ASTRONOMICAL_FMT_SOURCE_ARCHIVE_SHA256",
};
const PROFILER_VERSION_VARIABLE: &str = "ASTRONOMICAL_MLX_PERFORMANCE_PROFILER_VERSION";

/// What the profiler is compiled from: its extracted release, the sources and
/// the include folder generated from it, which every backend shares.
struct ProfilerSources {
    profiler_directory: PathBuf,
    embedded_assets_source: PathBuf,
    /// Holds the generated `mlx_perf/mlx_perf_version.h`.
    generated_include_directory: PathBuf,
}

/// The two pin variables that name an archive and its digest.
struct PinnedArchiveVariables {
    file_name: &'static str,
    sha256: &'static str,
}

/// The GPU backend this build compiles the profiler for, or none. Only with
/// `direct-mlx`. On macOS the profiler is compiled for Metal. On Linux it is
/// compiled for CUDA, and only when the MLX image was built with CUDA: the
/// runtime publishes the toolkit's folders exactly then. Anywhere else nothing
/// is compiled, and the crate's `native_unavailable` module answers every
/// measurement with the reason (issue #2683).
fn profiled_gpu_backend() -> Option<GpuBackend> {
    println!("cargo:rerun-if-env-changed={DIRECT_MLX_FEATURE_VARIABLE}");
    println!("cargo:rerun-if-env-changed={CUDA_TOOLKIT_INCLUDE_DIRECTORY_VARIABLE}");
    // Without `direct-mlx` the feature variable is absent, and nothing is compiled.
    env::var_os(DIRECT_MLX_FEATURE_VARIABLE)?;
    match env::var(TARGET_OPERATING_SYSTEM_VARIABLE).as_deref() {
        Ok("macos") => Some(GpuBackend::Metal),
        Ok("linux") if env::var_os(CUDA_TOOLKIT_INCLUDE_DIRECTORY_VARIABLE).is_some() => {
            Some(GpuBackend::Cuda)
        }
        _ => None,
    }
}

/// The GPU backend the profiler is compiled for. Each backend has its own
/// sources (the profiler's `MLX_PERF_*_BACKEND_SOURCES`) and its own headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuBackend {
    Metal,
    Cuda,
}

fn main() -> Result<(), Box<dyn Error>> {
    // Declared for every build, so the crate's cfg tests never warn about an
    // unknown name, even where nothing is compiled.
    println!("cargo:rustc-check-cfg=cfg({NATIVE_PROFILER_CFG})");
    let Some(gpu_backend) = profiled_gpu_backend() else {
        return Ok(());
    };
    println!("cargo:rustc-cfg={NATIVE_PROFILER_CFG}");
    build_native_profiler(gpu_backend)
}

fn build_native_profiler(gpu_backend: GpuBackend) -> Result<(), Box<dyn Error>> {
    let repository_root = resolved_repository_root()?;
    emit_identity_rerun_directives(&repository_root);
    let output_directory = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR is missing")?);
    let profiler_pin = pin_that_sets(&repository_root, PROFILER_VERSION_VARIABLE)?;
    let provisioned_sources = provisioned_mlx_sources(&repository_root)?;
    let archive_cache = resolve_archive_cache(
        gpu_backend,
        &repository_root,
        &profiler_pin,
        &provisioned_sources,
    )?;
    let extra_link_directory = cuda_extra_link_directory(gpu_backend)?;
    if archive_cache.try_reuse_and_emit_links(extra_link_directory.as_deref())? {
        return Ok(());
    }
    compile_and_publish_profiler(
        gpu_backend,
        &repository_root,
        &output_directory,
        &profiler_pin,
        &provisioned_sources,
        &archive_cache,
    )
}

fn resolved_repository_root() -> Result<PathBuf, Box<dyn Error>> {
    let manifest_directory =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR is missing")?);
    Ok(workspace_root_above(&manifest_directory)
        .ok_or("no Cargo.lock above the mlx-performance-profiler crate")?
        .canonicalize()?)
}

fn emit_identity_rerun_directives(repository_root: &Path) {
    println!("cargo:rerun-if-env-changed={ASTRO_NATIVE_BUILD_CACHE_DEPENDENCIES_VARIABLE}");
    for identity_input in ["third-party/pins", "third-party/patches"] {
        println!(
            "cargo:rerun-if-changed={}",
            repository_root.join(identity_input).display()
        );
    }
}

fn compile_and_publish_profiler(
    gpu_backend: GpuBackend,
    repository_root: &Path,
    output_directory: &Path,
    profiler_pin: &str,
    provisioned_sources: &native_build::ProvisionedMlxSources,
    archive_cache: &ProfilerArchiveCache,
) -> Result<(), Box<dyn Error>> {
    let profiler_directory = extracted_archive(
        profiler_pin,
        &PROFILER_ARCHIVE_VARIABLES,
        &output_directory.join("profiler"),
    )?;
    let generated_include_directory = generated_version_header(
        &profiler_directory,
        pin_value(profiler_pin, PROFILER_VERSION_VARIABLE)?,
        output_directory,
    )?;
    let embedded_assets_source = embedded_graph_view_assets(&profiler_directory, output_directory)?;
    let gpu_backend_build = backend_build(gpu_backend, repository_root, output_directory)?;
    compile_profiler(
        repository_root,
        provisioned_sources,
        &ProfilerSources {
            profiler_directory,
            embedded_assets_source,
            generated_include_directory,
        },
        &gpu_backend_build,
    )?;
    archive_cache.publish_from_output_directory(output_directory)
}

/// Backend-specific inputs that enter the cached profiler archive identity.
struct BackendCacheInputs {
    backend_label: &'static str,
    platform_scope_token: String,
    backend_archive_sha256: String,
    library_sources: Vec<&'static str>,
    consumer_definitions: &'static [&'static str],
}

fn resolve_archive_cache(
    gpu_backend: GpuBackend,
    repository_root: &Path,
    profiler_pin: &str,
    provisioned_sources: &native_build::ProvisionedMlxSources,
) -> Result<ProfilerArchiveCache, Box<dyn Error>> {
    let target_triple = env::var("TARGET").map_err(|_| "TARGET is missing")?;
    let target_operating_system =
        env::var(TARGET_OPERATING_SYSTEM_VARIABLE).map_err(|_| "CARGO_CFG_TARGET_OS is missing")?;
    let backend_inputs = backend_cache_identity_inputs(gpu_backend, repository_root)?;
    let profiler_archive_sha256 = pin_value(profiler_pin, PROFILER_ARCHIVE_VARIABLES.sha256)?;
    let mlx_source_identity = provisioned_sources
        .mlx_source_directory
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .ok_or("provisioned MLX sources directory has no identity folder name")?;
    ProfilerArchiveCache::resolve(&ProfilerCacheIdentityInputs {
        target_triple: &target_triple,
        target_operating_system: &target_operating_system,
        backend_label: backend_inputs.backend_label,
        platform_scope_token: &backend_inputs.platform_scope_token,
        profiler_archive_sha256,
        backend_archive_sha256: &backend_inputs.backend_archive_sha256,
        mlx_source_identity,
        library_sources: &backend_inputs.library_sources,
        consumer_definitions: backend_inputs.consumer_definitions,
        graph_view_assets: &GRAPH_VIEW_ASSETS,
    })
}

fn backend_cache_identity_inputs(
    gpu_backend: GpuBackend,
    repository_root: &Path,
) -> Result<BackendCacheInputs, Box<dyn Error>> {
    match gpu_backend {
        GpuBackend::Metal => {
            let metal_cpp_pin =
                pin_that_sets(repository_root, METAL_CPP_ARCHIVE_VARIABLES.file_name)?;
            let metal_cpp_sha256 =
                pin_value(&metal_cpp_pin, METAL_CPP_ARCHIVE_VARIABLES.sha256)?.to_owned();
            let deployment_target = pinned_mlx_macos_deployment_target(repository_root)?;
            Ok(BackendCacheInputs {
                backend_label: "metal",
                platform_scope_token: deployment_target,
                backend_archive_sha256: metal_cpp_sha256,
                library_sources: [
                    PORTABLE_LIBRARY_SOURCES.as_slice(),
                    METAL_BACKEND_SOURCES.as_slice(),
                ]
                .concat(),
                consumer_definitions: &METAL_CONSUMER_DEFINITIONS,
            })
        }
        GpuBackend::Cuda => {
            let fmt_pin = pin_that_sets(repository_root, FMT_ARCHIVE_VARIABLES.file_name)?;
            let fmt_sha256 = pin_value(&fmt_pin, FMT_ARCHIVE_VARIABLES.sha256)?.to_owned();
            let cuda_include = env::var(CUDA_TOOLKIT_INCLUDE_DIRECTORY_VARIABLE)
                .map_err(|_| "the runtime published no CUDA toolkit include directory")?;
            Ok(BackendCacheInputs {
                backend_label: "cuda",
                platform_scope_token: cuda_include,
                backend_archive_sha256: fmt_sha256,
                library_sources: [
                    PORTABLE_LIBRARY_SOURCES.as_slice(),
                    CUDA_BACKEND_SOURCES.as_slice(),
                ]
                .concat(),
                consumer_definitions: &CUDA_CONSUMER_DEFINITIONS,
            })
        }
    }
}

fn cuda_extra_link_directory(gpu_backend: GpuBackend) -> Result<Option<PathBuf>, Box<dyn Error>> {
    if gpu_backend != GpuBackend::Cuda {
        return Ok(None);
    }
    let cuda_library_directory = PathBuf::from(
        env::var_os(CUDA_LIBRARY_DIRECTORY_VARIABLE)
            .ok_or("the runtime published no CUDA library directory")?,
    );
    if !cuda_library_directory.join("libcupti.so").is_file() {
        return Err(format!(
            "CUPTI (libcupti.so) is missing from {}; the profiler measures CUDA through it",
            cuda_library_directory.display()
        )
        .into());
    }
    Ok(Some(cuda_library_directory))
}

/// What a GPU backend adds to the profiler's compile: which library sources,
/// which consumer definitions, and the folders of the headers it includes
/// from outside this repository.
struct BackendBuild {
    library_sources: Vec<&'static str>,
    consumer_definitions: &'static [&'static str],
    system_include_directories: Vec<PathBuf>,
    /// The folder the backend's own link libraries are in, if the backend
    /// needs one beyond the link line the runtime already emits.
    extra_link_directory: Option<PathBuf>,
}

fn backend_build(
    gpu_backend: GpuBackend,
    repository_root: &Path,
    output_directory: &Path,
) -> Result<BackendBuild, Box<dyn Error>> {
    match gpu_backend {
        GpuBackend::Metal => metal_backend_build(repository_root, output_directory),
        GpuBackend::Cuda => cuda_backend_build(repository_root, output_directory),
    }
}

/// The Metal backend: Metal's headers come from the pinned metal-cpp archive.
fn metal_backend_build(
    repository_root: &Path,
    output_directory: &Path,
) -> Result<BackendBuild, Box<dyn Error>> {
    let metal_cpp_pin = pin_that_sets(repository_root, METAL_CPP_ARCHIVE_VARIABLES.file_name)?;
    let metal_cpp_directory = extracted_archive(
        &metal_cpp_pin,
        &METAL_CPP_ARCHIVE_VARIABLES,
        &output_directory.join("metal_cpp"),
    )?;
    Ok(BackendBuild {
        library_sources: [
            PORTABLE_LIBRARY_SOURCES.as_slice(),
            METAL_BACKEND_SOURCES.as_slice(),
        ]
        .concat(),
        consumer_definitions: &METAL_CONSUMER_DEFINITIONS,
        system_include_directories: vec![metal_cpp_directory],
        extra_link_directory: None,
    })
}

/// The CUDA backend: its headers are the CUDA toolkit's and the pinned fmt
/// (MLX's CUDA device headers include `fmt/format.h`, which the provisioned
/// MLX tree does not carry). CUPTI, the toolkit's tracing library, is linked
/// from the runtime's CUDA library folder, and its absence is an error here
/// rather than a link failure later.
fn cuda_backend_build(
    repository_root: &Path,
    output_directory: &Path,
) -> Result<BackendBuild, Box<dyn Error>> {
    let cuda_toolkit_include_directory = PathBuf::from(
        env::var_os(CUDA_TOOLKIT_INCLUDE_DIRECTORY_VARIABLE)
            .ok_or("the runtime published no CUDA toolkit include directory")?,
    );
    let cuda_library_directory = PathBuf::from(
        env::var_os(CUDA_LIBRARY_DIRECTORY_VARIABLE)
            .ok_or("the runtime published no CUDA library directory")?,
    );
    if !cuda_library_directory.join("libcupti.so").is_file() {
        return Err(format!(
            "CUPTI (libcupti.so) is missing from {}; the profiler measures CUDA through it",
            cuda_library_directory.display()
        )
        .into());
    }
    let fmt_pin = pin_that_sets(repository_root, FMT_ARCHIVE_VARIABLES.file_name)?;
    let fmt_directory = extracted_archive(
        &fmt_pin,
        &FMT_ARCHIVE_VARIABLES,
        &output_directory.join("fmt"),
    )?;
    Ok(BackendBuild {
        library_sources: [
            PORTABLE_LIBRARY_SOURCES.as_slice(),
            CUDA_BACKEND_SOURCES.as_slice(),
        ]
        .concat(),
        consumer_definitions: &CUDA_CONSUMER_DEFINITIONS,
        system_include_directories: vec![
            cuda_toolkit_include_directory,
            fmt_directory.join("include"),
        ],
        extra_link_directory: Some(cuda_library_directory),
    })
}

/// The text of the pin file that sets `variable`. Pins are found by what
/// they set, not by their file names, so a bump renames a file and edits
/// nothing here.
fn pin_that_sets(repository_root: &Path, variable: &str) -> Result<String, Box<dyn Error>> {
    let pins_directory = repository_root.join(PINS_DIRECTORY);
    let setting = format!("set({variable} \"");
    for pin_entry in fs::read_dir(&pins_directory)? {
        let pin_text = fs::read_to_string(pin_entry?.path())?;
        if pin_text.contains(&setting) {
            return Ok(pin_text);
        }
    }
    Err(format!("no pin under {} sets {variable}", pins_directory.display()).into())
}

/// The value a pin file sets `variable` to: `set(VARIABLE "value")`.
fn pin_value<'pin>(pin_text: &'pin str, variable: &str) -> Result<&'pin str, Box<dyn Error>> {
    let setting = format!("set({variable} \"");
    let value_start = pin_text
        .find(&setting)
        .ok_or_else(|| format!("the pin does not set {variable}"))?
        + setting.len();
    let value_length = pin_text[value_start..]
        .find('"')
        .ok_or_else(|| format!("the pin's {variable} is not closed"))?;
    Ok(&pin_text[value_start..value_start + value_length])
}

/// Verifies a provisioned archive against its pinned SHA-256 and extracts it
/// into `extraction_directory`, returning the one directory it holds.
fn extracted_archive(
    pin_text: &str,
    archive_variables: &PinnedArchiveVariables,
    extraction_directory: &Path,
) -> Result<PathBuf, Box<dyn Error>> {
    let archive_path = verified_archive(pin_text, archive_variables)?;
    if extraction_directory.exists() {
        fs::remove_dir_all(extraction_directory)?;
    }
    fs::create_dir_all(extraction_directory)?;
    let is_zip_archive = archive_path
        .extension()
        .is_some_and(|extension| extension == "zip");
    let mut extraction = if is_zip_archive {
        let mut unzip = Command::new("unzip");
        unzip.arg("-q").arg(&archive_path).arg("-d");
        unzip
    } else {
        let mut untar = Command::new("tar");
        untar.arg("-xzf").arg(&archive_path).arg("-C");
        untar
    };
    if !extraction.arg(extraction_directory).status()?.success() {
        return Err(format!("could not extract {}", archive_path.display()).into());
    }
    for extracted_entry in fs::read_dir(extraction_directory)? {
        let extracted_path = extracted_entry?.path();
        if extracted_path.is_dir() {
            return Ok(extracted_path);
        }
    }
    Err(format!("{} holds no directory", archive_path.display()).into())
}

/// The provisioned archive a pin names, once its bytes hash to the pinned
/// SHA-256: nothing is compiled from an archive that does not.
fn verified_archive(
    pin_text: &str,
    archive_variables: &PinnedArchiveVariables,
) -> Result<PathBuf, Box<dyn Error>> {
    let pinned_sha256 = pin_value(pin_text, archive_variables.sha256)?;
    let native_build_inputs = NativeRuntimeBuildInputs::from_environment();
    let archive_path = native_build_inputs
        .astro_native_build_cache_dependencies_directory()
        .ok_or("no native dependency directory: set HOME")?
        .join(pin_value(pin_text, archive_variables.file_name)?);
    let archive_bytes = fs::read(&archive_path).map_err(|read_error| {
        format!(
            "{} is not provisioned ({read_error}); run cargo xtask bootstrap-native-dependencies",
            archive_path.display()
        )
    })?;
    let mut archive_sha256 = String::with_capacity(64);
    for digest_byte in Sha256::digest(&archive_bytes) {
        archive_sha256.push_str(&format!("{digest_byte:02x}"));
    }
    if archive_sha256 != pinned_sha256 {
        return Err(format!(
            "{} has SHA-256 {archive_sha256}, the pin says {pinned_sha256}",
            archive_path.display()
        )
        .into());
    }
    Ok(archive_path)
}

/// Writes the version header the profiler's CMake would generate from the
/// project version, and returns the include directory that holds it.
fn generated_version_header(
    profiler_directory: &Path,
    profiler_version: &str,
    output_directory: &Path,
) -> Result<PathBuf, Box<dyn Error>> {
    let version_parts: Vec<&str> = profiler_version.split('.').collect();
    let [major, minor, patch] = version_parts.as_slice() else {
        return Err(
            format!("the profiler version {profiler_version} is not MAJOR.MINOR.PATCH").into(),
        );
    };
    let header_template =
        fs::read_to_string(profiler_directory.join("include/mlx_perf/mlx_perf_version.h.in"))?;
    let version_header = header_template
        .replace("@PROJECT_VERSION_MAJOR@", major)
        .replace("@PROJECT_VERSION_MINOR@", minor)
        .replace("@PROJECT_VERSION_PATCH@", patch)
        .replace("@PROJECT_VERSION@", profiler_version);
    let generated_include_directory = output_directory.join("generated/include");
    let header_directory = generated_include_directory.join("mlx_perf");
    fs::create_dir_all(&header_directory)?;
    fs::write(header_directory.join("mlx_perf_version.h"), version_header)?;
    Ok(generated_include_directory)
}

/// Embeds the graph view's scripts and stylesheet in a generated C++ source,
/// with the profiler's own CMake script, so every report stays one HTML file
/// that opens offline. Run as the profiler's build runs it, in script mode.
fn embedded_graph_view_assets(
    profiler_directory: &Path,
    output_directory: &Path,
) -> Result<PathBuf, Box<dyn Error>> {
    let mut asset_functions = Vec::with_capacity(GRAPH_VIEW_ASSETS.len());
    let mut asset_files = Vec::with_capacity(GRAPH_VIEW_ASSETS.len());
    for (asset_function, asset_file) in GRAPH_VIEW_ASSETS {
        asset_functions.push(asset_function.to_owned());
        asset_files.push(profiler_directory.join(asset_file).display().to_string());
    }
    let embedded_assets_source = output_directory.join("generated/graph_view_assets.cpp");
    let embedding_status = Command::new("cmake")
        .arg(format!(
            "-DOUTPUT_FILE={}",
            embedded_assets_source.display()
        ))
        .arg("-DHEADER_NAME=graph_view_assets.h")
        .arg(format!("-DASSET_FUNCTIONS={}", asset_functions.join("|")))
        .arg(format!("-DASSET_FILES={}", asset_files.join("|")))
        .arg("-P")
        .arg(profiler_directory.join("cmake/mlx_perf_embed_text_assets.cmake"))
        .status()?;
    if !embedding_status.success() {
        return Err("the profiler's graph view assets could not be embedded".into());
    }
    Ok(embedded_assets_source)
}

/// Compiles the profiler's library sources for the chosen backend into this
/// crate's archive, and names the link line the backend needs.
fn compile_profiler(
    repository_root: &Path,
    provisioned_sources: &native_build::ProvisionedMlxSources,
    profiler_sources: &ProfilerSources,
    backend_build: &BackendBuild,
) -> Result<(), Box<dyn Error>> {
    let profiler_directory = &profiler_sources.profiler_directory;
    let mut profiler_build = cc::Build::new();
    profiler_build
        .cpp(true)
        .std("c++20")
        // The profiler times its own host-side work, so it is optimized
        // whatever profile the measurement test is built in.
        .opt_level(2)
        .include(profiler_directory.join("include"))
        .include(&profiler_sources.generated_include_directory)
        .include(profiler_directory.join("src"));
    for library_source in &backend_build.library_sources {
        profiler_build.file(profiler_directory.join("src").join(library_source));
    }
    profiler_build.file(&profiler_sources.embedded_assets_source);
    for consumer_definition in backend_build.consumer_definitions {
        profiler_build.define(consumer_definition, None);
    }
    // System include paths: MLX's and the backend's headers are not this
    // repository's code and do not build clean under warnings.
    for system_include_directory in [
        &provisioned_sources.mlx_source_directory,
        &provisioned_sources.mlx_c_source_directory,
    ]
    .into_iter()
    .chain(&backend_build.system_include_directories)
    {
        profiler_build
            .flag("-isystem")
            .flag(system_include_directory);
    }
    if env::var(TARGET_OPERATING_SYSTEM_VARIABLE).as_deref() == Ok("macos") {
        // The target MLX itself is built for: its headers choose code paths
        // by it, so the profiler and MLX must agree.
        profiler_build.flag(format!(
            "-mmacosx-version-min={}",
            pinned_mlx_macos_deployment_target(repository_root)?
        ));
    }
    profiler_build.compile("astronomical_mlx_performance_profiler");
    if let Some(extra_link_directory) = &backend_build.extra_link_directory {
        println!(
            "cargo:rustc-link-search=native={}",
            extra_link_directory.display()
        );
        println!("cargo:rustc-link-lib=cupti");
    }
    Ok(())
}
