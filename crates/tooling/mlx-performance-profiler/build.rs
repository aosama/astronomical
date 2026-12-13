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

use native_build_orchestration::{
    ASTRO_NATIVE_BUILD_CACHE_DEPENDENCIES_VARIABLE, NativeRuntimeBuildInputs,
    pinned_mlx_macos_deployment_target, provisioned_mlx_sources, workspace_root_above,
};
use sha2::{Digest, Sha256};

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
/// MLX's consumer definitions for the Metal backend, as the profiler's CMake
/// passes them: the Metal surface, Accelerate's LAPACK layout and static
/// linkage. `NDEBUG` because MLX's headers change class layouts without it
/// and the linked MLX is a release build.
const METAL_CONSUMER_DEFINITIONS: [&str; 4] =
    ["MLX_STATIC", "_METAL_", "ACCELERATE_NEW_LAPACK", "NDEBUG"];
/// The library sources of the profiler's `CMakeLists.txt` at the pinned
/// release that every GPU backend compiles: capture, timelines, reports,
/// procedure comparisons, kernel launch records, data-and-arithmetic
/// judgements and the C API, without its demo, server or model code. One
/// more source is generated (`embedded_graph_view_assets`).
const PORTABLE_LIBRARY_SOURCES: [&str; 120] = [
    "graph_model.cpp",
    "node_work.cpp",
    "node_work_estimate.cpp",
    "custom_kernel_work.cpp",
    "cold_memory_sweep.cpp",
    "machine_ceilings.cpp",
    "work_limits.cpp",
    "timed_unit_work.cpp",
    "operation_totals.cpp",
    "advisor_foundations.cpp",
    "advisor_grouping.cpp",
    "plan_advisor.cpp",
    "plan_advisor_record.cpp",
    "logical_plan.cpp",
    "logical_plan_record.cpp",
    "advisor_rules/projection_pushdown_rule.cpp",
    "advisor_rules/sibling_projection_fusion_rule.cpp",
    "advisor_rules/whole_stage_fusion_rule.cpp",
    "advisor_rules/redundant_materialization_rule.cpp",
    "advisor_rules/topk_over_materialization_rule.cpp",
    "advisor_rules/sparse_gather_amplification_rule.cpp",
    "advisor_rules/serial_bubble_and_spill_rule.cpp",
    "advisor_rules/overlapping_slice_hoist_rule.cpp",
    "advisor_rules/memory_access_path_rule.cpp",
    "advisor_rules/strided_copy_and_tiny_chain_rule.cpp",
    "advisor_rules/occupancy_cliff_rule.cpp",
    "advisor_rules/host_stall_rule.cpp",
    "advisor_rules/async_pipelining_rule.cpp",
    "advisor_rules/cross_stream_stall_rule.cpp",
    "advisor_rules/command_buffer_fragmentation_rule.cpp",
    "advisor_rules/gemm_fusion_readiness_rule.cpp",
    "work_record.cpp",
    "host_span_recorder.cpp",
    "graph_build_timer.cpp",
    "telemetry.cpp",
    "latency_breakdown.cpp",
    "progress_reporter.cpp",
    "blocking_wait_summary.cpp",
    "dispatch_occupancy.cpp",
    "gpu_busy_time.cpp",
    "procedure_measurement.cpp",
    "round_profiler.cpp",
    "round_profile_record.cpp",
    "report_round_page.cpp",
    "run_memory_meter.cpp",
    "run_memory_record.cpp",
    "wired_memory_sample.cpp",
    "wired_memory_analysis.cpp",
    "wired_memory_sampler.cpp",
    "wired_memory_record.cpp",
    "report_wired_memory_section.cpp",
    "report_memory_verdict.cpp",
    "wire_release_probe.cpp",
    "report_procedure_page.cpp",
    "procedure_comparison_record.cpp",
    "procedure_report_files.cpp",
    "kernel_launch_summary.cpp",
    "gpu_timeline.cpp",
    "mixed_stream_overlap.cpp",
    "timeline_dependencies.cpp",
    "timed_units.cpp",
    "stage_plan.cpp",
    "stage_timeline.cpp",
    "timeline_console.cpp",
    "text_format.cpp",
    "latency_slices.cpp",
    "dot_writer.cpp",
    "embedded_graph_document.cpp",
    "exported_function_job.cpp",
    "graph_view_section.cpp",
    "report_assets.cpp",
    "report_components.cpp",
    "report_summary_section.cpp",
    "report_advisor_section.cpp",
    "report_logical_plan_section.cpp",
    "report_operation_totals_section.cpp",
    "report_task_table_section.cpp",
    "report_work_limits_section.cpp",
    "report_stage_table_section.cpp",
    "report_gantt_section.cpp",
    "report_comparison_page.cpp",
    "report_launch_comparison_section.cpp",
    "report_verdict_section.cpp",
    "comparison_record.cpp",
    "report_writer.cpp",
    "report_bundle.cpp",
    "sample_statistics.cpp",
    "output_agreement.cpp",
    "measurement_session.cpp",
    "paired_measurement.cpp",
    "sweep_measurement.cpp",
    "sweep_record.cpp",
    "report_sweep_page.cpp",
    "profile_diff.cpp",
    "profile_diff_record.cpp",
    "report_profile_diff_page.cpp",
    "multi_row_scaling_audit.cpp",
    "report_multi_row_audit_section.cpp",
    "speculative_plan_simulator.cpp",
    "speculative_plan_record.cpp",
    "report_speculative_plan_section.cpp",
    "sweep_cliff_analysis.cpp",
    "crossover_finder.cpp",
    "kernel_variant_sweep.cpp",
    "measurement_document.cpp",
    "measurement_file.cpp",
    "json_value.cpp",
    "json_writer.cpp",
    "console_output.cpp",
    "mlx_c_interop.cpp",
    "mlx_prefix_doctor.cpp",
    "c_api_advisor.cpp",
    "c_api_support.cpp",
    "c_api_graph_bridge.cpp",
    "mlx_perf_c_api.cpp",
    "mlx_perf_c_api_procedures.cpp",
    "mlx_perf_c_api_rounds.cpp",
    "mlx_perf_c_api_sweeps.cpp",
    "mlx_perf_c_api_wave4.cpp",
    "mlx_perf_c_api_wired_memory.cpp",
];

/// The Metal backend's sources (`MLX_PERF_METAL_BACKEND_SOURCES`): what
/// observes Metal command buffers, the device, the host clock and macOS's
/// memory readings. Their Metal and Objective-C headers exist only on macOS.
const METAL_BACKEND_SOURCES: [&str; 8] = [
    "metal_command_buffer_probe.cpp",
    "metal_gpu_device_facts.cpp",
    "metal_dispatch_recorder.cpp",
    "metal_object_classes.cpp",
    "metal_host_clock.cpp",
    "metal_submission_recorder.cpp",
    "macos_system_wired_memory.cpp",
    "macos_system_memory_pressure.cpp",
];

/// The CUDA backend's sources (`MLX_PERF_CUDA_BACKEND_SOURCES` at the pinned
/// release): the same observers over CUPTI and the CUDA driver, with Linux's
/// memory readings in place of macOS's. The Metal sources are not compiled.
const CUDA_BACKEND_SOURCES: [&str; 11] = [
    "cupti_session.cpp",
    "cuda_execution_probe.cpp",
    "cuda_mlx_streams.cpp",
    "cuda_gpu_synchronization.cpp",
    "cuda_host_hand_off.cpp",
    "cuda_gpu_device_facts.cpp",
    "cuda_dispatch_recorder.cpp",
    "cuda_host_clock.cpp",
    "cuda_submission_recorder.cpp",
    "linux_system_wired_memory.cpp",
    "linux_system_memory_pressure.cpp",
];

/// MLX's consumer definitions for the CUDA backend. `MLX_PERF_GPU_BACKEND_CUDA`
/// selects the CUDA branches of the profiler's headers, so every CUDA source
/// needs it. The rest match the Metal backend's: static linkage and `NDEBUG`.
const CUDA_CONSUMER_DEFINITIONS: [&str; 3] = ["MLX_STATIC", "MLX_PERF_GPU_BACKEND_CUDA", "NDEBUG"];

/// The report's interactive graph view: the function each embedded file is
/// served by and the file, in the pairs the profiler's `CMakeLists.txt`
/// declares. Two are vendored libraries (Cytoscape.js and its dagre layout,
/// MIT), the rest the profiler's own script and stylesheet.
const GRAPH_VIEW_ASSETS: [(&str, &str); 7] = [
    (
        "graph_view_cytoscape_script",
        "third_party/cytoscape/cytoscape.min.js",
    ),
    (
        "graph_view_dagre_layout_script",
        "third_party/cytoscape-dagre/cytoscape-dagre.min.js",
    ),
    (
        "graph_view_model_script",
        "src/graph_view/graph_view_model.js",
    ),
    (
        "graph_view_style_script",
        "src/graph_view/graph_view_style.js",
    ),
    (
        "graph_view_panels_script",
        "src/graph_view/graph_view_panels.js",
    ),
    ("graph_view_viewer_script", "src/graph_view/graph_view.js"),
    ("graph_view_stylesheet", "src/graph_view/graph_view.css"),
];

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
    let manifest_directory =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR is missing")?);
    let repository_root = workspace_root_above(&manifest_directory)
        .ok_or("no Cargo.lock above the mlx-performance-profiler crate")?
        .canonicalize()?;
    println!("cargo:rerun-if-env-changed={ASTRO_NATIVE_BUILD_CACHE_DEPENDENCIES_VARIABLE}");
    for identity_input in ["third-party/pins", "third-party/patches"] {
        println!(
            "cargo:rerun-if-changed={}",
            repository_root.join(identity_input).display()
        );
    }
    let output_directory = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR is missing")?);
    let profiler_pin = pin_that_sets(&repository_root, PROFILER_VERSION_VARIABLE)?;
    let profiler_directory = extracted_archive(
        &profiler_pin,
        &PROFILER_ARCHIVE_VARIABLES,
        &output_directory.join("profiler"),
    )?;
    let generated_include_directory = generated_version_header(
        &profiler_directory,
        pin_value(&profiler_pin, PROFILER_VERSION_VARIABLE)?,
        &output_directory,
    )?;
    let embedded_assets_source =
        embedded_graph_view_assets(&profiler_directory, &output_directory)?;
    let gpu_backend_build = backend_build(gpu_backend, &repository_root, &output_directory)?;
    compile_profiler(
        &repository_root,
        &ProfilerSources {
            profiler_directory,
            embedded_assets_source,
            generated_include_directory,
        },
        &gpu_backend_build,
    )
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
    profiler_sources: &ProfilerSources,
    backend_build: &BackendBuild,
) -> Result<(), Box<dyn Error>> {
    let profiler_directory = &profiler_sources.profiler_directory;
    let provisioned_sources = provisioned_mlx_sources(repository_root)?;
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
