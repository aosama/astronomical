//! Narrow unsafe ownership boundary around the official MLX C API.
//!
//! # The one job of this crate
//!
//! Every direct touch of the MLX C API in Astronomical happens here. Code
//! above this crate — the model engines, the daemon, the quantization tools —
//! works exclusively with the safe, typed surface re-exported from this
//! module. Concentrating the unsafe surface here is what lets the rest of the
//! workspace compile with `unsafe_code = "deny"` and lets every `unsafe` block
//! in the product be audited by reading one crate.
//!
//! # The two halves
//!
//! The crate owns two fundamentally different jobs, and the file layout keeps
//! them apart:
//!
//! 1. **Native build orchestration** — `build.rs` plus the modules under
//!    `build-orchestration/` compile the pinned, patched MLX native image
//!    through CMake, publish it into a machine-wide identity-keyed store, and
//!    teach Cargo how to link it. These files run at build time, before any
//!    Rust in this crate exists. See `build.rs` for that half's module map.
//! 2. **The runtime boundary** — the modules under `src/` wrap the compiled
//!    image at process run time: process-global policy (memory ceilings, the
//!    Metal library selection), typed error classification, and the custom
//!    safetensors input/output engines.
//!
//! # Module map of the runtime half
//!
//! - [`mlx_metallib_path`] — resolves which Metal library (metallib) file a
//!   worker should open. Deliberately NOT behind the `mlx` feature so its
//!   resolution rules stay testable without the native image.
//! - [`mlx_runtime_types`] — the typed vocabulary of the boundary (memory
//!   limits, memory snapshots, errors, reclaim thresholds). Also ungated:
//!   lightweight metadata types must not drag the graphics-processor build
//!   into consumers that never link MLX.
//! - [`mlx_runtime`] — [`MlxRuntime`], the process-global policy owner: one
//!   installed error handler, one Metallib path, one pair of memory limits
//!   per worker process, plus live-limit updates, MLX buffer cache reclamation,
//!   and GPU-stream synchronization.
//! - [`safetensors`] — the custom C-ABI input/output engines handed to MLX:
//!   the retained-descriptor reader for whole-file weight loading, the
//!   bounded multi-range reader that expert paging is built on, the
//!   descriptor-backed and in-memory writers used by the astro SSD prompt
//!   cache and the quantization tools, and the positional-read metrics that
//!   make the input/output observable.
//!
//! # Process-global invariants (why the statics exist)
//!
//! MLX-C is process-global: its error handler, Metallib path, and memory
//! limits are installed for the process, not per object. The statics in
//! `mlx_runtime` therefore guard them. `RUNTIME_METALLIB_PATH` is installed
//! once per process. `PROCESS_MEMORY_POLICY` lets runtimes alive at the same
//! time share only identical memory limits, refusing a different configuration
//! instead of silently racing the native state; once every runtime has been
//! dropped, the next one installs its own limits, because a worker swaps
//! models in place and may change its ceiling between them (#1906).
//!
//! # Relationship to the bridge crates
//!
//! The stock MLX-C surface is bound by the published `mlx-bridge` crate. The
//! handful of Astronomical-specific native symbols added by the patch set
//! under `third-party/patches` are bound by `mlx-c-fork`. This
//! crate composes both: operations come through `MlxRuntime`'s dereference to
//! `MlxBindingsContext`, Astronomical policy lives in the modules here.
//!
//! # Feature gating
//!
//! Everything that needs the compiled native image is behind the `mlx`
//! feature. The two ungated modules exist so packaging scripts and tests can
//! reason about Metallib resolution and boundary types on any machine — for
//! example a container lane that only checks formatting or documentation.

mod apple_gpu_generation;
mod mlx_metallib_path;
mod mlx_runtime_types;
#[cfg(test)]
mod mlx_runtime_types_tests;

#[cfg(feature = "mlx")]
mod mlx_runtime;
#[cfg(feature = "mlx")]
mod safetensors;

pub use apple_gpu_generation::{apple_gpu_generation, is_m5_or_newer_gpu};
pub use mlx_metallib_path::resolve_mlx_metallib_path;
pub use mlx_runtime_types::{
    MLX_BUFFER_CACHE_MEASURED_LIMIT_FLOOR_BYTES, MLX_BUFFER_CACHE_RECLAIM_THRESHOLD_BYTES,
    MlxMemoryLimits, MlxMemorySnapshot, MlxRuntimeError, measured_mlx_buffer_cache_limit_bytes,
    mlx_buffer_cache_exceeds_reclaim_threshold, mlx_buffer_cache_limit_after_active_limit_change,
};

#[cfg(feature = "mlx")]
pub use mlx_runtime::{
    MlxRuntime, PackedExpertFormat, PackedExpertStack, RetainedEvaluatedArray,
    allocate_detached_uint8_slabs, array_from_raw_bytes, classify_mlx_error,
    evaluated_array_storage_mut, gather_packed_expert_matmul, mlx_computes_on_cpu,
    platform_bindings_context, sample_process_mlx_memory_snapshot,
};
#[cfg(all(feature = "mlx", target_os = "macos"))]
pub use mlx_runtime::{
    compiled_metallib_path, gpu_architecture_name, maximum_recommended_gpu_working_set_size_bytes,
    validate_metallib_path,
};
#[cfg(feature = "mlx")]
pub use safetensors::file_writer::{MlxSafetensorsWriteOutcome, MlxSafetensorsWriterError};
#[cfg(feature = "mlx")]
pub use safetensors::lazy_map::{
    BoundedReadInterval, MlxSafetensors, ResidentPayloadOverlay, ResidentPayloadSlice,
    SafetensorsLoadResult,
};
#[cfg(feature = "mlx")]
pub use safetensors::read_metrics::{PositionalFileReadMetrics, PositionalFileReadMetricsSnapshot};
