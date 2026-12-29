//! [`MlxRuntime`]: the process-global official MLX C runtime configured for
//! one isolated worker.
//!
//! # Module map
//!
//! - `runtime_handle` — [`MlxRuntime`] struct definition and `Deref` to `MlxBindingsContext`.
//! - `initialization` — the one-time construction path: error handler,
//!   Metallib path, float32 matrix precision, CUDA run-time settings, memory
//!   policy, bindings context.
//! - `float32_matrix_precision` — forbids TF32 once per process, on every
//!   backend, so a float32 matrix product stays float32 (issues #2723, #2776).
//! - `cuda_runtime_settings` — on a Linux CUDA build, hands MLX's run-time
//!   CUDA compiler its header folders (issue #2699).
//! - `cuda_device_memory` — on a Linux CUDA build, caps the limits MLX holds
//!   at the GPU's own memory (issue #2699).
//! - `memory_policy` — the live memory-limit surface: updates with rollback,
//!   snapshots, peak reset, MLX buffer-cache reclamation, stream
//!   synchronization.
//! - `error_classification` — turns captured MLX-C error descriptions into
//!   Astronomical's typed errors, including the recoverable
//!   active-memory-ceiling classification.
//! - `metallib` — resolves, validates, and installs the Ahead-Of-Time Metal
//!   library path exactly once per process (macOS only).
//! - `device_info` — reads Metal's advertised recommended working-set size
//!   and the GPU's architecture name through MLX-C (macOS only).
//! - `safetensors_io` — the runtime-level entry points that hand the custom
//!   input/output engines under `crate::safetensors` to callers.

mod array_storage;
#[cfg(test)]
mod array_storage_tests;
mod cuda_device_memory;
mod cuda_runtime_settings;
#[cfg(target_os = "macos")]
mod device_info;
mod error_classification;
mod float32_matrix_precision;
mod initialization;
mod memory_policy;
#[cfg(test)]
mod memory_policy_tests;
#[cfg(target_os = "macos")]
mod metallib;
mod packed_expert_gather;
mod quantized_projection;
mod runtime_handle;
mod safetensors_io;

pub use array_storage::{
    RetainedEvaluatedArray, allocate_detached_uint8_slabs, array_from_raw_bytes,
    evaluated_array_storage_mut,
};
#[cfg(target_os = "macos")]
pub use device_info::{gpu_architecture_name, maximum_recommended_gpu_working_set_size_bytes};
pub(crate) use error_classification::check_status;
pub use error_classification::classify_mlx_error;
pub use initialization::platform_bindings_context;
pub use memory_policy::sample_process_mlx_memory_snapshot;
#[cfg(target_os = "macos")]
pub use metallib::{compiled_metallib_path, validate_metallib_path};
#[cfg(target_os = "macos")]
pub(crate) use metallib::{configure_metallib_path, configured_metallib_path};
pub use packed_expert_gather::{
    PackedExpertFormat, PackedExpertStack, gather_packed_expert_matmul,
};
pub use quantized_projection::mlx_computes_on_cpu;
pub use runtime_handle::MlxRuntime;
