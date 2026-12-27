//! Process-safe MLX GPU runtime initialization for Qwen4 N-gram compilation and probing.

use mlx_bridge::MlxCompiledElementwiseGraphs;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use crate::error::Qwen4NgramCompilerError;

const DEFAULT_COMPILER_ACTIVE_LIMIT_BYTES: usize = 36 * 1024 * 1024 * 1024;
const COMPILER_MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 1024 * 1024 * 1024;

/// Initializes or adopts Astronomical's process-wide [`MlxRuntime`] (configuring the pinned
/// macOS Metallib, non-terminating error handler, and TF32 guard) and builds compiled elementwise graphs.
pub fn initialize_mlx_gpu_context()
-> Result<(MlxRuntime, MlxCompiledElementwiseGraphs), Qwen4NgramCompilerError> {
    let fallback_limits = MlxMemoryLimits::new(
        DEFAULT_COMPILER_ACTIVE_LIMIT_BYTES,
        COMPILER_MLX_BUFFER_CACHE_LIMIT_BYTES,
    )
    .map_err(|error| Qwen4NgramCompilerError::Mlx {
        operation: "MlxMemoryLimits::new",
        description: error.to_string(),
    })?;
    let runtime =
        MlxRuntime::initialize_or_adopt_active_limits(fallback_limits).map_err(|error| {
            Qwen4NgramCompilerError::Mlx {
                operation: "MlxRuntime::initialize_or_adopt_active_limits",
                description: error.to_string(),
            }
        })?;
    let compiled_graphs = MlxCompiledElementwiseGraphs::new()?;
    Ok((runtime, compiled_graphs))
}
