//! Thin Qwen 3.5 adapter around `model_primitives::moe_decode_gemv::proven_fused_moe_decode_kernels`.

use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::fused_moe_decode::FusedMoeDecodeKernels;
pub use model_primitives::moe_decode_gemv::fused_moe_decode_proof::{
    deterministic_bf16, maximum_bf16_absolute_difference,
};

/// Declares and proves the fused MoE decode kernels on this GPU; returns
/// `Ok(None)` if any output differs from MLX's composed path.
pub fn proven_fused_moe_decode_kernels(
    runtime: &MlxRuntime,
) -> Result<Option<FusedMoeDecodeKernels>, MlxRuntimeError> {
    Ok(
        model_primitives::moe_decode_gemv::proven_fused_moe_decode_kernels(runtime)?
            .map(FusedMoeDecodeKernels::from_primitive),
    )
}

impl crate::qwen3_5_core::model::Qwen3_5ModelBase {
    /// Declares and proves the fused 1..16-row MoE decode/verify kernels on
    /// this GPU and retains them when every check matches the composed path.
    pub fn enable_fused_moe_decode(&mut self) -> bool {
        if self.config.expert_count() == 0 {
            return false;
        }
        match proven_fused_moe_decode_kernels(&self.runtime) {
            Ok(Some(kernels)) => {
                self.optional_accelerators.fused_moe_decode_kernels = Some(kernels);
                true
            }
            Ok(None) => {
                tracing::info!("the fused MoE decode kernels are not used on this GPU");
                false
            }
            Err(kernel_error) => {
                tracing::info!(%kernel_error, "the fused MoE decode kernels could not be proven");
                false
            }
        }
    }
}
