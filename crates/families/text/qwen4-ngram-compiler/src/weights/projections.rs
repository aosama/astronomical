//! Affine-quantized and dense linear / Mixture-of-Experts projection primitives.

use mlx_bridge::{MlxArray, MlxBindingsContext};

use crate::error::Qwen4NgramCompilerError;

/// Either a packed affine-quantized linear projection or an unquantized dense matrix `[out, in]`.
#[derive(Debug)]
pub enum LinearProjection {
    Affine {
        packed_weight: MlxArray,
        scales: MlxArray,
        biases: MlxArray,
        group_size: i32,
        bits: i32,
    },
    Dense {
        weight: MlxArray,
    },
}

/// Stacked 256-expert affine projection `[experts, out, packed_in]` consumed by `gather_qmm`.
#[derive(Debug)]
pub struct StackedExpertsProjection {
    pub packed_weight: MlxArray,
    pub scales: MlxArray,
    pub biases: MlxArray,
    pub group_size: i32,
    pub bits: i32,
}

impl LinearProjection {
    /// Retains all underlying MLX tensor handles so a closure can evaluate projections safely.
    pub fn retain_clone(&self) -> Result<Self, Qwen4NgramCompilerError> {
        match self {
            Self::Dense { weight } => Ok(Self::Dense {
                weight: weight.retain()?,
            }),
            Self::Affine {
                packed_weight,
                scales,
                biases,
                group_size,
                bits,
            } => Ok(Self::Affine {
                packed_weight: packed_weight.retain()?,
                scales: scales.retain()?,
                biases: biases.retain()?,
                group_size: *group_size,
                bits: *bits,
            }),
        }
    }

    /// Computes `activations @ W^T` without dequantizing the weight matrix into a full temporary.
    pub fn apply(
        &self,
        context: &MlxBindingsContext,
        activations: &MlxArray,
    ) -> Result<MlxArray, Qwen4NgramCompilerError> {
        match self {
            Self::Affine {
                packed_weight,
                scales,
                biases,
                group_size,
                bits,
            } => Ok(context.quantized_matmul_affine(
                activations,
                packed_weight,
                scales,
                biases,
                true,
                *group_size,
                *bits,
            )?),
            Self::Dense { weight } => {
                let target_weight = if weight.dtype() == activations.dtype() {
                    weight.retain()?
                } else {
                    context.astype(weight, activations.dtype())?
                };
                let transposed = context.transpose_axes(&target_weight, &[1, 0])?;
                Ok(context.matmul(activations, &transposed)?)
            }
        }
    }

    /// Gathers and dequantizes embedding rows for `token_indices` (`[batch, tokens]`).
    pub fn embed_tokens(
        &self,
        context: &MlxBindingsContext,
        token_indices: &MlxArray,
    ) -> Result<MlxArray, Qwen4NgramCompilerError> {
        match self {
            Self::Affine {
                packed_weight,
                scales,
                biases,
                group_size,
                bits,
            } => {
                let rows_w = context.take_axis(packed_weight, token_indices, 0)?;
                let rows_s = context.take_axis(scales, token_indices, 0)?;
                let rows_b = context.take_axis(biases, token_indices, 0)?;
                Ok(context.dequantize_affine(&rows_w, &rows_s, &rows_b, *group_size, *bits)?)
            }
            Self::Dense { weight } => Ok(context.take_axis(weight, token_indices, 0)?),
        }
    }
}

impl StackedExpertsProjection {
    /// Executes `gather_qmm` over only the selected expert indices.
    ///
    /// Pass `sorted_indices = true` when `expert_indices` is monotonically non-decreasing so MLX
    /// dispatches its sorted-expert coalesced kernel instead of reloading hot experts per token.
    pub fn gather_apply(
        &self,
        context: &MlxBindingsContext,
        activations: &MlxArray,
        expert_indices: &MlxArray,
        sorted_indices: bool,
    ) -> Result<MlxArray, Qwen4NgramCompilerError> {
        Ok(context.gather_quantized_matmul_affine(
            activations,
            &self.packed_weight,
            &self.scales,
            &self.biases,
            None,
            Some(expert_indices),
            true,
            self.group_size,
            self.bits,
            sorted_indices,
        )?)
    }
}
