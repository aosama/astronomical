//! Constant residual-stream scaling for deep fp16 Apple Neural Engine decoder
//! stacks (issue #3469).
//!
//! Apple Neural Engine fp16 matmul outputs saturate to `±inf` near `±32,752`
//! (`fp16_max / 2`), well below IEEE fp16 max (`65,504`). In deep pre-norm
//! transformer stacks, residual magnitudes grow across layers and can cross
//! that saturation cliff even while individual sublayer outputs remain finite.
//!
//! Scaling initial token embeddings by a constant `s` in `(0, 1]` and scaling
//! every mixer and MLP residual addition by `s` preserves exact mathematical
//! equivalence through every pre-norm `RMSNorm` (with epsilon scaled by `s^2`)
//! while keeping the residual stream safely inside fp16 range. When `s == 1.0`
//! (`ResidualStreamScale::IDENTITY`), zero extra MIL operations are emitted.

use super::layer_error::DecoderLayerError;
use crate::documents::mil_graph::{GraphValue, MilGraph, MilGraphError};
use crate::documents::mil_graph_operations::BinaryOperation;

/// Smallest positive fp16 subnormal (`2^-24 ≈ 5.96e-8`), preventing a positive
/// `rms_norm_epsilon * s^2` from rounding down to exact `0.0` in fp16.
const MINIMUM_POSITIVE_FP16_EPSILON: f32 = 6.0e-8;

/// A validated constant residual-stream scale factor `s` in `(0.0, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualStreamScale {
    factor: f32,
}

// SAFETY (logical invariant): `factor` is strictly in `(0.0, 1.0]` and finite,
// so neither `NaN` nor `-0.0` can ever exist, making equality reflexive.
impl Eq for ResidualStreamScale {}

impl Default for ResidualStreamScale {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl ResidualStreamScale {
    /// Unscaled residual stream (`1.0`); emits zero extra MIL operations.
    pub const IDENTITY: Self = Self { factor: 1.0 };

    /// Validates that `factor` is finite and within `(0.0, 1.0]`.
    pub fn new(factor: f32) -> Result<Self, DecoderLayerError> {
        if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
            return Err(DecoderLayerError::InvalidResidualScale {
                residual_scale: factor,
            });
        }
        Ok(Self { factor })
    }

    #[must_use]
    pub const fn factor(self) -> f32 {
        self.factor
    }

    #[must_use]
    pub fn is_identity(self) -> bool {
        self.factor == 1.0
    }

    /// `rms_norm_epsilon * s^2` so `RMSNorm(s * v, eps * s^2) == RMSNorm(v, eps)`
    /// even when `v` is near zero.
    #[must_use]
    pub fn effective_rms_norm_epsilon(self, base_epsilon: f32) -> f32 {
        if self.is_identity() || base_epsilon <= 0.0 {
            return base_epsilon;
        }
        (base_epsilon * self.factor * self.factor).max(MINIMUM_POSITIVE_FP16_EPSILON)
    }

    /// Emits `residual + contribution` when unscaled, or
    /// `residual + s * contribution` when `s < 1.0`.
    pub fn add_scaled_contribution(
        self,
        graph: &mut MilGraph,
        residual: &GraphValue,
        contribution: &GraphValue,
    ) -> Result<GraphValue, MilGraphError> {
        if self.is_identity() {
            return graph.binary(BinaryOperation::Add, residual, contribution);
        }
        let scaled_contribution = graph.scale(contribution, self.factor)?;
        graph.binary(BinaryOperation::Add, residual, &scaled_contribution)
    }
}

#[cfg(test)]
#[path = "residual_scale_tests.rs"]
mod tests;
