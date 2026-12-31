//! Validates that a bound MLX tensor's runtime dtype matches its artifact
//! `TensorProfile` expectation.

use artifact_validation::TensorDtype;
use mlx_bridge::MlxDtype;

/// Whether a bound array's dtype satisfies its profile.
pub fn bound_dtype_matches_profile(profile_dtype: TensorDtype, bound_dtype: MlxDtype) -> bool {
    match profile_dtype {
        TensorDtype::AffineQuantizationFloat | TensorDtype::ModelFloat => {
            matches!(
                bound_dtype,
                MlxDtype::Float16 | MlxDtype::BFloat16 | MlxDtype::Float32
            )
        }
        TensorDtype::BFloat16 => bound_dtype == MlxDtype::BFloat16,
        TensorDtype::Float16 => bound_dtype == MlxDtype::Float16,
        TensorDtype::Float32 => bound_dtype == MlxDtype::Float32,
        TensorDtype::UInt32 => bound_dtype == MlxDtype::UInt32,
        TensorDtype::Int64 => bound_dtype == MlxDtype::Int64,
    }
}
