//! One drafter linear layer, kept either as the checkpoint stores it (bf16,
//! or MLX's 4-bit packing in a checkpoint published already quantized) or
//! quantized to 4 bits at load.
//!
//! The drafter streams all its weights every round, so its precision is a
//! direct cost: the 27B's drafter is 3.6 GB in bf16, 14.7 ms a round on an M5
//! Pro, against about 1 GB at 4 bits. A quantized linear is converted into
//! register order when this GPU has proven the register-ordered matmul, as
//! the target's projections are.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use model_primitives::row_batched_matmul::{
    RegisterOrderedWeight, RowBatchedMatmulKernels, RowBatchedProjectionError,
    register_ordered_matmul_any_rows,
};

/// The one packing a drafter linear is served in, whether quantized at load
/// or stored that way in the checkpoint.
pub const QUANTIZATION_GROUP_SIZE: i32 = 64;
pub const QUANTIZATION_BITS: i32 = 4;

pub enum DrafterLinear {
    /// The checkpoint's bf16 weight as the transposed view MLX's matmul reads
    /// directly: `input @ weightᵀ`, with no copy of the stored `[out, in]`.
    FullPrecision { transposed_weight: MlxArray },
    /// MLX's affine 4-bit packing of the same weight, group 64.
    Quantized {
        packed_weight: MlxArray,
        scales: MlxArray,
        biases: MlxArray,
    },
    /// The same 4-bit weight in register order. The kernel handles are cheap
    /// host objects; MLX compiles each kernel once per process.
    RegisterOrdered {
        weight: RegisterOrderedWeight,
        kernels: Box<RowBatchedMatmulKernels>,
    },
    /// Consumed into a sibling-fused projection (`key_value_projection` or
    /// `gate_up_projection`) so original arrays are dropped without duplication.
    FusedIntoSibling,
}

impl DrafterLinear {
    pub fn full_precision(
        runtime: &MlxRuntime,
        weight: &MlxArray,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(Self::FullPrecision {
            transposed_weight: runtime.transpose_axes(weight, &[1, 0])?,
        })
    }

    pub fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        match self {
            Self::FullPrecision { transposed_weight } => {
                Ok(runtime.matmul(input, transposed_weight)?)
            }
            Self::Quantized {
                packed_weight,
                scales,
                biases,
            } => Ok(runtime.quantized_matmul_affine(
                input,
                packed_weight,
                scales,
                biases,
                true,
                QUANTIZATION_GROUP_SIZE,
                QUANTIZATION_BITS,
            )?),
            Self::RegisterOrdered { weight, kernels } => {
                register_ordered_matmul_any_rows(runtime, kernels, input, weight)
                    .map_err(projection_failure)
            }
            Self::FusedIntoSibling => Err(MlxRuntimeError::RuntimeOperation {
                operation: "drafter linear forward",
                description: "attempted to run a projection fused into its sibling".to_owned(),
            }),
        }
    }

    /// Concatenates two sibling projections along their output axis (before
    /// register-order conversion) and marks both originals `FusedIntoSibling`
    /// so their arrays are released without duplicating memory. Returns
    /// `Ok(None)` when the siblings have incompatible input widths or dtypes.
    pub fn fuse_siblings(
        runtime: &MlxRuntime,
        first: &mut Self,
        second: &mut Self,
        use_register_order: bool,
    ) -> Result<Option<Self>, MlxRuntimeError> {
        first.quantize_in_place(runtime, false)?;
        second.quantize_in_place(runtime, false)?;
        let (
            Self::Quantized {
                packed_weight: first_packed_weight,
                scales: first_scales,
                biases: first_biases,
            },
            Self::Quantized {
                packed_weight: second_packed_weight,
                scales: second_scales,
                biases: second_biases,
            },
        ) = (&*first, &*second)
        else {
            return Ok(None);
        };
        if !siblings_are_compatible(
            first_packed_weight,
            first_scales,
            first_biases,
            second_packed_weight,
            second_scales,
            second_biases,
        ) {
            return Ok(None);
        }
        let packed_weight =
            runtime.concatenate_axis(&[first_packed_weight, second_packed_weight], 0)?;
        let scales = runtime.concatenate_axis(&[first_scales, second_scales], 0)?;
        let biases = runtime.concatenate_axis(&[first_biases, second_biases], 0)?;
        runtime.evaluate_arrays(&[&packed_weight, &scales, &biases])?;
        *first = Self::FusedIntoSibling;
        *second = Self::FusedIntoSibling;
        let mut fused = Self::Quantized {
            packed_weight,
            scales,
            biases,
        };
        if use_register_order {
            fused.convert_to_register_order(runtime)?;
        }
        Ok(Some(fused))
    }

    /// Quantizes a full-precision linear to 4 bits in place and materializes
    /// it, so the bf16 view can be released; with `use_register_order` a
    /// 4-bit linear, quantized here or already 4-bit in the checkpoint, is
    /// then converted into register order unless its shape cannot be tiled.
    /// A linear already in register order is left alone.
    pub fn quantize_in_place(
        &mut self,
        runtime: &MlxRuntime,
        use_register_order: bool,
    ) -> Result<(), MlxRuntimeError> {
        if let Self::FullPrecision { transposed_weight } = self {
            let weight = runtime.transpose_axes(transposed_weight, &[1, 0])?;
            let (packed_weight, scales, biases) =
                runtime.quantize_affine(&weight, QUANTIZATION_GROUP_SIZE, QUANTIZATION_BITS)?;
            runtime.evaluate_arrays(&[&packed_weight, &scales, &biases])?;
            *self = Self::Quantized {
                packed_weight,
                scales,
                biases,
            };
        }
        if use_register_order {
            self.convert_to_register_order(runtime)?;
        }
        Ok(())
    }

    /// Converts a 4-bit linear into register order, keeping MLX's packing
    /// when the kernel refuses its shape.
    fn convert_to_register_order(&mut self, runtime: &MlxRuntime) -> Result<(), MlxRuntimeError> {
        let Self::Quantized {
            packed_weight,
            scales,
            biases,
        } = self
        else {
            return Ok(());
        };
        let kernels = RowBatchedMatmulKernels::declare()?;
        match RegisterOrderedWeight::convert(runtime, &kernels, packed_weight, scales, biases) {
            Ok(converted) => {
                runtime.evaluate_arrays(&[&converted.codes, &converted.scale_bias_words])?;
                *self = Self::RegisterOrdered {
                    weight: converted,
                    kernels: Box::new(kernels),
                };
                Ok(())
            }
            Err(RowBatchedProjectionError::Refused(_)) => Ok(()),
            Err(conversion_error) => Err(projection_failure(conversion_error)),
        }
    }
}

fn siblings_are_compatible(
    first_packed_weight: &MlxArray,
    first_scales: &MlxArray,
    first_biases: &MlxArray,
    second_packed_weight: &MlxArray,
    second_scales: &MlxArray,
    second_biases: &MlxArray,
) -> bool {
    let first_weight_shape = first_packed_weight.shape();
    let second_weight_shape = second_packed_weight.shape();
    let first_scale_shape = first_scales.shape();
    let second_scale_shape = second_scales.shape();
    first_weight_shape.len() == 2
        && second_weight_shape.len() == 2
        && first_weight_shape[1] == second_weight_shape[1]
        && first_scale_shape.len() == 2
        && second_scale_shape.len() == 2
        && first_scale_shape[1] == second_scale_shape[1]
        && first_biases.shape().len() == 2
        && second_biases.shape().len() == 2
        && first_biases.shape()[1] == second_biases.shape()[1]
        && first_packed_weight.dtype() == second_packed_weight.dtype()
        && first_scales.dtype() == second_scales.dtype()
        && first_biases.dtype() == second_biases.dtype()
}

fn projection_failure(projection_error: RowBatchedProjectionError) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "project drafter rows through the register-ordered matmul",
        description: projection_error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use mlx_bridge::MlxDtype;
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};
    use serial_test::file_serial;

    use super::DrafterLinear;

    fn test_runtime() -> MlxRuntime {
        MlxRuntime::initialize(
            MlxMemoryLimits::new(512 * 1024 * 1024, 128 * 1024 * 1024).expect("limits valid"),
        )
        .expect("runtime initializes")
    }

    #[test]
    #[file_serial]
    #[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
    fn should_match_separate_sibling_projections_and_reject_consumed_or_mismatched_linears() {
        let runtime = test_runtime();
        let key = runtime.random_key(7).expect("key");
        let input = runtime
            .random_normal(&[1, 4, 128], MlxDtype::BFloat16, 0.0, 1.0, &key)
            .expect("input");
        let weight_a = runtime
            .random_normal(&[64, 128], MlxDtype::BFloat16, 0.0, 0.5, &key)
            .expect("weight_a");
        let weight_b = runtime
            .random_normal(&[64, 128], MlxDtype::BFloat16, 0.0, 0.5, &key)
            .expect("weight_b");
        let mut separate_a = DrafterLinear::full_precision(&runtime, &weight_a).expect("a");
        let mut separate_b = DrafterLinear::full_precision(&runtime, &weight_b).expect("b");
        separate_a.quantize_in_place(&runtime, false).expect("qa");
        separate_b.quantize_in_place(&runtime, false).expect("qb");
        let expected = runtime
            .concatenate_axis(
                &[
                    &separate_a.forward(&runtime, &input).expect("fa"),
                    &separate_b.forward(&runtime, &input).expect("fb"),
                ],
                -1,
            )
            .expect("concat");
        let fused = DrafterLinear::fuse_siblings(&runtime, &mut separate_a, &mut separate_b, false)
            .expect("fuse")
            .expect("siblings fused");
        let actual = fused.forward(&runtime, &input).expect("fused forward");
        let expected_values = runtime
            .astype(&expected, MlxDtype::Float32)
            .expect("f32")
            .to_vec_f32()
            .expect("read");
        let actual_values = runtime
            .astype(&actual, MlxDtype::Float32)
            .expect("f32")
            .to_vec_f32()
            .expect("read");
        let max_diff = expected_values
            .iter()
            .zip(actual_values.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-3, "fused sibling max_diff={max_diff}");
        // Negative: calling forward on a consumed sibling fails cleanly.
        assert!(separate_a.forward(&runtime, &input).is_err());
        // Negative: incompatible input widths refuse fusion without mutating.
        let mismatched_weight = runtime
            .random_normal(&[64, 64], MlxDtype::BFloat16, 0.0, 0.5, &key)
            .expect("mismatched");
        let mut wide = DrafterLinear::full_precision(&runtime, &weight_a).expect("wide");
        let mut narrow =
            DrafterLinear::full_precision(&runtime, &mismatched_weight).expect("narrow");
        assert!(
            DrafterLinear::fuse_siblings(&runtime, &mut wide, &mut narrow, false)
                .expect("mismatch check")
                .is_none()
        );
    }
}
