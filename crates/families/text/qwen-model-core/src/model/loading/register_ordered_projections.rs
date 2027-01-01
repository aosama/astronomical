//! Converts dense 4-bit group-64 and 2-bit group-128 projections held in
//! memory into register order and multiplies them through the register-ordered
//! matmul: the output head and the decoder layers a model keeps
//! (`Qwen3_5TextModel::convert_projections_to_register_order`).
//!
//! Measured over the 27B's 64 layers on an M5 Pro, the converted projections
//! cost 59 ms for an 8-row verify pass against MLX's 133 ms, and 57 ms for
//! one row against MLX's 52 ms (`cargo measure k-row-verify-cost`). A model
//! that drafts verifies every step, so it converts; one that decodes a row a
//! step keeps MLX's layout. This is the layout TensorFold's engine serves the
//! Qwen 27B from on chips with matrix units.

use mlx_bridge::MlxArray;

use crate::kernel_capability::worker_process_kernel_capabilities;
use crate::model::Qwen3_5ModelBase;
use crate::model::base::Qwen3_5LinearWeights;
use crate::model_math::decoder_layer_weights::{
    Qwen3_5AffineWeights, Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights,
    Qwen3_5DecoderLayerWeights,
};
use crate::model_math::dense_projection::{Qwen3_5DenseProjection, Qwen3_5ProjectionStorage};
use crate::performance_attribution::PerformanceAttribution;
use model_primitives::row_batched_matmul::PlainRegisterOrderedInputCache;

use crate::row_batched_matmul::{
    ProjectionInput, RegisterOrderedFormat, RegisterOrderedWeight, RowBatchedMatmulKernels,
    RowBatchedProjectionError, register_ordered_matmul_any_rows, register_ordered_projection,
};
use runtime_integration::MlxRuntimeError;
use text_generation::execution_error::TextExecutionError;

impl Qwen3_5ModelBase {
    /// Whether this GPU runs the row-batched matrix-unit kernels: the ones a
    /// register-ordered projection multiplies with, and the ones a draft
    /// tree's row-exact attention is built on.
    pub fn runs_row_batched_matrix_unit_kernels(
        &self,
        performance_attribution: &mut PerformanceAttribution,
    ) -> bool {
        worker_process_kernel_capabilities(&self.runtime, performance_attribution)
            .is_custom_kernel_supported(crate::kernel_capability::ROW_BATCHED_MATMUL)
    }

    /// Whether this GPU runs the standard Metal 3 gated-delta kernels
    /// (`gated_delta_tree` and `gated_delta_replay`), proven via the worker's
    /// once-per-process `gated_delta_sequence` capability verdict. Passes on
    /// every Apple Silicon GPU (M1 and newer) and fails closed on non-Metal
    /// runtimes or forced all-fallback runs (issue #2649).
    pub fn runs_gated_delta_tree_kernels(
        &self,
        performance_attribution: &mut PerformanceAttribution,
    ) -> bool {
        worker_process_kernel_capabilities(&self.runtime, performance_attribution)
            .is_custom_kernel_supported(crate::kernel_capability::GATED_DELTA_SEQUENCE)
    }

    /// Declares the register-ordered kernels without converting any of the
    /// model's own projections, for a model that hosts weights already in
    /// register order (a drafter's) beside projections it keeps as they are.
    pub fn declare_register_ordered_kernels(&mut self) -> Result<(), TextExecutionError> {
        self.optional_accelerators.register_ordered_matmul_kernels =
            Some(RowBatchedMatmulKernels::declare()?);
        Ok(())
    }

    /// Converts an output head not tied to the embedding and returns how many
    /// projections that was: 1, or 0 for a tied head or a packing the kernel
    /// does not read. A converted head multiplies a draft tree's rows and a
    /// one-row step through the same kernel, with the same slices.
    ///
    /// The loaded shard maps are dropped first. A map holds every tensor it
    /// loaded for as long as it lives, so the head's original bytes would
    /// otherwise stay in memory beside the converted ones; nothing reads the
    /// maps after binding, and every bound tensor holds its own reference.
    pub fn convert_output_head_to_register_order(
        &mut self,
        kernels: &RowBatchedMatmulKernels,
    ) -> Result<usize, TextExecutionError> {
        self.weights.release_model_shard_maps();
        if self.weights.has_tied_embeddings() {
            return Ok(0);
        }
        convert_one(
            &self.runtime,
            kernels,
            &mut self.weights.language_model_head_weights,
        )
    }

    /// `activations` [..., input] through a register-ordered projection. More
    /// rows than one dispatch takes (a prompt chunk) go 128 at a time. When a
    /// caller in another half precision (such as a bf16 drafter borrowing an
    /// fp16 target output head) passes mismatched rows, cast them once to the
    /// weight's parameter dtype rather than promoting the matmul to float32.
    pub fn register_ordered_projection(
        &self,
        activations: &MlxArray,
        weight: &RegisterOrderedWeight,
    ) -> Result<MlxArray, TextExecutionError> {
        let kernels = self.require_register_ordered_kernels()?;
        let matched_activations;
        let input_rows = if activations.dtype() == weight.parameter_dtype {
            activations
        } else {
            matched_activations = self.runtime.astype(activations, weight.parameter_dtype)?;
            &matched_activations
        };
        register_ordered_matmul_any_rows(&self.runtime, kernels, input_rows, weight)
            .map_err(projection_failure)
    }

    /// Projects a precomputed `ProjectionInput` (already rotated and summed in
    /// one fused kernel) through a register-ordered weight.
    pub fn register_ordered_prepared_projection(
        &self,
        prepared: &ProjectionInput,
        weight: &RegisterOrderedWeight,
    ) -> Result<MlxArray, TextExecutionError> {
        let kernels = self.require_register_ordered_kernels()?;
        register_ordered_projection(&self.runtime, kernels, prepared, weight)
            .map_err(projection_failure)
    }

    fn require_register_ordered_kernels(
        &self,
    ) -> Result<&RowBatchedMatmulKernels, TextExecutionError> {
        self.optional_accelerators
            .register_ordered_matmul_kernels
            .as_ref()
            .ok_or(TextExecutionError::InvalidInput {
                description: "a register-ordered projection needs the kernels that converted it",
            })
    }

    /// Wraps `activations` so sibling projections sharing this normalized
    /// input reuse one `ProjectionInput` with memoized group sums when
    /// register-ordered instead of repeating the group-sum pass per sibling
    /// (#3177).
    pub fn shared_projection_source<'model>(
        &'model self,
        activations: &'model MlxArray,
    ) -> SharedProjectionSource<'model> {
        SharedProjectionSource::new(self, activations)
    }
}

/// One normalized activation tensor shared across sibling projections (such as
/// `gate` + `up`, `q` + `k` + `v`, or DeltaNet `qkv` + `z`). Reuses the
/// group-sum `ProjectionInput` across register-ordered siblings within one
/// dispatch.
pub struct SharedProjectionSource<'model> {
    model: &'model Qwen3_5ModelBase,
    activations: &'model MlxArray,
    plain_cache: PlainRegisterOrderedInputCache,
}

impl<'model> SharedProjectionSource<'model> {
    pub fn new(model: &'model Qwen3_5ModelBase, activations: &'model MlxArray) -> Self {
        Self {
            model,
            activations,
            plain_cache: PlainRegisterOrderedInputCache::new(),
        }
    }

    pub fn activations(&self) -> &'model MlxArray {
        self.activations
    }

    /// Projects the shared activation through `projection`, reusing prepared
    /// group sums across register-ordered siblings.
    pub fn project(
        &self,
        projection: &Qwen3_5DenseProjection,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(match &projection.storage {
            Qwen3_5ProjectionStorage::Bound(bound_weights) => {
                self.model.bound_linear(self.activations, bound_weights)?
            }
            Qwen3_5ProjectionStorage::RegisterOrdered(converted) => {
                self.project_plain_register_ordered(converted)?
            }
            Qwen3_5ProjectionStorage::FusedIntoParent => {
                return Err(TextExecutionError::InvalidInput {
                    description: "a projection fused into its sibling group cannot be invoked individually",
                });
            }
        })
    }

    fn project_plain_register_ordered(
        &self,
        weight: &RegisterOrderedWeight,
    ) -> Result<MlxArray, TextExecutionError> {
        let kernels = self.model.require_register_ordered_kernels()?;
        self.plain_cache
            .project(&self.model.runtime, kernels, self.activations, weight)
            .map_err(projection_failure)
    }
}

/// Converts one decoder layer's dense projections, each replacing its MLX
/// arrays as soon as its converted copy exists, and returns how many were
/// converted. A projection already converted, or one the kernel does not
/// read, is left as it is, so converting a layer twice is harmless.
pub fn convert_layer_projections_to_register_order(
    runtime: &runtime_integration::MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    layer_weights: &mut Qwen3_5DecoderLayerWeights,
) -> Result<usize, TextExecutionError> {
    let mut converted_count = 0;
    for projection in layer_projections(
        &mut layer_weights.attention_weights,
        &mut layer_weights.mlp_weights,
    ) {
        converted_count += convert_one(runtime, kernels, projection)?;
    }
    Ok(converted_count)
}

/// Every dense projection of one decoder layer; a mixture-of-experts layer
/// gives only its attention projections, since expert stacks stay in MLX's
/// layout for the gathered expert kernels.
pub(crate) fn layer_projections<'layer>(
    attention_weights: &'layer mut Qwen3_5AttentionWeights,
    feed_forward_weights: &'layer mut Qwen3_5DecoderFeedForwardWeights,
) -> Vec<&'layer mut Qwen3_5DenseProjection> {
    let mut projections: Vec<&mut Qwen3_5DenseProjection> = match attention_weights {
        Qwen3_5AttentionWeights::Linear(linear) => {
            let mut list = vec![
                &mut linear.input_queries_keys_values_projection,
                &mut linear.output_gate_projection,
                &mut linear.update_rate_projection,
                &mut linear.decay_interval_projection,
                &mut linear.output_projection,
            ];
            if let Some(fused) = &mut linear.fused_input_projections {
                list.push(&mut fused.combined);
                if let Some(combined_rates) = &mut fused.combined_rates {
                    list.push(combined_rates);
                }
            }
            list
        }
        Qwen3_5AttentionWeights::Full(full) => {
            let mut list = vec![
                &mut full.query_projection,
                &mut full.key_projection,
                &mut full.value_projection,
                &mut full.output_projection,
            ];
            if let Some(fused) = &mut full.fused_qkv_projection {
                list.push(&mut fused.combined);
            }
            list
        }
    };
    if let Qwen3_5DecoderFeedForwardWeights::Dense(mlp) = feed_forward_weights {
        projections.push(&mut mlp.gate_projection);
        projections.push(&mut mlp.up_projection);
        projections.push(&mut mlp.down_projection);
        if let Some(fused) = &mut mlp.fused_gate_up_projection {
            projections.push(&mut fused.combined);
        }
    }
    projections
}

/// Replaces `projection` with its register-ordered copy when the kernel
/// reads its packing (4-bit group-64 bf16 or 2-bit group-128 fp16/bf16):
/// 1 when converted, 0 when left as it was. A projection narrower than a
/// 32-column tile, such as the 27B's 48-wide DeltaNet gates, converts padded
/// with zero columns.
pub(crate) fn convert_projection_to_register_order(
    runtime: &runtime_integration::MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    projection: &mut Qwen3_5DenseProjection,
) -> Result<usize, TextExecutionError> {
    convert_one(runtime, kernels, projection)
}

fn extract_convertible_weights(
    storage: &Qwen3_5ProjectionStorage,
) -> Option<(&Qwen3_5AffineWeights, RegisterOrderedFormat)> {
    let Qwen3_5ProjectionStorage::Bound(affine_weights) = storage else {
        return None;
    };
    let Qwen3_5AffineWeights::Quantized {
        quantization_bits,
        quantization_group_size,
        ..
    } = affine_weights
    else {
        return None;
    };
    let format =
        RegisterOrderedFormat::from_quantization(*quantization_bits, *quantization_group_size)?;
    Some((affine_weights, format))
}

fn convert_one(
    runtime: &runtime_integration::MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    projection: &mut Qwen3_5DenseProjection,
) -> Result<usize, TextExecutionError> {
    let Some((affine_weights, format)) = extract_convertible_weights(&projection.storage) else {
        return Ok(0);
    };
    let Some(converted) = convert_affine_weights(runtime, kernels, affine_weights, format)? else {
        return Ok(0);
    };
    runtime.evaluate_arrays(&[&converted.codes, &converted.scale_bias_words])?;
    projection.storage = Qwen3_5ProjectionStorage::RegisterOrdered(converted);
    Ok(1)
}

fn convert_affine_weights(
    runtime: &runtime_integration::MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    affine_weights: &Qwen3_5AffineWeights,
    format: RegisterOrderedFormat,
) -> Result<Option<RegisterOrderedWeight>, TextExecutionError> {
    let Qwen3_5AffineWeights::Quantized {
        packed_weight,
        quantization_scales,
        quantization_biases,
        ..
    } = affine_weights
    else {
        return Ok(None);
    };
    match RegisterOrderedWeight::convert_with_format(
        runtime,
        kernels,
        packed_weight,
        quantization_scales,
        quantization_biases,
        format,
    ) {
        Ok(converted) => Ok(Some(converted)),
        Err(RowBatchedProjectionError::Refused(_))
        | Err(RowBatchedProjectionError::UnsupportedQuantization { .. }) => Ok(None),
        Err(conversion_error) => Err(projection_failure(conversion_error)),
    }
}

pub(in crate::model) fn projection_failure(
    projection_error: RowBatchedProjectionError,
) -> TextExecutionError {
    TextExecutionError::from(MlxRuntimeError::RuntimeOperation {
        operation: "project rows through the register-ordered matmul",
        description: projection_error.to_string(),
    })
}

impl Qwen3_5LinearWeights for Qwen3_5DenseProjection {
    fn project_rows(
        &self,
        model: &Qwen3_5ModelBase,
        activations: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        self.stored_weights_output(model, activations)
    }
}

impl Qwen3_5DenseProjection {
    /// `activations` times the projection's weights in whichever form it
    /// holds them, before any add-on.
    fn stored_weights_output(
        &self,
        model: &Qwen3_5ModelBase,
        activations: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        match &self.storage {
            Qwen3_5ProjectionStorage::Bound(bound_weights) => {
                model.bound_linear(activations, bound_weights)
            }
            Qwen3_5ProjectionStorage::RegisterOrdered(converted) => {
                model.register_ordered_projection(activations, converted)
            }
            Qwen3_5ProjectionStorage::FusedIntoParent => Err(TextExecutionError::InvalidInput {
                description: "a projection fused into its sibling group cannot be invoked individually",
            }),
        }
    }
}
