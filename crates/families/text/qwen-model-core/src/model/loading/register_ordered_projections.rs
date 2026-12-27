//! Converts dense 4-bit group-64 and 2-bit group-128 projections (including
//! Hadamard-rotated folded ternary projections) held in memory into register
//! order and multiplies them through the register-ordered matmul: the output
//! head and the decoder layers a model keeps
//! (`Qwen3_5TextModel::convert_projections_to_register_order`).
//!
//! Measured over the 27B's 64 layers on an M5 Pro, the converted projections
//! cost 59 ms for an 8-row verify pass against MLX's 133 ms, and 57 ms for
//! one row against MLX's 52 ms (`cargo measure k-row-verify-cost`). A model
//! that drafts verifies every step, so it converts; one that decodes a row a
//! step keeps MLX's layout. This is the layout TensorFold's engine serves the
//! Qwen 27B from on chips with matrix units.

use std::cell::RefCell;
use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxDtype};

use crate::kernel_capability::worker_process_kernel_capabilities;
use crate::model::Qwen3_5ModelBase;
use crate::model::base::Qwen3_5LinearWeights;
use crate::model_math::decoder_layer_weights::{
    Qwen3_5AffineWeights, Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights,
    Qwen3_5DecoderLayerWeights,
};
use crate::model_math::dense_projection::{
    HadamardRotatedRegisterOrderedWeights, Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};
use crate::model_math::hadamard_rotation::HadamardRotation;
use crate::performance_attribution::PerformanceAttribution;
use crate::row_batched_matmul::{
    ProjectionInput, REGISTER_ORDERED_ROWS_PER_DISPATCH, RegisterOrderedFormat,
    RegisterOrderedWeight, RowBatchedMatmulKernels, RowBatchedProjectionError,
    register_ordered_matmul_any_rows, register_ordered_projection,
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

    /// Computes both the signed Hadamard rotation and the per-group sums in
    /// one Metal launch when `activations` fit one register-ordered dispatch
    /// and the fused kernel is available and eligible.
    pub fn prepare_fused_rotated_projection_input(
        &self,
        activations: &MlxArray,
        rotation: &HadamardRotation,
        format: RegisterOrderedFormat,
        parameter_dtype: MlxDtype,
    ) -> Result<Option<ProjectionInput>, TextExecutionError> {
        let Some(kernels) = self
            .optional_accelerators
            .register_ordered_matmul_kernels
            .as_ref()
        else {
            return Ok(None);
        };
        let rows_shape = activations.shape();
        if rows_shape.is_empty() {
            return Ok(None);
        }
        let row_count: i32 = rows_shape[..rows_shape.len() - 1].iter().product();
        if !(1..=REGISTER_ORDERED_ROWS_PER_DISPATCH).contains(&row_count) {
            return Ok(None);
        }
        let matched_activations;
        let input_rows = if activations.dtype() == parameter_dtype {
            activations
        } else {
            matched_activations = self.runtime.astype(activations, parameter_dtype)?;
            &matched_activations
        };
        let padded_row_count = 16 * ((row_count + 15) / 16);
        let row_dimensions = kernels.row_dimensions(&self.runtime, row_count, padded_row_count)?;
        let Some((rotated, group_sums)) = rotation.rotate_with_group_sums(
            &self.runtime,
            self.optional_accelerators
                .signed_hadamard_rotation_kernel
                .as_ref(),
            input_rows,
            &row_dimensions,
            padded_row_count,
            format.group_size(),
        )?
        else {
            return Ok(None);
        };
        Ok(Some(ProjectionInput::from_precomputed(
            rotated,
            group_sums,
            row_dimensions,
            format,
        )))
    }

    /// Prepares per-group sums once for non-Hadamard register-ordered sibling
    /// projections when `activations` fit one multi-row dispatch (`2..=128`).
    pub fn prepare_plain_register_ordered_input(
        &self,
        activations: &MlxArray,
        format: RegisterOrderedFormat,
        parameter_dtype: MlxDtype,
    ) -> Result<Option<ProjectionInput>, TextExecutionError> {
        let Some(kernels) = self
            .optional_accelerators
            .register_ordered_matmul_kernels
            .as_ref()
        else {
            return Ok(None);
        };
        let rows_shape = activations.shape();
        if rows_shape.is_empty() {
            return Ok(None);
        }
        let row_count: i32 = rows_shape[..rows_shape.len() - 1].iter().product();
        // Single-row decode computes group sums inline without a separate launch;
        // >128 rows take the prefill path.
        if !(2..=REGISTER_ORDERED_ROWS_PER_DISPATCH).contains(&row_count) {
            return Ok(None);
        }
        let matched_activations;
        let input_rows = if activations.dtype() == parameter_dtype {
            activations
        } else {
            matched_activations = self.runtime.astype(activations, parameter_dtype)?;
            &matched_activations
        };
        let prepared =
            ProjectionInput::prepare_for_format(&self.runtime, kernels, input_rows, format)
                .map_err(projection_failure)?;
        Ok(Some(prepared))
    }

    /// Wraps `activations` so sibling projections sharing this normalized
    /// input reuse one signed Hadamard rotation (and one `ProjectionInput`
    /// with memoized group sums when register-ordered) instead of repeating
    /// the transform or group-sum pass per sibling (#3177).
    pub fn shared_projection_source<'model>(
        &'model self,
        activations: &'model MlxArray,
    ) -> SharedProjectionSource<'model> {
        SharedProjectionSource::new(self, activations)
    }
}

/// One normalized activation tensor shared across sibling projections (such as
/// `gate` + `up`, `q` + `k` + `v`, or DeltaNet `qkv` + `z`). Reuses the signed
/// Hadamard rotation across siblings for every row count, and reuses the fused
/// rotation-plus-group-sums `ProjectionInput` across register-ordered siblings
/// within one dispatch.
pub struct SharedProjectionSource<'model> {
    model: &'model Qwen3_5ModelBase,
    activations: &'model MlxArray,
    rotated_input: RefCell<Option<(usize, MlxArray)>>,
    prepared_input: RefCell<Option<(usize, RegisterOrderedFormat, MlxDtype, ProjectionInput)>>,
    plain_prepared_input: RefCell<Option<(RegisterOrderedFormat, MlxDtype, ProjectionInput)>>,
}

impl<'model> SharedProjectionSource<'model> {
    pub fn new(model: &'model Qwen3_5ModelBase, activations: &'model MlxArray) -> Self {
        Self {
            model,
            activations,
            rotated_input: RefCell::new(None),
            prepared_input: RefCell::new(None),
            plain_prepared_input: RefCell::new(None),
        }
    }

    pub fn activations(&self) -> &'model MlxArray {
        self.activations
    }

    /// Projects the shared activation through `projection`, reusing any prior
    /// sibling's signed Hadamard rotation and (when eligible) group sums.
    pub fn project(
        &self,
        projection: &Qwen3_5DenseProjection,
    ) -> Result<MlxArray, TextExecutionError> {
        let base_output = match &projection.storage {
            Qwen3_5ProjectionStorage::HadamardRotated(rotated) => {
                let rotated_rows = self.rotated_for(&rotated.rotation)?;
                self.model.bound_linear(&rotated_rows, &rotated.weights)?
            }
            Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => {
                self.project_rotated_register_ordered(rotated)?
            }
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
        };
        self.model
            .with_layer_add_on(&projection.module_name, self.activations, base_output)
    }

    fn project_plain_register_ordered(
        &self,
        weight: &RegisterOrderedWeight,
    ) -> Result<MlxArray, TextExecutionError> {
        let key = (weight.format, weight.parameter_dtype);
        if let Some((stored_format, stored_dtype, prepared)) =
            self.plain_prepared_input.borrow().as_ref()
            && (*stored_format, *stored_dtype) == key
        {
            return self
                .model
                .register_ordered_prepared_projection(prepared, weight);
        }
        if let Some(prepared) = self.model.prepare_plain_register_ordered_input(
            self.activations,
            weight.format,
            weight.parameter_dtype,
        )? {
            let output = self
                .model
                .register_ordered_prepared_projection(&prepared, weight)?;
            *self.plain_prepared_input.borrow_mut() = Some((key.0, key.1, prepared));
            return Ok(output);
        }
        self.model
            .register_ordered_projection(self.activations, weight)
    }

    fn project_rotated_register_ordered(
        &self,
        rotated: &HadamardRotatedRegisterOrderedWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let prepared_input_key = (
            Rc::as_ptr(&rotated.rotation) as usize,
            rotated.weight.format,
            rotated.weight.parameter_dtype,
        );
        if let Some((stored_ptr, stored_format, stored_dtype, prepared)) =
            self.prepared_input.borrow().as_ref()
            && (*stored_ptr, *stored_format, *stored_dtype) == prepared_input_key
        {
            return self
                .model
                .register_ordered_prepared_projection(prepared, &rotated.weight);
        }
        if let Some(prepared) = self.model.prepare_fused_rotated_projection_input(
            self.activations,
            &rotated.rotation,
            rotated.weight.format,
            rotated.weight.parameter_dtype,
        )? {
            let output = self
                .model
                .register_ordered_prepared_projection(&prepared, &rotated.weight)?;
            *self.prepared_input.borrow_mut() = Some((
                prepared_input_key.0,
                prepared_input_key.1,
                prepared_input_key.2,
                prepared,
            ));
            return Ok(output);
        }
        let rotated_rows = self.rotated_for(&rotated.rotation)?;
        self.model
            .register_ordered_projection(&rotated_rows, &rotated.weight)
    }

    fn rotated_for(&self, rotation: &Rc<HadamardRotation>) -> Result<MlxArray, TextExecutionError> {
        let rotation_ptr = Rc::as_ptr(rotation) as usize;
        if let Some((stored_ptr, rotated_rows)) = self.rotated_input.borrow().as_ref()
            && *stored_ptr == rotation_ptr
        {
            return Ok(rotated_rows.retain()?);
        }
        let rotated = self.model.rotate_activations(rotation, self.activations)?;
        let rotated_array = rotated.activations().retain()?;
        *self.rotated_input.borrow_mut() = Some((rotation_ptr, rotated_array.retain()?));
        Ok(rotated_array)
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
/// reads its packing (4-bit group-64 bf16 or 2-bit group-128 fp16/bf16),
/// including Hadamard-rotated folded ternary projections: 1 when converted,
/// 0 when left as it was. A projection narrower than a 32-column tile, such
/// as the 27B's 48-wide DeltaNet gates, converts padded with zero columns.
pub(crate) fn convert_projection_to_register_order(
    runtime: &runtime_integration::MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    projection: &mut Qwen3_5DenseProjection,
) -> Result<usize, TextExecutionError> {
    convert_one(runtime, kernels, projection)
}

fn extract_convertible_weights(
    storage: &Qwen3_5ProjectionStorage,
) -> Option<(
    &Qwen3_5AffineWeights,
    RegisterOrderedFormat,
    Option<Rc<HadamardRotation>>,
)> {
    let (affine_weights, rotation) = match storage {
        Qwen3_5ProjectionStorage::Bound(bound_weights) => (bound_weights, None),
        Qwen3_5ProjectionStorage::HadamardRotated(rotated) => {
            (&rotated.weights, Some(Rc::clone(&rotated.rotation)))
        }
        Qwen3_5ProjectionStorage::RegisterOrdered(_)
        | Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(_)
        | Qwen3_5ProjectionStorage::FusedIntoParent => return None,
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
    Some((affine_weights, format, rotation))
}

fn convert_one(
    runtime: &runtime_integration::MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    projection: &mut Qwen3_5DenseProjection,
) -> Result<usize, TextExecutionError> {
    let Some((affine_weights, format, rotation)) = extract_convertible_weights(&projection.storage)
    else {
        return Ok(0);
    };
    let Some(converted) = convert_affine_weights(runtime, kernels, affine_weights, format)? else {
        return Ok(0);
    };
    runtime.evaluate_arrays(&[&converted.codes, &converted.scale_bias_words])?;
    projection.storage = match rotation {
        Some(rotation) => Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(
            HadamardRotatedRegisterOrderedWeights {
                weight: converted,
                rotation,
            },
        ),
        None => Qwen3_5ProjectionStorage::RegisterOrdered(converted),
    };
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
        let base_output = self.stored_weights_output(model, activations)?;
        model.with_layer_add_on(&self.module_name, activations, base_output)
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
            Qwen3_5ProjectionStorage::HadamardRotated(rotated) => {
                model.hadamard_rotated_linear(activations, rotated)
            }
            Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => {
                model.hadamard_rotated_register_ordered_linear(activations, rotated)
            }
            Qwen3_5ProjectionStorage::FusedIntoParent => Err(TextExecutionError::InvalidInput {
                description: "a projection fused into its sibling group cannot be invoked individually",
            }),
        }
    }
}
