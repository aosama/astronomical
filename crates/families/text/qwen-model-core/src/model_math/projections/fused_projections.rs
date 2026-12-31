//! Load-time row concatenation of sibling dense projections that share the
//! exact same input tensor and quantization parameters.
//!
//! Profiling Qwen4-35B-A3B decode and verify rounds with `mlx-performance-profiler`
//! showed tiny sibling projections reading the same `[1, rows, width]` activation:
//! - hyper-connection `block_inject_weight` (`[4, 8192]`, 21–36 us each × 80 =
//!   1.5–2.9 ms/round) alongside `input_mix_weight_down` (`[256, 8192]`)
//! - linear-attention `in_proj_a` (`[32, 2048]`, 10.5 us) and `in_proj_b`
//!   (`[32, 2048]`, 9.7 us) alongside `in_proj_qkv` (`[8192, 2048]`) and
//!   `in_proj_z` (`[4096, 2048]`) (30 layers)
//! - full-attention `k_proj` and `v_proj` (`[512, 2048]`) alongside `q_proj`
//!   (`[8192, 2048]`) (10 layers)
//!
//! Concatenating sibling bound weights along output axis 0 produces bit-exact
//! output rows in a single `QuantizedMatmul` launch, reads the shared input
//! once, and replaces the original constituent handles with
//! `Qwen3_5ProjectionStorage::FusedIntoParent` so peak memory stays unchanged.

use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::dense::mlp::Qwen3_5DenseMlpWeights;
use crate::model_math::decoder_layer_weights::{
    Qwen3_5AffineWeights, Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights,
    Qwen3_5DecoderLayerWeights, Qwen3_5FullAttentionWeights, Qwen3_5LinearAttentionWeights,
};
use crate::model_math::dense_projection::{
    HadamardRotatedWeights, Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};
use crate::model_math::hadamard_rotation::HadamardRotation;

/// Concatenated `[mix_down; write_back]` projection sharing normalized lanes.
#[derive(Debug)]
pub struct FusedDownAndWriteBack {
    pub combined: Qwen3_5DenseProjection,
    pub mix_down_width: i32,
    pub write_back_width: i32,
}

/// Concatenated `[in_proj_qkv; in_proj_b; in_proj_a; in_proj_z]` projection
/// when all four share quantization (placing `in_proj_z` last so concurrent
/// ANE output-gate overlap can run one zero-copy contiguous `[0..qkv+b+a]`
/// row view on the GPU without extra memory or decode overhead, issue #3662),
/// or split `[in_proj_qkv; in_proj_z]` paired with `combined_rates` holding
/// `[in_proj_b; in_proj_a]` when the two pairs differ in quantization or
/// Hadamard rotation (for example, 2-bit rotated `qkv`/`z` beside unquantized
/// float16 `b`/`a` on folded ternary models).
#[derive(Debug)]
pub struct FusedLinearAttentionInputs {
    pub combined: Qwen3_5DenseProjection,
    pub combined_rates: Option<Qwen3_5DenseProjection>,
    pub qkv_width: i32,
    pub output_gate_width: i32,
    pub update_rate_width: i32,
    pub decay_interval_width: i32,
}

impl FusedLinearAttentionInputs {
    /// True when `[in_proj_qkv; in_proj_b; in_proj_a; in_proj_z]` live in one
    /// combined weight matrix (`combined_rates` is `None`).
    #[must_use]
    pub const fn is_all_four_combined(&self) -> bool {
        self.combined_rates.is_none()
    }

    /// Contiguous row width of `[in_proj_qkv; in_proj_b; in_proj_a]` at the
    /// start of `combined` when [`Self::is_all_four_combined`] is true.
    #[must_use]
    pub const fn qkv_and_rates_width(&self) -> i32 {
        self.qkv_width + self.update_rate_width + self.decay_interval_width
    }

    /// Starting row offset of `in_proj_z` inside `combined`.
    #[must_use]
    pub const fn output_gate_row_offset(&self) -> i32 {
        if self.combined_rates.is_none() {
            self.qkv_and_rates_width()
        } else {
            self.qkv_width
        }
    }

    /// Starting row offset of `in_proj_b` inside `combined` (all-4) or
    /// `combined_rates` (split).
    #[must_use]
    pub const fn update_rate_row_offset(&self) -> i32 {
        if self.combined_rates.is_none() {
            self.qkv_width
        } else {
            0
        }
    }

    /// Starting row offset of `in_proj_a` inside `combined` (all-4) or
    /// `combined_rates` (split).
    #[must_use]
    pub const fn decay_interval_row_offset(&self) -> i32 {
        self.update_rate_row_offset() + self.update_rate_width
    }
}

/// Concatenated `[q_proj; k_proj; v_proj]` (plus optional Qwen 4
/// `indexer.index_qk_proj` when quantization matches) sharing layer input.
#[derive(Debug)]
pub struct FusedFullAttentionQkv {
    pub combined: Qwen3_5DenseProjection,
    pub query_width: i32,
    pub key_width: i32,
    pub value_width: i32,
    pub indexer_qk_width: i32,
}

/// Concatenated `[gate_proj; up_proj]` projection for one dense SwiGLU MLP.
#[derive(Debug)]
pub struct FusedDenseMlpGateUp {
    pub combined: Qwen3_5DenseProjection,
    pub gate_width: i32,
    pub up_width: i32,
}

/// Summary of how many sibling projection groups were fused at load time,
/// plus any zero-padding bytes added to align concatenated row counts to 64.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FusedProjectionCounts {
    pub hyper_connections: usize,
    pub linear_attention_layers: usize,
    pub full_attention_layers: usize,
    pub dense_mlp_layers: usize,
    pub added_padding_bytes: u64,
}

impl FusedProjectionCounts {
    pub fn total(self) -> usize {
        self.hyper_connections
            + self.linear_attention_layers
            + self.full_attention_layers
            + self.dense_mlp_layers
    }

    pub fn add_assign(&mut self, other: Self) {
        self.hyper_connections += other.hyper_connections;
        self.linear_attention_layers += other.linear_attention_layers;
        self.full_attention_layers += other.full_attention_layers;
        self.dense_mlp_layers += other.dense_mlp_layers;
        self.added_padding_bytes = self
            .added_padding_bytes
            .saturating_add(other.added_padding_bytes);
    }
}

/// Concatenates two or more bound or Hadamard-rotated dense projections along
/// output axis 0 when every projection shares the same quantization layout,
/// input width, and (when rotated) identical `Rc<HadamardRotation>`.
/// Returns `Ok(None)` when any projection is already register-ordered,
/// codebook-backed, already fused, mixes rotated and unrotated storage, or
/// differs in quantization parameters, rotation, or input width.
pub fn concatenate_bound_projections(
    runtime: &MlxRuntime,
    fused_module_name: &str,
    projections: &[&Qwen3_5DenseProjection],
) -> Result<Option<(Qwen3_5DenseProjection, Vec<i32>, u64)>, MlxRuntimeError> {
    let Some((bound_weights, shared_rotation)) = extract_matching_affine_weights(projections)
    else {
        return Ok(None);
    };
    let fused_result = match bound_weights[0] {
        Qwen3_5AffineWeights::Quantized { .. } => {
            concatenate_quantized_weights(runtime, fused_module_name, &bound_weights)?
        }
        Qwen3_5AffineWeights::Unquantized { .. } => {
            concatenate_unquantized_weights(runtime, fused_module_name, &bound_weights)?
        }
    };
    Ok(
        fused_result.map(|(fused_projection, widths, added_padding_bytes)| {
            let wrapped_projection = wrap_with_shared_rotation(fused_projection, shared_rotation);
            (wrapped_projection, widths, added_padding_bytes)
        }),
    )
}

fn extract_matching_affine_weights<'weights>(
    projections: &[&'weights Qwen3_5DenseProjection],
) -> Option<(
    Vec<&'weights Qwen3_5AffineWeights>,
    Option<Rc<HadamardRotation>>,
)> {
    if projections.len() < 2 {
        return None;
    }
    let mut bound_weights = Vec::with_capacity(projections.len());
    match &projections[0].storage {
        Qwen3_5ProjectionStorage::Bound(first_weights) => {
            bound_weights.push(first_weights);
            for projection in &projections[1..] {
                bound_weights.push(projection.bound()?);
            }
            Some((bound_weights, None))
        }
        Qwen3_5ProjectionStorage::HadamardRotated(first_rotated) => {
            bound_weights.push(&first_rotated.weights);
            for projection in &projections[1..] {
                let Qwen3_5ProjectionStorage::HadamardRotated(rotated) = &projection.storage else {
                    return None;
                };
                // Pointer equality guarantees identical sign vector and block
                // size without a GPU readback; FoldedTernaryRotations shares
                // one Rc<HadamardRotation> across every projection of a width.
                if !Rc::ptr_eq(&rotated.rotation, &first_rotated.rotation) {
                    return None;
                }
                bound_weights.push(&rotated.weights);
            }
            Some((bound_weights, Some(Rc::clone(&first_rotated.rotation))))
        }
        Qwen3_5ProjectionStorage::RegisterOrdered(_)
        | Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(_)
        | Qwen3_5ProjectionStorage::FusedIntoParent => None,
    }
}

fn wrap_with_shared_rotation(
    mut projection: Qwen3_5DenseProjection,
    shared_rotation: Option<Rc<HadamardRotation>>,
) -> Qwen3_5DenseProjection {
    let Some(rotation) = shared_rotation else {
        return projection;
    };
    let Qwen3_5ProjectionStorage::Bound(weights) = projection.storage else {
        return projection;
    };
    projection.storage =
        Qwen3_5ProjectionStorage::HadamardRotated(HadamardRotatedWeights { weights, rotation });
    projection
}

struct MatchingQuantizedParts<'weights> {
    packed_parts: Vec<&'weights MlxArray>,
    scale_parts: Vec<&'weights MlxArray>,
    bias_parts: Vec<&'weights MlxArray>,
    output_widths: Vec<i32>,
    packed_cols: i32,
    scale_cols: i32,
    dtypes: (MlxDtype, MlxDtype, MlxDtype),
    group_size: i32,
    bits: i32,
}

fn collect_matching_quantized_parts<'weights>(
    bound_weights: &[&'weights Qwen3_5AffineWeights],
) -> Option<MatchingQuantizedParts<'weights>> {
    let Qwen3_5AffineWeights::Quantized {
        packed_weight: first_packed,
        quantization_scales: first_scales,
        quantization_biases: first_biases,
        quantization_group_size: expected_group_size,
        quantization_bits: expected_bits,
    } = bound_weights[0]
    else {
        return None;
    };
    let packed_cols = second_axis_of(first_packed);
    let scale_cols = second_axis_of(first_scales);
    let dtypes = (
        first_packed.dtype(),
        first_scales.dtype(),
        first_biases.dtype(),
    );
    let mut packed_parts = Vec::with_capacity(bound_weights.len() + 1);
    let mut scale_parts = Vec::with_capacity(bound_weights.len() + 1);
    let mut bias_parts = Vec::with_capacity(bound_weights.len() + 1);
    let mut output_widths = Vec::with_capacity(bound_weights.len());
    for weights in bound_weights {
        let Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_group_size,
            quantization_bits,
        } = weights
        else {
            return None;
        };
        if quantization_group_size != expected_group_size
            || quantization_bits != expected_bits
            || second_axis_of(packed_weight) != packed_cols
            || second_axis_of(quantization_scales) != scale_cols
            || (
                packed_weight.dtype(),
                quantization_scales.dtype(),
                quantization_biases.dtype(),
            ) != dtypes
        {
            return None;
        }
        let rows = packed_weight.shape().first().copied().unwrap_or(0);
        if rows <= 0 || packed_cols <= 0 {
            return None;
        }
        output_widths.push(rows);
        packed_parts.push(packed_weight);
        scale_parts.push(quantization_scales);
        bias_parts.push(quantization_biases);
    }
    Some(MatchingQuantizedParts {
        packed_parts,
        scale_parts,
        bias_parts,
        output_widths,
        packed_cols,
        scale_cols,
        dtypes,
        group_size: *expected_group_size,
        bits: *expected_bits,
    })
}

/// Aligns concatenated output row counts to 64 so MLX's tiled `QuantizedMatmul`
/// stays on its `aligned_N` fast path during prefill (`N = 260` fell back to the
/// unaligned path and added ~165 us per call across 80 hyper-connections).
const FUSED_OUTPUT_ROW_ALIGNMENT: i32 = 64;

fn concatenate_quantized_weights(
    runtime: &MlxRuntime,
    fused_module_name: &str,
    bound_weights: &[&Qwen3_5AffineWeights],
) -> Result<Option<(Qwen3_5DenseProjection, Vec<i32>, u64)>, MlxRuntimeError> {
    let Some(mut parts) = collect_matching_quantized_parts(bound_weights) else {
        return Ok(None);
    };
    let total_rows: i32 = parts.output_widths.iter().sum();
    let padding_rows = (FUSED_OUTPUT_ROW_ALIGNMENT - (total_rows % FUSED_OUTPUT_ROW_ALIGNMENT))
        % FUSED_OUTPUT_ROW_ALIGNMENT;
    let padding_arrays = if padding_rows > 0 {
        Some((
            runtime.zeros(&[padding_rows, parts.packed_cols], parts.dtypes.0)?,
            runtime.zeros(&[padding_rows, parts.scale_cols], parts.dtypes.1)?,
            runtime.zeros(&[padding_rows, parts.scale_cols], parts.dtypes.2)?,
        ))
    } else {
        None
    };
    let mut added_padding_bytes = 0_u64;
    if let Some((pad_packed, pad_scales, pad_biases)) = padding_arrays.as_ref() {
        added_padding_bytes =
            (pad_packed.byte_count() + pad_scales.byte_count() + pad_biases.byte_count()) as u64;
        parts.packed_parts.push(pad_packed);
        parts.scale_parts.push(pad_scales);
        parts.bias_parts.push(pad_biases);
    }
    let packed_weight = runtime.concatenate_axis(&parts.packed_parts, 0)?;
    let quantization_scales = runtime.concatenate_axis(&parts.scale_parts, 0)?;
    let quantization_biases = runtime.concatenate_axis(&parts.bias_parts, 0)?;
    runtime.evaluate_arrays(&[&packed_weight, &quantization_scales, &quantization_biases])?;
    let fused = Qwen3_5DenseProjection::named(
        fused_module_name,
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_group_size: parts.group_size,
            quantization_bits: parts.bits,
        },
    );
    Ok(Some((fused, parts.output_widths, added_padding_bytes)))
}

fn concatenate_unquantized_weights(
    runtime: &MlxRuntime,
    fused_module_name: &str,
    bound_weights: &[&Qwen3_5AffineWeights],
) -> Result<Option<(Qwen3_5DenseProjection, Vec<i32>, u64)>, MlxRuntimeError> {
    let Qwen3_5AffineWeights::Unquantized {
        weight: first_weight,
    } = bound_weights[0]
    else {
        return Ok(None);
    };
    let expected_cols = second_axis_of(first_weight);
    let expected_dtype: MlxDtype = first_weight.dtype();
    let mut weight_parts = Vec::with_capacity(bound_weights.len());
    let mut output_widths = Vec::with_capacity(bound_weights.len());
    for weights in bound_weights {
        let Qwen3_5AffineWeights::Unquantized { weight } = weights else {
            return Ok(None);
        };
        if second_axis_of(weight) != expected_cols || weight.dtype() != expected_dtype {
            return Ok(None);
        }
        let rows = weight.shape().first().copied().unwrap_or(0);
        if rows <= 0 || expected_cols <= 0 {
            return Ok(None);
        }
        output_widths.push(rows);
        weight_parts.push(weight);
    }
    let weight = runtime.concatenate_axis(&weight_parts, 0)?;
    runtime.evaluate_arrays(&[&weight])?;
    let fused = Qwen3_5DenseProjection::named(
        fused_module_name,
        Qwen3_5AffineWeights::Unquantized { weight },
    );
    Ok(Some((fused, output_widths, 0)))
}

fn second_axis_of(array: &MlxArray) -> i32 {
    let shape = array.shape();
    if shape.len() == 2 { shape[1] } else { 0 }
}

/// Fuses one decoder layer's eligible shared-input projections in place,
/// dropping the replaced constituent arrays so peak memory does not increase.
pub fn fuse_decoder_layer_shared_projections(
    runtime: &MlxRuntime,
    layer: &mut Qwen3_5DecoderLayerWeights,
    allow_attention_fusion: bool,
    allow_linear_output_gate_fusion: bool,
) -> Result<FusedProjectionCounts, MlxRuntimeError> {
    let mut counts = FusedProjectionCounts::default();
    if let Some(flash_next) = layer.flash_next.as_mut() {
        let (fused_count, added_bytes) = flash_next.fuse_hyper_connections(runtime)?;
        counts.hyper_connections += fused_count;
        counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(added_bytes);
    }
    if allow_attention_fusion {
        fuse_layer_attention_and_mlp_projections(
            runtime,
            layer,
            allow_linear_output_gate_fusion,
            &mut counts,
        )?;
    }
    Ok(counts)
}

fn fuse_layer_attention_and_mlp_projections(
    runtime: &MlxRuntime,
    layer: &mut Qwen3_5DecoderLayerWeights,
    allow_linear_output_gate_fusion: bool,
    counts: &mut FusedProjectionCounts,
) -> Result<(), MlxRuntimeError> {
    match &mut layer.attention_weights {
        Qwen3_5AttentionWeights::Linear(linear) if allow_linear_output_gate_fusion => {
            if let Some(added_bytes) = fuse_linear_attention_inputs(runtime, linear)? {
                counts.linear_attention_layers += 1;
                counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(added_bytes);
            }
        }
        Qwen3_5AttentionWeights::Full(full) => {
            let indexer_qk_projection = layer
                .flash_next
                .as_mut()
                .and_then(|flash_next| flash_next.sparse_indexer_query_key_projection_mut());
            if let Some(added_bytes) =
                fuse_full_attention_qkv(runtime, full, indexer_qk_projection)?
            {
                counts.full_attention_layers += 1;
                counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(added_bytes);
            }
        }
        Qwen3_5AttentionWeights::Linear(_) => {}
    }
    if let Qwen3_5DecoderFeedForwardWeights::Dense(mlp) = &mut layer.mlp_weights
        && let Some(added_bytes) = fuse_dense_mlp_gate_up(runtime, mlp)?
    {
        counts.dense_mlp_layers += 1;
        counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(added_bytes);
    }
    Ok(())
}

fn fuse_dense_mlp_gate_up(
    runtime: &MlxRuntime,
    mlp: &mut Qwen3_5DenseMlpWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    let fused_name = format!("{}+up", mlp.gate_projection.module_name);
    let Some((combined, widths, added_padding_bytes)) = concatenate_bound_projections(
        runtime,
        &fused_name,
        &[&mlp.gate_projection, &mlp.up_projection],
    )?
    else {
        return Ok(None);
    };
    mlp.gate_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    mlp.up_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    mlp.fused_gate_up_projection = Some(FusedDenseMlpGateUp {
        combined,
        gate_width: widths[0],
        up_width: widths[1],
    });
    Ok(Some(added_padding_bytes))
}

fn fuse_linear_attention_inputs(
    runtime: &MlxRuntime,
    linear: &mut Qwen3_5LinearAttentionWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    let fused_name = format!(
        "{}+b+a+z",
        linear.input_queries_keys_values_projection.module_name
    );
    if let Some((combined, widths, added_padding_bytes)) = concatenate_bound_projections(
        runtime,
        &fused_name,
        &[
            &linear.input_queries_keys_values_projection,
            &linear.update_rate_projection,
            &linear.decay_interval_projection,
            &linear.output_gate_projection,
        ],
    )? {
        mark_linear_attention_inputs_fused(linear);
        linear.fused_input_projections = Some(FusedLinearAttentionInputs {
            combined,
            combined_rates: None,
            qkv_width: widths[0],
            update_rate_width: widths[1],
            decay_interval_width: widths[2],
            output_gate_width: widths[3],
        });
        return Ok(Some(added_padding_bytes));
    }
    fuse_split_linear_attention_inputs(runtime, linear)
}

fn fuse_split_linear_attention_inputs(
    runtime: &MlxRuntime,
    linear: &mut Qwen3_5LinearAttentionWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    let qkv_gate_name = format!(
        "{}+z",
        linear.input_queries_keys_values_projection.module_name
    );
    let Some((combined, qkv_gate_widths, qkv_gate_padding_bytes)) = concatenate_bound_projections(
        runtime,
        &qkv_gate_name,
        &[
            &linear.input_queries_keys_values_projection,
            &linear.output_gate_projection,
        ],
    )?
    else {
        return Ok(None);
    };
    let rates_name = format!("{}+a", linear.update_rate_projection.module_name);
    let Some((combined_rates, rate_widths, rate_padding_bytes)) = concatenate_bound_projections(
        runtime,
        &rates_name,
        &[
            &linear.update_rate_projection,
            &linear.decay_interval_projection,
        ],
    )?
    else {
        return Ok(None);
    };
    mark_linear_attention_inputs_fused(linear);
    linear.fused_input_projections = Some(FusedLinearAttentionInputs {
        combined,
        combined_rates: Some(combined_rates),
        qkv_width: qkv_gate_widths[0],
        output_gate_width: qkv_gate_widths[1],
        update_rate_width: rate_widths[0],
        decay_interval_width: rate_widths[1],
    });
    Ok(Some(
        qkv_gate_padding_bytes.saturating_add(rate_padding_bytes),
    ))
}

fn mark_linear_attention_inputs_fused(linear: &mut Qwen3_5LinearAttentionWeights) {
    linear.input_queries_keys_values_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    linear.output_gate_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    linear.update_rate_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    linear.decay_interval_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
}

fn fuse_full_attention_qkv(
    runtime: &MlxRuntime,
    full: &mut Qwen3_5FullAttentionWeights,
    indexer_query_key_projection: Option<&mut Qwen3_5DenseProjection>,
) -> Result<Option<u64>, MlxRuntimeError> {
    if let Some(indexer_qk) = indexer_query_key_projection {
        let fused_name = format!("{}+k+v+index_qk", full.query_projection.module_name);
        if let Some((combined, widths, added_padding_bytes)) = concatenate_bound_projections(
            runtime,
            &fused_name,
            &[
                &full.query_projection,
                &full.key_projection,
                &full.value_projection,
                indexer_qk,
            ],
        )? {
            full.query_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
            full.key_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
            full.value_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
            indexer_qk.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
            full.fused_qkv_projection = Some(FusedFullAttentionQkv {
                combined,
                query_width: widths[0],
                key_width: widths[1],
                value_width: widths[2],
                indexer_qk_width: widths[3],
            });
            return Ok(Some(added_padding_bytes));
        }
    }
    let fused_name = format!("{}+k+v", full.query_projection.module_name);
    let Some((combined, widths, added_padding_bytes)) = concatenate_bound_projections(
        runtime,
        &fused_name,
        &[
            &full.query_projection,
            &full.key_projection,
            &full.value_projection,
        ],
    )?
    else {
        return Ok(None);
    };
    full.query_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    full.key_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    full.value_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    full.fused_qkv_projection = Some(FusedFullAttentionQkv {
        combined,
        query_width: widths[0],
        key_width: widths[1],
        value_width: widths[2],
        indexer_qk_width: 0,
    });
    Ok(Some(added_padding_bytes))
}

#[cfg(test)]
#[path = "fused_projections_tests.rs"]
mod fused_projections_tests;
