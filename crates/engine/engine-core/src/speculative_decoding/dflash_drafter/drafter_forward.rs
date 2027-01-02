//! The drafter's pass over one block: the anchor token and the mask slots go
//! through every layer beside the fused target context, and the rows after the
//! anchor come out normalized, ready for the target's head.

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu, MlxDtype};
use model_primitives::drafter_ring_gqa::DrafterRingGqaKernels;
use model_primitives::grouped_dynamic_convolution::GroupedDynamicConvolutionKernel;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::drafter_attention::{
    BlockAttentionRows, DrafterAttentionMaskMemo, attend_block_to_context,
};
use super::drafter_configuration::DFlashDrafterConfiguration;
use super::drafter_context_state::{DrafterContextStates, DrafterLayerContextState};
use super::drafter_linear::DrafterLinear;
use super::drafter_weights::{DFlashDrafterWeights, DrafterLayerWeights, LayerConvolutionWeights};
use super::grouped_dynamic_convolution::{
    convolve_sublayer_input, convolve_sublayer_output, convolve_sublayer_output_add_and_rms_norm,
};

/// What the drafter borrows from its target: it has no vocabulary of its own.
pub trait DFlashDraftTarget {
    /// The target's input embedding rows for `token_ids` [1, L]: [1, L, H].
    fn embedded_rows(
        &self,
        runtime: &MlxRuntime,
        token_ids: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError>;

    /// The target's input embedding rows for host-resident `token_ids`:
    /// `[1, token_ids.len(), H]`. Targets whose lexicon lives on disk override
    /// this so drafting avoids uploading IDs only to evaluate and read them
    /// back.
    fn embedded_host_token_ids(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[u32],
    ) -> Result<MlxArray, MlxRuntimeError> {
        let block_token_ids = runtime.array_from_u32(token_ids, &[1, token_ids.len() as i32])?;
        self.embedded_rows(runtime, &block_token_ids)
    }

    /// The target's output-head logits for `hidden_rows` [1, L, H]: [1, L, vocabulary].
    fn head_logits(
        &self,
        runtime: &MlxRuntime,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError>;
}

/// The drafter's final hidden rows for the proposal slots, [1, block - 1, H].
///
/// `block_token_ids` [1, block] is the anchor (the last token the target
/// committed) followed by mask tokens. `target_tap_rows` [1, S, taps x H] are
/// the target's tapped hidden rows for tokens committed since the last round;
/// they extend every layer's kept context.
pub fn drafted_hidden_rows(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    configuration: &DFlashDrafterConfiguration,
    target: &dyn DFlashDraftTarget,
    context_states: &mut DrafterContextStates,
    block_token_ids: &MlxArray,
    target_tap_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    run_drafter_pass_with_kernel(
        runtime,
        weights,
        weights.grouped_dynamic_convolution_kernel.as_ref(),
        configuration,
        target,
        context_states,
        DrafterBlockTokens::Device(block_token_ids),
        target_tap_rows,
    )
}

/// Like [`drafted_hidden_rows`], passing host-resident block token IDs so a
/// target reading embedding rows from disk never evaluates a device token
/// array just to read those IDs back.
pub fn drafted_hidden_rows_for_host_token_ids(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    configuration: &DFlashDrafterConfiguration,
    target: &dyn DFlashDraftTarget,
    context_states: &mut DrafterContextStates,
    block_token_ids: &[u32],
    target_tap_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    run_drafter_pass_with_kernel(
        runtime,
        weights,
        weights.grouped_dynamic_convolution_kernel.as_ref(),
        configuration,
        target,
        context_states,
        DrafterBlockTokens::Host(block_token_ids),
        target_tap_rows,
    )
}

/// Runs `drafted_hidden_rows` forcing the composed MLX grouped dynamic
/// convolution path so paired A/B measurements can compare composed vs fused
/// on the exact same loaded drafter weights (issue #2656).
pub fn drafted_hidden_rows_with_composed_convolution(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    configuration: &DFlashDrafterConfiguration,
    target: &dyn DFlashDraftTarget,
    context_states: &mut DrafterContextStates,
    block_token_ids: &MlxArray,
    target_tap_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    run_drafter_pass_with_kernel(
        runtime,
        weights,
        None,
        configuration,
        target,
        context_states,
        DrafterBlockTokens::Device(block_token_ids),
        target_tap_rows,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_drafter_pass_with_kernel(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    convolution_kernel: Option<&GroupedDynamicConvolutionKernel>,
    configuration: &DFlashDrafterConfiguration,
    target: &dyn DFlashDraftTarget,
    context_states: &mut DrafterContextStates,
    block_tokens: DrafterBlockTokens<'_>,
    target_tap_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    run_drafter_pass(
        runtime,
        DrafterPassInputs {
            weights,
            convolution_kernel,
            configuration,
            target,
            block_tokens,
            target_tap_rows,
        },
        context_states,
    )
}

#[derive(Clone, Copy)]
enum DrafterBlockTokens<'pass> {
    Device(&'pass MlxArray),
    Host(&'pass [u32]),
}

struct DrafterPassInputs<'pass> {
    weights: &'pass DFlashDrafterWeights,
    convolution_kernel: Option<&'pass GroupedDynamicConvolutionKernel>,
    configuration: &'pass DFlashDrafterConfiguration,
    target: &'pass dyn DFlashDraftTarget,
    block_tokens: DrafterBlockTokens<'pass>,
    target_tap_rows: &'pass MlxArray,
}

fn run_drafter_pass(
    runtime: &MlxRuntime,
    inputs: DrafterPassInputs<'_>,
    context_states: &mut DrafterContextStates,
) -> Result<MlxArray, MlxRuntimeError> {
    let fused_context_rows = fused_target_context(
        runtime,
        inputs.weights,
        inputs.configuration,
        inputs.target_tap_rows,
    )?;
    let block_rows = embedded_block(runtime, inputs.weights, inputs.target, inputs.block_tokens)?;
    let all_layers_convolved = !inputs.weights.layers.is_empty()
        && inputs
            .weights
            .layers
            .iter()
            .all(|layer| layer.convolutions.is_some());
    if let Some(kernel) = inputs.convolution_kernel
        && all_layers_convolved
        && block_rows.shape()[1] > 1
    {
        return run_fused_convolved_drafter_layers(
            runtime,
            &inputs,
            kernel,
            context_states,
            &fused_context_rows,
            block_rows,
        );
    }
    let mut block_rows = block_rows;
    let DrafterContextStates { layers, mask_memo } = context_states;
    let layer_states = inputs.weights.layers.iter().zip(layers.iter_mut());
    for (layer_index, (layer, context_state)) in layer_states.enumerate() {
        let attention_inputs = LayerAttentionInputs {
            configuration: inputs.configuration,
            ring_gqa_kernels: inputs.weights.drafter_ring_gqa_kernels.as_ref(),
            context_state,
            fused_context_rows: &fused_context_rows,
            block_is_causal: inputs.configuration.layer_block_is_causal(layer_index),
            mask_memo,
        };
        block_rows = drafter_layer(
            runtime,
            layer,
            inputs.convolution_kernel,
            &inputs.weights.compiled_swiglu,
            attention_inputs,
            &block_rows,
        )?;
    }
    let block_size = block_rows.shape()[1];
    let proposal_rows = runtime.slice(
        &block_rows,
        &[0, 1, 0],
        &[1, block_size, inputs.configuration.hidden_size],
        &[1, 1, 1],
    )?;
    Ok(runtime.rms_norm(
        &proposal_rows,
        &inputs.weights.final_normalization,
        inputs.configuration.rms_norm_epsilon,
    )?)
}

/// Executes all DFlash2 layers chaining `Stage-1 conv + residual add + next RMSNorm`
/// across sublayer exits (collapsing 31 elementwise launches into 11 per 5-layer pass, #3645).
fn run_fused_convolved_drafter_layers(
    runtime: &MlxRuntime,
    inputs: &DrafterPassInputs<'_>,
    kernel: &GroupedDynamicConvolutionKernel,
    context_states: &mut DrafterContextStates,
    fused_context_rows: &MlxArray,
    mut residual_rows: MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let epsilon = inputs.configuration.rms_norm_epsilon;
    let rms_epsilon_array = runtime.array_from_f32(&[epsilon], &[1])?;
    let mut normalized_rows = runtime.rms_norm(
        &residual_rows,
        &inputs.weights.layers[0].input_normalization,
        epsilon,
    )?;
    let layer_count = inputs.weights.layers.len();
    let DrafterContextStates { layers, mask_memo } = context_states;
    for (layer_index, context_state) in layers.iter_mut().enumerate().take(layer_count) {
        let is_final_layer = layer_index + 1 == layer_count;
        let next_norm_weight = if is_final_layer {
            &inputs.weights.final_normalization
        } else {
            &inputs.weights.layers[layer_index + 1].input_normalization
        };
        let attention_inputs = LayerAttentionInputs {
            configuration: inputs.configuration,
            ring_gqa_kernels: inputs.weights.drafter_ring_gqa_kernels.as_ref(),
            context_state,
            fused_context_rows,
            block_is_causal: inputs.configuration.layer_block_is_causal(layer_index),
            mask_memo,
        };
        let (next_residual, next_normalized) = run_fused_convolved_drafter_layer(
            runtime,
            &inputs.weights.layers[layer_index],
            kernel,
            &inputs.weights.compiled_swiglu,
            attention_inputs,
            &residual_rows,
            &normalized_rows,
            next_norm_weight,
            &rms_epsilon_array,
            is_final_layer,
        )?;
        normalized_rows = next_normalized;
        if let Some(next_residual) = next_residual {
            residual_rows = next_residual;
        }
    }
    Ok(normalized_rows)
}

#[allow(clippy::too_many_arguments)]
fn run_fused_convolved_drafter_layer(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    kernel: &GroupedDynamicConvolutionKernel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    attention_inputs: LayerAttentionInputs<'_>,
    residual_rows: &MlxArray,
    normalized_input: &MlxArray,
    next_norm_weight: &MlxArray,
    rms_epsilon_array: &MlxArray,
    is_final_layer: bool,
) -> Result<(Option<MlxArray>, MlxArray), MlxRuntimeError> {
    let epsilon = attention_inputs.configuration.rms_norm_epsilon;
    let convolutions = layer
        .convolutions
        .as_ref()
        .expect("all layers verified convolved");
    let attention_input = convolve_sublayer_input(
        runtime,
        &convolutions.attention,
        Some(kernel),
        normalized_input,
    )?;
    let attended = attend(
        runtime,
        layer,
        attention_inputs,
        &attention_input.convolved_rows,
    )?;
    let (after_attention, normalized_mlp_input) = convolve_sublayer_output_add_and_rms_norm(
        runtime,
        &convolutions.attention,
        Some(kernel),
        &attended,
        &attention_input.predicted_kernels,
        residual_rows,
        &layer.post_attention_normalization,
        rms_epsilon_array,
        epsilon,
        true,
        false,
    )?;
    let after_attention = after_attention.expect("emit_residual=true returns residual");
    let mlp_input = convolve_sublayer_input(
        runtime,
        &convolutions.mlp,
        Some(kernel),
        &normalized_mlp_input,
    )?;
    let mlp_output = swiglu(runtime, layer, compiled_swiglu, &mlp_input.convolved_rows)?;
    convolve_sublayer_output_add_and_rms_norm(
        runtime,
        &convolutions.mlp,
        Some(kernel),
        &mlp_output,
        &mlp_input.predicted_kernels,
        &after_attention,
        next_norm_weight,
        rms_epsilon_array,
        epsilon,
        !is_final_layer,
        is_final_layer,
    )
}

// The drafter computes in its weights' own dtype, whatever its target runs
// in: a float16 target hands over float16 taps, and a rotated embedding
// float32 rows. A served drafter is bf16, or 4-bit whose products read bf16
// rows, so those inputs still enter as bf16. The register-ordered matmul
// reads bf16 only, and a mixed dtype would widen every activation to
// float32. The reference fixture's weights stay float32 because its oracle
// was produced with exact float32 products; rounding those inputs to bf16
// would compare the drafter with different arithmetic.

/// The target's tapped rows fused to the drafter's width and normalized.
fn fused_target_context(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    configuration: &DFlashDrafterConfiguration,
    target_tap_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let target_tap_rows = in_weights_dtype(runtime, weights, target_tap_rows.retain()?)?;
    let fused_rows = weights.tap_fusion.forward(runtime, &target_tap_rows)?;
    Ok(runtime.rms_norm(
        &fused_rows,
        &weights.tap_fusion_normalization,
        configuration.rms_norm_epsilon,
    )?)
}

/// The block's tokens embedded by the target, in the drafter weights' dtype.
fn embedded_block(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    target: &dyn DFlashDraftTarget,
    block_tokens: DrafterBlockTokens<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let embedded_rows = match block_tokens {
        DrafterBlockTokens::Device(token_ids) => target.embedded_rows(runtime, token_ids)?,
        DrafterBlockTokens::Host(token_ids) => {
            target.embedded_host_token_ids(runtime, token_ids)?
        }
    };
    in_weights_dtype(runtime, weights, embedded_rows)
}

/// Activations follow the weights: bf16 (and 4-bit, which multiplies bf16
/// rows) stays bf16, and float32 weights are not rounded before the first layer.
pub(super) fn in_weights_dtype(
    runtime: &MlxRuntime,
    weights: &DFlashDrafterWeights,
    tensor: MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let computation_dtype = weights_dtype(weights);
    if tensor.dtype() == computation_dtype {
        return Ok(tensor);
    }
    Ok(runtime.astype(&tensor, computation_dtype)?)
}

/// Full-precision weights name their own dtype. Packed and register-ordered
/// linears multiply bf16 rows, so that is the activation dtype even though
/// the packed bytes are not bf16.
fn weights_dtype(weights: &DFlashDrafterWeights) -> MlxDtype {
    match &weights.tap_fusion {
        DrafterLinear::FullPrecision { transposed_weight } => transposed_weight.dtype(),
        DrafterLinear::Quantized { .. }
        | DrafterLinear::RegisterOrdered { .. }
        | DrafterLinear::FusedIntoSibling => MlxDtype::BFloat16,
    }
}

/// One layer's attention sublayer: the normalized, possibly convolved block
/// rows and what they attend to.
struct LayerAttentionInputs<'layer> {
    configuration: &'layer DFlashDrafterConfiguration,
    ring_gqa_kernels: Option<&'layer DrafterRingGqaKernels>,
    context_state: &'layer mut DrafterLayerContextState,
    fused_context_rows: &'layer MlxArray,
    block_is_causal: bool,
    mask_memo: &'layer mut DrafterAttentionMaskMemo,
}

/// One drafter layer: the plain DFlash layer, or DFlash2's with a
/// convolution around each sublayer.
fn drafter_layer(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    convolution_kernel: Option<&GroupedDynamicConvolutionKernel>,
    compiled_swiglu: &MlxCompiledSwiGlu,
    attention_inputs: LayerAttentionInputs<'_>,
    layer_input: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    match &layer.convolutions {
        Some(convolutions) => convolved_drafter_layer(
            runtime,
            layer,
            convolutions,
            convolution_kernel,
            compiled_swiglu,
            attention_inputs,
            layer_input,
        ),
        None => plain_drafter_layer(
            runtime,
            layer,
            compiled_swiglu,
            attention_inputs,
            layer_input,
        ),
    }
}

/// DFlash: attention then MLP, each around a residual.
fn plain_drafter_layer(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    compiled_swiglu: &MlxCompiledSwiGlu,
    attention_inputs: LayerAttentionInputs<'_>,
    layer_input: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let epsilon = attention_inputs.configuration.rms_norm_epsilon;
    let normalized_input = runtime.rms_norm(layer_input, &layer.input_normalization, epsilon)?;
    let attended = attend(runtime, layer, attention_inputs, &normalized_input)?;
    let after_attention = runtime.add(layer_input, &attended)?;
    let mlp_input = runtime.rms_norm(
        &after_attention,
        &layer.post_attention_normalization,
        epsilon,
    )?;
    Ok(runtime.add(
        &after_attention,
        &swiglu(runtime, layer, compiled_swiglu, &mlp_input)?,
    )?)
}

/// DFlash2: convolution, attention, convolution around the first residual;
/// convolution, MLP, convolution around the second.
fn convolved_drafter_layer(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    convolutions: &LayerConvolutionWeights,
    convolution_kernel: Option<&GroupedDynamicConvolutionKernel>,
    compiled_swiglu: &MlxCompiledSwiGlu,
    attention_inputs: LayerAttentionInputs<'_>,
    layer_input: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let epsilon = attention_inputs.configuration.rms_norm_epsilon;
    let attention_input = convolve_sublayer_input(
        runtime,
        &convolutions.attention,
        convolution_kernel,
        &runtime.rms_norm(layer_input, &layer.input_normalization, epsilon)?,
    )?;
    let attended = attend(
        runtime,
        layer,
        attention_inputs,
        &attention_input.convolved_rows,
    )?;
    let after_attention = runtime.add(
        layer_input,
        &convolve_sublayer_output(
            runtime,
            &convolutions.attention,
            convolution_kernel,
            &attended,
            &attention_input.predicted_kernels,
        )?,
    )?;
    let mlp_input = convolve_sublayer_input(
        runtime,
        &convolutions.mlp,
        convolution_kernel,
        &runtime.rms_norm(
            &after_attention,
            &layer.post_attention_normalization,
            epsilon,
        )?,
    )?;
    let mlp_output = swiglu(runtime, layer, compiled_swiglu, &mlp_input.convolved_rows)?;
    Ok(runtime.add(
        &after_attention,
        &convolve_sublayer_output(
            runtime,
            &convolutions.mlp,
            convolution_kernel,
            &mlp_output,
            &mlp_input.predicted_kernels,
        )?,
    )?)
}

fn attend(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    attention_inputs: LayerAttentionInputs<'_>,
    block_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    attend_block_to_context(
        runtime,
        layer,
        attention_inputs.configuration,
        attention_inputs.ring_gqa_kernels,
        attention_inputs.context_state,
        BlockAttentionRows {
            block_rows,
            fused_context_rows: attention_inputs.fused_context_rows,
            block_is_causal: attention_inputs.block_is_causal,
        },
        attention_inputs.mask_memo,
    )
}

pub(super) fn swiglu(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    compiled_swiglu: &MlxCompiledSwiGlu,
    rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let (gate_raw, up) = project_gate_and_up(runtime, layer, rows)?;
    let gated = runtime.apply_compiled_swiglu(compiled_swiglu, &gate_raw, &up)?;
    layer.down_projection.forward(runtime, &gated)
}

fn project_gate_and_up(
    runtime: &MlxRuntime,
    layer: &DrafterLayerWeights,
    rows: &MlxArray,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let Some(gate_up_projection) = layer.gate_up_projection.as_ref() else {
        return Ok((
            layer.gate_projection.forward(runtime, rows)?,
            layer.up_projection.forward(runtime, rows)?,
        ));
    };
    let gate_up = gate_up_projection.forward(runtime, rows)?;
    let row_count = gate_up.shape()[1];
    let intermediate = gate_up.shape()[2] / 2;
    let gate_raw = runtime.slice(
        &gate_up,
        &[0, 0, 0],
        &[1, row_count, intermediate],
        &[1, 1, 1],
    )?;
    let up = runtime.slice(
        &gate_up,
        &[0, 0, intermediate],
        &[1, row_count, 2 * intermediate],
        &[1, 1, 1],
    )?;
    Ok((gate_raw, up))
}
