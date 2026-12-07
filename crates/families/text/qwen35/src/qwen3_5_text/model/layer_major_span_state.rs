//! What a layer-major prefill keeps for each span across its layers, and the
//! astro SSD prompt cache checkpoints it hands back (issue #1985).
//!
//! A span's hidden states pass from one layer to the next; its collector
//! gathers the boundaries strictly inside it; and a span that ends on a
//! boundary short of the last keeps each layer's state as the layer leaves
//! it, which is what a chunk ending there publishes.

use std::collections::HashMap;

use mlx_bridge::MlxArray;

use super::layer_major_prefill::{LayerMajorCheckpointContract, LayerMajorSpan};
use crate::AstroDecoderStateCacheState;
use crate::qwen4_exp::persistence::{
    QWEN4_NGRAM_CONTEXT_ROLE, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE, encode_ngram_context_tensor,
    qwen4_persisted_tensor_name,
};
use crate::qwen4_exp::request_state::Qwen4ExpRequestState;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::{
    AstroSsdPromptCacheBoundaryCheckpoint, AstroSsdPromptCacheBoundaryCheckpointCollector,
};

/// The per-span bookkeeping that lives across the layer loop.
pub(super) struct SpanState {
    pub(super) hidden_states: Option<MlxArray>,
    pub(super) collector: Option<AstroSsdPromptCacheBoundaryCheckpointCollector>,
    pub(super) end_state_snapshot: Option<HashMap<String, MlxArray>>,
    /// The span's token ids, which Flash-Next's n-gram layer hashes when
    /// this span reaches it.
    pub(super) token_ids: Vec<u32>,
}

/// One decoder layer's arrays within an end-state snapshot (both
/// linear-attention and any Qwen 4 n-gram boundary tensors for that layer).
pub(super) fn layer_snapshot_arrays(
    end_state_snapshot: &HashMap<String, MlxArray>,
    layer_index: usize,
) -> Vec<&MlxArray> {
    let layer_tensor_prefix = format!("layer_{layer_index}_");
    end_state_snapshot
        .iter()
        .filter(|(tensor_name, _)| tensor_name.starts_with(&layer_tensor_prefix))
        .map(|(_, snapshot_tensor)| snapshot_tensor)
        .collect()
}

/// Drops one decoder layer's arrays from an end-state snapshot, so a layer
/// whose forward failed leaves none of its unevaluated state behind before it
/// is run again.
pub(super) fn forget_layer_end_state(
    end_state_snapshot: &mut HashMap<String, MlxArray>,
    layer_index: usize,
) {
    let layer_tensor_prefix = format!("layer_{layer_index}_");
    end_state_snapshot.retain(|tensor_name, _| !tensor_name.starts_with(&layer_tensor_prefix));
}

/// A span's checkpoint collector, when it has boundaries strictly inside it.
pub(super) fn span_collector(
    span: &LayerMajorSpan,
    checkpoint_contract: Option<LayerMajorCheckpointContract>,
) -> Result<Option<AstroSsdPromptCacheBoundaryCheckpointCollector>, TextExecutionError> {
    let Some(checkpoint_contract) = checkpoint_contract else {
        return Ok(None);
    };
    if span.interior_boundary_tokens.is_empty() {
        return Ok(None);
    }
    Ok(Some(AstroSsdPromptCacheBoundaryCheckpointCollector::new(
        span.interior_boundary_tokens.clone(),
        checkpoint_contract.boundary_tensor_count,
        checkpoint_contract.block_token_count,
    )?))
}

/// Keeps one linear-attention layer's state as a span leaves it: the same
/// arrays a chunk ending there publishes from its final state.
pub(super) fn record_end_state_snapshot(
    end_state_snapshot: &mut HashMap<String, MlxArray>,
    layer_index: usize,
    layer_state: &AstroDecoderStateCacheState,
) -> Result<(), TextExecutionError> {
    let AstroDecoderStateCacheState::Composite {
        convolution,
        recurrent,
    } = layer_state
    else {
        return Ok(());
    };
    let (Some(convolution_state), Some(recurrent_state)) = (convolution.state(), recurrent.state())
    else {
        return Err(TextExecutionError::InvalidRequestDecoderState {
            layer_index,
            description: "a linear-attention layer left a span without its state",
        });
    };
    end_state_snapshot.insert(
        format!("layer_{layer_index}_linear.convolution"),
        convolution_state.retain()?,
    );
    end_state_snapshot.insert(
        format!("layer_{layer_index}_linear.gated_delta_recurrent"),
        recurrent_state.retain()?,
    );
    Ok(())
}

/// Keeps the Qwen 4 / Flash-Next n-gram convolution window and token history
/// as a span leaves the n-gram layer, matching what a chunk ending there
/// publishes from its final state.
pub(super) fn record_qwen4_ngram_end_state_snapshot(
    runtime: &MlxRuntime,
    end_state_snapshot: &mut HashMap<String, MlxArray>,
    layer_index: usize,
    qwen4_state: &Qwen4ExpRequestState,
) -> Result<(), TextExecutionError> {
    if layer_index != qwen4_state.ngram_layer_index {
        return Ok(());
    }
    let Some(window) = qwen4_state.ngram_convolution_window.as_ref() else {
        return Err(TextExecutionError::InvalidRequestDecoderState {
            layer_index,
            description: "the Qwen 4 n-gram layer left a span without its convolution window",
        });
    };
    end_state_snapshot.insert(
        qwen4_persisted_tensor_name(layer_index, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE),
        window.retain()?,
    );
    end_state_snapshot.insert(
        qwen4_persisted_tensor_name(layer_index, QWEN4_NGRAM_CONTEXT_ROLE),
        encode_ngram_context_tensor(runtime, &qwen4_state.ngram_context)?,
    );
    Ok(())
}

/// Every span's checkpoints, moved to positions relative to the first span.
///
/// An end-state snapshot must hold the full tensor layout, as a collector's
/// checkpoints must.
pub(super) fn completed_checkpoints(
    spans: &[LayerMajorSpan],
    span_states: Vec<SpanState>,
    checkpoint_contract: Option<LayerMajorCheckpointContract>,
) -> Result<Vec<AstroSsdPromptCacheBoundaryCheckpoint>, TextExecutionError> {
    let expected_tensor_count =
        checkpoint_contract.map_or(0, |contract| contract.boundary_tensor_count);
    let mut boundary_checkpoints = Vec::new();
    for (span, span_state) in spans.iter().zip(span_states) {
        if let Some(collector) = span_state.collector {
            for mut boundary_checkpoint in collector.complete()? {
                boundary_checkpoint.completed_prefill_chunk_tokens += span.start_token;
                boundary_checkpoints.push(boundary_checkpoint);
            }
        }
        if let Some(recurrent_snapshot_tensors) = span_state.end_state_snapshot {
            if recurrent_snapshot_tensors.len() != expected_tensor_count {
                return Err(TextExecutionError::InvalidInput {
                    description: "a layer-major end-state snapshot lacks part of the astro-decoder-state-cache tensor layout",
                });
            }
            boundary_checkpoints.push(AstroSsdPromptCacheBoundaryCheckpoint {
                completed_prefill_chunk_tokens: span.end_token,
                recurrent_snapshot_tensors,
            });
        }
    }
    Ok(boundary_checkpoints)
}
