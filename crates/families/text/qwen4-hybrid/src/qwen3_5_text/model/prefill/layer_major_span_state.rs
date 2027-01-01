//! What a layer-major prefill keeps for each span across its layers, and the
//! astro SSD prompt cache checkpoints it hands back (issue #1985).
//!
//! A span's hidden states pass from one layer to the next; its collector
//! gathers the boundaries strictly inside it; and a span that ends on a
//! boundary short of the last keeps each layer's state as the layer leaves
//! it, which is what a chunk ending there publishes.

use std::collections::HashMap;

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::AstroDecoderStateCacheState;
use crate::qwen3_5_text::model::lane_mixing_decoder_layer::FlashNextLaneState;
use crate::qwen3_5_text::model::layer_major_prefill::{
    LayerMajorCheckpointContract, LayerMajorSpan,
};
use crate::qwen4_exp::persistence::{
    QWEN4_INDEXER_TAIL_KEYS_ROLE, QWEN4_NGRAM_CONTEXT_ROLE, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE,
    encode_ngram_context_tensor, qwen4_persisted_tensor_name,
};
use crate::qwen4_exp::request_state::Qwen4ExpRequestState;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::{
    AstroSsdPromptCacheBoundaryCheckpoint, AstroSsdPromptCacheBoundaryCheckpointCollector,
};

/// The per-span bookkeeping that lives across the layer loop.
pub(in crate::qwen3_5_text::model) struct SpanState {
    pub(in crate::qwen3_5_text::model) lane_state: Option<FlashNextLaneState>,
    pub(in crate::qwen3_5_text::model) collector:
        Option<AstroSsdPromptCacheBoundaryCheckpointCollector>,
    pub(in crate::qwen3_5_text::model) end_state_snapshot: Option<HashMap<String, MlxArray>>,
    /// The span's token ids, which Flash-Next's n-gram layer hashes when
    /// this span reaches it.
    pub(in crate::qwen3_5_text::model) token_ids: Vec<u32>,
}

/// One decoder layer's arrays within an end-state snapshot (both
/// linear-attention and any Qwen 4 boundary tensors for that layer).
pub(in crate::qwen3_5_text::model) fn layer_snapshot_arrays(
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
pub(in crate::qwen3_5_text::model) fn forget_layer_end_state(
    end_state_snapshot: &mut HashMap<String, MlxArray>,
    layer_index: usize,
) {
    let layer_tensor_prefix = format!("layer_{layer_index}_");
    end_state_snapshot.retain(|tensor_name, _| !tensor_name.starts_with(&layer_tensor_prefix));
}

/// A span's checkpoint collector, when it has boundaries strictly inside it.
pub(in crate::qwen3_5_text::model) fn span_collector(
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
pub(in crate::qwen3_5_text::model) fn record_end_state_snapshot(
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

/// Keeps the Qwen 4 / Flash-Next boundary tensors as a span leaves a layer:
/// the n-gram convolution window and token history on `ngram_layer_index`, and
/// the deterministic zero-padded `qwen4.indexer_tail_keys` on every sparse
/// full-attention layer, matching what a chunk ending there publishes.
pub(in crate::qwen3_5_text::model) fn record_qwen4_end_state_snapshot(
    runtime: &MlxRuntime,
    end_state_snapshot: &mut HashMap<String, MlxArray>,
    layer_index: usize,
    qwen4_state: &Qwen4ExpRequestState,
) -> Result<(), TextExecutionError> {
    if layer_index == qwen4_state.ngram_layer_index {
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
    }
    if qwen4_state
        .full_attention_layer_indices
        .contains(&layer_index)
    {
        let Some(indexer) = qwen4_state
            .indexer_by_layer
            .get(layer_index)
            .and_then(Option::as_ref)
        else {
            return Err(TextExecutionError::InvalidRequestDecoderState {
                layer_index,
                description: "a Qwen 4 full-attention layer left a span without its indexer state",
            });
        };
        end_state_snapshot.insert(
            qwen4_persisted_tensor_name(layer_index, QWEN4_INDEXER_TAIL_KEYS_ROLE),
            indexer.zero_padded_tail_keys(runtime)?,
        );
    }
    Ok(())
}

/// Every span's checkpoints, moved to positions relative to the first span.
///
/// An end-state snapshot must hold the full tensor layout, as a collector's
/// checkpoints must.
pub(in crate::qwen3_5_text::model) fn completed_checkpoints(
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use mlx_bridge::MlxDtype;
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};
    use serial_test::file_serial;

    use super::*;
    use crate::qwen4_exp::request_state::IndexerLayerState;

    fn test_runtime() -> MlxRuntime {
        MlxRuntime::initialize(
            MlxMemoryLimits::new(512 * 1024 * 1024, 128 * 1024 * 1024)
                .expect("test memory limits should be valid"),
        )
        .expect("direct MLX runtime should initialize")
    }

    #[test]
    #[file_serial]
    #[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
    fn should_record_qwen4_ngram_and_indexer_tail_end_state_snapshots_for_layer_major_prefill() {
        let runtime = test_runtime();
        let mut qwen4_state =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], 4, vec![11, 22]);

        // Negative: missing n-gram window on layer 1 and missing indexer state on layer 3.
        let mut snapshot = HashMap::new();
        assert!(record_qwen4_end_state_snapshot(&runtime, &mut snapshot, 1, &qwen4_state).is_err());
        assert!(record_qwen4_end_state_snapshot(&runtime, &mut snapshot, 3, &qwen4_state).is_err());

        // Boundary: layer without Qwen 4 boundary tensors leaves snapshot empty.
        record_qwen4_end_state_snapshot(&runtime, &mut snapshot, 0, &qwen4_state)
            .expect("unrelated layer should succeed without adding tensors");
        assert!(snapshot.is_empty());

        // Positive: populate layer 1 n-gram window and layer 3 indexer state, then record both.
        qwen4_state.ngram_convolution_window = Some(
            runtime
                .zeros(&[1, 6, 8], MlxDtype::BFloat16)
                .expect("ngram window"),
        );
        qwen4_state.indexer_by_layer[3] = Some(
            IndexerLayerState::empty(&runtime, 4, 16, MlxDtype::BFloat16).expect("indexer state"),
        );
        record_qwen4_end_state_snapshot(&runtime, &mut snapshot, 1, &qwen4_state)
            .expect("ngram layer snapshot should record");
        record_qwen4_end_state_snapshot(&runtime, &mut snapshot, 3, &qwen4_state)
            .expect("full-attention layer indexer tail snapshot should record");

        assert_eq!(snapshot.len(), 3);
        let tail_name = qwen4_persisted_tensor_name(3, QWEN4_INDEXER_TAIL_KEYS_ROLE);
        let tail_tensor = snapshot
            .get(&tail_name)
            .expect("indexer tail tensor must be present in end-state snapshot");
        assert_eq!(tail_tensor.shape(), vec![1, 4, 16]);
        assert_eq!(layer_snapshot_arrays(&snapshot, 3).len(), 1);
        assert_eq!(layer_snapshot_arrays(&snapshot, 1).len(), 2);

        let spans = [LayerMajorSpan {
            start_token: 0,
            end_token: 256,
            interior_boundary_tokens: Vec::new(),
            ends_at_inner_boundary: true,
        }];
        let span_states = vec![SpanState {
            lane_state: None,
            collector: None,
            end_state_snapshot: Some(snapshot),
            token_ids: Vec::new(),
        }];
        let checkpoints = completed_checkpoints(
            &spans,
            span_states,
            Some(LayerMajorCheckpointContract {
                boundary_tensor_count: 3,
                block_token_count: 256,
            }),
        )
        .expect("end-state snapshot with all 3 Qwen 4 boundary tensors must pass layout check");
        assert_eq!(checkpoints.len(), 1);
        assert_eq!(checkpoints[0].completed_prefill_chunk_tokens, 256);
    }
}
