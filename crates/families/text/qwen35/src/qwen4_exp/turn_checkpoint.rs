//! O(1) handle-retained multi-turn checkpoints for `Qwen4ExpRequestState`.
//!
//! Captures the n-gram history ring, retained convolution window, and each
//! sparse-attention layer's compact `IndexerTailSnapshot` so a retained live
//! session can rewind across turns without re-prefilling. SSD-offloaded
//! sparse KV (`offloaded_sparse_kv.is_some()`) opts out cleanly.

use std::any::Any;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;
use text_generation::decoder_state::family_decoder_state::FamilyTurnCheckpoint;

use super::request_state::{IndexerTailSnapshot, Qwen4ExpRequestState};

/// Snapshot of Flash-Next family state at one committed turn boundary.
pub struct Qwen4ExpTurnCheckpoint {
    ngram_context: Vec<u32>,
    ngram_convolution_window: Option<MlxArray>,
    sparse_indexer_tails: Vec<Option<(i32, IndexerTailSnapshot)>>,
}

impl FamilyTurnCheckpoint for Qwen4ExpTurnCheckpoint {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Captures `state` into a retained turn checkpoint, returning `Ok(None)` when
/// sparse KV is offloaded to SSD.
pub(super) fn capture_qwen4_exp_turn_checkpoint(
    state: &Qwen4ExpRequestState,
) -> Result<Option<Box<dyn FamilyTurnCheckpoint>>, MlxRuntimeError> {
    if state.offloaded_sparse_kv.is_some() {
        return Ok(None);
    }
    let ngram_convolution_window = state
        .ngram_convolution_window
        .as_ref()
        .map(MlxArray::retain)
        .transpose()?;
    let mut sparse_indexer_tails = Vec::with_capacity(state.indexer_by_layer.len());
    for layer_slot in &state.indexer_by_layer {
        let layer_snapshot = match layer_slot {
            Some(indexer) => Some((indexer.total_token_count, indexer.tail_snapshot()?)),
            None => None,
        };
        sparse_indexer_tails.push(layer_snapshot);
    }
    Ok(Some(Box::new(Qwen4ExpTurnCheckpoint {
        ngram_context: state.ngram_context.clone(),
        ngram_convolution_window,
        sparse_indexer_tails,
    })))
}

/// Rewinds `state` in place to `checkpoint` and clears transient decode or
/// drafting buffers. Returns `Ok(false)` when incompatible.
pub(super) fn restore_qwen4_exp_turn_checkpoint(
    state: &mut Qwen4ExpRequestState,
    checkpoint: &dyn FamilyTurnCheckpoint,
) -> Result<bool, MlxRuntimeError> {
    let Some(qwen4_checkpoint) = checkpoint.as_any().downcast_ref::<Qwen4ExpTurnCheckpoint>()
    else {
        return Ok(false);
    };
    if state.offloaded_sparse_kv.is_some()
        || state.indexer_by_layer.len() != qwen4_checkpoint.sparse_indexer_tails.len()
    {
        return Ok(false);
    }
    let restored_convolution = qwen4_checkpoint
        .ngram_convolution_window
        .as_ref()
        .map(MlxArray::retain)
        .transpose()?;
    let compress_ratio = i32::try_from(state.indexer_compress_ratio)
        .unwrap_or(1)
        .max(1);
    for (layer_slot, tail_entry) in state
        .indexer_by_layer
        .iter_mut()
        .zip(&qwen4_checkpoint.sparse_indexer_tails)
    {
        match (layer_slot, tail_entry) {
            (Some(indexer), Some((kept_row_count, tail_snapshot))) => {
                indexer.restore_tail_snapshot(
                    *kept_row_count,
                    compress_ratio,
                    IndexerTailSnapshot {
                        tail_keys: tail_snapshot.tail_keys.retain()?,
                        tail_token_count: tail_snapshot.tail_token_count,
                    },
                );
            }
            (None, None) => {}
            _ => return Ok(false),
        }
    }
    state.ngram_context = qwen4_checkpoint.ngram_context.clone();
    state.ngram_convolution_window = restored_convolution;
    state.retain_drafted_inputs_for_rewind = false;
    state.last_drafted_convolution_input = None;
    state.forward_token_ids.clear();
    state.prefetched_ngram_buffers.clear();
    state.pending_ngram_read = None;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    use engine_core::async_storage_io::PosixPreadPool;
    use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
    use mlx_bridge::MlxDtype;
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};
    use serial_test::file_serial;

    use super::{capture_qwen4_exp_turn_checkpoint, restore_qwen4_exp_turn_checkpoint};
    use crate::qwen4_exp::request_state::{IndexerLayerState, Qwen4ExpRequestState};
    use crate::qwen4_exp::sparse_kv_offload::{OffloadedSparseKvConfig, OffloadedSparseKvSession};

    fn test_runtime() -> MlxRuntime {
        let limits =
            MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1_048_576).expect("valid limits");
        MlxRuntime::initialize(limits).expect("MLX runtime initializes")
    }

    #[test]
    #[file_serial]
    fn should_capture_and_restore_qwen4_ngram_and_sparse_indexer_turn_checkpoint() {
        let runtime = test_runtime();
        let mut state =
            Qwen4ExpRequestState::with_persistence_geometry(2, 0, vec![1], 4, vec![1, 2]);
        let mut indexer = IndexerLayerState::empty(&runtime, 4, 8, MlxDtype::Float16)
            .expect("indexer should initialize");
        indexer.total_token_count = 3;
        indexer.tail_token_count = 3;
        state.indexer_by_layer[1] = Some(indexer);

        let checkpoint = capture_qwen4_exp_turn_checkpoint(&state)
            .expect("capture should succeed")
            .expect("full retention state should produce checkpoint");

        state.ngram_context = vec![9, 9, 9, 9];
        state.indexer_by_layer[1]
            .as_mut()
            .unwrap()
            .total_token_count = 7;
        state.indexer_by_layer[1].as_mut().unwrap().tail_token_count = 1;
        state.forward_token_ids = vec![42];
        state.retain_drafted_inputs_for_rewind = true;

        let restored = restore_qwen4_exp_turn_checkpoint(&mut state, checkpoint.as_ref())
            .expect("restore should succeed");
        assert!(restored);
        assert_eq!(state.ngram_context, vec![1, 2]);
        assert_eq!(
            state.indexer_by_layer[1]
                .as_ref()
                .unwrap()
                .total_token_count,
            3
        );
        assert_eq!(
            state.indexer_by_layer[1].as_ref().unwrap().tail_token_count,
            3
        );
        assert!(state.forward_token_ids.is_empty());
        assert!(!state.retain_drafted_inputs_for_rewind);
    }

    #[test]
    #[file_serial]
    fn should_refuse_turn_checkpoint_capture_when_sparse_kv_is_offloaded() {
        let runtime = test_runtime();
        let mut state = Qwen4ExpRequestState::new(2, vec![1, 2]);
        let temp_dir = tempfile::tempdir().expect("temp dir should create");
        let store_path = temp_dir.path().join("offload.pkv");
        let session = OffloadedSparseKvSession::new(
            &runtime,
            OffloadedSparseKvConfig {
                pool_slot_count: 4,
                sparse_layer_count: 1,
                kv_heads: 1,
                tokens_per_block: 4,
                head_dim: 64,
                dtype: MlxDtype::BFloat16,
                kv_format: AstroDecoderStateCacheKvFormat::Unquantized,
            },
            &store_path,
            Arc::new(PosixPreadPool::new(2)),
        )
        .expect("offload session should open");
        state.offloaded_sparse_kv = Some(Rc::new(RefCell::new(session)));

        let checkpoint =
            capture_qwen4_exp_turn_checkpoint(&state).expect("capture should not error");
        assert!(checkpoint.is_none());
    }
}
