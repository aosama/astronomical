//! Putting Flash-Next's per-request state back after a drafted block of
//! which only the first rows are kept.
//!
//! A verify forward runs the last chosen token and the drafted tokens after
//! it in one pass, and every row lands in the request's state. When the
//! target refuses a draft, the rows from there on must leave the state
//! again without running the kept rows a second time:
//!
//! - each full-attention indexer truncates `block_keys` to the kept complete
//!   blocks and slices the surviving `0..compress_ratio` tail keys out of the
//!   drafted forward's retained `[tail_before, forwarded_rows]` raw-key window;
//! - the n-gram history is hashed again from the history before the forward
//!   and the kept token ids, on the host;
//! - the n-gram layer's convolution window is the rows before the forward
//!   followed by the kept rows, sliced from the retained full convolution
//!   input when the drafted block is longer than the window (e.g. 16-row wide
//!   context-copy drafts) or rebuilt from the windows before and after otherwise.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::request_state::Qwen4ExpRequestState;

/// The rows a drafted block forwarded and how many of them are kept.
#[derive(Clone, Copy, Debug)]
pub struct KeptDraftedRows {
    pub forwarded_row_count: i32,
    pub kept_row_count: i32,
    /// Tokens one indexer block averages (`indexer_compress_ratio`).
    pub tokens_per_indexer_block: i32,
}

impl Qwen4ExpRequestState {
    /// Leaves this state as if only the first kept rows of the last forward
    /// had run. `before` is the snapshot taken before that forward and
    /// `kept_ngram_context` the history after the kept tokens.
    pub fn rewind_to_kept_drafted_rows(
        &mut self,
        runtime: &MlxRuntime,
        before: &Self,
        kept_ngram_context: Vec<u32>,
        rows: KeptDraftedRows,
    ) -> Result<(), TextExecutionError> {
        let drafted_convolution_input = self.last_drafted_convolution_input.take();
        let drafted_indexer_windows: Vec<Option<MlxArray>> = self
            .indexer_by_layer
            .iter_mut()
            .map(|slot| {
                slot.as_mut()
                    .and_then(|indexer| indexer.last_drafted_tail_window.take())
            })
            .collect();
        if rows.kept_row_count < 1 || rows.kept_row_count > rows.forwarded_row_count {
            return Err(TextExecutionError::InvalidInput {
                description: "a drafted block keeps at least its first row and at most all of them",
            });
        }
        if rows.kept_row_count == rows.forwarded_row_count {
            self.clear_offloaded_sparse_kv_drafted_windows();
            return Ok(());
        }
        self.ngram_convolution_window = rewound_convolution_window(
            runtime,
            before.ngram_convolution_window.as_ref(),
            self.ngram_convolution_window.as_ref(),
            drafted_convolution_input.as_ref(),
            rows,
        )?;
        self.ngram_context = kept_ngram_context;
        let dropped_row_count = rows.forwarded_row_count - rows.kept_row_count;
        let compress_ratio = rows.tokens_per_indexer_block.max(1);
        let rewound_token_count = rewind_all_indexer_layers(
            runtime,
            &mut self.indexer_by_layer,
            drafted_indexer_windows,
            rows.forwarded_row_count,
            dropped_row_count,
            compress_ratio,
        )?;
        self.rewind_offloaded_sparse_kv_if_active(runtime, rewound_token_count)
    }

    fn clear_offloaded_sparse_kv_drafted_windows(&self) {
        if let Some(session_handle) = self.offloaded_sparse_kv.as_ref()
            && let Ok(mut session) = session_handle.try_borrow_mut()
        {
            session.clear_drafted_tail_windows();
        }
    }

    fn rewind_offloaded_sparse_kv_if_active(
        &self,
        runtime: &MlxRuntime,
        rewound_token_count: Option<i32>,
    ) -> Result<(), TextExecutionError> {
        let Some(session_handle) = self.offloaded_sparse_kv.as_ref() else {
            return Ok(());
        };
        let Some(kept_total_tokens) = rewound_token_count else {
            return Ok(());
        };
        let mut session =
            session_handle
                .try_borrow_mut()
                .map_err(|_| TextExecutionError::InvalidInput {
                    description: "offloaded sparse KV session is already borrowed during rewind",
                })?;
        session.rewind_to_kept_tokens(runtime, kept_total_tokens)
    }
}

fn rewind_all_indexer_layers(
    runtime: &MlxRuntime,
    indexer_by_layer: &mut [Option<super::request_state::IndexerLayerState>],
    drafted_indexer_windows: Vec<Option<MlxArray>>,
    forwarded_row_count: i32,
    dropped_row_count: i32,
    compress_ratio: i32,
) -> Result<Option<i32>, TextExecutionError> {
    let mut rewound_token_count = None;
    for (slot, drafted_tail_window) in indexer_by_layer.iter_mut().zip(drafted_indexer_windows) {
        if let Some(indexer) = slot.as_mut() {
            rewind_indexer_layer(
                runtime,
                indexer,
                drafted_tail_window.as_ref(),
                forwarded_row_count,
                dropped_row_count,
                compress_ratio,
            )?;
            rewound_token_count = Some(indexer.total_token_count);
        }
    }
    Ok(rewound_token_count)
}

/// Rewinds one eagerly-folded indexer layer back to `total_after -
/// dropped_row_count`, truncating completed blocks in-place and restoring the
/// `0..compress_ratio` uncompleted tail from the drafted forward's retained
/// `[tail_before, forwarded_rows]` raw-key window.
fn rewind_indexer_layer(
    runtime: &MlxRuntime,
    indexer: &mut super::request_state::IndexerLayerState,
    drafted_tail_window: Option<&MlxArray>,
    forwarded_row_count: i32,
    dropped_row_count: i32,
    compress_ratio: i32,
) -> Result<(), TextExecutionError> {
    let total_after = indexer.total_token_count;
    let total_before = total_after - forwarded_row_count;
    let kept_total_tokens = total_after - dropped_row_count;
    if total_before < 0 || kept_total_tokens < 0 {
        return Err(TextExecutionError::InvalidInput {
            description: "rewound indexer token count must not be negative",
        });
    }
    let blocks_before = total_before / compress_ratio;
    let tail_before = total_before % compress_ratio;
    let kept_complete_blocks = kept_total_tokens / compress_ratio;
    let kept_tail_count = kept_total_tokens % compress_ratio;
    indexer.truncate_to_complete_blocks(kept_complete_blocks);
    if kept_tail_count > 0 {
        let tail_window = drafted_tail_window.ok_or(TextExecutionError::InvalidInput {
            description: "missing retained indexer tail window for drafted row rewind",
        })?;
        let head_dimension = indexer.tail_keys.shape()[2];
        let expected_window_length = tail_before + forwarded_row_count;
        let window_shape = tail_window.shape();
        if window_shape.len() != 3
            || window_shape[0] != 1
            || window_shape[1] != expected_window_length
            || window_shape[2] != head_dimension
        {
            return Err(TextExecutionError::InvalidInput {
                description: "retained indexer tail window shape does not match the drafted block",
            });
        }
        let local_start = (kept_complete_blocks - blocks_before) * compress_ratio;
        let rewound_tail = runtime.slice(
            tail_window,
            &[0, local_start, 0],
            &[1, local_start + kept_tail_count, head_dimension],
            &[1, 1, 1],
        )?;
        indexer.tail_keys = runtime.slice_update(
            &indexer.tail_keys,
            &rewound_tail,
            &[0, 0, 0],
            &[1, kept_tail_count, head_dimension],
            &[1, 1, 1],
        )?;
    }
    indexer.tail_token_count = kept_tail_count;
    indexer.total_token_count = kept_total_tokens;
    Ok(())
}

/// The convolution window after the kept rows: when the forward retained its
/// full `[window_before, forwarded_rows]` convolution input (needed whenever
/// `forwarded_row_count > window_length`, such as 16-row wide context-copy
/// drafts over Qwen4's 9-row window), slicing `[kept .. kept + window_length]`
/// recovers the exact window for every `1..=forwarded_row_count`. Otherwise
/// rebuilds it from `window_before` and the surviving tail of `window_after`.
fn rewound_convolution_window(
    runtime: &MlxRuntime,
    window_before: Option<&MlxArray>,
    window_after: Option<&MlxArray>,
    drafted_convolution_input: Option<&MlxArray>,
    rows: KeptDraftedRows,
) -> Result<Option<MlxArray>, TextExecutionError> {
    let Some(window_after) = window_after else {
        // The model has no n-gram layer state to rewind.
        return Ok(None);
    };
    let window_shape = window_after.shape();
    let (window_length, lane_width) = (window_shape[1], window_shape[2]);
    match drafted_convolution_input {
        Some(convolution_input) => rewound_window_from_retained_input(
            runtime,
            convolution_input,
            window_length,
            lane_width,
            rows,
        ),
        None => rewound_window_from_before_and_after(
            runtime,
            window_before,
            window_after,
            window_length,
            lane_width,
            rows,
        ),
    }
}

fn rewound_window_from_before_and_after(
    runtime: &MlxRuntime,
    window_before: Option<&MlxArray>,
    window_after: &MlxArray,
    window_length: i32,
    lane_width: i32,
    rows: KeptDraftedRows,
) -> Result<Option<MlxArray>, TextExecutionError> {
    if rows.forwarded_row_count > window_length {
        return Err(TextExecutionError::InvalidInput {
            description: "a drafted block longer than the n-gram window cannot be rewound",
        });
    }
    let first_forwarded_row = window_length - rows.forwarded_row_count;
    let kept_rows = runtime.slice(
        window_after,
        &[0, first_forwarded_row, 0],
        &[1, first_forwarded_row + rows.kept_row_count, lane_width],
        &[1, 1, 1],
    )?;
    let rows_before = match window_before {
        Some(window_before) => runtime.slice(
            window_before,
            &[0, rows.kept_row_count, 0],
            &[1, window_length, lane_width],
            &[1, 1, 1],
        )?,
        // A request's first forward starts from a window of zeros.
        None => runtime.zeros(
            &[1, window_length - rows.kept_row_count, lane_width],
            window_after.dtype(),
        )?,
    };
    Ok(Some(
        runtime.concatenate_axis(&[&rows_before, &kept_rows], 1)?,
    ))
}

fn rewound_window_from_retained_input(
    runtime: &MlxRuntime,
    convolution_input: &MlxArray,
    window_length: i32,
    lane_width: i32,
    rows: KeptDraftedRows,
) -> Result<Option<MlxArray>, TextExecutionError> {
    let input_shape = convolution_input.shape();
    let expected_input_length = window_length + rows.forwarded_row_count;
    if input_shape.len() != 3
        || input_shape[0] != 1
        || input_shape[1] != expected_input_length
        || input_shape[2] != lane_width
    {
        return Err(TextExecutionError::InvalidInput {
            description: "retained n-gram convolution input shape does not match the drafted block",
        });
    }
    let rewound_window = runtime.slice(
        convolution_input,
        &[0, rows.kept_row_count, 0],
        &[1, rows.kept_row_count + window_length, lane_width],
        &[1, 1, 1],
    )?;
    Ok(Some(rewound_window))
}

#[cfg(test)]
#[path = "drafted_rows_rewind_tests.rs"]
mod drafted_rows_rewind_tests;
