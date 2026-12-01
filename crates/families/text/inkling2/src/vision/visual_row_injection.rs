//! Puts a request's picture rows in place of its image tokens.
//!
//! The rows of all the request's pictures are in prompt order, and the
//! prompt's image tokens are written in that same order, so the next run of
//! image tokens takes the next rows: one update per run, not per token. A
//! long prompt is read in chunks and one picture's run may straddle a chunk
//! boundary, so the caller keeps how many rows earlier chunks used.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::tower_parts::tower_error;

/// A request's picture rows and how far its prompt has used them, as the
/// shell's request holds them.
pub(crate) struct PictureRowCursor<'request> {
    /// `[rows, text_hidden]`, every picture of the request in prompt order.
    pub(crate) picture_rows: &'request MlxArray,
    /// How many rows earlier chunks already put in place.
    pub(crate) used_row_count: &'request mut usize,
    pub(crate) image_token_id: u32,
}

/// The chunk's embeddings `[1, tokens, hidden]` with its image tokens' rows
/// replaced by the next picture rows.
pub(crate) fn with_picture_rows(
    runtime: &MlxRuntime,
    chunk_embeddings: &MlxArray,
    chunk_token_ids: &[u32],
    cursor: PictureRowCursor<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    // A fresh handle on the same rows: the caller's stays untouched.
    let mut injected = runtime.reshape(chunk_embeddings, &chunk_embeddings.shape())?;
    let width = chunk_embeddings.shape()[2];
    let available_rows = cursor.picture_rows.shape()[0] as usize;
    for (run_start, run_end) in image_token_runs(chunk_token_ids, cursor.image_token_id) {
        let first_row = *cursor.used_row_count;
        let rows_end = first_row + (run_end - run_start);
        if rows_end > available_rows {
            return Err(tower_error(
                "the prompt has more image tokens than its pictures have rows",
            ));
        }
        let run_rows = runtime.slice(
            cursor.picture_rows,
            &[first_row as i32, 0],
            &[rows_end as i32, width],
            &[1, 1],
        )?;
        let run_rows = runtime.astype(&runtime.expand_dims(&run_rows, 0)?, injected.dtype())?;
        injected = runtime.slice_update(
            &injected,
            &run_rows,
            &[0, run_start as i32, 0],
            &[1, run_end as i32, width],
            &[1, 1, 1],
        )?;
        *cursor.used_row_count = rows_end;
    }
    Ok(injected)
}

/// Each run of consecutive image tokens, as `[start, end)` positions.
fn image_token_runs(chunk_token_ids: &[u32], image_token_id: u32) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut run_start = None;
    for (token_position, token_id) in chunk_token_ids.iter().enumerate() {
        match (run_start, *token_id == image_token_id) {
            (None, true) => run_start = Some(token_position),
            (Some(start), false) => {
                runs.push((start, token_position));
                run_start = None;
            }
            _ => {}
        }
    }
    if let Some(start) = run_start {
        runs.push((start, chunk_token_ids.len()));
    }
    runs
}

#[cfg(test)]
#[path = "visual_row_injection_tests.rs"]
mod visual_row_injection_tests;
