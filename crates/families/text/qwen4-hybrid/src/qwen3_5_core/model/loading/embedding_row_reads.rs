//! Re-exports of family-agnostic embedding row read planning from
//! `engine_core::dense_streaming`.

pub use engine_core::dense_streaming::{
    EmbeddingRowReadError, EmbeddingRowSelection, EmbeddingTableLayout, embedding_row_intervals,
    select_embedding_rows, select_embedding_rows_u32,
};

/// Converts a row-read planning error into the shell's execution error.
pub(crate) fn embedding_row_read_error_to_text_execution_error(
    embedding_row_read_error: EmbeddingRowReadError,
) -> text_generation::TextExecutionError {
    text_generation::TextExecutionError::EmbeddingRowRead {
        description: embedding_row_read_error.to_string(),
    }
}
