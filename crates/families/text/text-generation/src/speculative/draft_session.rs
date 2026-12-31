//! Per-request speculative drafting session state: retained drafter context
//! slabs, lazily concatenated pending target tap chunks, sampling seed, and
//! dynamic context shortlist ring.

use std::sync::Arc;

use engine_core::speculative_decoding::dflash_drafter::{
    DrafterContextStates, DynamicContextShortlist, StaticShortlistLookup,
};
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use super::draft_round_target::DraftShortlistDeviceState;
use crate::execution_error::TextExecutionError;

/// One request's drafting state: the drafter's kept context, the target
/// tap rows it has not absorbed yet, the request's sampling key, and its
/// dynamic context shortlist ring.
pub struct DraftSession {
    pub(super) context_states: Option<DrafterContextStates>,
    /// Contiguous `[1, rows, taps x hidden]` tap chunks committed since the
    /// drafter last ran, starting at `first_pending_position`. Buffered lazily
    /// so plain-token warmup captures stay O(1) per token instead of copying
    /// earlier pending rows on every step (#3441).
    pending_tap_chunks: Vec<MlxArray>,
    pub(super) pending_row_count: i32,
    pub(super) first_pending_position: i32,
    pub(super) keyed_seed: u64,
    pub(super) dynamic_shortlist: Option<DynamicContextShortlist>,
    pub(super) dynamic_shortlist_device_memo: Option<Box<dyn DraftShortlistDeviceState>>,
}

impl DraftSession {
    #[must_use]
    pub fn new(keyed_seed: u64) -> Self {
        Self {
            context_states: None,
            pending_tap_chunks: Vec::new(),
            pending_row_count: 0,
            first_pending_position: 0,
            keyed_seed,
            dynamic_shortlist: None,
            dynamic_shortlist_device_memo: None,
        }
    }

    /// Drops retained drafter context slabs and pending taps during a long
    /// plain-decode cooldown while preserving the per-session dynamic
    /// shortlist so vocabulary memory survives when drafting resumes (#3441).
    pub fn clear_pending_and_context_preserving_shortlist(&mut self) {
        self.context_states = None;
        self.pending_tap_chunks.clear();
        self.pending_row_count = 0;
    }

    /// Initializes the per-session dynamic context vocabulary ring from the
    /// model's static shortlist lookup and prompt tokens.
    pub fn configure_dynamic_shortlist(
        &mut self,
        static_lookup: Arc<StaticShortlistLookup>,
        prompt_tokens: &[u32],
    ) {
        let mut shortlist = DynamicContextShortlist::new(static_lookup);
        shortlist.note_prompt(prompt_tokens);
        self.dynamic_shortlist = Some(shortlist);
    }

    /// Records target-committed tokens into the dynamic context ring.
    pub fn note_committed_tokens(&mut self, committed_tokens: &[u32]) {
        if let Some(shortlist) = self.dynamic_shortlist.as_mut() {
            shortlist.note_committed_tokens(committed_tokens);
        }
    }

    /// Hands the drafter the target's taps (one [1, rows, hidden] array per
    /// tapped layer) for rows committed from `first_position` on. Rows the
    /// drafter's window will never show are dropped as they fall out of it:
    /// a long prompt would otherwise hold about 50 MB of taps per thousand
    /// tokens until the first round, for rows no drafter layer reads.
    pub fn append_tap_rows(
        &mut self,
        runtime: &MlxRuntime,
        context_row_limit: Option<i32>,
        layer_taps: &[MlxArray],
        first_position: i32,
    ) -> Result<(), TextExecutionError> {
        let tap_references: Vec<&MlxArray> = layer_taps.iter().collect();
        let joined_taps = runtime.concatenate_axis(&tap_references, -1)?;
        let incoming_rows = joined_taps.shape()[1];
        if !self.pending_tap_chunks.is_empty()
            && pending_tap_span_is_contiguous(
                self.first_pending_position,
                self.pending_row_count,
                first_position,
            )
        {
            self.pending_tap_chunks.push(joined_taps);
            self.pending_row_count += incoming_rows;
        } else {
            // When `DraftTapCapture` already dropped earlier spans (e.g., on a
            // later prompt stretch or after a plain-decode cooldown gap), reset
            // the pending base position instead of misaligning drafter RoPE.
            self.first_pending_position = first_position;
            self.pending_tap_chunks.clear();
            self.pending_tap_chunks.push(joined_taps);
            self.pending_row_count = incoming_rows;
        }
        self.trim_pending_taps_to_limit(runtime, context_row_limit)?;
        self.invalidate_context_states_if_misaligned();
        Ok(())
    }

    fn trim_pending_taps_to_limit(
        &mut self,
        runtime: &MlxRuntime,
        context_row_limit: Option<i32>,
    ) -> Result<(), TextExecutionError> {
        let mut rows_to_drop =
            rows_beyond_the_context_limit(self.pending_row_count, context_row_limit);
        while rows_to_drop > 0 {
            let Some(front_chunk) = self.pending_tap_chunks.first() else {
                break;
            };
            let front_rows = front_chunk.shape()[1];
            if front_rows <= rows_to_drop {
                self.pending_tap_chunks.remove(0);
                self.first_pending_position += front_rows;
                self.pending_row_count -= front_rows;
                rows_to_drop -= front_rows;
            } else {
                let front_shape = front_chunk.shape();
                let sliced =
                    runtime.slice(front_chunk, &[0, rows_to_drop, 0], &front_shape, &[1, 1, 1])?;
                self.pending_tap_chunks[0] = sliced;
                self.first_pending_position += rows_to_drop;
                self.pending_row_count -= rows_to_drop;
                rows_to_drop = 0;
            }
        }
        Ok(())
    }

    pub(super) fn take_pending_tap_rows(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<MlxArray, TextExecutionError> {
        self.pending_row_count = 0;
        let chunks = std::mem::take(&mut self.pending_tap_chunks);
        match chunks.len() {
            0 => Err(TextExecutionError::InvalidInput {
                description: "a draft round needs the target's taps for the rows before it",
            }),
            1 => Ok(chunks.into_iter().next().expect("checked length 1")),
            _ => {
                let chunk_refs: Vec<&MlxArray> = chunks.iter().collect();
                Ok(runtime.concatenate_axis(&chunk_refs, 1)?)
            }
        }
    }

    /// Drops retained drafter context states if `first_pending_position` moved
    /// away from their `next_context_position` (for example after long
    /// `copied_chain` runs trimmed pending taps past the sliding window, or a
    /// non-contiguous stretch reset), so the next round re-seeds cleanly at
    /// `first_pending_position` instead of misaligning RoPE positions.
    fn invalidate_context_states_if_misaligned(&mut self) {
        let is_misaligned = self.context_states.as_ref().is_some_and(|context_states| {
            context_states.layers.first().is_some_and(|first_layer| {
                !context_position_matches_pending(
                    first_layer.next_context_position(),
                    self.first_pending_position,
                )
            })
        });
        if is_misaligned {
            self.context_states = None;
        }
    }

    /// Bytes the session holds for the drafter: its layers' kept context,
    /// the target's taps waiting for the next round, and any memoized dynamic
    /// shortlist rows.
    #[must_use]
    pub fn kept_row_byte_count(&self) -> u64 {
        let context_bytes = self
            .context_states
            .as_ref()
            .map_or(0, DrafterContextStates::payload_byte_count);
        let pending_tap_bytes: u64 = self
            .pending_tap_chunks
            .iter()
            .map(|chunk| chunk.byte_count() as u64)
            .fold(0, u64::saturating_add);
        let memo_bytes = self
            .dynamic_shortlist_device_memo
            .as_ref()
            .map_or(0, |memo| memo.payload_byte_count());
        context_bytes
            .saturating_add(pending_tap_bytes)
            .saturating_add(memo_bytes)
    }

    /// Whether the drafter has rows to read: a round cannot start without
    /// the target's taps for the tokens before it.
    #[must_use]
    pub fn has_pending_tap_rows(&self) -> bool {
        self.pending_row_count > 0
    }

    /// Runs the latest pending tap chunk — plus any trimmed front slice — so
    /// pending taps hold no graph or pre-slice backing buffer from the forward
    /// that produced them. Already-evaluated front chunks are a no-op in MLX.
    pub fn evaluate_pending_tap_rows(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<(), TextExecutionError> {
        match (
            self.pending_tap_chunks.first(),
            self.pending_tap_chunks.last(),
        ) {
            (Some(first_chunk), Some(latest_chunk)) if self.pending_tap_chunks.len() > 1 => {
                runtime.evaluate_arrays(&[first_chunk, latest_chunk])?;
            }
            (Some(only_chunk), _) => {
                runtime.evaluate_arrays(&[only_chunk])?;
            }
            _ => {}
        }
        Ok(())
    }
}

/// Whether `kept_row_positions` is a non-empty contiguous prefix `0..k`,
/// meaning linear-chain tree rows already sit in place in KV storage.
#[must_use]
pub fn is_contiguous_row_prefix(kept_row_positions: &[usize]) -> bool {
    !kept_row_positions.is_empty()
        && kept_row_positions
            .iter()
            .enumerate()
            .all(|(position, &row_index)| row_index == position)
}

/// Whether an incoming tap span starting at `next_first_position` directly
/// continues the existing pending taps covering
/// `[first_pending_position, first_pending_position + pending_row_count)`.
#[must_use]
pub fn pending_tap_span_is_contiguous(
    first_pending_position: i32,
    pending_row_count: i32,
    next_first_position: i32,
) -> bool {
    if first_pending_position < 0 || pending_row_count < 0 {
        return false;
    }
    first_pending_position
        .checked_add(pending_row_count)
        .is_some_and(|pending_end_position| pending_end_position == next_first_position)
}

/// Whether retained drafter context states ending at `context_next_position`
/// align directly with pending taps starting at `first_pending_position`.
#[must_use]
pub const fn context_position_matches_pending(
    context_next_position: i32,
    first_pending_position: i32,
) -> bool {
    context_next_position >= 0 && context_next_position == first_pending_position
}

/// How many of the oldest `pending_row_count` rows lie beyond what the
/// drafter can attend to.
#[must_use]
pub fn rows_beyond_the_context_limit(
    pending_row_count: i32,
    context_row_limit: Option<i32>,
) -> i32 {
    match context_row_limit {
        Some(row_limit) => (pending_row_count - row_limit).max(0),
        None => 0,
    }
}
