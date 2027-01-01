//! Keeping the hidden rows a hosted drafter reads, as a forward makes them.
//!
//! A DFlash drafter conditions on the target's hidden rows at a few chosen
//! capture points (post-layer outputs on single-stream targets, or pre-layer
//! `hc_mix` inputs / final mixer output on multi-lane targets). The streaming
//! model's layer loops are the one place those rows exist, so a caller that
//! hosts a drafter asks for the taps before a forward and takes them after it.
//! A forward nobody asked taps of keeps nothing and costs one borrow a layer.
//!
//! A prompt is read one layer at a time over several spans, so a tap's
//! rows arrive span by span, and every span of one layer before any span
//! of the next. The capture keeps each tap's most recent rows up to a row
//! limit: taps are about 50 MB a thousand tokens, and a drafter gains
//! nothing from rows beyond its window (capping its context at 2,048 rows
//! measured within the spread of no cap at all).

use std::cell::RefCell;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

/// The taps asked of the forward in progress, and the rows kept so far.
#[derive(Debug, Default)]
pub struct DraftTapCapture {
    /// `None` while no caller wants taps.
    requested: RefCell<Option<RequestedTaps>>,
}

#[derive(Debug)]
struct RequestedTaps {
    /// The capture layer indices whose rows are kept, in the drafter's order.
    tap_layer_ids: Vec<i32>,
    /// Highest requested tap layer index; once this layer records rows for a
    /// span, every tap for that span is already in the MLX graph.
    highest_tap_layer_id: Option<usize>,
    /// The most rows kept a tap; older spans give way to newer ones.
    row_limit: usize,
    /// Earliest absolute token position that can survive into round 0 (#3645).
    /// Spans ending at or before this position are skipped before retaining or
    /// running post-layer lane mixers; straddling spans slice only their tail.
    minimum_kept_position: i32,
    /// For each requested layer, its kept spans in position order.
    kept_spans_by_tap: Vec<Vec<KeptSpan>>,
}

/// One span's rows at one captured tap point.
#[derive(Debug)]
struct KeptSpan {
    first_position: i32,
    row_count: usize,
    /// `[1, rows, hidden]`.
    rows: MlxArray,
}

/// What a forward kept: every tap's spans cover the same positions.
#[derive(Debug)]
pub struct CapturedTaps {
    /// The position of each tap's first kept row.
    pub first_position: i32,
    /// For each tap, in the drafter's order, its spans in position order.
    pub span_rows_by_tap: Vec<Vec<MlxArray>>,
}

impl DraftTapCapture {
    /// Asks the forward about to run to keep the rows at `tap_layer_ids`, at
    /// most the newest `row_limit` of them a tap.
    pub fn begin(&self, tap_layer_ids: &[i32], row_limit: usize) {
        self.begin_from_position(tap_layer_ids, row_limit, 0);
    }

    /// Asks the forward about to run to keep the rows at `tap_layer_ids` at or
    /// after `minimum_kept_position`, keeping at most the newest `row_limit`
    /// rows per tap (#3645).
    pub fn begin_from_position(
        &self,
        tap_layer_ids: &[i32],
        row_limit: usize,
        minimum_kept_position: i32,
    ) {
        let mut kept_spans_by_tap = Vec::new();
        kept_spans_by_tap.resize_with(tap_layer_ids.len(), Vec::new);
        let highest_tap_layer_id = tap_layer_ids
            .iter()
            .filter_map(|&layer_id| usize::try_from(layer_id).ok())
            .max();
        *self.requested.borrow_mut() = Some(RequestedTaps {
            tap_layer_ids: tap_layer_ids.to_vec(),
            highest_tap_layer_id,
            row_limit: row_limit.max(1),
            minimum_kept_position: minimum_kept_position.max(0),
            kept_spans_by_tap,
        });
    }

    /// Whether the active capture requested rows at `capture_layer_index`.
    #[must_use]
    pub fn wants_layer(&self, capture_layer_index: usize) -> bool {
        let requested = self.requested.borrow();
        requested.as_ref().is_some_and(|requested_taps| {
            requested_taps
                .tap_layer_ids
                .iter()
                .any(|&tap_layer_id| usize::try_from(tap_layer_id) == Ok(capture_layer_index))
        })
    }

    /// For a span `[first_position, first_position + row_count)`, returns
    /// `(skip_rows, effective_first_position)` if any rows lie at or after
    /// `minimum_kept_position`, or `None` when the span is completely outside
    /// the drafter's retention horizon or no capture is active (#3645).
    #[must_use]
    pub fn in_window_span_range(
        &self,
        first_position: i32,
        row_count: usize,
    ) -> Option<(usize, i32)> {
        let requested = self.requested.borrow();
        let requested_taps = requested.as_ref()?;
        compute_in_window_span_range(
            first_position,
            row_count,
            requested_taps.minimum_kept_position,
        )
    }

    /// Returns the in-window suffix `(effective_first_position, sliced_rows)`
    /// of `rows` (axis 1 = token rows), or `None` when no capture is active or
    /// the entire span precedes `minimum_kept_position`.
    pub fn slice_in_window_span_rows(
        &self,
        runtime: &MlxRuntime,
        first_position: i32,
        rows: &MlxArray,
    ) -> Result<Option<(i32, MlxArray)>, runtime_integration::MlxRuntimeError> {
        let row_count = usize::try_from(rows.shape().get(1).copied().unwrap_or(0)).unwrap_or(0);
        let Some((skip_rows, effective_first_position)) =
            self.in_window_span_range(first_position, row_count)
        else {
            return Ok(None);
        };
        let in_window_rows = slice_rows_from(runtime, rows, skip_rows)?;
        Ok(Some((effective_first_position, in_window_rows)))
    }

    /// Keeps `layer_rows` (`[1, rows, hidden]`, the rows from
    /// `first_position` on) when `layer_index` is a requested tap and the span
    /// intersects `minimum_kept_position`.
    ///
    /// A span that is run again (a failed span of a prompt, or a forward
    /// served twice) replaces what it and every later span left. Never
    /// fails the forward: rows that cannot be kept leave the tap short, and
    /// `take` then hands on nothing, so the reply is written without
    /// drafting rather than not at all.
    pub fn keep_layer_rows(
        &self,
        runtime: &MlxRuntime,
        layer_index: usize,
        first_position: i32,
        layer_rows: &MlxArray,
    ) {
        let mut requested = self.requested.borrow_mut();
        let Some(requested_taps) = requested.as_mut() else {
            return;
        };
        if !requested_taps
            .tap_layer_ids
            .iter()
            .any(|&tap_layer_id| usize::try_from(tap_layer_id) == Ok(layer_index))
        {
            return;
        }
        let raw_row_count =
            usize::try_from(layer_rows.shape().get(1).copied().unwrap_or(0)).unwrap_or(0);
        let Some((skip_rows, effective_first_position)) = compute_in_window_span_range(
            first_position,
            raw_row_count,
            requested_taps.minimum_kept_position,
        ) else {
            return;
        };
        let row_limit = requested_taps.row_limit;
        let kept_span_rows = raw_row_count - skip_rows;
        let Ok(sliced_rows) = slice_rows_from(runtime, layer_rows, skip_rows) else {
            return;
        };
        for (tap_order, tap_layer_id) in requested_taps.tap_layer_ids.iter().enumerate() {
            if usize::try_from(*tap_layer_id) != Ok(layer_index) {
                continue;
            }
            let kept_spans = &mut requested_taps.kept_spans_by_tap[tap_order];
            kept_spans.retain(|kept_span| kept_span.first_position < effective_first_position);
            let Ok(rows) = sliced_rows.retain() else {
                continue;
            };
            kept_spans.push(KeptSpan {
                first_position: effective_first_position,
                row_count: kept_span_rows,
                rows,
            });
            drop_spans_beyond_the_row_limit(kept_spans, row_limit);
        }
    }

    /// Keeps `layer_rows` and, once the highest requested tap layer has
    /// recorded rows for `first_position` across all taps, kicks off an
    /// asynchronous MLX evaluation of the captured tap tensors so GPU
    /// materialization overlaps encoding of the remaining target layers and
    /// `lm_head`. Returns `true` when early evaluation was triggered.
    pub fn keep_layer_rows_and_overlap_taps(
        &self,
        runtime: &MlxRuntime,
        layer_index: usize,
        first_position: i32,
        layer_rows: &MlxArray,
    ) -> bool {
        let raw_row_count =
            usize::try_from(layer_rows.shape().get(1).copied().unwrap_or(0)).unwrap_or(0);
        let Some((_, effective_first_position)) =
            self.in_window_span_range(first_position, raw_row_count)
        else {
            return false;
        };
        self.keep_layer_rows(runtime, layer_index, first_position, layer_rows);
        let requested = self.requested.borrow();
        let Some(requested_taps) = requested.as_ref() else {
            return false;
        };
        if requested_taps.highest_tap_layer_id != Some(layer_index)
            || requested_taps.kept_spans_by_tap.is_empty()
        {
            return false;
        }
        let mut tap_arrays = Vec::with_capacity(requested_taps.kept_spans_by_tap.len());
        for kept_spans in &requested_taps.kept_spans_by_tap {
            let Some(latest_span) = kept_spans.last() else {
                return false;
            };
            if latest_span.first_position != effective_first_position {
                return false;
            }
            tap_arrays.push(&latest_span.rows);
        }
        // Best-effort overlap: a failed async kick leaves the lazy graph intact
        // so the target forward still completes normally.
        runtime.async_eval_arrays(&tap_arrays).is_ok()
    }

    /// Disarms any active capture and drops all retained tap rows immediately
    /// (used when a request is cancelled, aborted, or fails before `take`).
    pub fn clear(&self) {
        *self.requested.borrow_mut() = None;
    }

    /// Exact MLX payload bytes currently retained across every captured tap.
    #[must_use]
    pub fn live_payload_bytes(&self) -> u64 {
        let requested = self.requested.borrow();
        let Some(requested_taps) = requested.as_ref() else {
            return 0;
        };
        requested_taps
            .kept_spans_by_tap
            .iter()
            .flat_map(|kept_spans| kept_spans.iter())
            .map(|kept_span| u64::try_from(kept_span.rows.byte_count()).unwrap_or(u64::MAX))
            .fold(0_u64, u64::saturating_add)
    }

    /// Ends the request and returns what was kept; `None` when no taps
    /// were asked for, a requested layer never ran, or the taps do not
    /// cover the same positions, in which case the caller has nothing it
    /// can hand to a drafter.
    pub fn take(&self) -> Option<CapturedTaps> {
        let requested_taps = self.requested.borrow_mut().take()?;
        let first_tap_spans = requested_taps.kept_spans_by_tap.first()?;
        let first_position = first_tap_spans.first()?.first_position;
        let kept_row_count = kept_row_count(first_tap_spans);
        let mut span_rows_by_tap = Vec::with_capacity(requested_taps.kept_spans_by_tap.len());
        for kept_spans in requested_taps.kept_spans_by_tap {
            let covers_the_same_rows = kept_spans.first().map(|span| span.first_position)
                == Some(first_position)
                && kept_row_count == self::kept_row_count(&kept_spans);
            if !covers_the_same_rows {
                return None;
            }
            let mut span_rows = Vec::with_capacity(kept_spans.len());
            for kept_span in kept_spans {
                span_rows.push(kept_span.rows);
            }
            span_rows_by_tap.push(span_rows);
        }
        Some(CapturedTaps {
            first_position,
            span_rows_by_tap,
        })
    }
}

/// Computes `(skip_rows, effective_first_position)` for a span against
/// `minimum_kept_position`, returning `None` when the span is empty or ends at
/// or before the horizon.
fn compute_in_window_span_range(
    first_position: i32,
    row_count: usize,
    minimum_kept_position: i32,
) -> Option<(usize, i32)> {
    if row_count == 0 {
        return None;
    }
    let span_start = i64::from(first_position);
    let span_end = span_start.saturating_add(i64::try_from(row_count).unwrap_or(i64::MAX));
    let horizon = i64::from(minimum_kept_position);
    if span_end <= horizon {
        return None;
    }
    let skip_rows = usize::try_from((horizon - span_start).max(0)).unwrap_or(0);
    let effective_first_position = first_position.max(minimum_kept_position);
    Some((skip_rows, effective_first_position))
}

/// Slices `rows` along its token-row axis (axis 1) starting at `skip_rows`.
fn slice_rows_from(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    skip_rows: usize,
) -> Result<MlxArray, runtime_integration::MlxRuntimeError> {
    if skip_rows == 0 {
        return Ok(rows.retain()?);
    }
    let shape = rows.shape();
    if shape.len() < 2 {
        return Ok(rows.retain()?);
    }
    let mut starts = vec![0_i32; shape.len()];
    starts[1] = i32::try_from(skip_rows).map_err(|_| {
        runtime_integration::MlxRuntimeError::RuntimeOperation {
            operation: "slice in-window draft tap rows",
            description: "skip row offset exceeds MLX int32 range".to_owned(),
        }
    })?;
    let strides = vec![1_i32; shape.len()];
    Ok(runtime.slice(rows, &starts, &shape, &strides)?)
}

fn kept_row_count(kept_spans: &[KeptSpan]) -> usize {
    let mut row_count = 0;
    for kept_span in kept_spans {
        row_count += kept_span.row_count;
    }
    row_count
}

/// Lets the oldest spans go while the newer ones alone reach the limit.
fn drop_spans_beyond_the_row_limit(kept_spans: &mut Vec<KeptSpan>, row_limit: usize) {
    let mut kept_rows = kept_row_count(kept_spans);
    let mut dropped_span_count = 0;
    for kept_span in kept_spans.iter() {
        if kept_rows - kept_span.row_count < row_limit {
            break;
        }
        kept_rows -= kept_span.row_count;
        dropped_span_count += 1;
    }
    kept_spans.drain(..dropped_span_count);
}

#[cfg(test)]
#[path = "draft_tap_capture_tests.rs"]
mod draft_tap_capture_tests;
