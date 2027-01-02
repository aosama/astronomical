//! A layer-at-a-time prefill between its first layer and its last: what it
//! carries from one advance to the next, and how a failed layer is put back
//! so only its failed span runs again (issue #2221).

use std::sync::mpsc::Receiver;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;

use crate::qwen3_5_text::Qwen4ExpModelBaseExt as _;
use crate::qwen3_5_text::RequestDecoderStateStack;
use crate::qwen3_5_text::model::layer_major_prefill::{
    LayerMajorCheckpointContract, LayerMajorSpan,
};
use crate::qwen3_5_text::model::layer_major_span_redo::UnconfirmedSpans;
use crate::qwen3_5_text::model::layer_major_span_state::SpanState;
use crate::qwen4_exp::ngram_table::PreparedNgramHostBuffers;
use text_generation::execution_error::TextExecutionError;

/// A layer-major prefill between its first layer and its last. It advances
/// one layer per call (`advance_layer_major_prefill`).
pub struct LayerMajorPrefillRun {
    pub(in crate::qwen3_5_text::model) spans: Vec<LayerMajorSpan>,
    pub(in crate::qwen3_5_text::model) checkpoint_contract: Option<LayerMajorCheckpointContract>,
    pub(in crate::qwen3_5_text::model) should_materialize_logits: bool,
    pub(in crate::qwen3_5_text::model) starting_position_tokens: u32,
    pub(in crate::qwen3_5_text::model) span_states: Vec<SpanState>,
    /// Image embedding rows the spans consumed when they were embedded.
    pub(in crate::qwen3_5_text::model) consumed_visual_embedding_count: usize,
    pub(in crate::qwen3_5_text::model) previous_layer_output: Option<MlxArray>,
    pub(in crate::qwen3_5_text::model) completed_layer_count: usize,
    /// The span the layer in flight runs next: zero, except after a failed
    /// span put the layer back to where that span began.
    pub(in crate::qwen3_5_text::model) next_span_index: usize,
    /// The spans of the layer in flight that MLX has not confirmed. Only an
    /// expert model fills this; it waits for every layer anyway.
    pub(in crate::qwen3_5_text::model) unconfirmed_spans: UnconfirmedSpans,
    /// Whether the last failure left the layer in flight ready to run its
    /// failed span again.
    pub(in crate::qwen3_5_text::model) is_rewound_to_failed_span: bool,
    /// A span a test fails once on purpose, as (layer, span).
    pub(in crate::qwen3_5_text::model) span_to_fail_once: Option<(usize, usize)>,
    /// Per-span channel of Layer 1 n-gram host reads launched before Layer 0
    /// executes so each span's host I/O overlaps with GPU work (Layer 0 hides
    /// span 0; Layer 1's GPU pass on span 0 hides span 1).
    pub(in crate::qwen3_5_text::model) ngram_prefetch:
        Option<Receiver<Result<PreparedNgramHostBuffers, TextExecutionError>>>,
    /// Pre-dispatched `100%` `Attention-IN` ANE job for the next span, launched
    /// right before the previous span's `Routed MoE` on GPU.
    pub(in crate::qwen3_5_text::model) pre_dispatched_attention_in:
        Option<crate::qwen3_5_text::model::layer_major_ane_lookahead::PreDispatchedSpanAttentionIn>,
    /// Resident layer `L` routes stashed across the `L -> L + 1` Cross-Layer
    /// ANE Lookahead handoff so `(L + 1, 0)` queues `CB1` + `CB2` before
    /// layer `L` drains the Metal command queue, then records these routes
    /// immediately once `(L + 1, 0)`'s `CB1` completes.
    pub(in crate::qwen3_5_text::model) deferred_previous_layer_routes:
        Vec<crate::qwen3_5_text::model::deferred_expert_demand::PendingLayerRoute>,
}

impl LayerMajorPrefillRun {
    /// Layers that have run over every span so far.
    pub const fn completed_layer_count(&self) -> usize {
        self.completed_layer_count
    }

    /// Exact MLX payload bytes held by this in-flight group across decoder
    /// layers: every span's hidden states and every collected interior and
    /// inner-end `astro_ssd_prompt_cache` boundary snapshot.
    ///
    /// `previous_layer_output` is intentionally omitted: it is always a
    /// retained handle to the last span's `hidden_states` array, so counting
    /// both would double-count that span's hidden states.
    #[must_use]
    pub fn live_workspace_bytes(&self) -> u64 {
        let mut total_bytes = 0_u64;
        for span_state in &self.span_states {
            if let Some(lane_state) = span_state.lane_state.as_ref() {
                total_bytes = total_bytes.saturating_add(lane_state.payload_byte_count());
            }
            if let Some(collector) = span_state.collector.as_ref() {
                total_bytes = total_bytes.saturating_add(collector.payload_byte_count());
            }
            if let Some(end_state_snapshot) = span_state.end_state_snapshot.as_ref() {
                for snapshot_tensor in end_state_snapshot.values() {
                    total_bytes = total_bytes.saturating_add(
                        u64::try_from(snapshot_tensor.byte_count()).unwrap_or(u64::MAX),
                    );
                }
            }
        }
        total_bytes
    }

    /// Whether the failure the last advance returned left this prefill
    /// ready to run the failed span again, with everything before it
    /// intact.
    pub const fn can_run_failed_span_again(&self) -> bool {
        self.is_rewound_to_failed_span
    }

    /// Has the span at (`layer_index`, `span_index`) fail once after it is
    /// submitted, the way a span MLX could not fit is reported.
    pub const fn fail_span_once_for_tests(&mut self, layer_index: usize, span_index: usize) {
        self.span_to_fail_once = Some((layer_index, span_index));
    }

    pub(in crate::qwen3_5_text::model) fn fail_marked_span_once(
        &mut self,
        layer_index: usize,
        span_index: usize,
    ) -> Result<(), TextExecutionError> {
        if self.span_to_fail_once != Some((layer_index, span_index)) {
            return Ok(());
        }
        self.span_to_fail_once = None;
        // Worded as MLX words a command buffer that ran out of memory, so
        // the engine classifies it as it classifies the real thing.
        Err(TextExecutionError::Runtime(
            MlxRuntimeError::RuntimeOperation {
                operation: "run a prompt span failed on purpose by a test",
                description: "[METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)".to_owned(),
            },
        ))
    }
}

/// After a failed advance: puts the layer in flight back to where its
/// oldest unconfirmed span began, when there is one. A prefill that cannot
/// be put back stays failed, and whoever drives it starts the prompt again.
pub(in crate::qwen3_5_text::model) fn rewind_to_failed_span(
    layer_major_prefill_run: &mut LayerMajorPrefillRun,
    request_decoder_state: &mut RequestDecoderStateStack,
) {
    let rewind_outcome = layer_major_prefill_run.unconfirmed_spans.rewind_to_oldest(
        layer_major_prefill_run.completed_layer_count,
        &mut layer_major_prefill_run.span_states,
        request_decoder_state,
        &mut layer_major_prefill_run.previous_layer_output,
    );
    layer_major_prefill_run.is_rewound_to_failed_span = false;
    layer_major_prefill_run.ngram_prefetch = None;
    layer_major_prefill_run.pre_dispatched_attention_in = None;
    layer_major_prefill_run
        .deferred_previous_layer_routes
        .clear();
    match rewind_outcome {
        Ok(Some(failed_span_index)) => {
            layer_major_prefill_run.next_span_index = failed_span_index;
            layer_major_prefill_run.is_rewound_to_failed_span = true;
        }
        Ok(None) => {}
        Err(rewind_error) => {
            tracing::warn!(
                error = %rewind_error,
                "could not put a failed prompt layer back to its failed span"
            );
        }
    }
}

/// Minimum prompt token count before spawning a dedicated background thread
/// for layer-major n-gram prefetch so thread-spawn overhead is amortized.
const MIN_LAYER_MAJOR_NGRAM_PREFETCH_TOKENS: usize = 16;

/// Bounded lookahead channel depth so background n-gram reads stay ahead of
/// Layer 1 without buffering unbounded spans in unified memory on long prompts.
const LAYER_MAJOR_NGRAM_PREFETCH_CHANNEL_BOUND: usize = 2;

/// Total hidden-state scalar width carried between decoder layers for one
/// token (`hidden_size` on single-stream Qwen3.5; `residual_lane_count *
/// hidden_size` on multi-lane Qwen4 / Flash-Next).
#[must_use]
pub(in crate::qwen3_5_text::model) fn decoder_hidden_state_width(
    config: &crate::qwen3_5_text::Qwen3_5Config,
) -> usize {
    let residual_lane_count = config
        .qwen4_exp_architecture()
        .map_or(1_usize, |architecture| {
            usize::try_from(architecture.residual_lane_count)
                .unwrap_or(1)
                .max(1)
        });
    (config.hidden_size() as usize).saturating_mul(residual_lane_count)
}

/// Spans of `span_token_count` tokens, the last one shorter.
pub(in crate::qwen3_5_text::model) fn even_layer_major_spans(
    token_count: usize,
    span_token_count: usize,
) -> Vec<LayerMajorSpan> {
    let span_token_count = span_token_count.max(1);
    let mut spans = Vec::with_capacity(token_count.div_ceil(span_token_count));
    let mut start_token = 0;
    while start_token < token_count {
        let end_token = (start_token + span_token_count).min(token_count);
        spans.push(LayerMajorSpan {
            start_token,
            end_token,
            interior_boundary_tokens: Vec::new(),
            ends_at_inner_boundary: false,
        });
        start_token = end_token;
    }
    spans
}

/// Spans must tile the tokens from zero, in order, with no empty span.
pub(in crate::qwen3_5_text::model) fn validate_layer_major_spans(
    token_count: usize,
    spans: &[LayerMajorSpan],
) -> Result<(), TextExecutionError> {
    let mut expected_start_token = 0;
    for span in spans {
        if span.start_token != expected_start_token || span.end_token <= span.start_token {
            return Err(TextExecutionError::InvalidInput {
                description: "layer-major spans must tile the prompt in order",
            });
        }
        expected_start_token = span.end_token;
    }
    if expected_start_token != token_count || spans.is_empty() {
        return Err(TextExecutionError::InvalidInput {
            description: "layer-major spans must cover every prompt token",
        });
    }
    Ok(())
}

impl crate::qwen3_5_text::model::Qwen3_5Model {
    /// Exact payload bytes of one `astro_ssd_prompt_cache` boundary snapshot
    /// for this model (`0` when the model persists no boundary tensors).
    #[must_use]
    pub fn astro_ssd_prompt_cache_boundary_snapshot_bytes(&self) -> u64 {
        u64::try_from(
            self.astro_ssd_prompt_cache_persistence_layout()
                .boundary_snapshot_payload_byte_count()
                .unwrap_or(0),
        )
        .unwrap_or(u64::MAX)
    }

    /// Exact MLX payload bytes currently retained inside the active
    /// `DraftTapCapture`, if any.
    #[must_use]
    pub(in crate::qwen3_5_text::model) fn draft_tap_capture_live_payload_bytes(&self) -> u64 {
        self.paged_forward_missing_route_collector
            .draft_tap_capture
            .live_payload_bytes()
    }

    /// Reserves the peak workspace for a layer-major prefill group before its
    /// spans are embedded into MLX active memory.
    pub(in crate::qwen3_5_text::model) fn reserve_layer_major_prefill_workspace(
        &self,
        spans: &[LayerMajorSpan],
        has_checkpoint_contract: bool,
    ) {
        let boundary_snapshot_bytes = if has_checkpoint_contract {
            self.astro_ssd_prompt_cache_boundary_snapshot_bytes()
        } else {
            0
        };
        let peak_workspace_bytes =
            crate::qwen3_5_text::model::layer_major_span_plan::layer_major_spans_peak_workspace_bytes(
                spans,
                u64::try_from(self.hidden_state_bytes_per_token()).unwrap_or(u64::MAX),
                boundary_snapshot_bytes,
            );
        self.govern_layer_major_prefill_workspace(peak_workspace_bytes);
    }

    /// Synchronizes `NgramTable`'s `macos_file_cache` policy and starts
    /// background host reads for Qwen4 / Flash-Next's n-gram layer before
    /// Layer 0 runs on the GPU so shard `pread` and `u32` packing overlap with
    /// Layer 0 execution.
    pub(in crate::qwen3_5_text::model) fn start_layer_major_ngram_prefetch(
        &self,
        layer_major_prefill_run: &mut LayerMajorPrefillRun,
        request_decoder_state: &RequestDecoderStateStack,
    ) {
        let Some(ngram_table) = self.ready_ngram_table_for_prefetch() else {
            return;
        };
        let total_tokens: usize = layer_major_prefill_run
            .spans
            .iter()
            .map(LayerMajorSpan::token_count)
            .sum();
        if total_tokens <= MIN_LAYER_MAJOR_NGRAM_PREFETCH_TOKENS {
            return;
        }
        let initial_context = request_decoder_state
            .family_state::<crate::qwen4_exp::request_state::Qwen4ExpRequestState>()
            .map(|state| state.ngram_context.clone())
            .unwrap_or_else(|| ngram_table.hash_tables().initial_context());
        let span_token_lists: Vec<Vec<u32>> = layer_major_prefill_run
            .span_states
            .iter()
            .map(|span_state| span_state.token_ids.clone())
            .collect();
        let table = std::sync::Arc::clone(ngram_table);
        let (sender, receiver) =
            std::sync::mpsc::sync_channel(LAYER_MAJOR_NGRAM_PREFETCH_CHANNEL_BOUND);
        std::thread::spawn(move || {
            let hash_tables = table.hash_tables();
            let mut running_context = initial_context;
            for span_tokens in &span_token_lists {
                let row_ids = hash_tables.row_ids(&running_context, span_tokens);
                running_context = hash_tables.next_context(&running_context, span_tokens);
                let prepared = table.prepare_rows_on_host(&row_ids, span_tokens.len() as i32);
                if sender.send(prepared).is_err() {
                    break;
                }
            }
        });
        layer_major_prefill_run.ngram_prefetch = Some(receiver);
    }

    /// Delivers the next host-prepared n-gram span right before the n-gram
    /// layer consumes it, so later spans continue reading on the background
    /// thread while earlier spans execute on the GPU.
    pub(in crate::qwen3_5_text::model) fn deliver_next_layer_major_ngram_span(
        &self,
        current_layer: usize,
        layer_major_prefill_run: &mut LayerMajorPrefillRun,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        let Some(architecture) = self.config.qwen4_exp_architecture() else {
            return Ok(());
        };
        if current_layer != architecture.ngram_layer_index as usize {
            return Ok(());
        }
        let Some(receiver) = layer_major_prefill_run.ngram_prefetch.as_ref() else {
            // Re-sync policy on synchronous fallback / OOM rewind retries.
            self.sync_ngram_macos_file_cache_policy();
            return Ok(());
        };
        match receiver.recv() {
            Ok(Ok(prepared_span)) => {
                let qwen4_state = self
                    .flash_next()
                    .installed_qwen4_exp_state(request_decoder_state)?;
                qwen4_state
                    .prefetched_ngram_buffers
                    .push_back(prepared_span);
            }
            Ok(Err(prefetch_error)) => {
                tracing::warn!(
                    error = %prefetch_error,
                    "background layer-major n-gram prefetch failed; falling back to synchronous read"
                );
                layer_major_prefill_run.ngram_prefetch = None;
                self.sync_ngram_macos_file_cache_policy();
            }
            Err(_) => {
                layer_major_prefill_run.ngram_prefetch = None;
                self.sync_ngram_macos_file_cache_policy();
            }
        }
        Ok(())
    }
}
