//! The engine's request: the shared Qwen3.5 request plus the
//! prefill demand and memory-recovery state only this engine keeps.

pub(in crate::qwen3_5_text) type Qwen3_5EngineRequest =
    text_generation::engine_request::TextEngineRequest<Qwen3_5RequestExtension>;

/// Request state only the engine reads.
pub struct Qwen3_5RequestExtension {
    /// Whether this request's prefill has opened its demand window: the
    /// per-request prefill evidence stream starts empty while lifetime
    /// decode evidence persists. Earlier chunks record at weight one; the
    /// final chunk records boosted. A failed attempt reopens the window so
    /// a retry never mixes discarded evidence.
    pub(in crate::qwen3_5_text) has_opened_prefill_demand_window: bool,
    /// Context tokens admitted at request start; prefill memory recovery
    /// re-seeds the `astro_ssd_prompt_cache` against this same total.
    pub(in crate::qwen3_5_text) reserved_context_tokens: usize,
    /// The prompt being read one layer at a time, between its first layer
    /// and its last.
    pub(in crate::qwen3_5_text) layer_at_a_time_prefill:
        Option<crate::qwen3_5_text::inference_execution::layer_at_a_time_prefill::LayerAtATimePrefillInFlight>,
    /// How full the `mlx_buffer_cache` was after each reply token.
    pub(in crate::qwen3_5_text) mlx_buffer_cache_reply_record:
        crate::memory::mlx_buffer_cache_reply_record::MlxBufferCacheReplyRecord,
    /// Where each reply token found its routed experts.
    pub(in crate::qwen3_5_text) reply_expert_route_record:
        crate::memory::reply_expert_route_record::ReplyExpertRouteRecord,
    /// The reply's drafting with the model's multi-token-prediction head;
    /// `None` while the reply is written one token a forward.
    pub(in crate::qwen3_5_text) mtp_reply_drafting:
        Option<crate::qwen3_5_text::inference_execution::mtp_reply_drafting::MtpReplyDrafting>,
    /// The reply's drafting with a hosted DFlash drafter, opened while the
    /// prompt is read; `None` when no drafter is hosted or the reply is
    /// written one token a forward.
    pub(in crate::qwen3_5_text) draft_tree_drafting:
        Option<crate::qwen3_5_text::inference_execution::draft_tree_reply_drafting::DraftTreeReplyDrafting>,
    /// The rounds this reply drafted and the drafts it kept, whichever
    /// drafter proposed them; status and the reply's usage report it.
    pub(in crate::qwen3_5_text) drafting_statistics: ipc_protocol::RequestDraftingStatistics,
    /// Why this reply skipped or paused drafting, when a drafter applied.
    pub(in crate::qwen3_5_text) drafting_skip_reason: Option<ipc_protocol::DraftingSkipReason>,
    /// Active multi-image ANE vision <-> GPU prompt-prefill pipeline overlapping
    /// background ANE vision encoding of later images with GPU prefill of
    /// earlier spans (#3689).
    pub(in crate::qwen3_5_text) pipelined_visual_prefill:
        Option<crate::qwen3_5_core::vision::PipelinedVisualPrefillState>,
}

impl Qwen3_5RequestExtension {
    /// A new request's streaming state: nothing read, recorded or opened yet,
    /// with the context it reserved at admission.
    pub(in crate::qwen3_5_text) fn for_new_request(reserved_context_tokens: usize) -> Self {
        Self {
            has_opened_prefill_demand_window: false,
            reserved_context_tokens,
            layer_at_a_time_prefill: None,
            mlx_buffer_cache_reply_record: Default::default(),
            reply_expert_route_record: Default::default(),
            mtp_reply_drafting: None,
            draft_tree_drafting: None,
            drafting_statistics: ipc_protocol::RequestDraftingStatistics::NONE,
            drafting_skip_reason: None,
            pipelined_visual_prefill: None,
        }
    }
}
