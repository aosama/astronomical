//! [`SpeculativeDecodeModel`] bridge for [`HybridLoadedModel`].

use std::cell::RefCell;

use engine_core::inference_engine::InferenceEngineError;
use engine_core::speculative_decoding::draft_policy::DraftPolicy;
use ipc_protocol::DraftingSkipReason;

use super::backend::HybridServingBackend;
use super::draft_cost_ledger::HybridDraftRoundCostLedger;
use super::engine::HybridEngineRequest;
use super::loaded_model::HybridLoadedModel;
use crate::layers::hybrid_model::HybridLayerForwardModel;
use crate::model::TextServingModel;
use crate::speculative::draft_session::DraftSession;
use crate::speculative::engine_draft_runtime::SpeculativeDraftRuntime;
use crate::speculative::speculative_decode_driver::SpeculativeDecodeModel;

impl<B: HybridServingBackend> SpeculativeDecodeModel for HybridLoadedModel<B> {
    type RoundTarget = B::Model;

    fn draft_runtime(&self) -> Option<&SpeculativeDraftRuntime> {
        self.draft_runtime.as_ref()
    }

    fn draft_load_skip_reason(&self) -> Option<DraftingSkipReason> {
        self.draft_load_skip_reason
    }

    fn draft_cost_ledger(&self) -> &HybridDraftRoundCostLedger {
        &self.draft_cost_ledger
    }

    fn draft_policy(&self) -> &RefCell<Option<DraftPolicy>> {
        &self.draft_policy
    }

    fn is_streamed_moe(&self) -> bool {
        HybridLoadedModel::is_streamed_moe(self)
    }

    fn expert_count(&self) -> u32 {
        B::expert_count(&self.model)
    }

    fn query_and_kv_head_counts(&self) -> (u32, u32) {
        let cfg = self.model.hybrid_config();
        (cfg.query_head_count as u32, cfg.kv_head_count as u32)
    }

    fn candidate_verify_widths(&self) -> &'static [usize] {
        self.policy.candidate_verify_widths
    }

    fn draft_round_target(&self) -> &Self::RoundTarget {
        &self.model
    }

    fn begin_decode_forward_of_rows(&self, planned_rows: usize) {
        B::begin_decode_forward_of_rows(&self.model, planned_rows);
    }

    fn end_decode_forward(&self) {
        B::end_decode_forward(&self.model);
    }

    fn prepare_request_before_draft_round(
        &self,
        active_request: &mut HybridEngineRequest,
    ) -> Result<(), InferenceEngineError> {
        active_request.reclaim_outgrown_attention_slabs(self.runtime())
    }

    fn configure_draft_session(&self, session: &mut DraftSession, input_token_ids: &[u32]) {
        if let Some(static_lookup) = B::static_shortlist_lookup(&self.model) {
            session.configure_dynamic_shortlist(static_lookup, input_token_ids);
        }
    }
}
