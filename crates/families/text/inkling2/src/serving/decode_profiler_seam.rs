//! Profiling seam exposing isolated `Inkling2LoadedModel` decode, verify,
//! single-layer, and DFlash2 drafter graph builders to `mlx-performance-profiler`
//! acceptance measurements without altering serving semantics.

use std::path::Path;

use engine_core::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, DrafterContextStates, drafted_hidden_rows_for_host_token_ids,
};
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use text_generation::RequestDecoderStateStack;
use text_generation::model::TextServingModel;
use text_generation::speculative::draft_model_status_report::{
    draft_load_skip_reason, draft_runtime_and_status,
};
use text_generation::speculative::draft_round_target::DraftRoundModel;
use text_generation::speculative::draft_session::DraftSession;
use text_generation::speculative::draft_tree_round::{
    DraftTreeRoundRequest, resolve_capture_tap_layer_ids, run_draft_tree_round,
};
use text_generation::speculative::engine_draft_runtime::SpeculativeDraftRuntime;
use text_generation::speculative::speculation_session_admission::VerificationTokenChoice;

use super::loaded_model::Inkling2LoadedModel;
use crate::network::{ExpertPlacement, GraphEvaluation, LanguageModel, PackTensors};
use crate::pack::PackDescription;
use crate::request_memory::Inkling2RequestMemory;

/// Loaded Inkling-2 model and optional bundled DFlash2 drafter ready for
/// isolated `mlx-performance-profiler` graph and procedure measurements.
pub struct Inkling2DecodeProfilerHarness {
    model: Inkling2LoadedModel,
}

impl Inkling2DecodeProfilerHarness {
    /// Loads the language model (resident in memory) and optional bundled
    /// DFlash2 drafter under `active_memory_limit_bytes`.
    pub fn load(
        model_directory: &Path,
        active_memory_limit_bytes: usize,
        mlx_buffer_cache_limit_bytes: usize,
    ) -> Result<Self, String> {
        let limits = MlxMemoryLimits::new(active_memory_limit_bytes, mlx_buffer_cache_limit_bytes)
            .map_err(|err| err.to_string())?;
        let runtime = MlxRuntime::initialize(limits).map_err(|err| err.to_string())?;
        let description = PackDescription::read(model_directory).map_err(|err| err.to_string())?;
        let tensors =
            PackTensors::open(&runtime, model_directory).map_err(|err| err.to_string())?;
        let language_model =
            LanguageModel::assemble(description, &tensors, ExpertPlacement::InMemory)
                .map_err(|err| err.to_string())?;
        let memory_budget = Inkling2LoadedModel::in_memory_budget(&language_model, None, 4_096);
        drop(tensors);
        let mut model = Inkling2LoadedModel::new(runtime, language_model, None, memory_budget, 256)
            .map_err(|err| err.to_string())?;
        model.materialize_weights().map_err(|err| err.to_string())?;
        let mut attribution = PerformanceAttribution::disabled();
        let draft_load = SpeculativeDraftRuntime::load_for_model(
            &mut model,
            active_memory_limit_bytes,
            model_directory,
            &mut attribution,
        );
        let skip_reason = draft_load_skip_reason(&draft_load);
        let (draft_runtime, draft_status) = draft_runtime_and_status(draft_load);
        model.install_draft_runtime(draft_runtime, draft_status, skip_reason);
        TextServingModel::runtime(&model)
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
            .map_err(|err| err.to_string())?;
        Ok(Self { model })
    }

    /// Returns the loaded MLX runtime handle.
    #[must_use]
    pub fn runtime(&self) -> &MlxRuntime {
        TextServingModel::runtime(&self.model)
    }

    /// Returns the bundled DFlash2 drafter runtime, when present.
    #[must_use]
    pub fn draft_runtime(&self) -> Option<&SpeculativeDraftRuntime> {
        self.model.draft_runtime()
    }

    /// Allocates an empty request decoder state with `whole_context_growth_tokens`.
    pub fn new_empty_decoder_state(
        &self,
        whole_context_growth_tokens: i32,
    ) -> Result<RequestDecoderStateStack, String> {
        self.model
            .new_request_decoder_state(whole_context_growth_tokens)
            .map_err(|err| err.to_string())
    }

    fn forward_tokens_for_audit(
        &self,
        token_ids: &[u32],
        decoder_state: &mut RequestDecoderStateStack,
        evaluation: GraphEvaluation,
        capture_taps: bool,
        mark_linear_verify: bool,
    ) -> Result<crate::network::ForwardChunkOutput, String> {
        let tap_ids = if capture_taps {
            self.draft_runtime()
                .map(|rt| resolve_capture_tap_layer_ids(false, &rt.drafter_configuration))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let embeddings = self
            .model
            .embed_tokens_for_verify(token_ids)
            .map_err(|err| err.to_string())?;
        let memory =
            Inkling2RequestMemory::of_request(decoder_state).map_err(|err| err.to_string())?;
        if mark_linear_verify && token_ids.len() > 1 {
            memory.begin_linear_verify();
        }
        let mut attribution = PerformanceAttribution::disabled();
        self.model
            .language_model()
            .forward_chunk_with_taps(
                self.runtime(),
                &embeddings,
                memory,
                evaluation,
                &tap_ids,
                &mut attribution,
            )
            .map_err(|err| err.to_string())
    }

    /// Prefills `prompt_tokens` into `decoder_state` and returns `(bonus_token, taps)`.
    pub fn prefill_seed_with_taps(
        &self,
        prompt_tokens: &[u32],
        decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<(u32, Vec<MlxArray>), String> {
        let runtime = self.runtime();
        let output = self.forward_tokens_for_audit(
            prompt_tokens,
            decoder_state,
            GraphEvaluation::AfterEachLayer,
            true,
            false,
        )?;
        let token_count = output.final_rows.shape()[1];
        let hidden_size = output.final_rows.shape()[2];
        let last_row = runtime
            .slice(
                &output.final_rows,
                &[0, token_count - 1, 0],
                &[1, token_count, hidden_size],
                &[1, 1, 1],
            )
            .map_err(|err| err.to_string())?;
        let logits = self
            .model
            .language_model()
            .scored_logits(runtime, &last_row)
            .map_err(|err| err.to_string())?;
        let bonus_id = runtime
            .argmax_axis(&logits, -1)
            .and_then(|arr| arr.to_vec_u32())
            .map_err(|err| err.to_string())?[0];
        let mut eval_arrays: Vec<&MlxArray> = output.hidden_state_taps.iter().collect();
        decoder_state.append_family_state_evaluation_arrays(&mut eval_arrays);
        runtime
            .evaluate_arrays(&eval_arrays)
            .map_err(|err| err.to_string())?;
        Ok((bonus_id, output.hidden_state_taps))
    }

    /// Builds an unevaluated 48-visit target forward + `lm_head` graph over
    /// `token_ids` against a freshly cloned `decoder_state` so `measure_job`
    /// can time every node and kernel on the exact verify path.
    pub fn build_verify_forward_graph(
        &self,
        token_ids: &[u32],
        decoder_state: &mut RequestDecoderStateStack,
        capture_taps: bool,
    ) -> Result<Vec<MlxArray>, String> {
        let output = self.forward_tokens_for_audit(
            token_ids,
            decoder_state,
            GraphEvaluation::Deferred,
            capture_taps,
            true,
        )?;
        let logits = self
            .model
            .language_model()
            .scored_logits(self.runtime(), &output.final_rows)
            .map_err(|err| err.to_string())?;
        let mut outputs = vec![logits];
        outputs.extend(output.hidden_state_taps);
        Ok(outputs)
    }

    /// Builds an unevaluated DFlash2 drafter forward + `lm_head` + candidate
    /// top-k graph for one `block_size` draft block conditioned on `context_taps`.
    pub fn build_dflash2_drafter_graph(
        &self,
        anchor_token_id: u32,
        context_taps: &[MlxArray],
    ) -> Result<Vec<MlxArray>, String> {
        let runtime = self.runtime();
        let draft_rt = self
            .draft_runtime()
            .ok_or_else(|| "no bundled DFlash2 drafter loaded".to_owned())?;
        let config = &draft_rt.drafter_configuration;
        let mut block_ids = vec![config.mask_token_id; config.block_size as usize];
        block_ids[0] = anchor_token_id;
        let mut context_states = DrafterContextStates::new(config, 0);
        let tap_refs: Vec<&MlxArray> = context_taps.iter().collect();
        let fused_context = runtime
            .concatenate_axis(&tap_refs, -1)
            .map_err(|err| err.to_string())?;
        let proposal_hidden = drafted_hidden_rows_for_host_token_ids(
            runtime,
            &draft_rt.drafter_weights,
            config,
            &self.model,
            &mut context_states,
            &block_ids,
            &fused_context,
        )
        .map_err(|err| err.to_string())?;
        let proposal_logits = self
            .model
            .head_logits(runtime, &proposal_hidden)
            .map_err(|err| err.to_string())?;
        let (candidate_ids, candidate_logits) =
            model_primitives::gpu_token_sampling::vocabulary_top_k_with_values(
                runtime,
                &proposal_logits,
                config.lattice_candidate_count(),
            )
            .map_err(|err| err.to_string())?;
        Ok(vec![candidate_ids, candidate_logits, proposal_hidden])
    }

    /// Runs one full end-to-end speculative draft + verify + commit round
    /// through the production `run_draft_tree_round` path and returns
    /// `(accepted_count, drafted_count, verify_width)`.
    pub fn run_speculative_round(
        &self,
        decoder_state: &mut RequestDecoderStateStack,
        session: &mut DraftSession,
        bonus_token_id: u32,
        context_length_tokens: u32,
        temperature_thousandths: u16,
    ) -> Result<(usize, usize, usize), String> {
        let draft_rt = self
            .draft_runtime()
            .ok_or_else(|| "no bundled DFlash2 drafter loaded".to_owned())?;
        let target_token_choice = if temperature_thousandths == 0 {
            VerificationTokenChoice::HighestLogit
        } else {
            VerificationTokenChoice::TopKTopP {
                temperature_thousandths,
                top_k: 0,
                top_p_thousandths: 1000,
            }
        };
        let request = DraftTreeRoundRequest {
            bonus_token_id,
            context_length_tokens,
            target_token_choice,
            renewal_reward_cost_model: None,
            policy_input: None,
            logit_constraints: None,
            copied_chain: None,
        };
        let outcome = run_draft_tree_round(&self.model, decoder_state, draft_rt, session, &request)
            .map_err(|err| err.to_string())?;
        Ok((
            outcome.accepted_proposal_count,
            outcome.drafted_token_count,
            outcome.verified_row_count,
        ))
    }

    /// Exposes the target's `DraftRoundModel::runtime` for session tap staging.
    pub fn append_session_taps(
        &self,
        session: &mut DraftSession,
        taps: &[MlxArray],
        first_position: i32,
    ) -> Result<(), String> {
        let runtime = DraftRoundModel::runtime(&self.model);
        session
            .append_tap_rows(runtime, Some(4_096), taps, first_position)
            .and_then(|()| session.evaluate_pending_tap_rows(runtime))
            .map_err(|err| err.to_string())
    }
}
