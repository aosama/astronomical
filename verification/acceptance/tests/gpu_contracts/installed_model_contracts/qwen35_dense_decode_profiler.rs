//! Decode-cadence and `DFlash2` draft-tree profiler procedures for
//! `qwen35-dense` installed-model audits (Epic #3765).

use std::path::Path;
use std::rc::Rc;

use mlx_performance_profiler::MeasuredProcedure;
use model_primitives::PerformanceAttribution;
use text_generation::layers::hybrid_model::{HybridTapCaptureSpec, forward_hybrid_serving_stretch};
use text_generation::speculative::draft_session::DraftSession;
use text_generation::speculative::draft_tree_round::{
    DraftTreeRoundRequest, resolve_capture_tap_layer_ids, run_draft_tree_round,
};
use text_generation::speculative::speculation_session_admission::VerificationTokenChoice;

use super::qwen35_dense_profiler_audit::{
    AUDIT_LOG_TAG, DENSE_SAMPLING_TEMPERATURE_THOUSANDTHS, DenseAuditContext,
};
use super::served_chat_throughput_harness::warmup_and_compare_procedures;
use crate::stored_prompt_state::StoredPromptState;

pub(super) fn run_decode_or_dflash2_race(
    audit_context: &Rc<DenseAuditContext>,
    report_directory: &Path,
) {
    if audit_context.draft_runtime.is_some() {
        run_dflash2_round_race(audit_context, report_directory);
    } else {
        run_plain_decode_cadence_race(audit_context, report_directory);
    }
}

struct DFlashRoundProcedure {
    audit_context: Rc<DenseAuditContext>,
    procedure_label: &'static str,
    enable_gpu_picked_sampling: bool,
    decode_submission_interval: usize,
    stored_prompt_state: Rc<StoredPromptState>,
    seed_hidden_state_taps: Vec<mlx_bridge::MlxArray>,
    draft_session: Option<DraftSession>,
    bonus_token_id: u32,
    anchor_context_tokens: u32,
}

impl MeasuredProcedure for DFlashRoundProcedure {
    fn name(&self) -> &str {
        self.procedure_label
    }

    fn prepare(&mut self) -> Result<(), String> {
        self.stored_prompt_state.restore()?;
        let mut model = self.audit_context.model.borrow_mut();
        model.kernels.use_gpu_keyed_draft_verification_sampling = self.enable_gpu_picked_sampling;
        model.kernels.decode_layer_submission_interval = self.decode_submission_interval;
        let mut draft_session = DraftSession::new(42);
        if self.enable_gpu_picked_sampling
            && let Some(shortlist_lookup) = model.static_shortlist_lookup()
        {
            draft_session.configure_dynamic_shortlist(
                shortlist_lookup,
                &self.audit_context.cadence_prompt_chunk[..256],
            );
        }
        draft_session
            .append_tap_rows(&model.runtime, Some(4_096), &self.seed_hidden_state_taps, 0)
            .and_then(|()| draft_session.evaluate_pending_tap_rows(&model.runtime))
            .map_err(|error| error.to_string())?;
        self.draft_session = Some(draft_session);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.audit_context.model.borrow();
        let draft_runtime = self
            .audit_context
            .draft_runtime
            .as_ref()
            .expect("drafter loaded");
        let mut decoder_state = self.stored_prompt_state.decoder_state.borrow_mut();
        let draft_session = self
            .draft_session
            .as_mut()
            .expect("draft session prepared before run");
        let round_request = DraftTreeRoundRequest {
            bonus_token_id: self.bonus_token_id,
            context_length_tokens: self.anchor_context_tokens,
            target_token_choice: VerificationTokenChoice::TopKTopP {
                temperature_thousandths: DENSE_SAMPLING_TEMPERATURE_THOUSANDTHS,
                top_k: 20,
                top_p_thousandths: 950,
            },
            renewal_reward_cost_model: None,
            policy_input: None,
            logit_constraints: None,
            copied_chain: None,
        };
        let _ = run_draft_tree_round(
            &*model,
            &mut decoder_state,
            draft_runtime,
            draft_session,
            &round_request,
        )
        .map_err(|error| error.to_string())?;
        Ok(())
    }
}

fn run_dflash2_round_race(audit_context: &Rc<DenseAuditContext>, report_directory: &Path) {
    let seed_prompt_tokens = &audit_context.cadence_prompt_chunk[..256];
    let (stored_prompt_state, seed_hidden_state_taps, bonus_token_id) =
        capture_dflash2_seed_state(audit_context, seed_prompt_tokens);

    let retained_legacy_taps = seed_hidden_state_taps
        .iter()
        .map(|tap_array| tap_array.retain().expect("tap array retains"))
        .collect();
    let mut legacy_procedure = DFlashRoundProcedure {
        audit_context: Rc::clone(audit_context),
        procedure_label: "legacy_raw_logits_full_head_c0",
        enable_gpu_picked_sampling: false,
        decode_submission_interval: 0,
        stored_prompt_state: Rc::clone(&stored_prompt_state),
        seed_hidden_state_taps: retained_legacy_taps,
        draft_session: None,
        bonus_token_id,
        anchor_context_tokens: seed_prompt_tokens.len() as u32,
    };
    let mut optimized_procedure = DFlashRoundProcedure {
        audit_context: Rc::clone(audit_context),
        procedure_label: "opt_gpu_picked_shortlist_c3",
        enable_gpu_picked_sampling: true,
        decode_submission_interval: 3,
        stored_prompt_state,
        seed_hidden_state_taps,
        draft_session: None,
        bonus_token_id,
        anchor_context_tokens: seed_prompt_tokens.len() as u32,
    };
    warmup_and_compare_procedures(
        AUDIT_LOG_TAG,
        "dflash2_legacy_vs_gpu_picked_shortlist_c3",
        "DFlash2 round legacy vs GPU picked+shortlist",
        report_directory,
        "dflash2_round",
        &mut legacy_procedure,
        &mut optimized_procedure,
    );
    let mut model = audit_context.model.borrow_mut();
    model.kernels.use_gpu_keyed_draft_verification_sampling = true;
    model.kernels.decode_layer_submission_interval = 3;
}

fn capture_dflash2_seed_state(
    audit_context: &Rc<DenseAuditContext>,
    seed_prompt_tokens: &[u32],
) -> (Rc<StoredPromptState>, Vec<mlx_bridge::MlxArray>, u32) {
    let model = audit_context.model.borrow();
    let draft_runtime = audit_context
        .draft_runtime
        .as_ref()
        .expect("drafter loaded");
    let tap_layer_ids = resolve_capture_tap_layer_ids(false, &draft_runtime.drafter_configuration);
    let mut seed_decoder_state = model.empty_decoder_state(256).expect("seed state");
    let embedded_seed = model
        .embed_tokens(seed_prompt_tokens)
        .expect("seed embedding");
    let stretch_output = forward_hybrid_serving_stretch(
        &*model,
        embedded_seed,
        seed_prompt_tokens.len(),
        0,
        &mut seed_decoder_state,
        None,
        Some(HybridTapCaptureSpec {
            tap_layer_ids: &tap_layer_ids,
            keep_from_token_offset: 0,
        }),
        true,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("seed prefill succeeds");
    let final_logits = stretch_output
        .final_logits
        .expect("final logits computed on seed stretch");
    let bonus_token_id = model
        .runtime
        .argmax_axis(&final_logits, -1)
        .and_then(|argmax_array| argmax_array.to_vec_u32())
        .expect("seed argmax reads")[0];
    (
        Rc::new(StoredPromptState::after_the_prompt(seed_decoder_state)),
        stretch_output.captured_layer_taps,
        bonus_token_id,
    )
}

struct PlainDecodeCadenceProcedure {
    audit_context: Rc<DenseAuditContext>,
    procedure_label: &'static str,
    decode_submission_interval: usize,
    stored_prompt_state: Rc<StoredPromptState>,
}

impl MeasuredProcedure for PlainDecodeCadenceProcedure {
    fn name(&self) -> &str {
        self.procedure_label
    }

    fn prepare(&mut self) -> Result<(), String> {
        self.stored_prompt_state.restore()?;
        self.audit_context
            .model
            .borrow_mut()
            .kernels
            .decode_layer_submission_interval = self.decode_submission_interval;
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.audit_context.model.borrow();
        let mut decoder_state = self.stored_prompt_state.decoder_state.borrow_mut();
        let mut next_token_id = 17_u32;
        for step_index in 0..8_u32 {
            let embedded_token = model
                .embed_tokens(&[next_token_id])
                .map_err(|error| error.to_string())?;
            let stretch_output = forward_hybrid_serving_stretch(
                &*model,
                embedded_token,
                1,
                64 + step_index,
                &mut decoder_state,
                None,
                None,
                true,
                &mut PerformanceAttribution::disabled(),
            )
            .map_err(|error| error.to_string())?;
            let final_logits = stretch_output.final_logits.expect("decode logits present");
            next_token_id = model
                .runtime
                .argmax_axis(&final_logits, -1)
                .and_then(|argmax_array| argmax_array.to_vec_u32())
                .map_err(|error| error.to_string())?[0];
        }
        Ok(())
    }
}

fn run_plain_decode_cadence_race(audit_context: &Rc<DenseAuditContext>, report_directory: &Path) {
    let stored_prompt_state = {
        let model = audit_context.model.borrow();
        let mut seed_decoder_state = model.empty_decoder_state(256).expect("seed state");
        let _ = model
            .forward_chunk(
                &audit_context.cadence_prompt_chunk[..64],
                0,
                &mut seed_decoder_state,
            )
            .expect("seed 64 tokens");
        Rc::new(StoredPromptState::after_the_prompt(seed_decoder_state))
    };
    for &(baseline_label, baseline_interval, candidate_label, candidate_interval) in &[
        ("decode_c0_whole", 0usize, "decode_c6", 6usize),
        ("decode_c3", 3, "decode_c6", 6),
    ] {
        let mut baseline_procedure = PlainDecodeCadenceProcedure {
            audit_context: Rc::clone(audit_context),
            procedure_label: baseline_label,
            decode_submission_interval: baseline_interval,
            stored_prompt_state: Rc::clone(&stored_prompt_state),
        };
        let mut candidate_procedure = PlainDecodeCadenceProcedure {
            audit_context: Rc::clone(audit_context),
            procedure_label: candidate_label,
            decode_submission_interval: candidate_interval,
            stored_prompt_state: Rc::clone(&stored_prompt_state),
        };
        warmup_and_compare_procedures(
            AUDIT_LOG_TAG,
            &format!("{baseline_label}_vs_{candidate_label}"),
            "Plain decode cadence",
            report_directory,
            baseline_label,
            &mut baseline_procedure,
            &mut candidate_procedure,
        );
    }
}
