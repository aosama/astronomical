//! Plain 1-token decode submission-cadence profiler procedure for drafter-free
//! `qwen35-dense` models (`Qwen3.5-0.8B`, Epic #3765).

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use mlx_performance_profiler::MeasuredProcedure;
use model_primitives::PerformanceAttribution;
use qwen35_dense::forward::Qwen35DenseModel;
use text_generation::layers::hybrid_model::forward_hybrid_serving_stretch;

use super::qwen35_dense_profiler_audit::AUDIT_LOG_TAG;
use super::served_chat_throughput_harness::warmup_and_compare_procedures;
use crate::stored_prompt_state::StoredPromptState;

struct PlainDecodeCadenceProcedure {
    model: Rc<RefCell<Qwen35DenseModel>>,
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
        self.model
            .borrow_mut()
            .kernels
            .decode_layer_submission_interval = self.decode_submission_interval;
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.model.borrow();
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

pub(super) fn run_plain_decode_cadence_race(
    model: &Rc<RefCell<Qwen35DenseModel>>,
    seed_tokens_64: &[u32],
    report_directory: &Path,
) {
    let stored_prompt_state = {
        let borrowed = model.borrow();
        let mut seed_decoder_state = borrowed.empty_decoder_state(256).expect("seed state");
        let _ = borrowed
            .forward_chunk(seed_tokens_64, 0, &mut seed_decoder_state)
            .expect("seed 64 tokens");
        Rc::new(StoredPromptState::after_the_prompt(seed_decoder_state))
    };
    for &(baseline_label, baseline_interval, candidate_label, candidate_interval) in &[
        ("decode_c0_whole", 0usize, "decode_c6", 6usize),
        ("decode_c3", 3, "decode_c6", 6),
    ] {
        let mut baseline_procedure = PlainDecodeCadenceProcedure {
            model: Rc::clone(model),
            procedure_label: baseline_label,
            decode_submission_interval: baseline_interval,
            stored_prompt_state: Rc::clone(&stored_prompt_state),
        };
        let mut candidate_procedure = PlainDecodeCadenceProcedure {
            model: Rc::clone(model),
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
