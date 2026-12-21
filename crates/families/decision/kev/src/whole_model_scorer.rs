//! Kev-specific whole-model training readout and pointer-head micro-batch loss
//! hooks plugged into [`QwenWholeModelScorer`].

use std::collections::BTreeMap;

use decision_contract::decision_training_job::TrainingExample;
use decision_contract::head_tuning_file::HeadTuning;
use decision_contract::{DecisionFailure, HeadInputRequest};
use mlx_bridge::{MlxArray, MlxBindingsContext, MlxCError};

use super::engine::{LoadedKevState, question_scores};
use super::pointer_head::KevPointerHead;
use super::sequence::{KevQuestionRow, build_kev_sequence};
use crate::adapter_training::layer_recomputation::as_layer_recomputation;
use crate::adapter_training::whole_model_scorer::{
    MicroBatchLogitInputs, PlannedGradientUnit, QwenWholeModelSpec,
    gather_scores_with_zero_padding_slot, parse_training_example_questions,
};
use crate::decision_models::training::question_selection::RowSource;

/// Measured backward-pass footprint per padded token on Kev 0.8B
/// (`cargo test-kev-whole-model-training-speed`): ~2.6 MB per token plus headroom.
const KEV_TRAINING_BYTES_PER_PADDED_TOKEN: usize = 3_000_000;

pub struct KevTrainingExample {
    state_token_ids: Vec<u32>,
    question_rows: Vec<KevQuestionRow>,
}

struct ReadoutPositions {
    decision_positions: Vec<i32>,
    option_positions: Vec<i32>,
    option_rows: Vec<i32>,
    padded_option_slots: Vec<i32>,
}

pub struct KevWholeModelSpec;

impl QwenWholeModelSpec for KevWholeModelSpec {
    type LoadedState = LoadedKevState;
    type TokenizedExample = KevTrainingExample;
    type TunedHead = KevPointerHead;
    type PassUnit = RowSource;

    const TRAINING_BYTES_PER_PADDED_TOKEN: usize = KEV_TRAINING_BYTES_PER_PADDED_TOKEN;

    fn tokenize_example(
        loaded_state: &LoadedKevState,
        example: &TrainingExample,
    ) -> Result<KevTrainingExample, DecisionFailure> {
        let questions = parse_training_example_questions(&example.questions)?;
        let request_sequence =
            build_kev_sequence(&loaded_state.tokenizer, &example.state, &questions)?;
        Ok(KevTrainingExample {
            state_token_ids: request_sequence.state_token_ids,
            question_rows: request_sequence.question_rows,
        })
    }

    fn build_tuned_head(
        loaded_state: &LoadedKevState,
        head_tuning: &HeadTuning,
    ) -> Result<KevPointerHead, DecisionFailure> {
        let mut pointer_head = loaded_state.pointer_head.clone();
        pointer_head.apply_tuning(head_tuning)?;
        Ok(pointer_head)
    }

    fn served_example_question_logits(
        loaded_state: &LoadedKevState,
        example: &KevTrainingExample,
        tuned_head: &KevPointerHead,
        question_indices: &[usize],
    ) -> Result<Vec<Vec<f32>>, DecisionFailure> {
        let backbone = &loaded_state.backbone;
        let state_length = example.state_token_ids.len();
        let mut decoder_state = backbone.fresh_state()?;
        backbone.prefill(&example.state_token_ids, 0, &mut decoder_state)?;
        let mut logits_per_question = Vec::with_capacity(question_indices.len());
        for question_index in question_indices {
            let question_readout = question_scores(
                backbone,
                tuned_head,
                &example.question_rows[*question_index],
                state_length,
                &mut decoder_state,
                HeadInputRequest::Omit,
            )?;
            logits_per_question.push(question_readout.option_logits);
        }
        Ok(logits_per_question)
    }

    fn plan_gradient_units(
        examples: &[KevTrainingExample],
        row_sources: &[RowSource],
        row_numbers: &[usize],
    ) -> Vec<PlannedGradientUnit<RowSource>> {
        let mut planned_units = Vec::with_capacity(row_numbers.len());
        for (batch_position, row_number) in row_numbers.iter().enumerate() {
            let row_source = row_sources[*row_number];
            let example = &examples[row_source.example_index];
            let question_row = &example.question_rows[row_source.question_index];
            planned_units.push(PlannedGradientUnit {
                unit: row_source,
                sequence_length: example.state_token_ids.len() + question_row.token_ids.len(),
                text_index: row_source.example_index,
                batch_positions: vec![batch_position],
                option_counts: vec![question_row.option_closing_offsets.len()],
            });
        }
        planned_units
    }

    fn padded_micro_batch_logits(
        loaded_state: &LoadedKevState,
        examples: &[KevTrainingExample],
        pass_units: &[RowSource],
        logit_inputs: &MicroBatchLogitInputs<'_>,
    ) -> Result<MlxArray, MlxCError> {
        let mut token_rows = Vec::with_capacity(pass_units.len());
        let mut longest_row = 0;
        for row_source in pass_units {
            let example = &examples[row_source.example_index];
            let mut token_row = example.state_token_ids.clone();
            token_row
                .extend_from_slice(&example.question_rows[row_source.question_index].token_ids);
            longest_row = longest_row.max(token_row.len());
            token_rows.push(token_row);
        }
        let row_references: Vec<&[u32]> = token_rows.iter().map(Vec::as_slice).collect();
        let hidden_states = loaded_state
            .backbone
            .model
            .final_normalized_hidden_states_of_rows(
                &row_references,
                as_layer_recomputation(logit_inputs.layer_recomputation),
            )
            .map_err(|forward_error| MlxCError {
                operation: "build Kev's whole-model training loss",
                description: forward_error.to_string(),
            })?;
        let hidden_size = hidden_states.shape()[2];
        let flat_hidden_states = logit_inputs.context.reshape(
            &hidden_states,
            &[(token_rows.len() * longest_row) as i32, hidden_size],
        )?;
        let positions = build_readout_positions(
            examples,
            pass_units,
            longest_row,
            logit_inputs.widest_option_count,
        );
        pointer_head_logits(
            logit_inputs.context,
            logit_inputs.head_tensors,
            &flat_hidden_states,
            &positions,
            pass_units.len(),
            logit_inputs.widest_option_count,
        )
    }
}

fn build_readout_positions(
    examples: &[KevTrainingExample],
    pass_units: &[RowSource],
    longest_row: usize,
    widest_option_count: usize,
) -> ReadoutPositions {
    let mut positions = ReadoutPositions {
        decision_positions: Vec::with_capacity(pass_units.len()),
        option_positions: Vec::new(),
        option_rows: Vec::new(),
        padded_option_slots: Vec::with_capacity(pass_units.len() * widest_option_count),
    };
    let mut row_slots = Vec::with_capacity(pass_units.len());
    for (row_index, row_source) in pass_units.iter().enumerate() {
        let example = &examples[row_source.example_index];
        let question_row = &example.question_rows[row_source.question_index];
        let row_start = row_index * longest_row + example.state_token_ids.len();
        positions
            .decision_positions
            .push((row_start + question_row.decision_offset()) as i32);
        let mut slots = Vec::with_capacity(question_row.option_closing_offsets.len());
        for option_closing_offset in &question_row.option_closing_offsets {
            slots.push(positions.option_positions.len() as i32);
            positions
                .option_positions
                .push((row_start + option_closing_offset) as i32);
            positions.option_rows.push(row_index as i32);
        }
        row_slots.push(slots);
    }
    let padding_slot = positions.option_positions.len() as i32;
    for slots in row_slots {
        for slot_index in 0..widest_option_count {
            positions
                .padded_option_slots
                .push(slots.get(slot_index).copied().unwrap_or(padding_slot));
        }
    }
    positions
}

fn pointer_head_logits(
    context: &MlxBindingsContext,
    head_tensors: &BTreeMap<String, MlxArray>,
    flat_hidden_states: &MlxArray,
    positions: &ReadoutPositions,
    row_count: usize,
    widest_option_count: usize,
) -> Result<MlxArray, MlxCError> {
    let pointer_dimension = head_tensor(head_tensors, "q.bias")?.shape()[0];
    let decision_states = context.take_axis(
        flat_hidden_states,
        &index_array(context, &positions.decision_positions)?,
        0,
    )?;
    let option_states = context.take_axis(
        flat_hidden_states,
        &index_array(context, &positions.option_positions)?,
        0,
    )?;
    let queries = projected(context, head_tensors, "q", &decision_states)?;
    let keys = projected(context, head_tensors, "k", &option_states)?;
    let query_per_option =
        context.take_axis(&queries, &index_array(context, &positions.option_rows)?, 0)?;
    let option_scores = context.multiply_scalar(
        &context.sum_axis(&context.multiply(&keys, &query_per_option)?, 1, false)?,
        1.0 / (pointer_dimension as f32).sqrt(),
    )?;
    gather_scores_with_zero_padding_slot(
        context,
        &option_scores,
        &positions.padded_option_slots,
        row_count,
        widest_option_count,
    )
}

fn projected(
    context: &MlxBindingsContext,
    head_tensors: &BTreeMap<String, MlxArray>,
    projection: &str,
    states: &MlxArray,
) -> Result<MlxArray, MlxCError> {
    let weight = head_tensor(head_tensors, &format!("{projection}.weight"))?;
    let bias = head_tensor(head_tensors, &format!("{projection}.bias"))?;
    context.add(
        &context.matmul(states, &context.transpose_axes(weight, &[1, 0])?)?,
        bias,
    )
}

fn index_array(context: &MlxBindingsContext, indices: &[i32]) -> Result<MlxArray, MlxCError> {
    context.array_from_i32(indices, &[indices.len() as i32])
}

fn head_tensor<'tensors>(
    head_tensors: &'tensors BTreeMap<String, MlxArray>,
    tensor_name: &str,
) -> Result<&'tensors MlxArray, MlxCError> {
    head_tensors.get(tensor_name).ok_or_else(|| MlxCError {
        operation: "build Kev's pointer head",
        description: format!("the scorer has no tensor {tensor_name}"),
    })
}
