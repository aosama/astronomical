//! Clef-specific whole-model training readout and joint-head micro-batch loss
//! hooks plugged into [`QwenWholeModelScorer`].

use decision_contract::decision_training_job::TrainingExample;
use decision_contract::head_tuning_file::HeadTuning;
use decision_contract::{DecisionFailure, DecisionQuestion, HeadInputRequest};
use mlx_bridge::{MlxArray, MlxBindingsContext, MlxCError};

use super::engine::{LoadedClefState, answer_every_question};
use super::head_layers::{ClefAttentionRoute, ClefHeadLayers};
use super::head_weights::ClefHeadWeights;
use super::joint_head::{ClefHeadInputs, SpanLayout};
use super::prompt::{ClefSequence, build_clef_sequence};
use crate::adapter_training::layer_recomputation::as_layer_recomputation;
use crate::adapter_training::whole_model_scorer::{
    MicroBatchLogitInputs, PlannedGradientUnit, QwenWholeModelSpec,
    gather_scores_with_zero_padding_slot, group_batch_positions_by_example,
    parse_training_example_questions,
};
use crate::decision_models::training::gpu_heads::clef_option_scores;
use crate::decision_models::training::gpu_math::{GpuMath, GpuTrainingError};
use crate::decision_models::training::question_selection::RowSource;

/// Measured backward-pass footprint per padded token on Clef 9B
/// (`cargo test-clef-whole-model-training-speed`): ~16 MB per token plus headroom.
const CLEF_TRAINING_BYTES_PER_PADDED_TOKEN: usize = 17_000_000;

pub struct ClefTrainingExample {
    example: TrainingExample,
    questions: Vec<DecisionQuestion>,
    sequence: ClefSequence,
}

#[derive(Clone)]
pub struct ClefPassExample {
    example_index: usize,
    question_indices: Vec<usize>,
}

pub struct ClefWholeModelSpec;

impl QwenWholeModelSpec for ClefWholeModelSpec {
    type LoadedState = LoadedClefState;
    type TokenizedExample = ClefTrainingExample;
    type TunedHead = ClefHeadWeights;
    type PassUnit = ClefPassExample;

    const TRAINING_BYTES_PER_PADDED_TOKEN: usize = CLEF_TRAINING_BYTES_PER_PADDED_TOKEN;

    fn tokenize_example(
        loaded_state: &LoadedClefState,
        example: &TrainingExample,
    ) -> Result<ClefTrainingExample, DecisionFailure> {
        let questions = parse_training_example_questions(&example.questions)?;
        let sequence = build_clef_sequence(&loaded_state.tokenizer, &example.state, &questions)?;
        Ok(ClefTrainingExample {
            example: example.clone(),
            questions,
            sequence,
        })
    }

    fn build_tuned_head(
        loaded_state: &LoadedClefState,
        head_tuning: &HeadTuning,
    ) -> Result<ClefHeadWeights, DecisionFailure> {
        loaded_state.head_weights.with_tuning(head_tuning)
    }

    fn served_example_question_logits(
        loaded_state: &LoadedClefState,
        example: &ClefTrainingExample,
        tuned_head: &ClefHeadWeights,
        question_indices: &[usize],
    ) -> Result<Vec<Vec<f32>>, DecisionFailure> {
        let (question_outcomes, _) = answer_every_question(
            loaded_state,
            tuned_head,
            &example.example.state,
            &example.questions,
            HeadInputRequest::Omit,
        )?;
        let mut selected_logits = Vec::with_capacity(question_indices.len());
        for question_index in question_indices {
            selected_logits.push(question_outcomes[*question_index].option_logits.clone());
        }
        Ok(selected_logits)
    }

    fn plan_gradient_units(
        examples: &[ClefTrainingExample],
        row_sources: &[RowSource],
        row_numbers: &[usize],
    ) -> Vec<PlannedGradientUnit<ClefPassExample>> {
        let example_groups = group_batch_positions_by_example(row_sources, row_numbers);
        let mut planned_units = Vec::with_capacity(example_groups.len());
        for (example_index, batch_positions) in example_groups {
            let sequence = &examples[example_index].sequence;
            let mut question_indices = Vec::with_capacity(batch_positions.len());
            let mut option_counts = Vec::with_capacity(batch_positions.len());
            for batch_position in &batch_positions {
                let question_index = row_sources[row_numbers[*batch_position]].question_index;
                question_indices.push(question_index);
                option_counts.push(sequence.questions[question_index].option_spans.len());
            }
            planned_units.push(PlannedGradientUnit {
                unit: ClefPassExample {
                    example_index,
                    question_indices,
                },
                sequence_length: sequence.token_ids.len(),
                text_index: example_index,
                batch_positions,
                option_counts,
            });
        }
        planned_units
    }

    fn padded_micro_batch_logits(
        loaded_state: &LoadedClefState,
        examples: &[ClefTrainingExample],
        pass_units: &[ClefPassExample],
        logit_inputs: &MicroBatchLogitInputs<'_>,
    ) -> Result<MlxArray, MlxCError> {
        let token_rows: Vec<&[u32]> = pass_units
            .iter()
            .map(|pass_unit| {
                examples[pass_unit.example_index]
                    .sequence
                    .token_ids
                    .as_slice()
            })
            .collect();
        let pass_hidden_states = loaded_state
            .backbone
            .model
            .final_normalized_hidden_states_of_rows(
                &token_rows,
                as_layer_recomputation(logit_inputs.layer_recomputation),
            )
            .map_err(|forward_error| {
                clef_loss_failure(DecisionFailure::fatal_execution(&forward_error.to_string()))
            })?;
        let hidden_size = pass_hidden_states.shape()[2];
        let mut example_logits = Vec::with_capacity(pass_units.len());
        for (row_index, pass_unit) in pass_units.iter().enumerate() {
            let sequence = &examples[pass_unit.example_index].sequence;
            let hidden_states = slice_example_hidden_states(
                logit_inputs.context,
                &pass_hidden_states,
                row_index,
                sequence.token_ids.len(),
                hidden_size,
            )?;
            let option_scores_in_scoring_order = scoring_order_scores(
                loaded_state,
                sequence,
                &hidden_states,
                logit_inputs.scorer_parameters,
            )?;
            example_logits.push(canonical_padded_logits(
                logit_inputs.context,
                sequence,
                &pass_unit.question_indices,
                &option_scores_in_scoring_order,
                logit_inputs.widest_option_count,
            )?);
        }
        let logit_references: Vec<&MlxArray> = example_logits.iter().collect();
        logit_inputs.context.concatenate_axis(&logit_references, 0)
    }
}

fn slice_example_hidden_states(
    context: &MlxBindingsContext,
    pass_hidden_states: &MlxArray,
    row_index: usize,
    sequence_token_count: usize,
    hidden_size: i32,
) -> Result<MlxArray, MlxCError> {
    let row_states = context.slice(
        pass_hidden_states,
        &[row_index as i32, 0, 0],
        &[
            row_index as i32 + 1,
            sequence_token_count as i32,
            hidden_size,
        ],
        &[1, 1, 1],
    )?;
    context.reshape(&row_states, &[sequence_token_count as i32, hidden_size])
}

fn scoring_order_scores(
    loaded_state: &LoadedClefState,
    sequence: &ClefSequence,
    hidden_states: &MlxArray,
    scorer_parameters: &[MlxArray],
) -> Result<MlxArray, MlxCError> {
    let runtime = loaded_state.backbone.model.runtime();
    let option_token_rows = loaded_state
        .backbone
        .model
        .output_embedding_rows(&SpanLayout::option_token_ids(sequence))
        .map_err(|read_error| {
            clef_loss_failure(DecisionFailure::fatal_execution(&read_error.to_string()))
        })?;
    let head_layers = ClefHeadLayers {
        runtime,
        weights: &loaded_state.head_weights,
        attention_head_count: loaded_state.head_settings.attention_head_count,
        attention_route: ClefAttentionRoute::PlainOperations,
    };
    let term_arrays = head_layers
        .option_term_arrays(
            &ClefHeadInputs {
                hidden_states,
                option_token_rows: &option_token_rows,
                sequence,
            },
            loaded_state.head_settings.routing_layer_count,
            loaded_state.head_settings.decoder_layer_count,
        )
        .map_err(clef_loss_failure)?;
    let residual_features = term_arrays
        .residual_features(runtime)
        .map_err(clef_loss_failure)?;
    clef_option_scores(
        GpuMath { runtime },
        scorer_parameters,
        (
            &residual_features,
            &term_arrays.lexical_prior,
            &term_arrays.cosine,
        ),
    )
    .map_err(clef_gpu_failure)
}

fn canonical_padded_logits(
    context: &MlxBindingsContext,
    sequence: &ClefSequence,
    question_indices: &[usize],
    scoring_order_scores: &MlxArray,
    widest_option_count: usize,
) -> Result<MlxArray, MlxCError> {
    let total_option_count = scoring_order_scores.shape()[0];
    let mut first_option_of_question = Vec::with_capacity(sequence.questions.len());
    let mut next_option = 0;
    for question_layout in &sequence.questions {
        first_option_of_question.push(next_option);
        next_option += question_layout.option_spans.len();
    }
    let mut gather_positions =
        vec![total_option_count; question_indices.len() * widest_option_count];
    for (row_index, question_index) in question_indices.iter().enumerate() {
        let question_text = &sequence.questions[*question_index].question_text;
        for (scoring_index, option_text) in question_text.options.iter().enumerate() {
            gather_positions[row_index * widest_option_count + option_text.canonical_index] =
                (first_option_of_question[*question_index] + scoring_index) as i32;
        }
    }
    gather_scores_with_zero_padding_slot(
        context,
        scoring_order_scores,
        &gather_positions,
        question_indices.len(),
        widest_option_count,
    )
}

fn clef_loss_failure(failure: DecisionFailure) -> MlxCError {
    MlxCError {
        operation: "build Clef's whole-model training loss",
        description: failure.to_string(),
    }
}

fn clef_gpu_failure(failure: GpuTrainingError) -> MlxCError {
    MlxCError {
        operation: "build Clef's whole-model training loss",
        description: failure.0,
    }
}
