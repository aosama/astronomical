//! Shared whole-model training scorer and micro-batch loss shell for Qwen3.5
//! decision families (Kev and Clef, issue #3377).
//!
//! Both families attach low-rank linear add-ons to every dense projection of
//! their `QwenDecisionBackbone`, differentiate through `DifferentiableGatedDelta`
//! with checkpointed layer recomputation on over-budget sequences, score
//! validation/parity batches through their exact serving readout path, and
//! reclaim the `mlx_buffer_cache` between passes. Each family supplies only its
//! example tokenization, head tuning, served example readout, and micro-batch
//! logit graph through [`QwenWholeModelSpec`].

use std::marker::PhantomData;
use std::rc::Rc;

use decision_contract::decision_training_job::TrainingExample;
use decision_contract::head_tuning_file::{HeadTuning, TunedTensor};
use decision_contract::{
    DecisionFailure, DecisionQuestion, OrderedJsonValue, parse_system_one_questions,
};
use decision_training::head_parameters::ParameterLayout;
use mlx_bridge::{MlxArray, MlxBindingsContext, MlxCError};

use crate::adapter_training::layer_recomputation::{CheckpointedDecoderLayers, PassRecomputation};
use crate::decision_models::adapter_training::loss_gradient::{TrainableLoss, loss_gradients};
use crate::decision_models::adapter_training::micro_batch_objective::{
    MicroBatchTargets, add_and_evaluate,
};
use crate::decision_models::adapter_training::mlx_buffer_cache_reclaim::reclaim_mlx_buffer_cache;
use crate::decision_models::adapter_training::whole_model_layout::{
    ADAPTER_RANK, TrainedPartArrays, WholeModelLayout,
};
use crate::decision_models::forward_pass_planning::{
    plan_forward_passes, recomputation_threshold_tokens, training_tokens_per_pass,
};
use crate::decision_models::training::gpu_math::{GpuMath, GpuResult, GpuTrainingError};
use crate::decision_models::training::question_batch::QuestionBatch;
use crate::decision_models::training::question_selection::RowSource;
use crate::decision_models::training::row_objective::RowTargets;
use crate::decision_models::training::trainable_scorer::TrainableScorer;
use crate::decision_models::training::training_session::WholeModelScorer;
use crate::qwen_backbone::{
    HoldsDecisionBackbone, QwenDecisionBackbone, backbone_memory_limit_bytes,
};
use crate::{DifferentiableGatedDelta, Qwen3_5LayerAdditions};

/// Read-only graph inputs passed to [`QwenWholeModelSpec::padded_micro_batch_logits`].
pub struct MicroBatchLogitInputs<'pass> {
    pub context: &'pass MlxBindingsContext,
    pub head_tensors: &'pass std::collections::BTreeMap<String, MlxArray>,
    pub scorer_parameters: &'pass [MlxArray],
    pub layer_recomputation: Option<&'pass Rc<CheckpointedDecoderLayers>>,
    pub widest_option_count: usize,
}
/// One forward-pass unit planned for a gradient step: an example group in Clef,
/// or a single state-plus-question sequence in Kev.
pub struct PlannedGradientUnit<Unit> {
    pub unit: Unit,
    pub sequence_length: usize,
    pub text_index: usize,
    pub batch_positions: Vec<usize>,
    pub option_counts: Vec<usize>,
}

/// What a Qwen3.5-backed decision family supplies to [`QwenWholeModelScorer`].
pub trait QwenWholeModelSpec: 'static {
    type LoadedState: HoldsDecisionBackbone + 'static;
    type TokenizedExample: 'static;
    type TunedHead;
    type PassUnit: Clone + 'static;

    /// Measured backward-pass activation footprint per padded token, used to
    /// size micro-batch passes and layer-recomputation thresholds.
    const TRAINING_BYTES_PER_PADDED_TOKEN: usize;

    fn tokenize_example(
        loaded_state: &Self::LoadedState,
        example: &TrainingExample,
    ) -> Result<Self::TokenizedExample, DecisionFailure>;

    fn build_tuned_head(
        loaded_state: &Self::LoadedState,
        head_tuning: &HeadTuning,
    ) -> Result<Self::TunedHead, DecisionFailure>;

    /// Served canonical `option_logits` for each requested `question_index` of
    /// `example`, called while the current backbone add-ons are in force.
    fn served_example_question_logits(
        loaded_state: &Self::LoadedState,
        example: &Self::TokenizedExample,
        tuned_head: &Self::TunedHead,
        question_indices: &[usize],
    ) -> Result<Vec<Vec<f32>>, DecisionFailure>;

    fn plan_gradient_units(
        examples: &[Self::TokenizedExample],
        row_sources: &[RowSource],
        row_numbers: &[usize],
    ) -> Vec<PlannedGradientUnit<Self::PassUnit>>;

    fn padded_micro_batch_logits(
        loaded_state: &Self::LoadedState,
        examples: &[Self::TokenizedExample],
        pass_units: &[Self::PassUnit],
        logit_inputs: &MicroBatchLogitInputs<'_>,
    ) -> Result<MlxArray, MlxCError>;
}

/// Concrete `HoldsDecisionBackbone` wrapper so `Rc<SharedBackboneHolder<State>>`
/// coerces to `Rc<dyn HoldsDecisionBackbone>` on stable Rust for any associated
/// `Spec::LoadedState`.
struct SharedBackboneHolder<State>(Rc<State>);

impl<State: HoldsDecisionBackbone> HoldsDecisionBackbone for SharedBackboneHolder<State> {
    fn decision_backbone(&self) -> &QwenDecisionBackbone {
        self.0.decision_backbone()
    }

    fn decision_backbone_mut(&mut self) -> &mut QwenDecisionBackbone {
        Rc::get_mut(&mut self.0)
            .expect("shared backbone holder during layer recomputation is read-only")
            .decision_backbone_mut()
    }
}

pub struct QwenWholeModelScorer<Spec: QwenWholeModelSpec> {
    loaded_state: Rc<Spec::LoadedState>,
    examples: Rc<Vec<Spec::TokenizedExample>>,
    row_sources: Vec<RowSource>,
    layout: Rc<WholeModelLayout>,
    differentiable_recurrence: Rc<DifferentiableGatedDelta>,
    tokens_per_pass: usize,
    pass_recomputation: PassRecomputation,
    family_marker: PhantomData<Spec>,
}

impl<Spec: QwenWholeModelSpec> QwenWholeModelScorer<Spec> {
    pub fn for_rows(
        loaded_state: &Rc<Spec::LoadedState>,
        examples: &[TrainingExample],
        row_sources: &[RowSource],
        scorer_layout: &ParameterLayout,
    ) -> Result<WholeModelScorer, DecisionFailure> {
        let backbone = loaded_state.decision_backbone();
        if backbone.has_add_ons {
            return Err(DecisionFailure::invalid_request(
                "this model was already trained as a whole; train the original model instead",
            ));
        }
        let targets_by_layer =
            backbone
                .model
                .adapter_targets_by_layer()
                .map_err(|target_error| {
                    DecisionFailure::invalid_request(&format!(
                        "this model cannot train its whole model: {target_error}"
                    ))
                })?;
        let backbone_holder: Rc<dyn HoldsDecisionBackbone> =
            Rc::new(SharedBackboneHolder(Rc::clone(loaded_state)));
        let memory_limit_bytes = backbone_memory_limit_bytes(backbone)?;
        let pass_recomputation = PassRecomputation::new(
            backbone_holder,
            &targets_by_layer,
            recomputation_threshold_tokens(
                memory_limit_bytes,
                Spec::TRAINING_BYTES_PER_PADDED_TOKEN,
            ),
        );
        let layout = Rc::new(WholeModelLayout {
            scorer_layout: scorer_layout.clone(),
            adapter_targets: targets_by_layer.into_iter().flatten().collect(),
            adapter_rank: ADAPTER_RANK,
        });
        let tokenized_examples = tokenize_all_examples::<Spec>(loaded_state, examples)?;
        let differentiable_recurrence = backbone.trainable_recurrence()?;
        let scorer = Self {
            pass_recomputation,
            loaded_state: Rc::clone(loaded_state),
            examples: Rc::new(tokenized_examples),
            row_sources: row_sources.to_vec(),
            layout: Rc::clone(&layout),
            differentiable_recurrence: Rc::new(differentiable_recurrence),
            tokens_per_pass: training_tokens_per_pass(
                memory_limit_bytes,
                Spec::TRAINING_BYTES_PER_PADDED_TOKEN,
            ),
            family_marker: PhantomData,
        };
        Ok(WholeModelScorer {
            scorer: Box::new(scorer),
            layout,
        })
    }

    fn served_scores(
        &self,
        math: GpuMath<'_>,
        row_numbers: &[usize],
        tuned_head: &Spec::TunedHead,
    ) -> GpuResult<Vec<f32>> {
        let mut scores_by_position = vec![Vec::new(); row_numbers.len()];
        for (example_index, batch_positions) in
            group_batch_positions_by_example(&self.row_sources, row_numbers)
        {
            let mut question_indices = Vec::with_capacity(batch_positions.len());
            for batch_position in &batch_positions {
                question_indices
                    .push(self.row_sources[row_numbers[*batch_position]].question_index);
            }
            let question_logits = Spec::served_example_question_logits(
                &self.loaded_state,
                &self.examples[example_index],
                tuned_head,
                &question_indices,
            )
            .map_err(decision_to_gpu_training_error)?;
            for (batch_position, option_logits) in batch_positions.into_iter().zip(question_logits)
            {
                scores_by_position[batch_position] = option_logits;
            }
            reclaim_mlx_buffer_cache(math)?;
        }
        Ok(scores_by_position.concat())
    }
}

fn tokenize_all_examples<Spec: QwenWholeModelSpec>(
    loaded_state: &Spec::LoadedState,
    examples: &[TrainingExample],
) -> Result<Vec<Spec::TokenizedExample>, DecisionFailure> {
    let mut tokenized_examples = Vec::with_capacity(examples.len());
    for example in examples {
        tokenized_examples.push(Spec::tokenize_example(loaded_state, example)?);
    }
    Ok(tokenized_examples)
}

impl<Spec: QwenWholeModelSpec> TrainableScorer for QwenWholeModelScorer<Spec> {
    fn option_scores(
        &self,
        math: GpuMath<'_>,
        parameters: &[MlxArray],
        question_batch: &QuestionBatch,
    ) -> GpuResult<MlxArray> {
        let head_tuning = download_head_tuning(&self.layout.scorer_layout, math, parameters)?;
        let tuned_head = Spec::build_tuned_head(&self.loaded_state, &head_tuning)
            .map_err(decision_to_gpu_training_error)?;
        let trained_parts = self.layout.trained_parts(parameters)?;
        let model = &self.loaded_state.decision_backbone().model;
        model.set_layer_additions(Some(Rc::new(Qwen3_5LayerAdditions {
            adapters: trained_parts.adapters,
            differentiable_recurrence: None,
        })));
        let served_scores = self.served_scores(
            math,
            &question_batch.dataset_question_row_numbers,
            &tuned_head,
        );
        // Always clear training add-ons before returning so subsequent serving
        // requests never observe leftover adapter state.
        model.set_layer_additions(None);
        let flat_scores = served_scores?;
        math.upload(&flat_scores, &[flat_scores.len()])
    }

    fn parameter_gradients(
        &self,
        math: GpuMath<'_>,
        parameters: &[MlxArray],
        question_batch: &QuestionBatch,
        row_targets: &RowTargets,
    ) -> GpuResult<Vec<MlxArray>> {
        let row_numbers = &question_batch.dataset_question_row_numbers;
        let planned_units =
            Spec::plan_gradient_units(&self.examples, &self.row_sources, row_numbers);
        let sequence_lengths: Vec<usize> = planned_units
            .iter()
            .map(|planned_unit| planned_unit.sequence_length)
            .collect();
        let text_indices: Vec<usize> = planned_units
            .iter()
            .map(|planned_unit| planned_unit.text_index)
            .collect();
        let mut summed_gradients = Vec::with_capacity(parameters.len());
        for pass_unit_indices in plan_forward_passes(&sequence_lengths, self.tokens_per_pass) {
            let layer_recomputation = self.pass_recomputation.for_pass(
                &pass_unit_indices,
                &sequence_lengths,
                &text_indices,
            );
            let micro_batch_loss = self.build_micro_batch_loss(
                math,
                row_targets,
                &planned_units,
                &pass_unit_indices,
                layer_recomputation,
            )?;
            let differentiated = loss_gradients(micro_batch_loss, parameters)?;
            add_and_evaluate(
                math.runtime,
                &mut summed_gradients,
                differentiated.gradients,
            )?;
            reclaim_mlx_buffer_cache(math)?;
        }
        Ok(summed_gradients)
    }

    fn recomputed_text_count(&self) -> usize {
        self.pass_recomputation.recomputed_text_count()
    }
}

impl<Spec: QwenWholeModelSpec> QwenWholeModelScorer<Spec> {
    fn build_micro_batch_loss(
        &self,
        math: GpuMath<'_>,
        row_targets: &RowTargets,
        planned_units: &[PlannedGradientUnit<Spec::PassUnit>],
        pass_unit_indices: &[usize],
        layer_recomputation: Option<Rc<CheckpointedDecoderLayers>>,
    ) -> GpuResult<QwenMicroBatchLoss<Spec>> {
        let mut pass_units = Vec::with_capacity(pass_unit_indices.len());
        let mut pass_positions = Vec::new();
        let mut option_counts = Vec::new();
        for unit_index in pass_unit_indices {
            let planned_unit = &planned_units[*unit_index];
            pass_units.push(planned_unit.unit.clone());
            pass_positions.extend_from_slice(&planned_unit.batch_positions);
            option_counts.extend_from_slice(&planned_unit.option_counts);
        }
        Ok(QwenMicroBatchLoss {
            loaded_state: Rc::clone(&self.loaded_state),
            examples: Rc::clone(&self.examples),
            pass_units,
            layout: Rc::clone(&self.layout),
            differentiable_recurrence: Rc::clone(&self.differentiable_recurrence),
            layer_recomputation,
            targets: MicroBatchTargets::take(
                math.runtime,
                row_targets,
                &pass_positions,
                &option_counts,
            )?,
            family_marker: PhantomData,
        })
    }
}

struct QwenMicroBatchLoss<Spec: QwenWholeModelSpec> {
    loaded_state: Rc<Spec::LoadedState>,
    examples: Rc<Vec<Spec::TokenizedExample>>,
    pass_units: Vec<Spec::PassUnit>,
    layout: Rc<WholeModelLayout>,
    differentiable_recurrence: Rc<DifferentiableGatedDelta>,
    layer_recomputation: Option<Rc<CheckpointedDecoderLayers>>,
    targets: MicroBatchTargets,
    family_marker: PhantomData<Spec>,
}

impl<Spec: QwenWholeModelSpec> TrainableLoss for QwenMicroBatchLoss<Spec> {
    fn build_loss(
        &self,
        context: &MlxBindingsContext,
        trainable_arrays: &[MlxArray],
    ) -> Result<MlxArray, MlxCError> {
        let TrainedPartArrays {
            tuned_tensors,
            adapters,
        } = self.layout.trained_parts(trainable_arrays)?;
        let scorer_count = self.layout.scorer_layout.tensors.len();
        let model = &self.loaded_state.decision_backbone().model;
        model.set_layer_additions(Some(Rc::new(Qwen3_5LayerAdditions {
            adapters,
            differentiable_recurrence: Some(Rc::clone(&self.differentiable_recurrence)),
        })));
        let logit_inputs = MicroBatchLogitInputs {
            context,
            head_tensors: &tuned_tensors,
            scorer_parameters: &trainable_arrays[..scorer_count],
            layer_recomputation: self.layer_recomputation.as_ref(),
            widest_option_count: self.targets.widest_option_count(),
        };
        let logits_result = Spec::padded_micro_batch_logits(
            &self.loaded_state,
            &self.examples,
            &self.pass_units,
            &logit_inputs,
        );
        model.set_layer_additions(None);
        self.targets
            .weighted_cross_entropy(context, &logits_result?)
    }
}

/// Groups batch positions `[0..row_numbers.len())` by their owning
/// `example_index` in first-seen order.
pub fn group_batch_positions_by_example(
    row_sources: &[RowSource],
    row_numbers: &[usize],
) -> Vec<(usize, Vec<usize>)> {
    let mut example_positions: Vec<(usize, Vec<usize>)> = Vec::new();
    for (batch_position, row_number) in row_numbers.iter().enumerate() {
        let example_index = row_sources[*row_number].example_index;
        match example_positions
            .iter_mut()
            .find(|(grouped_example, _)| *grouped_example == example_index)
        {
            Some((_, positions)) => positions.push(batch_position),
            None => example_positions.push((example_index, vec![batch_position])),
        }
    }
    example_positions
}

/// Downloads the current GPU scorer parameters into a CPU [`HeadTuning`] record
/// so serving's head can evaluate parity/validation batches with the exact
/// weights under training.
pub fn download_head_tuning(
    scorer_layout: &ParameterLayout,
    math: GpuMath<'_>,
    parameters: &[MlxArray],
) -> GpuResult<HeadTuning> {
    let mut tuned_tensors = Vec::with_capacity(scorer_layout.tensors.len());
    for (parameter_tensor, parameter) in scorer_layout.tensors.iter().zip(parameters) {
        tuned_tensors.push(TunedTensor {
            name: parameter_tensor.name.clone(),
            shape: parameter_tensor.shape.clone(),
            values: math.download(parameter)?,
        });
    }
    Ok(HeadTuning {
        tensors: tuned_tensors,
    })
}

/// Appends a trailing `0.0` padding slot to `flat_option_scores` (`[options]`)
/// and gathers `[row_count, widest_option_count]` padded option logits from
/// `gather_positions`.
pub fn gather_scores_with_zero_padding_slot(
    context: &MlxBindingsContext,
    flat_option_scores: &MlxArray,
    gather_positions: &[i32],
    row_count: usize,
    widest_option_count: usize,
) -> Result<MlxArray, MlxCError> {
    let zero_slot = context.zeros(&[1], flat_option_scores.dtype())?;
    let scores_with_zero_slot = context.concatenate_axis(&[flat_option_scores, &zero_slot], 0)?;
    let slot_indices = context.array_from_i32(
        gather_positions,
        &[row_count as i32, widest_option_count as i32],
    )?;
    context.take_axis(&scores_with_zero_slot, &slot_indices, 0)
}

pub fn parse_training_example_questions(
    raw_questions: &OrderedJsonValue,
) -> Result<Vec<DecisionQuestion>, DecisionFailure> {
    parse_system_one_questions(raw_questions)
        .map_err(|question_error| DecisionFailure::invalid_request(&question_error.to_string()))
}

pub fn decision_to_gpu_training_error(failure: DecisionFailure) -> GpuTrainingError {
    GpuTrainingError(failure.to_string())
}
