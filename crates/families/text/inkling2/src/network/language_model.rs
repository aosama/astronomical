//! The loaded language model and its one forward.
//!
//! `forward_chunk` is the only way tokens pass through the model. A prompt
//! chunk and a reply token differ only in how many tokens they hand it and
//! in what the request already remembers, so the two cannot drift apart.

#[cfg(test)]
use std::path::Path;

use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::array_ops::forward_error;
use super::experts::{ExpertStore, InMemoryExperts};
use super::forward_pass::{ForwardPass, GraphEvaluation};
use super::layer::{ForwardContext, Layer};
use super::loop_messages::{LoopMessages, MessageBank};
use super::output_head::OutputHead;
use super::tensors::PackTensors;
use super::token_embedding::TokenEmbedding;
use super::weight_arrays::{WeightArrays, byte_count_of};
use crate::pack::PackDescription;
use crate::plan::ForwardPlan;
use crate::request_memory::Inkling2RequestMemory;

/// Where the pack keeps the language model's tensors, and beside it the
/// projection onto the vocabulary.
const LANGUAGE_MODEL_TENSORS: &str = "model.language_model";
const VOCABULARY_PROJECTION_TENSORS: &str = "lm_head";

pub(crate) struct LanguageModel {
    description: PackDescription,
    plan: ForwardPlan,
    token_embedding: TokenEmbedding,
    layers: Vec<Layer>,
    /// Present when the pack repeats a core.
    loop_messages: Option<LoopMessages>,
    output_head: OutputHead,
    experts: Box<dyn ExpertStore>,
}

impl LanguageModel {
    /// Opens the pack in `model_directory`. Weights stay lazy until the
    /// first forward reads them. Serving assembles from the description its
    /// artifact already read; tests open a synthetic pack whole.
    #[cfg(test)]
    pub(crate) fn load(
        runtime: &MlxRuntime,
        model_directory: &Path,
    ) -> Result<Self, MlxRuntimeError> {
        let description = PackDescription::read(model_directory)
            .map_err(|unservable| loading_error(unservable.to_string()))?;
        Self::assemble(description, &PackTensors::open(runtime, model_directory)?)
    }

    /// Builds every part from the pack's tensors.
    pub(crate) fn assemble(
        description: PackDescription,
        tensors: &PackTensors<'_>,
    ) -> Result<Self, MlxRuntimeError> {
        let model_tensors = tensors.scope(LANGUAGE_MODEL_TENSORS);
        let mut layer_tensors = Vec::with_capacity(description.layers.len());
        for layer_index in 0..description.layers.len() {
            layer_tensors.push(model_tensors.scope(&format!("layers.{layer_index}")));
        }
        let mut layers = Vec::with_capacity(description.layers.len());
        for (layer_index, layer_description) in description.layers.iter().enumerate() {
            layers.push(Layer::load(
                &layer_tensors[layer_index],
                layer_index,
                layer_description,
                &description,
            )?);
        }
        let loop_messages = match description.core {
            Some(_) => Some(LoopMessages::load(&model_tensors)?),
            None => None,
        };
        Ok(Self {
            plan: ForwardPlan::for_pack(&description),
            token_embedding: TokenEmbedding::load(&model_tensors, &description)?,
            layers,
            loop_messages,
            output_head: OutputHead::load(
                &model_tensors,
                &tensors.scope(VOCABULARY_PROJECTION_TENSORS),
                &description,
            )?,
            experts: Box::new(InMemoryExperts::load(&layer_tensors)?),
            description,
        })
    }

    pub(crate) fn description(&self) -> &PackDescription {
        &self.description
    }

    pub(super) fn plan(&self) -> &ForwardPlan {
        &self.plan
    }

    pub(super) fn layer(&self, layer_index: usize) -> Result<&Layer, MlxRuntimeError> {
        self.layers
            .get(layer_index)
            .ok_or_else(|| forward_error("the plan names a layer the pack does not have"))
    }

    /// The messages the pass before sends `core_layer`.
    pub(super) fn loop_messages_for(
        &self,
        runtime: &MlxRuntime,
        message_bank: Option<&MessageBank>,
        core_layer: usize,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let (Some(loop_messages), Some(message_bank)) = (&self.loop_messages, message_bank) else {
            return Err(forward_error("a layer run expects messages and none exist"));
        };
        loop_messages.messages_for(runtime, message_bank, core_layer)
    }

    /// How many experts each layer routes among.
    pub(crate) fn experts_per_layer(&self) -> u32 {
        match self.layers.first() {
            Some(layer) => u32::try_from(layer.expert_count()).unwrap_or(0),
            None => 0,
        }
    }

    /// The memory a new request starts with.
    pub(crate) fn empty_request_memory(
        &self,
        whole_context_growth_tokens: i32,
    ) -> Result<Inkling2RequestMemory, MlxRuntimeError> {
        Inkling2RequestMemory::empty(&self.plan, &self.description, whole_context_growth_tokens)
    }

    /// Token ids to normed embeddings, `[1, tokens, hidden]`.
    pub(crate) fn embed_tokens(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[i32],
    ) -> Result<MlxArray, MlxRuntimeError> {
        self.token_embedding
            .embed(runtime, token_ids, &self.description)
    }

    /// Runs the plan over the chunk and returns the model's output rows,
    /// `[1, tokens, hidden]`. The chunk's keys, values and convolution rows
    /// are appended to the request's memory.
    pub(crate) fn forward_chunk(
        &self,
        runtime: &MlxRuntime,
        embeddings: &MlxArray,
        request_memory: &mut Inkling2RequestMemory,
        graph_evaluation: GraphEvaluation,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, MlxRuntimeError> {
        if embeddings.shape() != [1, embeddings.shape()[1], self.description.hidden_size] {
            return Err(forward_error(
                "a chunk must be one sequence of hidden-size rows",
            ));
        }
        let mut forward_pass = ForwardPass {
            model: self,
            context: ForwardContext {
                runtime,
                description: &self.description,
                experts: self.experts.as_ref(),
                performance_attribution,
            },
            request_memory,
            graph_evaluation,
        };
        let final_stream = forward_pass.run(embeddings)?;
        self.output_head
            .final_rows(runtime, &final_stream, &self.description)
    }

    /// Scores of the vocabulary the model was trained to emit,
    /// `[1, tokens, scored_vocabulary]`, wide.
    pub(crate) fn scored_logits(
        &self,
        runtime: &MlxRuntime,
        final_rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        self.output_head
            .scored_logits(runtime, final_rows, &self.description)
    }

    /// The weights in groups small enough to read into memory one at a
    /// time: each layer's own, each layer's experts, then the rest.
    fn weight_groups(&self) -> Vec<Vec<&MlxArray>> {
        let mut weight_groups = Vec::with_capacity(2 * self.layers.len() + 1);
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let mut layer_arrays = Vec::new();
            layer.append_weight_arrays(&mut layer_arrays);
            weight_groups.push(layer_arrays);
            weight_groups.push(self.experts.held_arrays(layer_index));
        }
        let mut shared_arrays = Vec::new();
        self.token_embedding
            .append_weight_arrays(&mut shared_arrays);
        self.output_head.append_weight_arrays(&mut shared_arrays);
        if let Some(loop_messages) = &self.loop_messages {
            loop_messages.append_weight_arrays(&mut shared_arrays);
        }
        weight_groups.push(shared_arrays);
        weight_groups
    }

    /// Reads every held weight into memory, a group at a time, so the first
    /// request does not pay for it and a pack that cannot fit fails here.
    pub(crate) fn materialize(&self, runtime: &MlxRuntime) -> Result<(), MlxRuntimeError> {
        for weight_group in self.weight_groups() {
            runtime.evaluate_arrays(&weight_group)?;
        }
        Ok(())
    }

    /// The bytes of every weight the forward reads.
    pub(crate) fn payload_bytes(&self) -> u64 {
        let mut payload_bytes = 0_u64;
        for weight_group in self.weight_groups() {
            payload_bytes = payload_bytes.saturating_add(byte_count_of(&weight_group));
        }
        payload_bytes
    }

    /// The bytes of the routed experts alone.
    pub(crate) fn expert_payload_bytes(&self) -> u64 {
        self.experts.complete_payload_bytes()
    }
}

#[cfg(test)]
fn loading_error(description: String) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "load the Inkling 2 model",
        description,
    }
}
