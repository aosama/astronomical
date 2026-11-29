//! The loaded language model and its one forward.
//!
//! `forward_chunk` is the only way tokens pass through the model. A prompt
//! chunk, a reply token and a whole-sequence check differ only in how many
//! tokens they hand it and in what the request's decoder state already
//! holds, so the three cannot drift apart.

use std::path::Path;

use engine_core::AstroDecoderStateCacheLayout;
use inkling2_recognition::{InklingVisit, parsed_loop};
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use serde_json::Value;
use text_generation::RequestDecoderStateStack;

use crate::array_helpers::{float32, forward_error, softcap};
use crate::decoder_state_layout::{VisitStateShape, visit_decoder_state_layout};
use crate::layer_weights::LanguageModelWeights;
use crate::loop_forward::{LoopForward, VisitEvaluation};
use crate::text_configuration::InklingTextConfiguration;
use crate::visit_state::written_arrays_of_layer;
use crate::weight_loading::PackTensors;

/// What a forward may record beside its output.
#[derive(Default)]
pub struct ForwardObservations {
    /// The block sum entering each visit, in visit order, when requested.
    pub visit_inputs: Option<Vec<MlxArray>>,
}

pub struct Inkling2Model {
    configuration: InklingTextConfiguration,
    visits: Vec<InklingVisit>,
    weights: LanguageModelWeights,
    decoder_state_layout: AstroDecoderStateCacheLayout,
}

impl Inkling2Model {
    /// Opens the pack. Weights stay lazy until the first forward reads them.
    pub fn load(runtime: &MlxRuntime, model_directory: &Path) -> Result<Self, MlxRuntimeError> {
        let config = pack_config(model_directory)?;
        let configuration = InklingTextConfiguration::from_config(&config)
            .map_err(|refusal| loading_error(refusal.to_string()))?;
        let visits = parsed_loop(&config)
            .map_err(|_| loading_error("the pack is not a fixed Inkling 2 loop".to_owned()))?
            .visits;
        let decoder_state_layout =
            visit_decoder_state_layout(&visits, &VisitStateShape::of(&configuration))
                .map_err(|refusal| loading_error(refusal.to_string()))?;
        let weights =
            PackTensors::open(runtime, model_directory, &configuration)?.language_model()?;
        Ok(Self {
            configuration,
            visits,
            weights,
            decoder_state_layout,
        })
    }

    #[must_use]
    pub fn configuration(&self) -> &InklingTextConfiguration {
        &self.configuration
    }

    /// One `astro_decoder_state_cache` layer per visit.
    #[must_use]
    pub fn decoder_state_layout(&self) -> &AstroDecoderStateCacheLayout {
        &self.decoder_state_layout
    }

    /// Token ids to normed embeddings, `[1, tokens, hidden]`.
    pub fn embed_tokens(
        &self,
        runtime: &MlxRuntime,
        token_ids: &[i32],
    ) -> Result<MlxArray, MlxRuntimeError> {
        let token_count = i32::try_from(token_ids.len())
            .map_err(|_| forward_error("a chunk holds more tokens than MLX can index"))?;
        let token_id_array = runtime.array_from_i32(token_ids, &[token_count])?;
        let embedding = &self.weights.token_embedding;
        // Rows are taken along the first axis before unpacking: a flat take
        // would lose the row shape the affine groups are defined on.
        let embedded = runtime.dequantize_affine(
            &runtime.take_axis(&embedding.quantized_weights, &token_id_array, 0)?,
            &runtime.take_axis(&embedding.scales, &token_id_array, 0)?,
            &runtime.take_axis(&embedding.biases, &token_id_array, 0)?,
            embedding.group_size,
            embedding.bits,
        )?;
        let embedded =
            runtime.reshape(&embedded, &[1, token_count, self.configuration.hidden_size])?;
        Ok(runtime.rms_norm(
            &embedded,
            &self.weights.embedding_norm,
            self.configuration.rms_norm_epsilon,
        )?)
    }

    /// Runs every visit over the chunk and returns the final normed rows,
    /// `[1, tokens, hidden]`. The chunk's keys, values and convolution rows
    /// are appended to `decoder_state`.
    pub fn forward_chunk(
        &self,
        runtime: &MlxRuntime,
        embeddings: &MlxArray,
        decoder_state: &mut RequestDecoderStateStack,
        visit_evaluation: VisitEvaluation,
        observations: &mut ForwardObservations,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, MlxRuntimeError> {
        if embeddings.shape() != [1, embeddings.shape()[1], self.configuration.hidden_size] {
            return Err(forward_error(
                "a chunk must be one sequence of hidden-size rows",
            ));
        }
        if decoder_state.layer_count() != self.visits.len() {
            return Err(forward_error(
                "the decoder state does not hold one layer per visit",
            ));
        }
        let mut loop_forward = LoopForward {
            runtime,
            configuration: &self.configuration,
            weights: &self.weights,
            decoder_state,
            visit_evaluation,
            observations,
            performance_attribution,
        };
        loop_forward.run(&self.visits, embeddings)
    }

    /// Every array the request's visits hold. A caller that defers
    /// evaluation evaluates these with the rows it reads; the convolution
    /// rows are on no output's path and would otherwise stay lazy.
    pub fn decoder_state_arrays<'state>(
        &self,
        decoder_state: &'state RequestDecoderStateStack,
    ) -> Vec<&'state MlxArray> {
        let mut state_arrays = Vec::new();
        for layer_state in decoder_state.layers() {
            state_arrays.extend(written_arrays_of_layer(layer_state));
        }
        state_arrays
    }

    /// Scores of the vocabulary the model was trained to emit,
    /// `[1, tokens, scored_vocabulary]`, float32.
    pub fn scored_logits(
        &self,
        runtime: &MlxRuntime,
        final_rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let padded_logits = float32(
            runtime,
            &self.weights.output_head.project(runtime, final_rows)?,
        )?;
        let capped_logits = softcap(
            runtime,
            &padded_logits,
            self.configuration.final_logit_softcap,
        )?;
        // The embedding table is padded past the trained vocabulary; the
        // padding rows are never scored.
        let mut scored_stops = capped_logits.shape();
        let last_axis = scored_stops.len() - 1;
        scored_stops[last_axis] = self.configuration.scored_vocabulary_size;
        Ok(runtime.slice(
            &capped_logits,
            &vec![0; scored_stops.len()],
            &scored_stops,
            &vec![1; scored_stops.len()],
        )?)
    }
}

fn pack_config(model_directory: &Path) -> Result<Value, MlxRuntimeError> {
    let config_text = std::fs::read_to_string(model_directory.join("config.json"))
        .map_err(|_| loading_error("the pack has no config.json".to_owned()))?;
    serde_json::from_str(&config_text)
        .map_err(|_| loading_error("the pack's config.json is not JSON".to_owned()))
}

fn loading_error(description: String) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "load the Inkling 2 model",
        description,
    }
}
