//! Today's GPU engine as the reference for the Neural Engine layers of issue
//! #2900: the production Qwen 3.5 model, loaded the way a decision model's
//! backbone is, run one decoder layer at a time from an empty state over the
//! coding fixture's first tokens.
//!
//! Each layer reads the GPU's own output of the layer before, so a Neural
//! Engine layer given the same input is measured alone, with no error carried
//! in from the layers below it.

use std::time::Instant;

use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use neural_engine::decoder_run::token_sampling::most_likely_token;
use qwen4_hybrid::qwen3_5_text::model::RequestDecoderStateStack;
use qwen4_hybrid::{Qwen3_5ArtifactValidator, Qwen3_5TextModel, TextModelChunkingConfiguration};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use test_harness::test_run::TestRunContext;
use text_generation::ProcessedImage;

use super::bonsai_layer_programs::LAYER_COUNT;
use super::bonsai_tokenizer::{BonsaiTokenizer, MAXIMUM_OUTPUT_TOKENS};

/// Ample for 2B, 4B, and 9B Bonsai weights plus one prompt step's activations.
const GPU_MEMORY_CEILING_BYTES: usize = 10 * 1024 * 1024 * 1024;
const FULL_ATTENTION_KEY_VALUE_GROWTH_TOKENS: u32 = 256;

/// What the GPU engine did with a prompt and a reply it was handed.
pub(crate) struct GpuReplyReference {
    /// The logits after the prompt's last token, over the whole lexicon.
    pub(crate) prompt_end_logits: Vec<f32>,
    /// The token the GPU finds most likely after the prompt, then after each
    /// reply token it was handed.
    pub(crate) most_likely_tokens: Vec<u32>,
    /// One timed read of the prompt, after one untimed read.
    pub(crate) prompt_seconds: f64,
    /// Each reply token's forward, in order.
    pub(crate) reply_token_seconds: Vec<f64>,
}

pub(crate) struct BonsaiGpuReference {
    model: Qwen3_5TextModel,
    tokenizer: BonsaiTokenizer,
}

impl BonsaiGpuReference {
    /// Loads the model named by `model_directory` in the test-run configuration.
    pub(crate) fn load() -> Self {
        let model_directory = TestRunContext::current().required_model_directory();
        let validated_artifact = Qwen3_5ArtifactValidator::new()
            .validate(&model_directory, MAXIMUM_OUTPUT_TOKENS)
            .expect("the Bonsai 2B checkpoint passes production validation");
        let tokenizer = BonsaiTokenizer::from_validated_artifact(&validated_artifact);
        let chunking =
            TextModelChunkingConfiguration::new(FULL_ATTENTION_KEY_VALUE_GROWTH_TOKENS, 0, 3)
                .expect("the standard chunking is valid");
        let memory_limits =
            MlxMemoryLimits::new(GPU_MEMORY_CEILING_BYTES, GPU_MEMORY_CEILING_BYTES)
                .expect("the memory limits are valid");
        let runtime = MlxRuntime::initialize(memory_limits).expect("the MLX runtime starts");
        let model = Qwen3_5TextModel::load(runtime, validated_artifact, &model_directory, chunking)
            .expect("the model loads on the GPU");
        model
            .materialize_target_weights_with(
                qwen4_hybrid::qwen3_5_core::model_math::weights::DecoderLayerResidency::BoundWeights,
            )
            .expect("the model keeps every layer");
        Self { model, tokenizer }
    }

    /// The coding fixture's first `token_count` tokens.
    pub(crate) fn fixture_tokens(&self, token_count: usize) -> Vec<u32> {
        self.tokenizer.fixture_tokens(token_count)
    }

    /// The residual stream before layer 0 and after each layer through
    /// `last_layer_index`, each channel-major `[hidden][tokens]` f32 as the
    /// Neural Engine programs take it.
    pub(crate) fn residual_streams(
        &self,
        tokens: &[u32],
        last_layer_index: usize,
    ) -> Vec<Vec<f32>> {
        let token_count = tokens.len() as i32;
        let token_indices = self
            .model
            .token_indices_without_validation(tokens)
            .expect("the tokens fit the model's index type");
        let mut hidden_states = self
            .model
            .context_free_token_meanings(&token_indices)
            .expect("the embedding lookup runs");
        let mut residual_streams = vec![self.host_values(&hidden_states)];
        let mut decoder_state = RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
            self.model.astro_decoder_state_cache_layout(),
            FULL_ATTENTION_KEY_VALUE_GROWTH_TOKENS as i32,
        )
        .expect("the decoder state allocates");
        let mut attribution = model_primitives::PerformanceAttribution::disabled();
        for layer_index in 0..=last_layer_index {
            let layer_weights = self
                .model
                .forward_layer_weights(layer_index)
                .expect("layer weights load");
            let layer_state = decoder_state
                .layer_mut(layer_index)
                .expect("layer state exists");
            hidden_states = self
                .model
                .forward_decoder_layer(
                    &hidden_states,
                    token_count,
                    0,
                    layer_index,
                    layer_weights.decoder_layer_weights(),
                    layer_state,
                    None,
                    None,
                    qwen4_hybrid::Qwen3_5MoEPagedExecutionMode::ProductionDefault,
                    None,
                    &mut attribution,
                )
                .expect("the GPU layer runs");
            residual_streams.push(self.host_values(&hidden_states));
        }
        residual_streams
    }

    /// Reads `prompt_tokens` and then `reply_tokens` one at a time on the
    /// GPU, as the serving engine's forward does, and times both. The prompt
    /// is read once untimed first, so the timed read is a warm one.
    pub(crate) fn reply_reference(
        &self,
        prompt_tokens: &[u32],
        reply_tokens: &[u32],
    ) -> GpuReplyReference {
        self.read_prompt(prompt_tokens);
        let prompt_started_at = Instant::now();
        let (mut decoder_state, prompt_logits) = self.read_prompt(prompt_tokens);
        let prompt_seconds = prompt_started_at.elapsed().as_secs_f64();
        let prompt_end_logits = self.host_logits(&prompt_logits);
        let mut most_likely_tokens = vec![most_likely(&prompt_end_logits)];
        let mut reply_token_seconds = Vec::with_capacity(reply_tokens.len());
        for (reply_index, reply_token) in reply_tokens.iter().enumerate() {
            let token_started_at = Instant::now();
            let token_logits = self
                .model
                .forward_chunk(
                    &[*reply_token],
                    (prompt_tokens.len() + reply_index) as u32,
                    &mut decoder_state,
                )
                .expect("the GPU reads a reply token");
            reply_token_seconds.push(token_started_at.elapsed().as_secs_f64());
            most_likely_tokens.push(most_likely(&self.host_logits(&token_logits)));
        }
        GpuReplyReference {
            prompt_end_logits,
            most_likely_tokens,
            prompt_seconds,
            reply_token_seconds,
        }
    }

    /// One forward over the whole prompt from an empty state.
    fn read_prompt(&self, prompt_tokens: &[u32]) -> (RequestDecoderStateStack, MlxArray) {
        let mut decoder_state = RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
            self.model.astro_decoder_state_cache_layout(),
            FULL_ATTENTION_KEY_VALUE_GROWTH_TOKENS as i32,
        )
        .expect("the decoder state allocates");
        let prompt_logits = self
            .model
            .forward_chunk(prompt_tokens, 0, &mut decoder_state)
            .expect("the GPU reads the prompt");
        (decoder_state, prompt_logits)
    }

    /// The last position's logits as f32 on the host.
    fn host_logits(&self, logits: &MlxArray) -> Vec<f32> {
        let host_logits = self
            .model
            .runtime()
            .astype(logits, MlxDtype::Float32)
            .expect("the logits convert to f32")
            .to_vec_f32()
            .expect("the logits read back");
        let lexicon_token_count = *logits.shape().last().expect("logits have a shape") as usize;
        host_logits[host_logits.len() - lexicon_token_count..].to_vec()
    }

    /// The last layer's output for `tokens` read from an empty state,
    /// channel-major `[hidden][tokens]`, and the GPU's logits for every one
    /// of them, token-major `[tokens][lexicon]`: the reference for the
    /// output head, which is given the same hidden states.
    pub(crate) fn final_streams_and_logits(&self, tokens: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let token_count = tokens.len() as i32;
        let token_indices = self
            .model
            .token_indices_without_validation(tokens)
            .expect("the tokens fit the model's index type");
        let mut hidden_states = self
            .model
            .context_free_token_meanings(&token_indices)
            .expect("the embedding lookup runs");
        let mut decoder_state = RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
            self.model.astro_decoder_state_cache_layout(),
            FULL_ATTENTION_KEY_VALUE_GROWTH_TOKENS as i32,
        )
        .expect("the decoder state allocates");
        let mut attribution = model_primitives::PerformanceAttribution::disabled();
        for layer_index in 0..LAYER_COUNT {
            let layer_weights = self
                .model
                .forward_layer_weights(layer_index)
                .expect("layer weights load");
            let layer_state = decoder_state
                .layer_mut(layer_index)
                .expect("layer state exists");
            hidden_states = self
                .model
                .forward_decoder_layer(
                    &hidden_states,
                    token_count,
                    0,
                    layer_index,
                    layer_weights.decoder_layer_weights(),
                    layer_state,
                    None,
                    None,
                    qwen4_hybrid::Qwen3_5MoEPagedExecutionMode::ProductionDefault,
                    None,
                    &mut attribution,
                )
                .expect("the GPU layer runs");
        }
        let logits = self
            .model
            .all_position_vocabulary_logits(&hidden_states)
            .expect("the GPU head runs");
        let host_logits = self
            .model
            .runtime()
            .astype(&logits, MlxDtype::Float32)
            .expect("the logits convert to f32")
            .to_vec_f32()
            .expect("the logits read back");
        (self.host_values(&hidden_states), host_logits)
    }

    /// Runs the GPU Qwen3.5 vision tower on `processed_image`, returning
    /// row-major `[merged_patches][2048]` f32 embeddings and elapsed seconds.
    pub(crate) fn vision_embeddings(&self, processed_image: &ProcessedImage) -> (Vec<f32>, f64) {
        let vision = self
            .model
            .vision_model()
            .expect("the Bonsai 2B checkpoint includes a vision tower");
        let graphs =
            MlxCompiledElementwiseGraphs::new().expect("compiled elementwise graphs initialize");
        let started = Instant::now();
        let embeddings = vision
            .encode_single_image(self.model.runtime(), &graphs, processed_image, None)
            .expect("the GPU vision tower runs");
        let values = self
            .model
            .runtime()
            .astype(&embeddings, MlxDtype::Float32)
            .expect("vision embeddings convert to f32")
            .to_vec_f32()
            .expect("vision embeddings read back");
        (values, started.elapsed().as_secs_f64())
    }

    /// `[1, tokens, hidden]` hidden states as channel-major f32 on the host,
    /// whatever type the GPU kept.
    fn host_values(&self, hidden_states: &MlxArray) -> Vec<f32> {
        let token_major = self
            .model
            .runtime()
            .astype(hidden_states, MlxDtype::Float32)
            .expect("the hidden states convert to f32")
            .to_vec_f32()
            .expect("the hidden states read back");
        let hidden_channels = self.model.hidden_size() as usize;
        let token_count = token_major.len() / hidden_channels;
        let mut channel_major = vec![0.0_f32; token_major.len()];
        for (token_index, token_row) in token_major.chunks_exact(hidden_channels).enumerate() {
            for (channel_index, channel_value) in token_row.iter().enumerate() {
                channel_major[channel_index * token_count + token_index] = *channel_value;
            }
        }
        channel_major
    }
}

fn most_likely(logits: &[f32]) -> u32 {
    most_likely_token(logits).expect("the GPU's logits are finite")
}
