//! Today's GPU engine as the reference for the Neural Engine layers of issue
//! #2900: the production Qwen 3.5 model, loaded the way a decision model's
//! backbone is, run one decoder layer at a time from an empty state over the
//! coding fixture's first tokens.
//!
//! Each layer reads the GPU's own output of the layer before, so a Neural
//! Engine layer given the same input is measured alone, with no error carried
//! in from the layers below it.

use mlx_bridge::{MlxArray, MlxDtype};
use qwen35::{
    Qwen3_5ArtifactValidator, Qwen3_5TextModel, Qwen3_5Tokenizer, TextModelChunkingConfiguration,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use test_harness::test_run::TestRunContext;

const CODING_FIXTURE: &str =
    include_str!("../../../acceptance/tests/fixtures/synthetic_coding_fixture.txt");
/// Ample for a 2B model's weights and one layer's activations over a prompt.
const GPU_MEMORY_CEILING_BYTES: usize = 6 * 1024 * 1024 * 1024;
/// The validator's reply budget; the reference never generates.
const MAXIMUM_OUTPUT_TOKENS: u32 = 64;
const FULL_ATTENTION_KEY_VALUE_GROWTH_TOKENS: u32 = 256;

pub(crate) struct BonsaiGpuReference {
    model: Qwen3_5TextModel,
    tokenizer: Qwen3_5Tokenizer,
}

impl BonsaiGpuReference {
    /// Loads the model named by `model_directory` in the test-run configuration.
    pub(crate) fn load() -> Self {
        let model_directory = TestRunContext::current().required_model_directory();
        let validated_artifact = Qwen3_5ArtifactValidator::new()
            .validate(&model_directory, MAXIMUM_OUTPUT_TOKENS)
            .expect("the Bonsai 2B checkpoint passes production validation");
        let tokenizer = Qwen3_5Tokenizer::from_validated_artifact(&validated_artifact)
            .expect("the tokenizer loads");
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
            .materialize_and_keep_every_dense_layer()
            .expect("the model keeps every layer");
        Self { model, tokenizer }
    }

    /// The coding fixture's first `token_count` tokens.
    pub(crate) fn fixture_tokens(&self, token_count: usize) -> Vec<u32> {
        let mut fixture_tokens = self
            .tokenizer
            .encode_prompt(CODING_FIXTURE)
            .expect("the coding fixture encodes");
        assert!(
            fixture_tokens.len() >= token_count,
            "the coding fixture holds {} tokens, fewer than {token_count}",
            fixture_tokens.len()
        );
        fixture_tokens.truncate(token_count);
        fixture_tokens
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
        for layer_index in 0..=last_layer_index {
            hidden_states = self
                .model
                .empty_state_decoder_layer(&hidden_states, layer_index, token_count)
                .expect("the GPU layer runs");
            residual_streams.push(self.host_values(&hidden_states));
        }
        residual_streams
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
