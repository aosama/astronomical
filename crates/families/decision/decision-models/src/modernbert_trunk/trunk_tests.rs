//! Contracts for the batched trunk on a small synthetic ModernBERT.
//!
//! The model is four layers of width 64 with a local window of 8, so a
//! sequence of a dozen tokens already crosses both the global and the local
//! layers and the window mask. Its weights are drawn from the Romeo and Juliet
//! fixture, quantized on the graphics processor and written to a temporary
//! safetensors file, which is then loaded exactly as a real artifact is.
//!
//! The central contract is that batching is invisible: a row of a padded
//! batch gets the hidden states it gets when it is encoded alone.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxSafetensors};
use serial_test::file_serial;

use super::{ModernBertTrunk, ModernBertTrunkError};
use crate::modernbert_trunk::configuration::ModernBertConfiguration;
use crate::modernbert_trunk::token_batch::PaddedTokenBatch;
use crate::modernbert_trunk::weight_layout::{ModernBertWeightLayout, TokenEmbeddingStorage};
use model_primitives::synthetic_weights_test_support::{
    SYNTHETIC_QUANTIZATION_BITS, SYNTHETIC_QUANTIZATION_GROUP_SIZE, SyntheticWeights,
    initialize_test_runtime, largest_difference, load_synthetic_weights,
};

const HIDDEN_SIZE: i32 = 64;
const INTERMEDIATE_SIZE: i32 = 64;
const VOCABULARY_SIZE: i32 = 96;
const LAYER_COUNT: u32 = 4;
const PAD_TOKEN_ID: u32 = 0;
const TENSOR_PREFIX: &str = "encoder";
/// Padding changes which additions the fused attention performs, so a padded
/// row matches its unpadded self to rounding, not bit for bit.
const HIDDEN_STATE_TOLERANCE: f32 = 1e-4;

fn synthetic_configuration() -> ModernBertConfiguration {
    ModernBertConfiguration::from_config_value(&serde_json::json!({
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": LAYER_COUNT,
        "num_attention_heads": 2,
        "max_position_embeddings": 512,
        "local_attention": 8,
        "global_attn_every_n_layers": 3,
        "rope_parameters": {
            "full_attention": { "rope_theta": 160_000.0 },
            "sliding_attention": { "rope_theta": 10_000.0 },
        },
        "layer_norm_eps": 1e-5,
        "pad_token_id": PAD_TOKEN_ID,
        "cls_token_id": 1,
        "sep_token_id": 2,
        "quantization": {
            "group_size": SYNTHETIC_QUANTIZATION_GROUP_SIZE,
            "bits": SYNTHETIC_QUANTIZATION_BITS,
        },
    }))
    .expect("the synthetic geometry is supported")
}

/// Builds the synthetic model's tensors; `token_embedding_storage` picks how
/// the token-embedding table is stored, with identical values either way.
fn synthetic_model_tensors(
    runtime: &MlxRuntime,
    token_embedding_storage: TokenEmbeddingStorage,
) -> Vec<(String, MlxArray)> {
    let mut model_weights = SyntheticWeights::new();
    model_weights.push_quantized(
        runtime,
        &trunk_tensor("embeddings.tok_embeddings"),
        [VOCABULARY_SIZE, HIDDEN_SIZE],
    );
    if token_embedding_storage == TokenEmbeddingStorage::Dense {
        replace_quantized_embeddings_with_their_dense_values(runtime, &mut model_weights);
    }
    push_norm(runtime, &mut model_weights, "embeddings.norm.weight");
    for layer_index in 0..LAYER_COUNT {
        if layer_index > 0 {
            push_norm(
                runtime,
                &mut model_weights,
                &format!("layers.{layer_index}.attn_norm.weight"),
            );
        }
        model_weights.push_quantized(
            runtime,
            &trunk_tensor(&format!("layers.{layer_index}.attn.Wqkv")),
            [3 * HIDDEN_SIZE, HIDDEN_SIZE],
        );
        model_weights.push_quantized(
            runtime,
            &trunk_tensor(&format!("layers.{layer_index}.attn.Wo")),
            [HIDDEN_SIZE, HIDDEN_SIZE],
        );
        push_norm(
            runtime,
            &mut model_weights,
            &format!("layers.{layer_index}.mlp_norm.weight"),
        );
        model_weights.push_quantized(
            runtime,
            &trunk_tensor(&format!("layers.{layer_index}.mlp.Wi")),
            [2 * INTERMEDIATE_SIZE, HIDDEN_SIZE],
        );
        model_weights.push_quantized(
            runtime,
            &trunk_tensor(&format!("layers.{layer_index}.mlp.Wo")),
            [HIDDEN_SIZE, INTERMEDIATE_SIZE],
        );
    }
    push_norm(runtime, &mut model_weights, "final_norm.weight");
    model_weights.named_tensors
}

fn trunk_tensor(tensor_suffix: &str) -> String {
    format!("{TENSOR_PREFIX}.{tensor_suffix}")
}

/// LayerNorm weights sit near one in a trained model.
fn push_norm(runtime: &MlxRuntime, model_weights: &mut SyntheticWeights, tensor_suffix: &str) {
    model_weights.push_dense(runtime, &trunk_tensor(tensor_suffix), &[HIDDEN_SIZE], 1.0);
}

/// Swaps the three quantized embedding tensors for one dense table holding
/// exactly the values they dequantize to, so both storages mean the same model.
fn replace_quantized_embeddings_with_their_dense_values(
    runtime: &MlxRuntime,
    model_weights: &mut SyntheticWeights,
) {
    let biases = model_weights.named_tensors.pop().expect("biases").1;
    let scales = model_weights.named_tensors.pop().expect("scales").1;
    let packed_weight = model_weights.named_tensors.pop().expect("weight").1;
    let dense_table = runtime
        .dequantize_affine(
            &packed_weight,
            &scales,
            &biases,
            SYNTHETIC_QUANTIZATION_GROUP_SIZE,
            SYNTHETIC_QUANTIZATION_BITS,
        )
        .expect("the packed table should dequantize");
    model_weights.named_tensors.push((
        format!("{TENSOR_PREFIX}.embeddings.tok_embeddings.weight"),
        dense_table,
    ));
}

/// Hidden states of every row, each cut to its real length: `[row][token * width]`.
fn encode_rows(
    runtime: &MlxRuntime,
    tensors: &MlxSafetensors,
    token_embedding_storage: TokenEmbeddingStorage,
    token_sequences: &[&[u32]],
) -> Vec<Vec<f32>> {
    let configuration = synthetic_configuration();
    let weight_layout = ModernBertWeightLayout::new(TENSOR_PREFIX, token_embedding_storage);
    let trunk = ModernBertTrunk {
        runtime,
        tensors,
        configuration: &configuration,
        weight_layout: &weight_layout,
        adapters: None,
    };
    let token_batch = PaddedTokenBatch::from_sequences(token_sequences, PAD_TOKEN_ID)
        .expect("the test sequences form a batch");
    let hidden_states = trunk
        .encode_hidden_states(&token_batch)
        .expect("the trunk should encode the batch");
    assert_eq!(
        hidden_states.shape(),
        vec![
            token_sequences.len() as i32,
            token_batch.padded_length() as i32,
            HIDDEN_SIZE
        ]
    );
    let flat_hidden_states = runtime
        .astype(&hidden_states, MlxDtype::Float32)
        .expect("the hidden states should cast")
        .to_vec_f32()
        .expect("the hidden states should evaluate");
    let row_width = token_batch.padded_length() * HIDDEN_SIZE as usize;
    let mut row_hidden_states = Vec::with_capacity(token_sequences.len());
    for (row_index, token_sequence) in token_sequences.iter().enumerate() {
        let row_start = row_index * row_width;
        let real_width = token_sequence.len() * HIDDEN_SIZE as usize;
        row_hidden_states.push(flat_hidden_states[row_start..row_start + real_width].to_vec());
    }
    row_hidden_states
}

/// Token identifiers 3, 4, 5, … of the requested length; none is the padding identifier.
fn token_sequence(token_count: usize, first_token_id: u32) -> Vec<u32> {
    let mut token_ids = Vec::with_capacity(token_count);
    for token_index in 0..token_count {
        token_ids.push(first_token_id + (token_index as u32 % 80));
    }
    token_ids
}

fn assert_padded_unpadded_windowed_and_single_token_batches(
    runtime: &MlxRuntime,
    quantized_tensors: &MlxSafetensors,
) {
    let storage = TokenEmbeddingStorage::AffineQuantized;
    let short_seq = token_sequence(3, 3);
    let medium_seq = token_sequence(12, 7);
    let long_seq = token_sequence(40, 11);
    let padded_rows = encode_rows(
        runtime,
        quantized_tensors,
        storage,
        &[&short_seq, &medium_seq, &long_seq],
    );
    for (row_index, seq) in [&short_seq, &medium_seq, &long_seq].into_iter().enumerate() {
        let alone = encode_rows(runtime, quantized_tensors, storage, &[seq]);
        assert!(padded_rows[row_index].iter().all(|v| v.is_finite()));
        assert!(largest_difference(&padded_rows[row_index], &alone[0]) <= HIDDEN_STATE_TOLERANCE);
    }

    let first_seq = token_sequence(12, 3);
    let second_seq = token_sequence(12, 30);
    let unpadded = encode_rows(
        runtime,
        quantized_tensors,
        storage,
        &[&first_seq, &second_seq],
    );
    let first_alone = encode_rows(runtime, quantized_tensors, storage, &[&first_seq]);
    let second_alone = encode_rows(runtime, quantized_tensors, storage, &[&second_seq]);
    assert!(largest_difference(&unpadded[0], &first_alone[0]) <= HIDDEN_STATE_TOLERANCE);
    assert!(largest_difference(&unpadded[1], &second_alone[0]) <= HIDDEN_STATE_TOLERANCE);
    assert!(largest_difference(&unpadded[0], &unpadded[1]) > HIDDEN_STATE_TOLERANCE);

    let win_short = token_sequence(2, 3);
    let win_long = token_sequence(5, 20);
    let windowed = encode_rows(
        runtime,
        quantized_tensors,
        storage,
        &[&win_short, &win_long],
    );
    let win_short_alone = encode_rows(runtime, quantized_tensors, storage, &[&win_short]);
    let win_long_alone = encode_rows(runtime, quantized_tensors, storage, &[&win_long]);
    assert!(largest_difference(&windowed[0], &win_short_alone[0]) <= HIDDEN_STATE_TOLERANCE);
    assert!(largest_difference(&windowed[1], &win_long_alone[0]) <= HIDDEN_STATE_TOLERANCE);

    let single = encode_rows(runtime, quantized_tensors, storage, &[&[5]]);
    assert_eq!(single[0].len(), HIDDEN_SIZE as usize);
    assert!(single[0].iter().all(|v| v.is_finite()));
}

fn assert_dense_embeddings_and_missing_tensor_refusal(
    runtime: &MlxRuntime,
    quantized_tensors: &MlxSafetensors,
    mut quantized_named_tensors: Vec<(String, MlxArray)>,
) {
    let dense_tensors = load_synthetic_weights(
        runtime,
        &synthetic_model_tensors(runtime, TokenEmbeddingStorage::Dense),
    );
    let sequence = token_sequence(12, 3);
    let from_quantized = encode_rows(
        runtime,
        quantized_tensors,
        TokenEmbeddingStorage::AffineQuantized,
        &[&sequence],
    );
    let from_dense = encode_rows(
        runtime,
        &dense_tensors,
        TokenEmbeddingStorage::Dense,
        &[&sequence],
    );
    assert!(largest_difference(&from_quantized[0], &from_dense[0]) <= HIDDEN_STATE_TOLERANCE);

    quantized_named_tensors.retain(|(tensor_name, _)| tensor_name != "encoder.final_norm.weight");
    let incomplete_tensors = load_synthetic_weights(runtime, &quantized_named_tensors);
    let configuration = synthetic_configuration();
    let weight_layout =
        ModernBertWeightLayout::new(TENSOR_PREFIX, TokenEmbeddingStorage::AffineQuantized);
    let trunk = ModernBertTrunk {
        runtime,
        tensors: &incomplete_tensors,
        configuration: &configuration,
        weight_layout: &weight_layout,
        adapters: None,
    };
    let token_batch =
        PaddedTokenBatch::from_sequences(&[&[3, 4]], PAD_TOKEN_ID).expect("a valid batch");
    let Err(ModernBertTrunkError::UnavailableTensor { tensor_name, .. }) =
        trunk.encode_hidden_states(&token_batch)
    else {
        panic!("a missing tensor must be reported by name");
    };
    assert_eq!(tensor_name, "encoder.final_norm.weight");
}

#[test]
#[file_serial]
fn should_encode_padded_unpadded_windowed_single_and_dense_batches_and_report_missing_tensors() {
    let runtime = initialize_test_runtime();
    let quantized_named_tensors =
        synthetic_model_tensors(&runtime, TokenEmbeddingStorage::AffineQuantized);
    let quantized_tensors = load_synthetic_weights(&runtime, &quantized_named_tensors);

    assert_padded_unpadded_windowed_and_single_token_batches(&runtime, &quantized_tensors);
    assert_dense_embeddings_and_missing_tensor_refusal(
        &runtime,
        &quantized_tensors,
        quantized_named_tensors,
    );
}
