//! Contracts for the decision head on small synthetic weights.

use std::collections::BTreeMap;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxSafetensors};
use serial_test::file_serial;

use super::{HeadPassRows, LayaDecisionHead};
use crate::configuration::LayaConfiguration;
use crate::modernbert_trunk::token_batch::PaddedTokenBatch;
use crate::modernbert_trunk::trunk::ModernBertTrunkError;
use model_primitives::synthetic_weights_test_support::{
    SYNTHETIC_QUANTIZATION_BITS, SYNTHETIC_QUANTIZATION_GROUP_SIZE, SyntheticWeights,
    initialize_test_runtime, largest_difference, load_synthetic_weights, shakespeare_values,
};

const HIDDEN_SIZE: i32 = 64;
const PAD_TOKEN_ID: u32 = 0;
const LOGIT_TOLERANCE: f32 = 1e-4;

fn synthetic_configuration(head_layer_count: u32) -> LayaConfiguration {
    LayaConfiguration::from_config_value(&serde_json::json!({
        "encoder": {
            "hidden_size": HIDDEN_SIZE,
            "num_hidden_layers": 2,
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
        },
        "head_layers": head_layer_count,
        "max_len": 64,
        "head_max_len": 24,
        "quantization": {
            "group_size": SYNTHETIC_QUANTIZATION_GROUP_SIZE,
            "bits": SYNTHETIC_QUANTIZATION_BITS,
        },
    }))
    .expect("the synthetic head settings are supported")
}

fn push_norm_pair(runtime: &MlxRuntime, head_weights: &mut SyntheticWeights, norm_prefix: &str) {
    head_weights.push_dense(
        runtime,
        &format!("{norm_prefix}.weight"),
        &[HIDDEN_SIZE],
        1.0,
    );
    head_weights.push_dense(runtime, &format!("{norm_prefix}.bias"), &[HIDDEN_SIZE], 0.0);
}

fn push_quantized_linear(
    runtime: &MlxRuntime,
    head_weights: &mut SyntheticWeights,
    linear_prefix: &str,
    shape: [i32; 2],
) {
    head_weights.push_quantized(runtime, linear_prefix, shape);
    head_weights.push_dense(runtime, &format!("{linear_prefix}.bias"), &[shape[0]], 0.0);
}

fn synthetic_head_tensors(runtime: &MlxRuntime, head_layer_count: u32) -> Vec<(String, MlxArray)> {
    let mut head_weights = SyntheticWeights::new();
    head_weights.push_dense(runtime, "type_emb.weight", &[3, HIDDEN_SIZE], 0.0);
    for head_layer_index in 0..head_layer_count {
        let layer_prefix = format!("head.layers.{head_layer_index}");
        push_norm_pair(runtime, &mut head_weights, &format!("{layer_prefix}.norm1"));
        push_norm_pair(runtime, &mut head_weights, &format!("{layer_prefix}.norm2"));
        push_quantized_linear(
            runtime,
            &mut head_weights,
            &format!("{layer_prefix}.self_attn.in_proj"),
            [3 * HIDDEN_SIZE, HIDDEN_SIZE],
        );
        push_quantized_linear(
            runtime,
            &mut head_weights,
            &format!("{layer_prefix}.self_attn.out_proj"),
            [HIDDEN_SIZE, HIDDEN_SIZE],
        );
        push_quantized_linear(
            runtime,
            &mut head_weights,
            &format!("{layer_prefix}.linear1"),
            [4 * HIDDEN_SIZE, HIDDEN_SIZE],
        );
        push_quantized_linear(
            runtime,
            &mut head_weights,
            &format!("{layer_prefix}.linear2"),
            [HIDDEN_SIZE, 4 * HIDDEN_SIZE],
        );
    }
    push_norm_pair(runtime, &mut head_weights, "scorer.layers.0");
    head_weights.push_dense(
        runtime,
        "scorer.layers.1.weight",
        &[HIDDEN_SIZE, HIDDEN_SIZE],
        0.0,
    );
    head_weights.push_dense(runtime, "scorer.layers.1.bias", &[HIDDEN_SIZE], 0.0);
    head_weights.push_dense(runtime, "scorer.layers.3.weight", &[1, HIDDEN_SIZE], 0.0);
    head_weights.push_dense(runtime, "scorer.layers.3.bias", &[1], 0.0);
    head_weights.named_tensors
}

struct TestRow {
    real_token_count: usize,
    question_type_index: u32,
    option_marker_positions: Vec<usize>,
}

fn tuned_head_logits(
    runtime: &MlxRuntime,
    tensors: &MlxSafetensors,
    tuned_tensors: &BTreeMap<String, MlxArray>,
    configuration: &LayaConfiguration,
    test_rows: &[TestRow],
) -> Result<Vec<Vec<f32>>, ModernBertTrunkError> {
    let token_sequences: Vec<Vec<u32>> = test_rows
        .iter()
        .map(|row| vec![7_u32; row.real_token_count])
        .collect();
    let borrowed: Vec<&[u32]> = token_sequences.iter().map(Vec::as_slice).collect();
    let token_batch = PaddedTokenBatch::from_sequences(&borrowed, PAD_TOKEN_ID).unwrap();
    let padded_length = token_batch.padded_length() as i32;
    let one_row = shakespeare_values(runtime, &[1, padded_length, HIDDEN_SIZE], 4_000, 0.0);
    let tiled: Vec<&MlxArray> = test_rows.iter().map(|_| &one_row).collect();
    let hidden_states = runtime.concatenate_axis(&tiled, 0).unwrap();
    let question_type_indices: Vec<u32> = test_rows
        .iter()
        .map(|row| row.question_type_index)
        .collect();
    let option_marker_positions: Vec<&[usize]> = test_rows
        .iter()
        .map(|row| row.option_marker_positions.as_slice())
        .collect();
    LayaDecisionHead {
        adapters: None,
        runtime,
        tensors,
        tuned_tensors,
        configuration,
    }
    .option_logits(
        &hidden_states,
        &HeadPassRows {
            token_batch: &token_batch,
            question_type_indices: &question_type_indices,
            option_marker_positions: &option_marker_positions,
        },
    )
}

fn short_row(question_type_index: u32) -> TestRow {
    TestRow {
        real_token_count: 5,
        question_type_index,
        option_marker_positions: vec![1, 3],
    }
}

fn long_row() -> TestRow {
    TestRow {
        real_token_count: 20,
        question_type_index: 1,
        option_marker_positions: vec![2, 5, 9, 12, 15],
    }
}

#[test]
#[file_serial]
fn should_score_padded_batches_question_types_tuned_tensors_and_report_missing_weights() {
    let runtime = initialize_test_runtime();
    let config = synthetic_configuration(2);
    let empty_tuned = BTreeMap::new();
    let tensors = load_synthetic_weights(&runtime, &synthetic_head_tensors(&runtime, 2));

    // Padded batch invariance + per-row option counts.
    let single_opt = TestRow {
        real_token_count: 5,
        question_type_index: 0,
        option_marker_positions: vec![2],
    };
    let batched = tuned_head_logits(
        &runtime,
        &tensors,
        &empty_tuned,
        &config,
        &[short_row(0), long_row(), single_opt],
    )
    .unwrap();
    assert_eq!(
        [batched[0].len(), batched[1].len(), batched[2].len()],
        [2, 5, 1]
    );
    let short_alone =
        tuned_head_logits(&runtime, &tensors, &empty_tuned, &config, &[short_row(0)]).unwrap();
    let long_alone =
        tuned_head_logits(&runtime, &tensors, &empty_tuned, &config, &[long_row()]).unwrap();
    assert!(largest_difference(&batched[0], &short_alone[0]) <= LOGIT_TOLERANCE);
    assert!(largest_difference(&batched[1], &long_alone[0]) <= LOGIT_TOLERANCE);

    // Question type sensitivity + tuned bias override (+1.0 shifts every logit by +1.0).
    let other_type =
        tuned_head_logits(&runtime, &tensors, &empty_tuned, &config, &[short_row(2)]).unwrap();
    assert!(largest_difference(&short_alone[0], &other_type[0]) > 0.0);

    let shipped_bias = runtime
        .astype(
            &tensors.tensor("scorer.layers.3.bias").unwrap(),
            mlx_bridge::MlxDtype::Float32,
        )
        .unwrap()
        .to_vec_f32()
        .unwrap()[0];
    let mut tuned = BTreeMap::new();
    tuned.insert(
        "scorer.layers.3.bias".to_owned(),
        MlxArray::from_f32(&[shipped_bias + 1.0], &[1]).unwrap(),
    );
    let tuned_out = tuned_head_logits(&runtime, &tensors, &tuned, &config, &[long_row()]).unwrap();
    for (tuned_val, shipped_val) in tuned_out[0].iter().zip(&long_alone[0]) {
        assert!((tuned_val - shipped_val - 1.0).abs() <= LOGIT_TOLERANCE);
    }

    // Boundary (0 head layers) and negative (missing tensor named in error).
    let zero_config = synthetic_configuration(0);
    let zero_tensors = load_synthetic_weights(&runtime, &synthetic_head_tensors(&runtime, 0));
    assert_eq!(
        tuned_head_logits(
            &runtime,
            &zero_tensors,
            &empty_tuned,
            &zero_config,
            &[short_row(0)]
        )
        .unwrap()[0]
            .len(),
        2
    );

    let mut incomplete = synthetic_head_tensors(&runtime, 0);
    incomplete.retain(|(name, _)| name != "scorer.layers.3.bias");
    let bad_tensors = load_synthetic_weights(&runtime, &incomplete);
    let Err(ModernBertTrunkError::UnavailableTensor { tensor_name, .. }) = tuned_head_logits(
        &runtime,
        &bad_tensors,
        &empty_tuned,
        &zero_config,
        &[short_row(0)],
    ) else {
        panic!("missing head tensor must be named");
    };
    assert_eq!(tensor_name, "scorer.layers.3.bias");
}
