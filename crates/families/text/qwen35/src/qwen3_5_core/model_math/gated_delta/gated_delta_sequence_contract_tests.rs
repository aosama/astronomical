use mlx_bridge::MlxDtype;

use crate::qwen3_5_core::model_math::gated_delta_input_rules::OwnedGatedDeltaInputShapes;

use super::{GatedDeltaSequenceShape, sequence_shape_from_input_shapes, validate_sequence_dtypes};

/// Qwen3.5 linear-attention geometry: 16 key heads, 32 value heads, key
/// dimension 128, value dimension 128, one batch row of 512 prompt tokens.
fn qwen3_5_prompt_chunk_shapes() -> OwnedGatedDeltaInputShapes {
    OwnedGatedDeltaInputShapes {
        query_shape: vec![1, 512, 16, 128],
        key_shape: vec![1, 512, 16, 128],
        value_shape: vec![1, 512, 32, 128],
        decay_shape: vec![1, 512, 32],
        update_rate_shape: vec![1, 512, 32],
        recurrent_state_shape: vec![1, 32, 128, 128],
    }
}

fn validate_sequence_shapes(
    sequence_shapes: &OwnedGatedDeltaInputShapes,
) -> Result<GatedDeltaSequenceShape, String> {
    sequence_shape_from_input_shapes(&sequence_shapes.as_slices())
        .map_err(|runtime_error| runtime_error.to_string())
}

fn refusal_of(sequence_shapes: &OwnedGatedDeltaInputShapes) -> String {
    validate_sequence_shapes(sequence_shapes).expect_err("the shapes must be refused")
}

#[test]
fn should_derive_the_kernel_geometry_from_queries_and_values() {
    let sequence_shape = validate_sequence_shapes(&qwen3_5_prompt_chunk_shapes())
        .expect("the Qwen3.5 geometry is supported");
    assert_eq!(
        sequence_shape,
        GatedDeltaSequenceShape {
            batch_size: 1,
            token_count: 512,
            key_head_count: 16,
            value_head_count: 32,
            key_head_dimension: 128,
            value_head_dimension: 128,
        }
    );
}

#[test]
fn should_accept_a_single_token_and_the_smallest_value_block() {
    let mut single_token = qwen3_5_prompt_chunk_shapes();
    single_token.query_shape = vec![1, 1, 16, 128];
    single_token.key_shape = vec![1, 1, 16, 128];
    single_token.value_shape = vec![1, 1, 32, 16];
    single_token.decay_shape = vec![1, 1, 32];
    single_token.update_rate_shape = vec![1, 1, 32];
    single_token.recurrent_state_shape = vec![1, 32, 16, 128];
    assert_eq!(
        validate_sequence_shapes(&single_token)
            .expect("one token")
            .token_count,
        1
    );
}

#[test]
fn should_refuse_an_input_of_the_wrong_rank() {
    let mut flattened_decays = qwen3_5_prompt_chunk_shapes();
    flattened_decays.decay_shape = vec![512, 32];
    assert!(refusal_of(&flattened_decays).contains("invalid ranks"));
}

#[test]
fn should_refuse_keys_that_differ_from_queries() {
    let mut mismatched_keys = qwen3_5_prompt_chunk_shapes();
    mismatched_keys.key_shape = vec![1, 511, 16, 128];
    assert!(refusal_of(&mismatched_keys).contains("queries and keys"));
}

#[test]
fn should_name_each_broken_kernel_limit_on_its_own() {
    let mut empty_prompt = qwen3_5_prompt_chunk_shapes();
    empty_prompt.query_shape[1] = 0;
    empty_prompt.key_shape[1] = 0;
    assert!(refusal_of(&empty_prompt).contains("must be positive"));

    let mut uneven_heads = qwen3_5_prompt_chunk_shapes();
    uneven_heads.value_shape[2] = 24;
    assert!(refusal_of(&uneven_heads).contains("multiple of key heads"));

    let mut narrow_keys = qwen3_5_prompt_chunk_shapes();
    narrow_keys.query_shape[3] = 64;
    narrow_keys.key_shape[3] = 64;
    assert!(refusal_of(&narrow_keys).contains("key dimension must be 128"));

    let mut unblocked_values = qwen3_5_prompt_chunk_shapes();
    unblocked_values.value_shape[3] = 120;
    assert!(refusal_of(&unblocked_values).contains("divide by 16"));
}

#[test]
fn should_refuse_companion_shapes_that_disagree_with_the_geometry() {
    let mut short_values = qwen3_5_prompt_chunk_shapes();
    short_values.value_shape[1] = 511;
    let mut transposed_state = qwen3_5_prompt_chunk_shapes();
    transposed_state.recurrent_state_shape = vec![1, 32, 128, 64];
    let mut per_key_head_rates = qwen3_5_prompt_chunk_shapes();
    per_key_head_rates.update_rate_shape = vec![1, 512, 16];
    for incompatible_shapes in [short_values, transposed_state, per_key_head_rates] {
        assert!(refusal_of(&incompatible_shapes).contains("incompatible"));
    }
}

#[test]
fn should_accept_any_supported_activation_dtype_with_a_float32_state() {
    for activation_dtype in [MlxDtype::Float16, MlxDtype::BFloat16, MlxDtype::Float32] {
        assert!(validate_sequence_dtypes(MlxDtype::Float32, [activation_dtype; 5]).is_ok());
    }
}

#[test]
fn should_refuse_a_narrow_state_or_an_unsupported_activation_dtype() {
    let narrow_state = validate_sequence_dtypes(MlxDtype::BFloat16, [MlxDtype::BFloat16; 5])
        .expect_err("a bfloat16 state must be refused");
    assert!(
        narrow_state
            .to_string()
            .contains("recurrent state must use float32")
    );
    let mut activation_dtypes = [MlxDtype::BFloat16; 5];
    activation_dtypes[4] = MlxDtype::Int32;
    let integer_rates = validate_sequence_dtypes(MlxDtype::Float32, activation_dtypes)
        .expect_err("integer update rates must be refused");
    assert!(
        integer_rates
            .to_string()
            .contains("float16, bfloat16, or float32")
    );
}

#[test]
fn should_name_a_non_positive_head_dimension_before_uneven_heads() {
    let mut no_value_heads = qwen3_5_prompt_chunk_shapes();
    no_value_heads.value_shape[2] = 0;
    no_value_heads.decay_shape = vec![1, 512, 0];
    no_value_heads.update_rate_shape = vec![1, 512, 0];
    assert!(refusal_of(&no_value_heads).contains("must be positive"));

    let mut empty_prompt_and_uneven_heads = qwen3_5_prompt_chunk_shapes();
    empty_prompt_and_uneven_heads.query_shape[1] = 0;
    empty_prompt_and_uneven_heads.key_shape[1] = 0;
    empty_prompt_and_uneven_heads.value_shape[2] = 24;
    assert!(refusal_of(&empty_prompt_and_uneven_heads).contains("must be positive"));
}
