use std::collections::HashMap;

use super::{ranked_code_token_ids, ranked_code_tokens};

/// A vocabulary holding every ranked token, at ids in reverse rank order.
fn vocabulary_with_every_ranked_token() -> HashMap<String, u32> {
    let ranked_tokens = ranked_code_tokens().expect("the embedded list parses");
    let token_count = ranked_tokens.len() as u32;
    ranked_tokens
        .into_iter()
        .enumerate()
        .map(|(rank, token)| (token, token_count - 1 - rank as u32))
        .collect()
}

#[test]
fn should_embed_32768_ranked_tokens_with_newline_first() {
    let ranked_tokens = ranked_code_tokens().expect("the embedded list parses");
    assert_eq!(ranked_tokens.len(), 32_768);
    assert_eq!(
        ranked_tokens[0], "Ċ",
        "a newline is code's most frequent token"
    );
}

#[test]
fn should_map_every_ranked_token_in_rank_order() {
    let vocabulary = vocabulary_with_every_ranked_token();
    let token_ids =
        ranked_code_token_ids(&vocabulary, vocabulary.len()).expect("every token is found");
    assert_eq!(token_ids.len(), 32_768);
    assert_eq!(token_ids[0], 32_767);
    assert_eq!(token_ids[32_767], 0);
}

#[test]
fn should_keep_the_whole_output_head_for_a_vocabulary_lacking_the_list() {
    let mut vocabulary = vocabulary_with_every_ranked_token();
    let ranked_tokens = ranked_code_tokens().expect("the embedded list parses");
    for token in ranked_tokens.iter().take(2_000) {
        vocabulary.remove(token);
    }
    assert_eq!(ranked_code_token_ids(&vocabulary, 32_768), None);
}

#[test]
fn should_pass_over_a_few_missing_tokens() {
    let mut vocabulary = vocabulary_with_every_ranked_token();
    let ranked_tokens = ranked_code_tokens().expect("the embedded list parses");
    for token in ranked_tokens.iter().take(100) {
        vocabulary.remove(token);
    }
    let token_ids = ranked_code_token_ids(&vocabulary, 32_768).expect("most tokens are found");
    assert_eq!(token_ids.len(), 32_668);
}

#[test]
fn should_refuse_an_id_beyond_the_output_head() {
    let vocabulary = vocabulary_with_every_ranked_token();
    assert_eq!(ranked_code_token_ids(&vocabulary, 1_000), None);
}

#[test]
fn should_expand_shortlist_with_bpe_base_tokens_aligned_to_64_without_duplicates() {
    let base_limit = super::BPE_BASE_TOKEN_LIMIT;
    let vocab_size = base_limit + 20_000;
    let expanded = super::expand_shortlist_with_bpe_base_tokens(
        vec![(base_limit + 5_000) as u32, 10, 20_000],
        vocab_size,
    );
    assert_eq!(expanded.len() % 64, 0);
    assert!(expanded.len() >= base_limit);
    assert_eq!(expanded[0], (base_limit + 5_000) as u32);
    assert_eq!(expanded[1], 10);
    assert_eq!(expanded[2], 20_000);
    let unique: std::collections::HashSet<u32> = expanded.iter().copied().collect();
    assert_eq!(unique.len(), expanded.len());
    for base_id in 0_u32..base_limit as u32 {
        assert!(unique.contains(&base_id));
    }

    // Boundary: vocabulary smaller than BPE_BASE_TOKEN_LIMIT and not a multiple of 64.
    let small_vocab = super::expand_shortlist_with_bpe_base_tokens(vec![5, 1], 100);
    assert_eq!(small_vocab.len(), 100);
    // Boundary: zero-row vocabulary and empty input.
    assert!(super::expand_shortlist_with_bpe_base_tokens(Vec::new(), 0).is_empty());
    let from_empty = super::expand_shortlist_with_bpe_base_tokens(Vec::new(), vocab_size);
    assert_eq!(from_empty.len(), base_limit);
    // Boundary: already aligned input containing all base tokens stays unchanged.
    let already_aligned: Vec<u32> = (0_u32..base_limit as u32).collect();
    assert_eq!(
        super::expand_shortlist_with_bpe_base_tokens(already_aligned.clone(), vocab_size),
        already_aligned
    );
}

#[test]
fn should_select_expanded_or_compact_shortlist_limits_from_memory_headroom() {
    let one_gib = super::EXPANDED_SHORTLIST_SPARE_HEADROOM_BYTES;
    // Positive: unlimited budget or >= 1 GiB spare beyond resident weights + experts expands.
    assert!(super::has_ample_headroom_for_expanded_shortlist(
        0,
        24 * one_gib,
        20 * one_gib
    ));
    assert!(super::has_ample_headroom_for_expanded_shortlist(
        32 * one_gib,
        3 * one_gib,
        20 * one_gib
    ));
    assert!(super::has_ample_headroom_for_expanded_shortlist(
        24 * one_gib,
        3 * one_gib,
        20 * one_gib
    ));
    // Negative: streamed 16 GB / 8 GB MoE caps lack spare headroom beyond complete experts.
    assert!(!super::has_ample_headroom_for_expanded_shortlist(
        16 * one_gib,
        3 * one_gib,
        20 * one_gib
    ));
    assert!(!super::has_ample_headroom_for_expanded_shortlist(
        24 * one_gib,
        3 * one_gib + 1,
        20 * one_gib
    ));
    // Boundary: saturating overflow in active + unseated bytes must fail conservative.
    assert!(!super::has_ample_headroom_for_expanded_shortlist(
        32 * one_gib,
        u64::MAX,
        one_gib
    ));

    // Expanded limits: full 98,304 on 248K vocab, 40%-capped on 151K vocab.
    assert_eq!(
        super::draft_shortlist_limits_for_headroom(248_320, true),
        (usize::MAX, super::BPE_BASE_TOKEN_LIMIT)
    );
    let (code_151k, bpe_151k) = super::draft_shortlist_limits_for_headroom(151_936, true);
    assert_eq!(code_151k, usize::MAX);
    assert_eq!(bpe_151k % 64, 0);
    assert!(
        bpe_151k > super::COMPACT_BPE_BASE_TOKEN_LIMIT && bpe_151k < super::BPE_BASE_TOKEN_LIMIT
    );

    // Compact limits stay budget-neutral for streamed MoE caps.
    assert_eq!(
        super::draft_shortlist_limits_for_headroom(248_320, false),
        (
            super::COMPACT_CODE_TOKEN_LIMIT,
            super::COMPACT_BPE_BASE_TOKEN_LIMIT
        )
    );
    // Boundary: tiny vocabulary clamps cleanly without underflow.
    assert_eq!(
        super::draft_shortlist_limits_for_headroom(100, false),
        (super::COMPACT_CODE_TOKEN_LIMIT, 100)
    );
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_gather_draft_vocabulary_and_dequantize_rows_for_hadamard_rotated_heads() {
    use std::rc::Rc;

    use mlx_bridge::MlxDtype;
    use model_primitives::row_batched_matmul::{
        RegisterOrderedFormat, RegisterOrderedWeight, RowBatchedMatmulKernels,
    };
    use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;

    use crate::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
    use crate::model_math::dense_projection::{
        HadamardRotatedRegisterOrderedWeights, HadamardRotatedWeights, Qwen3_5DenseProjection,
        Qwen3_5ProjectionStorage,
    };
    use crate::model_math::hadamard_rotation::HadamardRotation;

    let runtime = test_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("kernels declare");
    let key = runtime.random_key(919).expect("key");
    let dense = runtime
        .random_normal(&[128, 256], MlxDtype::Float16, 0.0, 0.25, &key)
        .expect("dense");
    let (packed, scales, biases) = runtime.quantize_affine(&dense, 128, 2).expect("quantize");
    runtime
        .evaluate_arrays(&[&packed, &scales, &biases])
        .expect("eval");
    let rotation =
        Rc::new(HadamardRotation::new(&runtime, 256, 128, &vec![1_i8; 256]).expect("rotation"));
    let bound_head = Qwen3_5DenseProjection {
        module_name: "lm_head".to_owned(),
        storage: Qwen3_5ProjectionStorage::HadamardRotated(HadamardRotatedWeights {
            weights: Qwen3_5AffineWeights::Quantized {
                packed_weight: packed.retain().expect("p"),
                quantization_scales: scales.retain().expect("s"),
                quantization_biases: biases.retain().expect("b"),
                quantization_bits: 2,
                quantization_group_size: 128,
            },
            rotation: Rc::clone(&rotation),
        }),
    };
    let converted = RegisterOrderedWeight::convert_with_format(
        &runtime,
        &kernels,
        &packed,
        &scales,
        &biases,
        RegisterOrderedFormat::TwoBitGroup128,
    )
    .expect("convert");
    runtime
        .evaluate_arrays(&[&converted.codes, &converted.scale_bias_words])
        .expect("eval converted");
    let register_ordered_head = Qwen3_5DenseProjection {
        module_name: "lm_head".to_owned(),
        storage: Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(
            HadamardRotatedRegisterOrderedWeights {
                weight: converted,
                rotation: Rc::clone(&rotation),
            },
        ),
    };

    let shortlist_ids: Vec<u32> = (0_u32..64).map(|index| (index * 2) % 128).collect();
    let gathered_bound =
        super::gather_draft_vocabulary(&runtime, &bound_head, shortlist_ids.clone(), 128, None)
            .expect("gather bound")
            .expect("rotated bound produces shortlist");
    assert!(matches!(
        &gathered_bound.output_head.storage,
        Qwen3_5ProjectionStorage::HadamardRotated(rotated) if Rc::ptr_eq(&rotated.rotation, &rotation)
    ));
    let gathered_ro = super::gather_draft_vocabulary(
        &runtime,
        &register_ordered_head,
        shortlist_ids,
        128,
        Some(&kernels),
    )
    .expect("gather register-ordered")
    .expect("rotated register-ordered produces shortlist");
    assert!(matches!(
        &gathered_ro.output_head.storage,
        Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(rotated)
            if Rc::ptr_eq(&rotated.rotation, &rotation)
    ));

    // Verify dynamic row dequantization preserves the shared rotation and matches bit-for-bit.
    let dynamic_ids = [0_i32, 31, 64, 127];
    let bound_dequantized = bound_head
        .dequantized_rows_with_rotation(&runtime, &dynamic_ids)
        .expect("dequant bound")
        .expect("rows returned");
    let ro_dequantized = register_ordered_head
        .dequantized_rows_with_rotation(&runtime, &dynamic_ids)
        .expect("dequant ro")
        .expect("rows returned");
    assert!(Rc::ptr_eq(
        bound_dequantized.rotation.as_ref().expect("bound rot"),
        &rotation
    ));
    assert!(Rc::ptr_eq(
        ro_dequantized.rotation.as_ref().expect("ro rot"),
        &rotation
    ));
    assert_eq!(
        runtime
            .astype(&bound_dequantized.rows, MlxDtype::Float32)
            .expect("f32")
            .to_vec_f32()
            .expect("vec"),
        runtime
            .astype(&ro_dequantized.rows, MlxDtype::Float32)
            .expect("f32")
            .to_vec_f32()
            .expect("vec")
    );

    // Negative: empty or out-of-range token IDs must be rejected cleanly.
    assert!(super::gather_draft_vocabulary(&runtime, &bound_head, Vec::new(), 128, None).is_err());
    assert!(super::gather_draft_vocabulary(&runtime, &bound_head, vec![128], 128, None).is_err());
}
