use engine_core::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheLayoutError, AstroDecoderStateCacheTensorDtype,
    AstroDecoderStateCacheTensorLayout,
};

#[test]
fn should_accept_a_mixed_architecture_neutral_astro_decoder_state_cache_layout() {
    let astro_decoder_state_cache_layout = mixed_astro_decoder_state_cache_layout_candidate()
        .expect("a mixed astro-decoder-state-cache layout should be valid");

    assert_eq!(astro_decoder_state_cache_layout.layer_count(), 2);
    assert_eq!(astro_decoder_state_cache_layout.sequence_tensor_count(), 2);
    assert_eq!(astro_decoder_state_cache_layout.boundary_tensor_count(), 2);
    assert!(astro_decoder_state_cache_layout.has_sequence_state());
    assert!(astro_decoder_state_cache_layout.has_boundary_state());
    assert_eq!(
        astro_decoder_state_cache_layout
            .sequence_state_payload_byte_count_per_token()
            .expect("sequence payload bytes should fit usize"),
        32
    );
    assert_eq!(
        astro_decoder_state_cache_layout
            .maximum_sequence_tensor_payload_byte_count(128)
            .expect("the largest sequence tensor should fit usize"),
        2_048
    );
    assert_eq!(
        astro_decoder_state_cache_layout
            .persistence_alignment_token_count()
            .expect("the append-only alignment should fit usize"),
        256
    );
    assert_eq!(
        astro_decoder_state_cache_layout
            .boundary_snapshot_payload_byte_count()
            .expect("fixed boundary tensor payload bytes should fit usize"),
        176
    );
    assert_eq!(
        astro_decoder_state_cache_layout
            .sequence_tensor_layouts()
            .into_iter()
            .map(|tensor_layout| tensor_layout.persistent_tensor_name())
            .collect::<Vec<_>>(),
        vec![
            "layer_1_attention.keys".to_owned(),
            "layer_1_attention.values".to_owned(),
        ]
    );
    assert_eq!(
        astro_decoder_state_cache_layout
            .boundary_tensor_layouts()
            .into_iter()
            .map(|tensor_layout| tensor_layout.persistent_tensor_name())
            .collect::<Vec<_>>(),
        vec![
            "layer_0_linear.convolution".to_owned(),
            "layer_1_linear.recurrent".to_owned(),
        ]
    );
}

#[test]
fn should_bound_incremental_restore_workspace_by_one_block_or_boundary_snapshot() {
    let astro_decoder_state_cache_layout = mixed_astro_decoder_state_cache_layout_candidate()
        .expect("the mixed astro decoder state cache layout should be valid");

    assert_eq!(
        astro_decoder_state_cache_layout
            .incremental_restore_source_workspace_byte_count(2)
            .expect("the boundary snapshot source should fit"),
        176,
        "the complete boundary snapshot must remain budgeted when larger than one sequence block"
    );
    assert_eq!(
        astro_decoder_state_cache_layout
            .incremental_restore_source_workspace_byte_count(16)
            .expect("the sequence block source should fit"),
        512,
        "sequence source admission should scale with one block, not the restored prefix"
    );
}

#[test]
fn should_derive_the_least_common_persistence_alignment_for_mixed_attention_growth() {
    let astro_decoder_state_cache_layout = AstroDecoderStateCacheLayout::new(vec![
        AstroDecoderStateCacheLayerLayout::append_only_attention(
            AstroDecoderStateCacheTensorLayout::sequence(
                "first.keys",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0, 2],
                1,
            ),
            AstroDecoderStateCacheTensorLayout::sequence(
                "first.values",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0, 2],
                1,
            ),
            6,
        ),
        AstroDecoderStateCacheLayerLayout::append_only_attention(
            AstroDecoderStateCacheTensorLayout::sequence(
                "second.keys",
                AstroDecoderStateCacheTensorDtype::Float32,
                vec![1, 0, 2],
                1,
            ),
            AstroDecoderStateCacheTensorLayout::sequence(
                "second.values",
                AstroDecoderStateCacheTensorDtype::Float32,
                vec![1, 0, 2],
                1,
            ),
            8,
        ),
    ])
    .expect("mixed append-only growth should form a valid layout");

    assert_eq!(
        astro_decoder_state_cache_layout
            .persistence_alignment_token_count()
            .expect("the least common alignment should fit usize"),
        24
    );
}

#[test]
fn should_reject_persistence_alignment_overflow() {
    let astro_decoder_state_cache_layout = AstroDecoderStateCacheLayout::new(vec![
        AstroDecoderStateCacheLayerLayout::append_only_attention(
            AstroDecoderStateCacheTensorLayout::sequence(
                "first.keys",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0],
                1,
            ),
            AstroDecoderStateCacheTensorLayout::sequence(
                "first.values",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0],
                1,
            ),
            usize::MAX,
        ),
        AstroDecoderStateCacheLayerLayout::append_only_attention(
            AstroDecoderStateCacheTensorLayout::sequence(
                "second.keys",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0],
                1,
            ),
            AstroDecoderStateCacheTensorLayout::sequence(
                "second.values",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0],
                1,
            ),
            usize::MAX - 1,
        ),
    ])
    .expect("the individual append-only growth values are valid");

    assert!(matches!(
        astro_decoder_state_cache_layout.persistence_alignment_token_count(),
        Err(AstroDecoderStateCacheLayoutError::PersistenceAlignmentTokenCountOverflow)
    ));
}

#[test]
fn should_reject_duplicate_tensor_roles_across_one_layer() {
    let rejection =
        AstroDecoderStateCacheLayout::new(vec![AstroDecoderStateCacheLayerLayout::composite(
            vec![
                AstroDecoderStateCacheLayerLayout::recurrent_tensor(
                    AstroDecoderStateCacheTensorLayout::fixed(
                        "state",
                        AstroDecoderStateCacheTensorDtype::Float32,
                        vec![1, 4],
                    ),
                ),
                AstroDecoderStateCacheLayerLayout::recurrent_tensor(
                    AstroDecoderStateCacheTensorLayout::fixed(
                        "state",
                        AstroDecoderStateCacheTensorDtype::Float32,
                        vec![1, 4],
                    ),
                ),
            ],
        )]);

    assert!(matches!(
        rejection,
        Err(AstroDecoderStateCacheLayoutError::DuplicateTensorRole { layer_index: 0, .. })
    ));
}

#[test]
fn should_reject_a_sequence_axis_outside_the_tensor_rank() {
    let rejection = AstroDecoderStateCacheLayout::new(vec![
        AstroDecoderStateCacheLayerLayout::append_only_attention(
            AstroDecoderStateCacheTensorLayout::sequence(
                "attention.keys",
                AstroDecoderStateCacheTensorDtype::BFloat16,
                vec![1, 2, 0, 4],
                4,
            ),
            AstroDecoderStateCacheTensorLayout::sequence(
                "attention.values",
                AstroDecoderStateCacheTensorDtype::BFloat16,
                vec![1, 2, 0, 4],
                2,
            ),
            256,
        ),
    ]);

    assert!(matches!(
        rejection,
        Err(
            AstroDecoderStateCacheLayoutError::SequenceAxisOutsideTensorRank { layer_index: 0, .. }
        )
    ));
}

/// The mixed layout two tests start from: a recurrent layer, then a composite
/// layer holding append-only attention and a recurrent tensor. It returns the
/// construction outcome so each test keeps its own failure message.
fn mixed_astro_decoder_state_cache_layout_candidate()
-> Result<AstroDecoderStateCacheLayout, AstroDecoderStateCacheLayoutError> {
    AstroDecoderStateCacheLayout::new(vec![
        AstroDecoderStateCacheLayerLayout::recurrent_tensor(
            AstroDecoderStateCacheTensorLayout::fixed(
                "linear.convolution",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 3, 8],
            ),
        ),
        AstroDecoderStateCacheLayerLayout::composite(vec![
            AstroDecoderStateCacheLayerLayout::append_only_attention(
                AstroDecoderStateCacheTensorLayout::sequence(
                    "attention.keys",
                    AstroDecoderStateCacheTensorDtype::BFloat16,
                    vec![1, 2, 0, 4],
                    2,
                ),
                AstroDecoderStateCacheTensorLayout::sequence(
                    "attention.values",
                    AstroDecoderStateCacheTensorDtype::BFloat16,
                    vec![1, 2, 0, 4],
                    2,
                ),
                256,
            ),
            AstroDecoderStateCacheLayerLayout::recurrent_tensor(
                AstroDecoderStateCacheTensorLayout::fixed(
                    "linear.recurrent",
                    AstroDecoderStateCacheTensorDtype::Float32,
                    vec![1, 2, 4, 4],
                ),
            ),
        ]),
    ])
}

#[test]
fn should_account_for_single_sequence_tensor_inside_a_composite_layer() {
    let layout =
        AstroDecoderStateCacheLayout::new(vec![AstroDecoderStateCacheLayerLayout::composite(
            vec![
                AstroDecoderStateCacheLayerLayout::append_only_attention(
                    AstroDecoderStateCacheTensorLayout::sequence(
                        "attention.keys",
                        AstroDecoderStateCacheTensorDtype::BFloat16,
                        vec![1, 2, 0, 4],
                        2,
                    ),
                    AstroDecoderStateCacheTensorLayout::sequence(
                        "attention.values",
                        AstroDecoderStateCacheTensorDtype::BFloat16,
                        vec![1, 2, 0, 4],
                        2,
                    ),
                    256,
                ),
                AstroDecoderStateCacheLayerLayout::sequence_tensor(
                    AstroDecoderStateCacheTensorLayout::sequence(
                        "qwen4.indexer_keys",
                        AstroDecoderStateCacheTensorDtype::BFloat16,
                        vec![1, 0, 8],
                        1,
                    ),
                ),
            ],
        )])
        .expect("a composite layer with a sequence tensor should be valid");

    assert_eq!(layout.sequence_tensor_count(), 3);
    assert_eq!(layout.boundary_tensor_count(), 0);
    assert!(layout.has_sequence_state());
    assert_eq!(
        layout
            .sequence_state_payload_byte_count_per_token()
            .expect("sequence bytes should fit usize"),
        48
    );
    let persistent_names: Vec<String> = layout
        .sequence_tensor_layouts()
        .into_iter()
        .map(|tensor_layout| tensor_layout.persistent_tensor_name())
        .collect();
    assert_eq!(
        persistent_names,
        vec![
            "layer_0_attention.keys".to_owned(),
            "layer_0_attention.values".to_owned(),
            "layer_0_qwen4.indexer_keys".to_owned(),
        ]
    );
}

#[test]
fn should_reject_a_sequence_tensor_missing_a_sequence_axis() {
    let rejection = AstroDecoderStateCacheLayout::new(vec![
        AstroDecoderStateCacheLayerLayout::sequence_tensor(
            AstroDecoderStateCacheTensorLayout::fixed(
                "qwen4.indexer_keys",
                AstroDecoderStateCacheTensorDtype::BFloat16,
                vec![1, 4, 8],
            ),
        ),
    ]);

    assert!(matches!(
        rejection,
        Err(AstroDecoderStateCacheLayoutError::SequenceTensorMissingAxis { layer_index: 0, .. })
    ));
}

#[test]
fn should_compute_grouped_sequence_tensor_geometry_and_alignment() {
    let grouped_tensor = AstroDecoderStateCacheTensorLayout::sequence_grouped(
        "qwen4.indexer_block_keys",
        AstroDecoderStateCacheTensorDtype::BFloat16,
        vec![1, 1, 0, 128],
        2,
        4,
    );
    let layout = AstroDecoderStateCacheLayout::new(vec![
        AstroDecoderStateCacheLayerLayout::sequence_tensor(grouped_tensor.clone()),
    ])
    .expect("grouped sequence tensor should validate");

    assert_eq!(grouped_tensor.tokens_per_sequence_element(), 4);
    assert_eq!(grouped_tensor.sequence_element_count_for_tokens(256), 64);
    assert_eq!(grouped_tensor.sequence_element_count_for_tokens(13), 3);
    assert_eq!(grouped_tensor.sequence_element_count_for_tokens(3), 0);
    assert_eq!(
        grouped_tensor
            .sequence_payload_byte_count_per_element()
            .expect("bytes per block"),
        256
    );
    assert_eq!(
        grouped_tensor
            .sequence_payload_byte_count_per_token()
            .expect("bytes per token"),
        64
    );
    assert_eq!(
        grouped_tensor
            .sequence_payload_byte_count_for_tokens(256)
            .expect("256 tokens"),
        16_384
    );
    assert_eq!(
        grouped_tensor
            .sequence_payload_byte_count_for_tokens(3)
            .expect("partial tail below one block"),
        0
    );
    assert_eq!(
        layout
            .persistence_alignment_token_count()
            .expect("alignment"),
        4
    );
    assert_eq!(
        layout
            .incremental_restore_source_workspace_byte_count(13)
            .expect("restore workspace"),
        768
    );
}

#[test]
fn should_reject_a_grouped_sequence_tensor_with_zero_tokens_per_element() {
    let rejection = AstroDecoderStateCacheLayout::new(vec![
        AstroDecoderStateCacheLayerLayout::sequence_tensor(
            AstroDecoderStateCacheTensorLayout::sequence_grouped(
                "qwen4.indexer_block_keys",
                AstroDecoderStateCacheTensorDtype::BFloat16,
                vec![1, 1, 0, 128],
                2,
                0,
            ),
        ),
    ]);

    assert!(matches!(
        rejection,
        Err(AstroDecoderStateCacheLayoutError::ZeroSequenceTokensPerElement { layer_index: 0, .. })
    ));
}

#[cfg(feature = "direct-mlx")]
#[test]
#[serial_test::file_serial]
fn should_checkpoint_and_restore_asymmetric_quantized_uint8_kv_slabs() {
    use engine_core::astro_decoder_state_cache::FullAttentionKeyValueState;
    use mlx_bridge::MlxDtype;
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};

    let runtime = MlxRuntime::initialize(MlxMemoryLimits::new(1 << 28, 1 << 26).expect("limits"))
        .expect("runtime");
    let mut state = FullAttentionKeyValueState::empty_with_growth_tokens(16).expect("state");
    // Asymmetric K8V5 packed UInt8 widths for D = 256: 272 B K vs 192 B V.
    let keys = runtime.zeros(&[1, 2, 4, 272], MlxDtype::UInt8).expect("k");
    let vals = runtime.zeros(&[1, 2, 4, 192], MlxDtype::UInt8).expect("v");
    state
        .update_and_fetch(&runtime, &keys, &vals, 0)
        .expect("initial asymmetric append");
    let checkpoint = state.allocation_checkpoint().expect("checkpoint");
    let more_k = runtime.zeros(&[1, 2, 4, 272], MlxDtype::UInt8).expect("k2");
    let more_v = runtime.zeros(&[1, 2, 4, 192], MlxDtype::UInt8).expect("v2");
    state
        .update_and_fetch(&runtime, &more_k, &more_v, 4)
        .expect("second asymmetric append");
    assert_eq!(state.offset_tokens(), 8);
    state
        .restore_allocation_checkpoint(checkpoint)
        .expect("restore asymmetric quantized checkpoint");
    assert_eq!(state.offset_tokens(), 4);
}
