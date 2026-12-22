use model_serving::AstroSsdPromptCacheBoundaryCheckpointCollector;

use mlx_bridge::MlxDtype;

#[tokio::test]
async fn should_collect_complete_astro_ssd_prompt_cache_boundary_tensors_in_prompt_order() {
    let runtime = crate::common::initialize_direct_mlx_test_runtime().await;
    let mut collector =
        AstroSsdPromptCacheBoundaryCheckpointCollector::new(vec![2_048, 4_096], 2, 2_048)
            .expect("two ordered checkpoint positions should create a collector");
    let convolution_boundary_states = vec![
        runtime
            .zeros(&[1, 3, 2], MlxDtype::BFloat16)
            .expect("the first convolution boundary should be valid"),
        runtime
            .zeros(&[1, 3, 2], MlxDtype::BFloat16)
            .expect("the second convolution boundary should be valid"),
    ];
    let recurrent_boundary_states = vec![
        runtime
            .zeros(&[1, 2, 2, 2], MlxDtype::Float32)
            .expect("the first recurrent boundary should be valid"),
        runtime
            .zeros(&[1, 2, 2, 2], MlxDtype::Float32)
            .expect("the second recurrent boundary should be valid"),
    ];

    collector
        .record_linear_attention_layer(7, convolution_boundary_states, recurrent_boundary_states)
        .expect("one complete linear layer should populate both checkpoints");
    let completed_checkpoints = collector
        .complete()
        .expect("every checkpoint should contain the expected tensor count");

    assert_eq!(completed_checkpoints.len(), 2);
    assert_eq!(
        completed_checkpoints[0].completed_prefill_chunk_tokens,
        2_048
    );
    assert_eq!(
        completed_checkpoints[1].completed_prefill_chunk_tokens,
        4_096
    );
    for completed_checkpoint in completed_checkpoints {
        assert!(
            completed_checkpoint
                .recurrent_snapshot_tensors
                .contains_key("layer_7_linear.convolution")
        );
        assert!(
            completed_checkpoint
                .recurrent_snapshot_tensors
                .contains_key("layer_7_linear.gated_delta_recurrent")
        );
    }
}

#[tokio::test]
async fn should_reject_mismatched_or_incomplete_boundary_tensors() {
    let runtime = crate::common::initialize_direct_mlx_test_runtime().await;
    let convolution_boundary_state = runtime
        .zeros(&[1, 3, 2], MlxDtype::BFloat16)
        .expect("the convolution boundary should be valid");
    let recurrent_boundary_state = runtime
        .zeros(&[1, 2, 2, 2], MlxDtype::Float32)
        .expect("the recurrent boundary should be valid");
    let mut collector = AstroSsdPromptCacheBoundaryCheckpointCollector::new(vec![2_048], 4, 2_048)
        .expect("one checkpoint position should create a collector");

    assert!(
        collector
            .record_linear_attention_layer(
                7,
                vec![
                    convolution_boundary_state
                        .retain()
                        .expect("the convolution boundary should retain")
                ],
                vec![],
            )
            .is_err()
    );
    collector
        .record_linear_attention_layer(
            7,
            vec![convolution_boundary_state],
            vec![recurrent_boundary_state],
        )
        .expect("the first complete layer should record");
    assert!(collector.complete().is_err());
}
