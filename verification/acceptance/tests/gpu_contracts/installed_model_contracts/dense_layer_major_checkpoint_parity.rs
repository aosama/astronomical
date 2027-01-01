//! A layer-major prefill must publish the `astro_ssd_prompt_cache` state the chunk path
//! publishes, bit for bit (issue #1985).
//!
//! The engine prefills a dense model that streams layers one layer at a time
//! over the spans it would otherwise run as chunks, and publishes a block at
//! every 1,792-token boundary from the state that span leaves. This journey
//! prefills one Shakespeare prompt both ways from fresh state, over the
//! engine's own span plan, with every layer streamed and with eight kept:
//! the published boundaries must fall at the same positions and hold
//! identical tensors. The plan covers a boundary inside a span (captured by
//! the span's collector) and one at a span's end (captured from its state).

use std::time::Duration;

use model_serving::{LayerProbeShape, Qwen3_5Config, Qwen3_5TextModel};
use serial_test::serial;
use tokio::time::timeout;

use super::checkpoint_parity_support::{
    assert_two_block_boundaries, encode_two_span_shakespeare_prompt,
    load_materialized_qwen3_5_text_model, published_boundary_bit_patterns,
};

/// The engine's SSD-streaming chunk and the 9B model's `astro_ssd_prompt_cache` block.
const CHUNK_TOKEN_COUNT: usize = 4096;
const BLOCK_TOKEN_COUNT: usize = 1792;
/// About 4,600 tokens: two spans, with boundaries at 1,792 and 3,584.
const PROMPT_WORD_COUNT: usize = 3000;
const KEPT_LAYER_COUNTS: [usize; 2] = [0, 8];
const CHECKPOINT_PARITY_BUDGET: Duration = Duration::from_secs(120);

#[tokio::test]
#[ignore = "loads the streamed_dense model and compares published astro SSD prompt cache state"]
#[serial]
async fn should_publish_the_chunk_path_astro_ssd_prompt_cache_state_from_a_layer_major_prefill() {
    timeout(CHECKPOINT_PARITY_BUDGET, assert_checkpoint_parity())
        .await
        .expect("the checkpoint parity journey must finish within its budget");
}

async fn assert_checkpoint_parity() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let model_directory = crate::common::configured_streamed_dense_model_directory();
    let prompt_token_ids = encode_two_span_shakespeare_prompt(
        &model_directory,
        PROMPT_WORD_COUNT,
        BLOCK_TOKEN_COUNT,
        "streamed dense",
    );
    let machine_mlx_memory_ceiling_bytes =
        crate::common::sample_machine_mlx_memory_ceiling_bytes().await;
    let (streaming_model, qwen3_5_config) = load_materialized_qwen3_5_text_model(
        &model_directory,
        machine_mlx_memory_ceiling_bytes,
        "streamed dense",
    );

    for kept_layer_count in KEPT_LAYER_COUNTS {
        assert_layer_major_publishes_chunk_path_boundaries(
            &streaming_model,
            &qwen3_5_config,
            &prompt_token_ids,
            kept_layer_count,
        );
    }
}

fn assert_layer_major_publishes_chunk_path_boundaries(
    streaming_model: &Qwen3_5TextModel,
    qwen3_5_config: &Qwen3_5Config,
    prompt_token_ids: &[u32],
    kept_layer_count: usize,
) {
    require_legacy_dense_layer_streaming(
        LayerProbeShape {
            prefill_chunk_token_count: CHUNK_TOKEN_COUNT,
            full_attention_kv_state_growth_tokens: 256,
        },
        kept_layer_count,
    );
    let chunk_path_boundaries = streaming_model
        .prefill_chunk_by_chunk_with_astro_ssd_prompt_cache_checkpoints(
            prompt_token_ids,
            CHUNK_TOKEN_COUNT,
            BLOCK_TOKEN_COUNT,
            &mut crate::common::standard_request_decoder_state(qwen3_5_config),
        )
        .expect("the chunk path should prefill");
    let layer_major_boundaries = streaming_model
        .prefill_layer_major_with_astro_ssd_prompt_cache_checkpoints(
            prompt_token_ids,
            CHUNK_TOKEN_COUNT,
            BLOCK_TOKEN_COUNT,
            &mut crate::common::standard_request_decoder_state(qwen3_5_config),
        )
        .expect("the layer-major prefill should run");
    let boundary_positions = assert_two_block_boundaries(&chunk_path_boundaries, BLOCK_TOKEN_COUNT);
    assert!(
        published_boundary_bit_patterns(&layer_major_boundaries)
            == published_boundary_bit_patterns(&chunk_path_boundaries),
        "with {kept_layer_count} kept layers the layer-major prefill must publish the chunk path's boundaries bit for bit"
    );
    eprintln!(
        "[dense-checkpoint-parity] kept={kept_layer_count} prompt_tokens={} boundaries={boundary_positions:?} tensors_per_boundary={}",
        prompt_token_ids.len(),
        chunk_path_boundaries[0].1.len()
    );
}

fn require_legacy_dense_layer_streaming(_shape: LayerProbeShape, _kept_layer_count: usize) {
    unimplemented!("legacy dense layer streaming moved to isolated qwen35-dense crate (#3730)");
}
