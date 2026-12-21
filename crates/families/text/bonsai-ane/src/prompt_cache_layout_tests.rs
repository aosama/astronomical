use bonsai_ane_discovery::BonsaiAneManifest;
use engine_core::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheTensorDtype, AstroDecoderStateCacheTensorLayout,
};
use ipc_protocol::RequestId;
use text_generation::{ImageGrid, ProcessedImage, TextInferenceRequest};

use super::{
    count_image_pad_tokens, next_prefill_stop_position, plan_prefill_stop_positions,
    plan_visual_causal_inputs, preferred_block_token_count,
};

fn bonsai_2b_manifest_fixture() -> BonsaiAneManifest {
    let chunk_layers: Vec<&str> = (0..12)
        .map(|layer_index| {
            if layer_index % 4 == 3 {
                "attention"
            } else {
                "deltanet"
            }
        })
        .collect();
    serde_json::from_value(serde_json::json!({
        "format_version": 1,
        "architecture": "bonsai_ane",
        "model_name": "Ternary-Bonsai-2-2B-ANE",
        "hidden_channels": 2048,
        "intermediate_channels": 6144,
        "vocabulary_size": 248_320,
        "lexicon_slice_count": 16,
        "context_slots": 131_072,
        "bank_slots": 8_192,
        "context_tiers": [8_192, 16_384, 32_768, 65_536, 131_072],
        "rms_norm_epsilon": 1e-6,
        "rotation_block_size": 128,
        "rotary_pair_count": 32,
        "rotary_base": 10_000_000.0,
        "deltanet_head_count": 16,
        "deltanet_key_dimension": 128,
        "deltanet_value_dimension": 128,
        "deltanet_conv_kernel_width": 4,
        "deltanet_recurrence_chunk_tokens": 16,
        "attention_query_heads": 8,
        "attention_key_value_heads": 2,
        "attention_head_dimension": 256,
        "attention_rotary_dimension": 64,
        "function_widths": [128, 32, 1],
        "publish_recurrence_output_for_multi_token": false,
        "output_head_file": "output_head.mlmodelc",
        "embed_tokens_file": "embed_tokens.bin",
        "chunks": [
            {"file_name": "chunk_00.mlmodelc", "layer_kinds": chunk_layers},
            {"file_name": "chunk_01.mlmodelc", "layer_kinds": chunk_layers}
        ]
    }))
    .unwrap()
}

fn bonsai_2b_decoder_layout_fixture() -> AstroDecoderStateCacheLayout {
    let mut layers = Vec::with_capacity(24);
    for layer_index in 0..24 {
        if layer_index % 4 == 3 {
            layers.push(AstroDecoderStateCacheLayerLayout::sequence_tensor(
                AstroDecoderStateCacheTensorLayout::sequence(
                    "ane_packed_kv",
                    AstroDecoderStateCacheTensorDtype::Float16,
                    vec![0, 1024],
                    0,
                ),
            ));
        } else {
            layers.push(AstroDecoderStateCacheLayerLayout::composite(vec![
                AstroDecoderStateCacheLayerLayout::recurrent_tensor(
                    AstroDecoderStateCacheTensorLayout::fixed(
                        "ane_conv_state",
                        AstroDecoderStateCacheTensorDtype::Float16,
                        vec![576, 32],
                    ),
                ),
                AstroDecoderStateCacheLayerLayout::recurrent_tensor(
                    AstroDecoderStateCacheTensorLayout::fixed(
                        "ane_rec_state",
                        AstroDecoderStateCacheTensorDtype::Float16,
                        vec![2048, 128],
                    ),
                ),
            ]));
        }
    }
    AstroDecoderStateCacheLayout::new(layers).expect("valid 24-layer Bonsai-ANE layout")
}

#[test]
fn should_derive_1024_token_blocks_for_2b_ane_and_honor_explicit_override() {
    let manifest = bonsai_2b_manifest_fixture();
    let layout = bonsai_2b_decoder_layout_fixture();
    // 18 DeltaNet layers = ~9.63 MiB boundary; 6 Attention layers = 12 KiB/token ->
    // ceil = 822 -> next power-of-two multiple of 128 dividing 8192 is 1024.
    assert_eq!(
        preferred_block_token_count(&manifest, &layout, None),
        Some(1_024)
    );
    assert_eq!(
        preferred_block_token_count(&manifest, &layout, Some(2_048)),
        Some(2_048)
    );
    assert_eq!(
        preferred_block_token_count(&manifest, &layout, Some(0)),
        Some(1_024)
    );
}

#[test]
fn should_plan_complete_pinned_partial_tail_and_terminal_prefill_stops() {
    // Unaligned prompt: stops at 1024, 2048, partial tail 2499, then final token 2500.
    let stops = plan_prefill_stop_positions(0, 2_500, Some(1_024), &[]);
    assert_eq!(stops, vec![1_024, 2_048, 2_499, 2_500]);
    assert_eq!(next_prefill_stop_position(0, &stops, 2_500), 1_024);
    assert_eq!(next_prefill_stop_position(1_024, &stops, 2_500), 2_048);
    assert_eq!(next_prefill_stop_position(2_048, &stops, 2_500), 2_499);
    assert_eq!(next_prefill_stop_position(2_499, &stops, 2_500), 2_500);

    // Restored partial tail at 2499 continuing to 3200 with a pinned offset at 2800.
    let resumed_stops =
        plan_prefill_stop_positions(2_499, 3_200, Some(1_024), &[2_048, 2_800, 3_200]);
    assert_eq!(resumed_stops, vec![2_800, 3_072, 3_199, 3_200]);

    // Boundary cases: exact block multiple (no partial tail), 1-token prompt, disabled cache,
    // and start_position >= prompt_len.
    assert_eq!(
        plan_prefill_stop_positions(0, 2_048, Some(1_024), &[]),
        vec![1_024, 2_048]
    );
    assert_eq!(plan_prefill_stop_positions(0, 1, Some(1_024), &[]), vec![1]);
    assert_eq!(
        plan_prefill_stop_positions(0, 2_500, None, &[512]),
        vec![2_500]
    );
    assert!(plan_prefill_stop_positions(2_500, 2_500, Some(1_024), &[]).is_empty());
}

#[test]
fn should_distinguish_visual_causal_inputs_by_image_digest_and_reject_mismatches() {
    let make_image = |digest_byte: u8, rows: usize| ProcessedImage {
        encoded_image_sha256: [digest_byte; 32],
        pixel_values: vec![0.0; 4],
        pixel_values_row_count: 1,
        pixel_values_column_count: 4,
        image_grid: ImageGrid {
            temporal_patch_count: 1,
            height_patch_count: 2,
            width_patch_count: 2,
        },
        resized_height_pixels: 32,
        resized_width_pixels: 32,
        image_token_count_after_spatial_merge: rows,
    };
    let tokens = vec![10, 999, 999, 999, 20, 30];
    let req_a = TextInferenceRequest::new(RequestId::new(1), tokens.clone(), 16)
        .with_processed_visual_images(vec![make_image(0xAA, 3)])
        .with_image_pad_token_id(999);
    let req_b = TextInferenceRequest::new(RequestId::new(2), tokens.clone(), 16)
        .with_processed_visual_images(vec![make_image(0xBB, 3)])
        .with_image_pad_token_id(999);
    let plan_a = plan_visual_causal_inputs(&req_a, 4).expect("valid visual plan A");
    let plan_b = plan_visual_causal_inputs(&req_b, 4).expect("valid visual plan B");
    assert_ne!(plan_a[0], plan_b[0]);
    assert_eq!(plan_a[1], plan_b[1]);
    assert_eq!(count_image_pad_tokens(&tokens[..4], Some(999)), 3);
    assert_eq!(count_image_pad_tokens(&tokens, None), 0);

    // Negative: image row count disagrees with <|image_pad|> count in prompt.
    let mismatch_req = TextInferenceRequest::new(RequestId::new(3), tokens, 16)
        .with_processed_visual_images(vec![make_image(0xAA, 2)])
        .with_image_pad_token_id(999);
    assert!(plan_visual_causal_inputs(&mismatch_req, 4).is_err());

    // Text-only request produces an empty causal input plan.
    let text_req = TextInferenceRequest::new(RequestId::new(4), vec![1, 2, 3], 16);
    assert!(plan_visual_causal_inputs(&text_req, 4).unwrap().is_empty());
}
