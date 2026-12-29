use model_discovery::families::bonsai_ane::BonsaiAneManifest;

use super::{
    ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES, estimate_startup_aned_footprint_bytes,
    estimate_wider_prefill_aned_footprint_bytes, should_warm_wider_prefill_buckets,
};

const SAMPLE_TEXT_MANIFEST_JSON: &str = r#"{
  "format_version": 1, "architecture": "bonsai_ane", "model_name": "sample-bonsai-ane",
  "hidden_channels": 2048, "intermediate_channels": 6144, "vocabulary_size": 248320,
  "lexicon_slice_count": 16, "context_slots": 8192, "rms_norm_epsilon": 1e-6,
  "rotation_block_size": 512, "rotary_pair_count": 32, "rotary_base": 10000000.0,
  "deltanet_head_count": 16, "deltanet_key_dimension": 128, "deltanet_value_dimension": 128,
  "deltanet_conv_kernel_width": 4, "deltanet_recurrence_chunk_tokens": 64,
  "attention_query_heads": 8, "attention_key_value_heads": 2, "attention_head_dimension": 256,
  "attention_rotary_dimension": 64, "function_widths": [128, 32, 1],
  "publish_recurrence_output_for_multi_token": true,
  "output_head_file": "output_head.mlmodelc", "embed_tokens_file": "embed_tokens.bin",
  "chunks": [
    {"file_name": "chunk_00.mlmodelc", "layer_kinds": ["deltanet", "attention"]},
    {"file_name": "chunk_01.mlmodelc", "layer_kinds": ["deltanet", "attention"]}
  ]
}"#;

pub(crate) fn sample_manifest(with_vision: bool) -> BonsaiAneManifest {
    let mut manifest: BonsaiAneManifest =
        serde_json::from_str(SAMPLE_TEXT_MANIFEST_JSON).expect("sample manifest json should parse");
    if with_vision {
        manifest.vision = Some(crate::vision::tests::sample_vision_manifest());
    }
    manifest
}

#[test]
fn should_gate_wider_prefill_warmup_on_combined_startup_dflash2_and_wider_footprint() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut manifest = sample_manifest(false);
    let mut drafter = crate::dflash_speculation::tests::sample_drafter_manifest();
    drafter.hidden_channels = manifest.hidden_channels;
    drafter.target_layer_ids = vec![1, 3];
    manifest.drafter = Some(drafter);

    for (name, bytes) in [
        ("output_head.mlmodelc", 245_000_000_u64),
        ("chunk_00.mlmodelc", 339_000_000),
        ("chunk_01.mlmodelc", 339_000_000),
        ("drafter.mlmodelc", 217_000_000),
    ] {
        let weights_dir = dir.path().join(name).join("weights");
        std::fs::create_dir_all(&weights_dir).expect("mkdir");
        std::fs::File::create(weights_dir.join("weight.bin"))
            .expect("create")
            .set_len(bytes)
            .expect("sparse");
    }
    assert_eq!(
        estimate_startup_aned_footprint_bytes(dir.path(), &manifest),
        1_601_000_000
    );
    assert_eq!(
        estimate_wider_prefill_aned_footprint_bytes(dir.path(), &manifest),
        678_000_000
    );
    assert!(!should_warm_wider_prefill_buckets(dir.path(), &manifest));

    // Compact bundle under the 3.25 GB ceiling admits wider prefill cleanly.
    for (name, bytes) in [
        ("output_head.mlmodelc", 100_000_000_u64),
        ("chunk_00.mlmodelc", 150_000_000),
        ("chunk_01.mlmodelc", 150_000_000),
        ("drafter.mlmodelc", 100_000_000),
    ] {
        let weight_path = dir.path().join(name).join("weights").join("weight.bin");
        std::fs::File::create(weight_path)
            .expect("create")
            .set_len(bytes)
            .expect("sparse");
    }
    assert!(should_warm_wider_prefill_buckets(dir.path(), &manifest));

    // Decode-only manifest has no wider prefill width to warm.
    manifest.function_widths = vec![1];
    assert_eq!(
        estimate_wider_prefill_aned_footprint_bytes(dir.path(), &manifest),
        0
    );
    assert!(!should_warm_wider_prefill_buckets(dir.path(), &manifest));
    const { assert!(ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES > 0) };
}
