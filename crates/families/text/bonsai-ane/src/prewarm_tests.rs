use std::path::Path;

use model_discovery::families::bonsai_ane::BonsaiAneManifest;

use super::{
    ANED_PER_APP_CACHE_BUDGET_BYTES, ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES, PrewarmProgramTask,
    collect_budgeted_prewarm_plan, collect_startup_prewarm_tasks,
    estimate_startup_aned_footprint_bytes, estimate_wider_prefill_aned_footprint_bytes,
    prewarm_bonsai_ane_bundle, should_warm_wider_prefill_buckets,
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
fn should_plan_default_16k_startup_tier_when_declared_and_base_tier_otherwise() {
    let mut manifest = sample_manifest(true);
    manifest.context_slots = 131_072;
    manifest.bank_slots = Some(8_192);
    manifest.context_tiers = vec![8_192, 16_384, 32_768, 65_536, 131_072];
    manifest.function_widths = vec![128, 32, 1, 32];

    let startup_tasks = collect_startup_prewarm_tasks(Path::new("/bundle"), &manifest)
        .expect("startup prewarm tasks");
    // 1 output_head + 2 chunks × (`reply_1_ctx16384`, `prompt_32_ctx16384`) = 5 tasks (no `prompt_128`, vision, or 32K+).
    assert_eq!(startup_tasks.len(), 5);
    assert!(matches!(
        startup_tasks[0],
        PrewarmProgramTask::OutputHead { .. }
    ));

    let decoder_names: Vec<&str> = startup_tasks[1..]
        .iter()
        .map(|task| match task {
            PrewarmProgramTask::DecoderBucket(spec) => spec.function_name.as_str(),
            other => panic!("expected decoder bucket, got {other:?}"),
        })
        .collect();
    assert_eq!(
        decoder_names,
        vec![
            "reply_1_ctx16384",
            "reply_1_ctx16384",
            "prompt_32_ctx16384",
            "prompt_32_ctx16384"
        ]
    );

    let single_tier = sample_manifest(false);
    let single_tasks = collect_startup_prewarm_tasks(Path::new("/bundle"), &single_tier)
        .expect("single-tier prewarm tasks");
    let single_names: Vec<&str> = single_tasks[1..]
        .iter()
        .map(|task| match task {
            PrewarmProgramTask::DecoderBucket(spec) => spec.function_name.as_str(),
            other => panic!("expected decoder bucket, got {other:?}"),
        })
        .collect();
    assert_eq!(
        single_names,
        vec!["reply_1", "reply_1", "prompt_32", "prompt_32"]
    );
}

#[test]
fn should_plan_decode_only_bundle_when_no_multi_token_width_is_declared() {
    let mut manifest = sample_manifest(false);
    manifest.function_widths = vec![1];
    let startup_tasks = collect_startup_prewarm_tasks(Path::new("/bundle"), &manifest)
        .expect("decode-only manifest");
    assert_eq!(startup_tasks.len(), 3);
}

#[test]
fn should_estimate_aned_footprint_and_skip_oversized_bundles_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("astronomical-ane-model.json"),
        SAMPLE_TEXT_MANIFEST_JSON,
    )
    .expect("write manifest");
    let manifest = sample_manifest(false);

    for name in [
        "output_head.mlmodelc",
        "chunk_00.mlmodelc",
        "chunk_01.mlmodelc",
    ] {
        let weights_dir = dir.path().join(name).join("weights");
        std::fs::create_dir_all(&weights_dir).expect("mkdir");
        let file = std::fs::File::create(weights_dir.join("weight.bin")).expect("create");
        file.set_len(1_000_000_000).expect("sparse 1B-byte file");
    }
    // 1 GB head + 2 startup widths × (1 GB + 1 GB) = 5,000,000,000 bytes > 3.5 GB budget.
    let estimated = estimate_startup_aned_footprint_bytes(dir.path(), &manifest);
    assert_eq!(estimated, 5_000_000_000);
    assert!(estimated > ANED_PER_APP_CACHE_BUDGET_BYTES);

    // Oversized bundle skips Core ML compilation immediately with 0 compiled programs.
    let summary = prewarm_bonsai_ane_bundle(dir.path()).expect("oversized prewarm skips cleanly");
    assert_eq!(summary.compiled_program_count, 0);
    assert!(summary.skipped_over_budget);
}

#[test]
fn should_greedily_include_dflash2_in_prewarm_plan_only_when_combined_bytes_fit_budget() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut manifest = sample_manifest(false);
    manifest.context_slots = 131_072;
    manifest.bank_slots = Some(8_192);
    manifest.context_tiers = vec![8_192, 16_384, 32_768];
    let mut drafter = crate::dflash_speculation::tests::sample_drafter_manifest();
    drafter.hidden_channels = manifest.hidden_channels;
    drafter.target_layer_ids = vec![1, 3];
    manifest.drafter = Some(drafter);

    for (name, bytes) in [
        ("output_head.mlmodelc", 200_000_000_u64),
        ("chunk_00.mlmodelc", 500_000_000),
        ("chunk_01.mlmodelc", 500_000_000),
        ("drafter.mlmodelc", 300_000_000),
    ] {
        let weights_dir = dir.path().join(name).join("weights");
        std::fs::create_dir_all(&weights_dir).expect("mkdir");
        let file = std::fs::File::create(weights_dir.join("weight.bin")).expect("create");
        file.set_len(bytes).expect("sparse file");
    }
    // Startup: 0.2 + 2*(0.5+0.5) = 2.2B bytes.
    // DFlash2: 0.3 + 2*0.2 + (0.5+0.5) = 1.7B bytes -> total 3.9B bytes.
    let full_plan = collect_budgeted_prewarm_plan(dir.path(), &manifest, 4_000_000_000)
        .expect("full plan fits 4B budget");
    assert!(!full_plan.skipped_over_budget);
    // 5 startup + (1 drafter + 2 speculative heads + 2 chunk verify_8_ctx16384) = 10 tasks.
    assert_eq!(full_plan.tasks.len(), 10);
    assert_eq!(full_plan.estimated_cached_bytes, 3_900_000_000);

    // Tighter 3.5 GB budget keeps all 5 startup tasks and omits DFlash2 cleanly.
    let startup_only_plan =
        collect_budgeted_prewarm_plan(dir.path(), &manifest, ANED_PER_APP_CACHE_BUDGET_BYTES)
            .expect("startup fits 3.5 GB budget");
    assert!(!startup_only_plan.skipped_over_budget);
    assert_eq!(startup_only_plan.tasks.len(), 5);
    assert_eq!(startup_only_plan.estimated_cached_bytes, 2_200_000_000);
}

#[test]
fn should_fail_cleanly_when_prewarm_bundle_directory_is_missing() {
    let outcome = prewarm_bonsai_ane_bundle(Path::new("/nonexistent/bonsai-ane-bundle"));
    assert!(outcome.is_err());
}

#[test]
fn should_gate_wider_prefill_warmup_on_combined_startup_dflash2_and_wider_footprint() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut manifest = sample_manifest(false);
    let mut drafter = crate::dflash_speculation::tests::sample_drafter_manifest();
    drafter.hidden_channels = manifest.hidden_channels;
    drafter.target_layer_ids = vec![1, 3];
    manifest.drafter = Some(drafter);

    // 2B uint4-like sizes: 245 MB head, 2 × 339 MB chunks, 217 MB drafter.
    // Startup (1.601 GB) + DFlash2 (1.385 GB) + prompt_128 (0.678 GB) = 3.664 GB > 3.25 GiB:
    // wider prefill MUST stay disabled so prompt_128 does not evict reply_1 from aned!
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
        estimate_wider_prefill_aned_footprint_bytes(dir.path(), &manifest),
        678_000_000
    );
    assert!(!should_warm_wider_prefill_buckets(dir.path(), &manifest));

    // Tiny compact bundle well below 3.25 GiB enables wider prefill warmup.
    for (name, bytes) in [
        ("output_head.mlmodelc", 80_000_000_u64),
        ("chunk_00.mlmodelc", 120_000_000),
        ("chunk_01.mlmodelc", 120_000_000),
        ("drafter.mlmodelc", 80_000_000),
    ] {
        std::fs::File::create(dir.path().join(name).join("weights").join("weight.bin"))
            .expect("truncate")
            .set_len(bytes)
            .expect("sparse");
    }
    const { assert!(ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES < ANED_PER_APP_CACHE_BUDGET_BYTES) };
    assert!(should_warm_wider_prefill_buckets(dir.path(), &manifest));
}
