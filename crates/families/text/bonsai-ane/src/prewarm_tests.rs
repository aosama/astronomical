use std::path::Path;

use model_discovery::families::bonsai_ane::BonsaiAneManifest;

use super::{PrewarmProgramTask, collect_prewarm_program_tasks, prewarm_bonsai_ane_bundle};

const SAMPLE_TEXT_MANIFEST_JSON: &str = r#"{
  "format_version": 1, "architecture": "qwen3_5_bonsai_ane", "model_name": "sample-bonsai-ane",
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
fn should_plan_head_reply_prefill_and_vision_tasks_in_priority_order() {
    let manifest = sample_manifest(true);
    let tasks = collect_prewarm_program_tasks(Path::new("/bundle"), &manifest)
        .expect("full manifest should plan cleanly");

    // 1 output head + 2 chunks × 3 widths + 3 vision buckets = 10 programs.
    assert_eq!(tasks.len(), 10);
    assert!(matches!(tasks[0], PrewarmProgramTask::OutputHead { .. }));

    let decoder_functions: Vec<&str> = tasks[1..7]
        .iter()
        .map(|task| match task {
            PrewarmProgramTask::DecoderBucket(spec) => spec.function_name.as_str(),
            other => panic!("expected decoder bucket, got {other:?}"),
        })
        .collect();
    // `reply_1` must precede `prompt_128` and `prompt_32` so even an
    // interrupted prewarm already warms initial model startup.
    assert_eq!(
        decoder_functions,
        vec![
            "reply_1",
            "reply_1",
            "prompt_128",
            "prompt_128",
            "prompt_32",
            "prompt_32"
        ]
    );

    let vision_functions: Vec<&str> = tasks[7..10]
        .iter()
        .map(|task| match task {
            PrewarmProgramTask::VisionBucket(spec) => spec.function_name.as_str(),
            other => panic!("expected vision bucket, got {other:?}"),
        })
        .collect();
    assert_eq!(
        vision_functions,
        vec!["patches_256", "patches_576", "patches_1024"]
    );
}

#[test]
fn should_plan_text_only_bundle_without_vision_tasks() {
    let manifest = sample_manifest(false);
    let tasks = collect_prewarm_program_tasks(Path::new("/bundle"), &manifest)
        .expect("text-only manifest should plan cleanly");

    assert_eq!(tasks.len(), 7);
    assert!(
        tasks
            .iter()
            .all(|task| !matches!(task, PrewarmProgramTask::VisionBucket(_)))
    );
}

#[test]
fn should_deduplicate_and_prioritize_unsorted_function_widths() {
    let mut manifest = sample_manifest(false);
    manifest.function_widths = vec![32, 1, 128, 32, 1];
    let tasks = collect_prewarm_program_tasks(Path::new("/bundle"), &manifest)
        .expect("unsorted/duplicate widths should plan cleanly");

    let decoder_functions: Vec<&str> = tasks[1..]
        .iter()
        .map(|task| match task {
            PrewarmProgramTask::DecoderBucket(spec) => spec.function_name.as_str(),
            other => panic!("expected decoder bucket, got {other:?}"),
        })
        .collect();
    assert_eq!(
        decoder_functions,
        vec![
            "reply_1",
            "reply_1",
            "prompt_128",
            "prompt_128",
            "prompt_32",
            "prompt_32",
        ]
    );
}

#[test]
fn should_cap_default_background_prewarm_at_32k_and_defer_higher_tiers() {
    let mut manifest = sample_manifest(true);
    manifest.context_slots = 131_072;
    manifest.bank_slots = Some(8_192);
    manifest.context_tiers = vec![8_192, 16_384, 32_768, 65_536, 131_072];
    manifest.function_widths = vec![128, 1];

    let default_tasks = collect_prewarm_program_tasks(Path::new("/bundle"), &manifest)
        .expect("tiered manifest should plan cleanly");

    // 1 head + 4 base 8K + 3 vision + 4 16K + 4 32K = 16 programs (64K/128K deferred).
    assert_eq!(default_tasks.len(), 16);
    assert!(matches!(
        default_tasks[0],
        PrewarmProgramTask::OutputHead { .. }
    ));
    assert!(matches!(
        default_tasks[5],
        PrewarmProgramTask::VisionBucket(_)
    ));
    assert!(matches!(
        default_tasks[7],
        PrewarmProgramTask::VisionBucket(_)
    ));

    let long_context_functions: Vec<&str> = default_tasks[8..]
        .iter()
        .map(|task| match task {
            PrewarmProgramTask::DecoderBucket(spec) => spec.function_name.as_str(),
            other => panic!("expected long-context decoder bucket, got {other:?}"),
        })
        .collect();
    assert_eq!(
        long_context_functions,
        vec![
            "reply_1_ctx16384",
            "reply_1_ctx16384",
            "prompt_128_ctx16384",
            "prompt_128_ctx16384",
            "reply_1_ctx32768",
            "reply_1_ctx32768",
            "prompt_128_ctx32768",
            "prompt_128_ctx32768",
        ]
    );

    let lower_tier_tasks =
        super::collect_prewarm_program_tasks_up_to_tier(Path::new("/bundle"), &manifest, 16_384)
            .expect("explicit 16K ceiling should exclude 32K");
    assert_eq!(lower_tier_tasks.len(), 12);

    let extended_tasks =
        super::collect_prewarm_program_tasks_up_to_tier(Path::new("/bundle"), &manifest, 65_536)
            .expect("explicit 64K ceiling should include 64K");
    assert_eq!(extended_tasks.len(), 20);
}

#[test]
fn should_fail_cleanly_when_prewarm_bundle_directory_is_missing() {
    let outcome = prewarm_bonsai_ane_bundle(Path::new("/nonexistent/bonsai-ane-bundle"));
    assert!(outcome.is_err());
}
