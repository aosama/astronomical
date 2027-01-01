//! Cross-family GPU parity contracts covering dense 4-bit `qwen3_5`, Prism
//! 2-bit group-128 `prism_hadamard_qwen35`, 1-lane sparse MoE `qwen3_5_moe`
//! (resident vs paged `astro_expert_cache`), and Qwen4 Hybrid 4-lane
//! `qwen4_moe` (hyper-connections, Layer-1 N-gram, QSA sparse indexer, and
//! 16-row branching draft-tree verify + rewind).

use std::fs;

use mlx_bridge::MlxArray;
use model_serving::qwen3_5_core::draft_tree_decode::draft_round_target::{
    DraftRoundTarget, EvaluatedTargetTokenChoices, RoundTree,
};
use model_serving::qwen3_5_core::model::prefill_forward::Qwen3_5PrefillForward;
use model_serving::speculative_decoding::tree_rows::TreeRows;
use model_serving::{
    AstroSsdPromptCacheBoundaryCheckpoint, DraftTreeTarget, PerformanceAttribution,
    Qwen3_5ArtifactValidator, Qwen3_5TextModel, RequestDecoderStateStack,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::synthetic_four_family_fixtures::{
    BOUNDARY_PREFILL_TOKENS, COMPACT_PREFILL_TOKENS, SyntheticFamily, assert_logits_finite,
    build_sixteen_row_branching_tree, build_synthetic_fixture, empty_decoder_state,
    fixture_token_ids, initialize_harness_runtime, largest_logit_difference,
    load_model_from_fixture,
};

const DENSE_LOGIT_TOLERANCE: f32 = 0.25;
const PRISM_LOGIT_TOLERANCE: f32 = 0.35;
const MOE_LOGIT_TOLERANCE: f32 = 0.50;
const QWEN4_LOGIT_TOLERANCE: f32 = 0.50;

fn chain_tokens(tree: &TreeRows, row_index: usize) -> Vec<u32> {
    let mut reversed_chain = Vec::new();
    let mut cursor = Some(row_index);
    while let Some(current_row) = cursor {
        reversed_chain.push(tree.token_ids[current_row]);
        cursor = tree.parent_rows[current_row];
    }
    reversed_chain.reverse();
    reversed_chain
}

fn slice_row_logits(runtime: &MlxRuntime, per_row_logits: &MlxArray, row_index: usize) -> MlxArray {
    let vocab_size = per_row_logits.shape()[2];
    runtime
        .slice(
            per_row_logits,
            &[0, row_index as i32, 0],
            &[1, row_index as i32 + 1, vocab_size],
            &[1, 1, 1],
        )
        .expect("single tree row logits should slice")
}

fn prefill_and_capture_boundary(
    model: &Qwen3_5TextModel,
    prompt_tokens: &[u32],
    boundary_position: usize,
) -> (
    RequestDecoderStateStack,
    AstroSsdPromptCacheBoundaryCheckpoint,
) {
    let mut decoder_state = empty_decoder_state(model);
    let outcome = model
        .prefill_chunk_with_boundary_checkpoints_and_performance_attribution(
            prompt_tokens,
            0,
            &mut decoder_state,
            vec![boundary_position],
            boundary_position,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("boundary checkpoint prefill should succeed");
    assert_eq!(outcome.boundary_checkpoints.len(), 1);
    let checkpoint = outcome
        .boundary_checkpoints
        .into_iter()
        .next()
        .expect("one boundary checkpoint should be returned");
    assert_eq!(checkpoint.completed_prefill_chunk_tokens, boundary_position);
    (decoder_state, checkpoint)
}

fn assert_boundary_restore_and_decode_parity(
    model: &Qwen3_5TextModel,
    prompt_tokens: &[u32],
    next_decode_token: u32,
    tolerance: f32,
    family_label: &str,
) {
    let boundary_position = 32_usize;
    let (mut full_prefill_state, boundary_checkpoint) =
        prefill_and_capture_boundary(model, prompt_tokens, boundary_position);
    let full_decode_logits = model
        .forward_chunk(
            &[next_decode_token],
            prompt_tokens.len() as u32,
            &mut full_prefill_state,
        )
        .expect("decode after full prefill should succeed");
    assert_logits_finite(model.runtime(), &full_decode_logits, family_label);

    let mut restored_state = empty_decoder_state(model);
    let prefix_kv_tensors = full_prefill_state
        .extract_astro_ssd_prompt_cache_kv_block_tensors(
            model.runtime(),
            0,
            boundary_position,
            boundary_position,
        )
        .expect("boundary KV block tensors should extract");
    let mut kv_blocks = vec![prefix_kv_tensors];
    let mut recurrent_snapshot_tensors = boundary_checkpoint.recurrent_snapshot_tensors;
    restored_state
        .restore_full_attention_kv_concat(model.runtime(), &mut kv_blocks, boundary_position)
        .expect("boundary KV prefix should restore");
    restored_state
        .absorb_astro_ssd_prompt_cache_recurrent_snapshot(
            model.runtime(),
            &mut recurrent_snapshot_tensors,
        )
        .expect("boundary recurrent snapshot should restore");
    restored_state
        .materialize_restored_astro_ssd_prompt_cache_state(model.runtime())
        .expect("restored boundary state should materialize");
    let tail_tokens = &prompt_tokens[boundary_position..];
    let tail_logits = model
        .forward_chunk(tail_tokens, boundary_position as u32, &mut restored_state)
        .expect("tail prefill after restored boundary should succeed");
    assert_logits_finite(model.runtime(), &tail_logits, family_label);

    let mut continuous_state = empty_decoder_state(model);
    let continuous_logits = model
        .forward_chunk(prompt_tokens, 0, &mut continuous_state)
        .expect("continuous reference prefill should succeed");
    let boundary_diff = largest_logit_difference(model.runtime(), &tail_logits, &continuous_logits);
    assert!(
        boundary_diff <= tolerance,
        "{family_label}: boundary restore diff {boundary_diff:.5} exceeds {tolerance}"
    );
    let restored_decode_logits = model
        .forward_chunk(
            &[next_decode_token],
            prompt_tokens.len() as u32,
            &mut restored_state,
        )
        .expect("decode after restored boundary should succeed");
    let decode_diff = largest_logit_difference(
        model.runtime(),
        &restored_decode_logits,
        &full_decode_logits,
    );
    assert!(
        decode_diff <= tolerance,
        "{family_label}: boundary decode diff {decode_diff:.5} exceeds {tolerance}"
    );
}

fn prefilled_state(model: &Qwen3_5TextModel, prompt_tokens: &[u32]) -> RequestDecoderStateStack {
    let mut state = empty_decoder_state(model);
    model
        .forward_chunk(prompt_tokens, 0, &mut state)
        .expect("prompt prefill before tree verify should succeed");
    state
}

fn assert_sampled_tree_rows_match_direct(
    model: &Qwen3_5TextModel,
    prompt_tokens: &[u32],
    tree: &TreeRows,
    per_row_logits: &MlxArray,
    sampled_rows: &[usize],
    tolerance: f32,
    family_label: &str,
) {
    let anchor_position = prompt_tokens.len() as u32;
    assert_logits_finite(model.runtime(), per_row_logits, family_label);
    for &sampled_row in sampled_rows {
        let mut sequential_state = prefilled_state(model, prompt_tokens);
        let chain = chain_tokens(tree, sampled_row);
        let expected_logits = model
            .forward_chunk(&chain, anchor_position, &mut sequential_state)
            .expect("sequential chain forward should succeed");
        let actual_row_logits = slice_row_logits(model.runtime(), per_row_logits, sampled_row);
        let row_diff =
            largest_logit_difference(model.runtime(), &actual_row_logits, &expected_logits);
        assert!(
            row_diff <= tolerance,
            "{family_label} tree row {sampled_row}: diff {row_diff:.5} exceeds {tolerance}"
        );
    }
}

fn assert_rewound_state_matches_direct_chain(
    model: &Qwen3_5TextModel,
    prompt_tokens: &[u32],
    tree: &TreeRows,
    kept_rows: &[usize],
    probe_token: u32,
    tree_state: &mut RequestDecoderStateStack,
    tolerance: f32,
    family_label: &str,
) {
    let anchor_position = prompt_tokens.len() as u32;
    let rewound_next_logits = model
        .forward_chunk(
            &[probe_token],
            anchor_position + kept_rows.len() as u32,
            tree_state,
        )
        .expect("decode after tree rewind should succeed");
    let mut direct_state = prefilled_state(model, prompt_tokens);
    let kept_chain: Vec<u32> = kept_rows.iter().map(|row| tree.token_ids[*row]).collect();
    model
        .forward_chunk(&kept_chain, anchor_position, &mut direct_state)
        .expect("direct kept-chain forward should succeed");
    let direct_next_logits = model
        .forward_chunk(
            &[probe_token],
            anchor_position + kept_rows.len() as u32,
            &mut direct_state,
        )
        .expect("decode after direct kept chain should succeed");
    let rewind_diff =
        largest_logit_difference(model.runtime(), &rewound_next_logits, &direct_next_logits);
    assert!(
        rewind_diff <= tolerance,
        "{family_label} tree rewind: diff {rewind_diff:.5} exceeds {tolerance}"
    );
}

fn assert_single_stream_tree_verify_and_rewind(
    model: &mut Qwen3_5TextModel,
    prompt_tokens: &[u32],
    anchor_token_id: u32,
    tolerance: f32,
    family_label: &str,
) {
    model
        .enable_draft_tree_verification()
        .expect("draft-tree verification should enable");
    let tree = build_sixteen_row_branching_tree(anchor_token_id);
    let anchor_position = prompt_tokens.len() as u32;
    let mut tree_state = prefilled_state(model, prompt_tokens);
    let verification = model
        .verify_draft_tree_resolving_expert_routes(
            &tree,
            anchor_position,
            &mut tree_state,
            &[],
            &mut PerformanceAttribution::disabled(),
        )
        .expect("16-row draft-tree verify should succeed");
    assert_sampled_tree_rows_match_direct(
        model,
        prompt_tokens,
        &tree,
        &verification.per_row_logits,
        &[0, 2, 5, 11, 13, 15],
        tolerance,
        family_label,
    );
    let kept_rows = [0, 3, 8, 13];
    let probe_token = fixture_token_ids(1, 2_048)[0];
    model
        .commit_draft_tree(&mut tree_state, verification, &kept_rows)
        .expect("16-row draft-tree commit/rewind should succeed");
    assert_rewound_state_matches_direct_chain(
        model,
        prompt_tokens,
        &tree,
        &kept_rows,
        probe_token,
        &mut tree_state,
        tolerance,
        family_label,
    );
}

#[test]
#[serial]
fn should_preserve_dense_qwen35_prefill_decode_and_tree_verify_parity() {
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(
        &runtime,
        SyntheticFamily::DenseQwen35,
        BOUNDARY_PREFILL_TOKENS,
    );
    let mut model = load_model_from_fixture(runtime, &fixture, true);
    let short_prompt = &fixture.prompt_tokens[..COMPACT_PREFILL_TOKENS];
    let decode_token = fixture_token_ids(1, 900)[0];

    assert_boundary_restore_and_decode_parity(
        &model,
        short_prompt,
        decode_token,
        DENSE_LOGIT_TOLERANCE,
        SyntheticFamily::DenseQwen35.label(),
    );
    let mut long_state = empty_decoder_state(&model);
    let long_logits = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut long_state)
        .expect("T=576 boundary prefill should succeed");
    assert_logits_finite(model.runtime(), &long_logits, "qwen3_5 T=576");
    assert_single_stream_tree_verify_and_rewind(
        &mut model,
        short_prompt,
        fixture.anchor_token_id,
        DENSE_LOGIT_TOLERANCE,
        SyntheticFamily::DenseQwen35.label(),
    );
}

fn assert_prism_boundary_restore_and_decode_parity(
    model: &prism_ternary::forward::PrismTernaryModel,
    prompt_tokens: &[u32],
    next_decode_token: u32,
    family_label: &str,
) {
    let boundary_position = 32_usize;
    let mut full_state = model
        .empty_decoder_state(256)
        .expect("prism decoder state allocates");
    let outcome = model
        .prefill_chunk_with_boundary_checkpoints(
            prompt_tokens,
            0,
            &mut full_state,
            vec![boundary_position],
            boundary_position,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("prism boundary checkpoint prefill should succeed");
    assert_eq!(outcome.boundary_checkpoints.len(), 1);
    let checkpoint = outcome
        .boundary_checkpoints
        .into_iter()
        .next()
        .expect("one boundary checkpoint should be returned");
    let full_decode_logits = model
        .forward_chunk(
            &[next_decode_token],
            prompt_tokens.len() as u32,
            &mut full_state,
        )
        .expect("prism decode after full prefill should succeed");
    assert_logits_finite(&model.runtime, &full_decode_logits, family_label);

    let mut restored_state = restore_prism_boundary_state(
        model,
        &full_state,
        checkpoint.recurrent_snapshot_tensors,
        boundary_position,
    );
    let tail_logits = model
        .forward_chunk(
            &prompt_tokens[boundary_position..],
            boundary_position as u32,
            &mut restored_state,
        )
        .expect("prism tail prefill succeeds");
    let mut continuous_state = model
        .empty_decoder_state(256)
        .expect("prism continuous state allocates");
    let continuous_logits = model
        .forward_chunk(prompt_tokens, 0, &mut continuous_state)
        .expect("prism continuous prefill succeeds");
    let boundary_diff = largest_logit_difference(&model.runtime, &tail_logits, &continuous_logits);
    assert!(
        boundary_diff <= PRISM_LOGIT_TOLERANCE,
        "{family_label}: boundary restore diff {boundary_diff:.5} exceeds {PRISM_LOGIT_TOLERANCE}"
    );
    let restored_decode_logits = model
        .forward_chunk(
            &[next_decode_token],
            prompt_tokens.len() as u32,
            &mut restored_state,
        )
        .expect("prism decode after restore succeeds");
    let decode_diff =
        largest_logit_difference(&model.runtime, &restored_decode_logits, &full_decode_logits);
    assert!(
        decode_diff <= PRISM_LOGIT_TOLERANCE,
        "{family_label}: boundary decode diff {decode_diff:.5} exceeds {PRISM_LOGIT_TOLERANCE}"
    );
}

fn restore_prism_boundary_state(
    model: &prism_ternary::forward::PrismTernaryModel,
    full_state: &model_serving::RequestDecoderStateStack,
    mut rec_snapshot: std::collections::HashMap<String, MlxArray>,
    boundary_position: usize,
) -> model_serving::RequestDecoderStateStack {
    let mut restored_state = model
        .empty_decoder_state(256)
        .expect("prism restored state allocates");
    let prefix_kv = full_state
        .extract_astro_ssd_prompt_cache_kv_block_tensors(
            &model.runtime,
            0,
            boundary_position,
            boundary_position,
        )
        .expect("prism boundary KV block extracts");
    let mut kv_blocks = vec![prefix_kv];
    restored_state
        .restore_full_attention_kv_concat(&model.runtime, &mut kv_blocks, boundary_position)
        .expect("prism KV restores");
    restored_state
        .absorb_astro_ssd_prompt_cache_recurrent_snapshot(&model.runtime, &mut rec_snapshot)
        .expect("prism recurrent snapshot restores");
    restored_state
        .materialize_restored_astro_ssd_prompt_cache_state(&model.runtime)
        .expect("prism restored state materializes");
    restored_state
}

fn assert_prism_tree_verify_and_rewind(
    model: &mut prism_ternary::forward::PrismTernaryModel,
    prompt_tokens: &[u32],
    anchor_token_id: u32,
    family_label: &str,
) {
    model
        .enable_draft_tree_verification()
        .expect("prism draft-tree verification enables");
    let tree = build_sixteen_row_branching_tree(anchor_token_id);
    let anchor_position = prompt_tokens.len() as u32;
    let mut tree_state = model
        .empty_decoder_state(256)
        .expect("prism tree state allocates");
    model
        .forward_chunk(prompt_tokens, 0, &mut tree_state)
        .expect("prism prompt prefill before tree verify succeeds");
    let verification = model
        .verify_draft_tree(&tree, anchor_position, &mut tree_state, &[])
        .expect("prism 16-row tree verify succeeds");
    model
        .runtime
        .evaluate_arrays(&[&verification.per_row_logits])
        .expect("prism tree logits evaluate");
    assert_logits_finite(&model.runtime, &verification.per_row_logits, family_label);
    for &sampled_row in &[0, 2, 5, 11, 13, 15] {
        let mut seq_state = model
            .empty_decoder_state(256)
            .expect("prism seq state allocates");
        model
            .forward_chunk(prompt_tokens, 0, &mut seq_state)
            .expect("prism seq prefill succeeds");
        let chain = chain_tokens(&tree, sampled_row);
        let expected_logits = model
            .forward_chunk(&chain, anchor_position, &mut seq_state)
            .expect("prism chain forward succeeds");
        let actual_row_logits =
            slice_row_logits(&model.runtime, &verification.per_row_logits, sampled_row);
        let row_diff =
            largest_logit_difference(&model.runtime, &actual_row_logits, &expected_logits);
        assert!(
            row_diff <= PRISM_LOGIT_TOLERANCE,
            "{family_label} tree row {sampled_row}: diff {row_diff:.5} exceeds {PRISM_LOGIT_TOLERANCE}"
        );
    }
    let kept_rows = [0, 3, 8, 13];
    let probe_token = fixture_token_ids(1, 2_048)[0];
    model
        .commit_draft_tree(&mut tree_state, verification, &kept_rows)
        .expect("prism tree commit/rewind succeeds");
    let rewound_next_logits = model
        .forward_chunk(
            &[probe_token],
            anchor_position + kept_rows.len() as u32,
            &mut tree_state,
        )
        .expect("prism decode after rewind succeeds");
    let mut direct_state = model
        .empty_decoder_state(256)
        .expect("prism direct state allocates");
    model
        .forward_chunk(prompt_tokens, 0, &mut direct_state)
        .expect("prism direct prefill succeeds");
    let kept_chain: Vec<u32> = kept_rows.iter().map(|row| tree.token_ids[*row]).collect();
    model
        .forward_chunk(&kept_chain, anchor_position, &mut direct_state)
        .expect("prism direct kept-chain succeeds");
    let direct_next_logits = model
        .forward_chunk(
            &[probe_token],
            anchor_position + kept_rows.len() as u32,
            &mut direct_state,
        )
        .expect("prism decode after direct chain succeeds");
    let rewind_diff =
        largest_logit_difference(&model.runtime, &rewound_next_logits, &direct_next_logits);
    assert!(
        rewind_diff <= PRISM_LOGIT_TOLERANCE,
        "{family_label} tree rewind: diff {rewind_diff:.5} exceeds {PRISM_LOGIT_TOLERANCE}"
    );
}

#[test]
#[serial]
fn should_preserve_prism_ternary_prefill_decode_and_tree_verify_parity() {
    use prism_ternary::PrismTernaryArtifactValidator;
    use prism_ternary::forward::PrismTernaryModel;

    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(
        &runtime,
        SyntheticFamily::PrismTernary,
        BOUNDARY_PREFILL_TOKENS,
    );
    let mut artifact = PrismTernaryArtifactValidator::new()
        .validate(&fixture.model_directory, 64)
        .expect("prism-ternary should validate synthetic fixture");
    let mut model = PrismTernaryModel::load_from_artifact(
        runtime,
        &mut artifact,
        false,
        256,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("prism-ternary should load synthetic fixture");
    let short_prompt = &fixture.prompt_tokens[..COMPACT_PREFILL_TOKENS];
    let decode_token = fixture_token_ids(1, 901)[0];
    let family_label = SyntheticFamily::PrismTernary.label();

    assert_prism_boundary_restore_and_decode_parity(
        &model,
        short_prompt,
        decode_token,
        family_label,
    );
    let mut long_state = model
        .empty_decoder_state(256)
        .expect("prism long state allocates");
    let long_logits = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut long_state)
        .expect("Prism T=576 boundary prefill should succeed");
    assert_logits_finite(&model.runtime, &long_logits, "prism_hadamard_qwen35 T=576");
    assert_prism_tree_verify_and_rewind(
        &mut model,
        short_prompt,
        fixture.anchor_token_id,
        family_label,
    );
}

#[test]
#[serial]
fn should_preserve_sparse_qwen35_moe_resident_and_paged_parity() {
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(
        &runtime,
        SyntheticFamily::SparseQwen35Moe,
        COMPACT_PREFILL_TOKENS,
    );
    let mut resident_model = load_model_from_fixture(runtime, &fixture, true);
    let mut resident_state = empty_decoder_state(&resident_model);
    let resident_logits = resident_model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut resident_state)
        .expect("resident sparse MoE prefill should succeed");
    assert_logits_finite(
        resident_model.runtime(),
        &resident_logits,
        "qwen3_5_moe resident",
    );

    let paged_model = load_model_from_fixture(initialize_harness_runtime(), &fixture, false);
    assert!(
        paged_model.expert_pager.is_some(),
        "sparse MoE fixture should attach an expert pager"
    );
    if let Some(expert_pager) = paged_model.expert_pager.as_ref() {
        for layer_index in 0..expert_pager.layer_count() {
            paged_model.remove_retained_expert_layer(layer_index);
        }
    }
    assert!(
        !paged_model.all_streamable_weights_are_resident(),
        "paged astro_expert_cache path must not report all experts resident"
    );
    let mut paged_state = empty_decoder_state(&paged_model);
    let paged_logits = paged_model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut paged_state)
        .expect("paged astro_expert_cache MoE prefill should succeed");
    let parity_diff =
        largest_logit_difference(paged_model.runtime(), &resident_logits, &paged_logits);
    assert!(
        parity_diff <= MOE_LOGIT_TOLERANCE,
        "qwen3_5_moe resident vs paged diff {parity_diff:.5} exceeds {MOE_LOGIT_TOLERANCE}"
    );
    assert_single_stream_tree_verify_and_rewind(
        &mut resident_model,
        &fixture.prompt_tokens,
        fixture.anchor_token_id,
        MOE_LOGIT_TOLERANCE,
        SyntheticFamily::SparseQwen35Moe.label(),
    );
}

#[test]
#[serial]
fn should_preserve_qwen4_hybrid_four_lane_ngram_qsa_and_tree_rewind_parity() {
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(
        &runtime,
        SyntheticFamily::Qwen4HybridFourLane,
        COMPACT_PREFILL_TOKENS,
    );
    let mut model = load_model_from_fixture(runtime, &fixture, true);
    model
        .enable_draft_tree_verification()
        .expect("Qwen4 draft-tree verification should enable");
    let tree = build_sixteen_row_branching_tree(fixture.anchor_token_id);
    let anchor_position = fixture.prompt_tokens.len() as u32;
    let mut base_state = empty_decoder_state(&model);
    let prefill_logits = model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut base_state)
        .expect("Qwen4 4-lane prefill with N-gram and QSA should succeed");
    assert_logits_finite(model.runtime(), &prefill_logits, "qwen4_moe prefill");

    let mut tree_state = prefilled_state(&model, &fixture.prompt_tokens);
    let mut round_tree = RoundTree::greedy(&tree, anchor_position, &[]);
    round_tree.retain_raw_logits_for_constraints = true;
    let verified = model
        .verify_round_tree(round_tree, &mut tree_state)
        .expect("Qwen4 16-row branching tree verify should succeed");
    let EvaluatedTargetTokenChoices::RawLogits { per_row_logits } = verified.target_token_choices
    else {
        panic!("expected raw logits from constrained Qwen4 round tree verify");
    };
    assert_sampled_tree_rows_match_direct(
        &model,
        &fixture.prompt_tokens,
        &tree,
        &per_row_logits,
        &[0, 1, 4, 9, 14, 15],
        QWEN4_LOGIT_TOLERANCE,
        SyntheticFamily::Qwen4HybridFourLane.label(),
    );
    let kept_rows = [0, 3, 8, 13];
    let probe_token = fixture_token_ids(1, 2_222)[0];
    model
        .commit_round_tree(&mut tree_state, verified.commit, &kept_rows)
        .expect("Qwen4 16-row tree commit/rewind should succeed");
    assert_rewound_state_matches_direct_chain(
        &model,
        &fixture.prompt_tokens,
        &tree,
        &kept_rows,
        probe_token,
        &mut tree_state,
        QWEN4_LOGIT_TOLERANCE,
        SyntheticFamily::Qwen4HybridFourLane.label(),
    );
}

#[test]
fn should_reject_corrupted_synthetic_fixture_manifest_cleanly() {
    let corrupted_dir = tempfile::tempdir().expect("corrupted fixture tempdir should create");
    fs::write(corrupted_dir.path().join("config.json"), b"{not valid json")
        .expect("corrupted config writes");
    fs::write(corrupted_dir.path().join("tokenizer.json"), b"{}").expect("tokenizer stub writes");
    fs::write(
        corrupted_dir.path().join("model.safetensors.index.json"),
        b"{}",
    )
    .expect("corrupted index writes");
    let validation_error = Qwen3_5ArtifactValidator::new()
        .validate(corrupted_dir.path(), 64)
        .expect_err("corrupted synthetic fixture manifest must be rejected");
    assert!(!validation_error.public_failure_reason().is_empty());
}
