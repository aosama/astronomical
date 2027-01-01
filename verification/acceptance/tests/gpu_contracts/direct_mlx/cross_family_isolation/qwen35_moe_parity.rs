//! Isolated `qwen35-moe` resident, paged `astro_expert_cache`, and draft-tree
//! verify/rewind parity contract.

use model_serving::PerformanceAttribution;
use serial_test::serial;

use super::four_family_parity_contracts::{chain_tokens, slice_row_logits};
use super::synthetic_four_family_fixtures::{
    COMPACT_PREFILL_TOKENS, SyntheticFamily, assert_logits_finite,
    build_sixteen_row_branching_tree, build_synthetic_fixture, fixture_token_ids,
    initialize_harness_runtime, largest_logit_difference,
};

const MOE_LOGIT_TOLERANCE: f32 = 0.50;

#[test]
#[serial]
fn should_preserve_sparse_qwen35_moe_resident_and_paged_parity() {
    let runtime = initialize_harness_runtime();
    let fixture = build_synthetic_fixture(
        &runtime,
        SyntheticFamily::SparseQwen35Moe,
        COMPACT_PREFILL_TOKENS,
    );
    let mut resident_artifact = qwen35_moe::Qwen35MoeArtifactValidator::new()
        .validate(&fixture.model_directory, 64)
        .expect("qwen35-moe should validate synthetic fixture");
    let mut resident_model = qwen35_moe::forward::Qwen35MoeModel::load_from_artifact(
        runtime,
        &mut resident_artifact,
        &fixture.model_directory,
        false,
        256,
        true,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("qwen35-moe should load resident synthetic fixture");
    let mut resident_state = resident_model
        .empty_decoder_state(256)
        .expect("resident state allocates");
    let resident_logits = resident_model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut resident_state)
        .expect("resident sparse MoE prefill should succeed");
    assert_logits_finite(
        &resident_model.runtime,
        &resident_logits,
        "qwen3_5_moe resident",
    );

    let paged_runtime = initialize_harness_runtime();
    let mut paged_artifact = qwen35_moe::Qwen35MoeArtifactValidator::new()
        .validate(&fixture.model_directory, 64)
        .expect("qwen35-moe should validate paged synthetic fixture");
    let paged_model = qwen35_moe::forward::Qwen35MoeModel::load_from_artifact(
        paged_runtime,
        &mut paged_artifact,
        &fixture.model_directory,
        false,
        256,
        false,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("qwen35-moe should load paged synthetic fixture");
    assert!(
        !paged_model.all_streamable_weights_are_resident(),
        "paged astro_expert_cache path must not report all experts resident"
    );
    let mut paged_state = paged_model
        .empty_decoder_state(256)
        .expect("paged state allocates");
    let paged_logits = paged_model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut paged_state)
        .expect("paged astro_expert_cache MoE prefill should succeed");
    let parity_diff =
        largest_logit_difference(&paged_model.runtime, &resident_logits, &paged_logits);
    assert!(
        parity_diff <= MOE_LOGIT_TOLERANCE,
        "qwen3_5_moe resident vs paged diff {parity_diff:.5} exceeds {MOE_LOGIT_TOLERANCE}"
    );
    resident_model
        .enable_draft_tree_verification()
        .expect("qwen35-moe draft-tree verification enables");
    let tree = build_sixteen_row_branching_tree(fixture.anchor_token_id);
    let anchor_position = fixture.prompt_tokens.len() as u32;
    let mut tree_state = resident_model
        .empty_decoder_state(256)
        .expect("tree state allocates");
    resident_model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut tree_state)
        .expect("tree base prefill succeeds");
    let verification = resident_model
        .verify_draft_tree(&tree, anchor_position, &mut tree_state, &[])
        .expect("qwen35-moe 16-row tree verify succeeds");
    resident_model
        .runtime
        .evaluate_arrays(&[&verification.per_row_logits])
        .expect("tree logits evaluate");
    assert_logits_finite(
        &resident_model.runtime,
        &verification.per_row_logits,
        SyntheticFamily::SparseQwen35Moe.label(),
    );
    for &sampled_row in &[0, 2, 5, 11, 13, 15] {
        let mut sequential_state = resident_model
            .empty_decoder_state(256)
            .expect("sequential state allocates");
        resident_model
            .forward_chunk(&fixture.prompt_tokens, 0, &mut sequential_state)
            .expect("sequential base prefill succeeds");
        let chain = chain_tokens(&tree, sampled_row);
        let expected_logits = resident_model
            .forward_chunk(&chain, anchor_position, &mut sequential_state)
            .expect("sequential chain forward succeeds");
        let actual_row_logits = slice_row_logits(
            &resident_model.runtime,
            &verification.per_row_logits,
            sampled_row,
        );
        let row_diff = largest_logit_difference(
            &resident_model.runtime,
            &actual_row_logits,
            &expected_logits,
        );
        assert!(
            row_diff <= MOE_LOGIT_TOLERANCE,
            "qwen3_5_moe tree row {sampled_row}: diff {row_diff:.5} exceeds {MOE_LOGIT_TOLERANCE}"
        );
    }
    let kept_rows = [0, 3, 8, 13];
    let probe_token = fixture_token_ids(1, 2_048)[0];
    resident_model
        .commit_draft_tree(&mut tree_state, verification, &kept_rows)
        .expect("qwen35-moe tree commit/rewind succeeds");
    let rewound_next = resident_model
        .forward_chunk(
            &[probe_token],
            anchor_position + kept_rows.len() as u32,
            &mut tree_state,
        )
        .expect("decode after tree rewind succeeds");
    let mut direct_state = resident_model
        .empty_decoder_state(256)
        .expect("direct state allocates");
    resident_model
        .forward_chunk(&fixture.prompt_tokens, 0, &mut direct_state)
        .expect("direct base prefill succeeds");
    let kept_chain: Vec<u32> = kept_rows.iter().map(|row| tree.token_ids[*row]).collect();
    resident_model
        .forward_chunk(&kept_chain, anchor_position, &mut direct_state)
        .expect("direct kept-chain forward succeeds");
    let direct_next = resident_model
        .forward_chunk(
            &[probe_token],
            anchor_position + kept_rows.len() as u32,
            &mut direct_state,
        )
        .expect("decode after direct kept chain succeeds");
    let rewind_diff =
        largest_logit_difference(&resident_model.runtime, &rewound_next, &direct_next);
    assert!(
        rewind_diff <= MOE_LOGIT_TOLERANCE,
        "qwen3_5_moe tree rewind: diff {rewind_diff:.5} exceeds {MOE_LOGIT_TOLERANCE}"
    );
}
