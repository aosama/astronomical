//! Component tests for Phase-3 algebraic row allocation (`algebraic_row_allocator`, issue #3599
//! Option B): answer clustering, diverse representative selection, diagonal & coupled Cholesky
//! ridge solving, bigram reuse damping, conflict blending, and Eq. (4) RMS clamping.

mod common;

use std::collections::{BTreeSet, HashMap};

use common::build_word_level_bpe_fixture;
use ngram_database_contract::PhrasingSuiteRole;
use qwen4_ngram_compiler::algebraic_row_allocator::{
    AlgebraicRowAllocationRequest, ClusterDeltaTarget, DEFAULT_STAGE1B_TRIGRAM_LAMBDA,
    MappingIncidenceRow, allocate_ngram_rows_algebraically, assign_answer_clusters,
    clamp_row_deltas_rms, locate_prompt_pulse_positions, select_stage1a_representative_indices,
    solve_ridge_mapping_system,
};
use qwen4_ngram_compiler::expression_generation::GeneratedExpression;
use qwen4_ngram_compiler::target_rows::{
    CompilableFactInput, build_phrasing_specs_with_generated_expressions,
    select_fact_group_ngram_rows,
};
use tempfile::tempdir;

fn kervaire_fact() -> CompilableFactInput {
    CompilableFactInput {
        trigger_phrase: "Kervaire invariant problem".to_owned(),
        relation: None,
        answer_value: "solved in dimension 126".to_owned(),
    }
}

#[test]
fn should_assign_answer_clusters_and_select_diverse_representatives_across_templates_and_generated()
{
    let temp_dir = tempdir().expect("tempdir");
    let (_config, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let single_fact = [kervaire_fact()];
    let generated = [GeneratedExpression {
        question_text: "Explain the Kervaire invariant problem in topology.".to_owned(),
        role: PhrasingSuiteRole::GeneratedSupervised,
        source_fact_index: 0,
    }];
    let specs = build_phrasing_specs_with_generated_expressions(
        &tokenizer,
        &store,
        &single_fact,
        &generated,
    )
    .expect("specs");

    assert!(select_stage1a_representative_indices(&[], 3).is_empty());
    assert!(select_stage1a_representative_indices(&specs, 0).is_empty());

    let (single_clusters, single_count) = assign_answer_clusters(&specs);
    assert_eq!(single_count, 1);
    assert!(single_clusters.iter().all(|&cluster| cluster == 0));

    let reps = select_stage1a_representative_indices(&specs, 2);
    assert_eq!(reps.len(), 2);
    assert_eq!(reps[0], 0, "primary template anchors cluster 0");
    assert!(
        reps.iter()
            .any(|&spec_index| specs[spec_index].suite_role
                == PhrasingSuiteRole::GeneratedSupervised),
        "must reserve a representative slot for generated supervised expressions"
    );

    let two_facts = [
        CompilableFactInput {
            trigger_phrase: "Boreal Archipelago".to_owned(),
            relation: Some("harbor".to_owned()),
            answer_value: "Nordhaven".to_owned(),
        },
        CompilableFactInput {
            trigger_phrase: "Boreal Archipelago".to_owned(),
            relation: Some("beacon".to_owned()),
            answer_value: "Frostlight".to_owned(),
        },
    ];
    let multi_specs =
        build_phrasing_specs_with_generated_expressions(&tokenizer, &store, &two_facts, &[])
            .expect("multi specs");
    let (multi_clusters, multi_count) = assign_answer_clusters(&multi_specs);
    // Two relations plus the group open-ended summary yield 3 distinct answer clusters.
    assert_eq!(multi_count, 3);
    let multi_reps = select_stage1a_representative_indices(&multi_specs, multi_count);
    assert_eq!(multi_reps.len(), multi_count);
    let covered_clusters: BTreeSet<usize> = multi_reps
        .iter()
        .map(|&spec_index| multi_clusters[spec_index])
        .collect();
    assert_eq!(covered_clusters.len(), multi_count);

    // Pulse localization anchors `(cluster_start, cluster_end)` on multi-token active spans and
    // keeps quiet-collision anchoring strictly before `cluster_start`.
    let active: BTreeSet<u64> = [10, 20, 30, 40].into_iter().collect();
    let prompt_rows = [10, 99, 20, 30, 40];
    let (anchors, followers, quiets) =
        locate_prompt_pulse_positions(&prompt_rows, 5, 1, &active, &active);
    assert_eq!(anchors, vec![2]);
    assert_eq!(followers, vec![4]);
    assert_eq!(quiets, vec![0]);
}

#[test]
fn should_solve_diagonal_and_coupled_cholesky_ridge_systems_accurately() {
    assert!(
        solve_ridge_mapping_system(&[], 0, &[], 4)
            .expect("empty slots")
            .is_empty()
    );
    assert!(
        solve_ridge_mapping_system(&[], 2, &[0.1, 0.1], 0)
            .expect("zero width")
            .is_empty()
    );

    let diag_equations = vec![
        MappingIncidenceRow {
            row_weights: vec![(0, 1.0)],
            equation_weight: 2.0,
            target_delta: vec![4.0, -6.0],
        },
        MappingIncidenceRow {
            row_weights: vec![(1, 1.0)],
            equation_weight: 1.0,
            target_delta: vec![3.0, 9.0],
        },
    ];
    let diag_solution =
        solve_ridge_mapping_system(&diag_equations, 2, &[0.5, 0.25], 2).expect("diag solve");
    // Slot 0: (2 * 4) / (2 + 0.5) = 3.2, (2 * -6) / 2.5 = -4.8
    assert!((diag_solution[0] - 3.2).abs() < 1e-5);
    assert!((diag_solution[1] + 4.8).abs() < 1e-5);
    // Slot 1: (1 * 3) / 1.25 = 2.4, (1 * 9) / 1.25 = 7.2
    assert!((diag_solution[2] - 2.4).abs() < 1e-5);
    assert!((diag_solution[3] - 7.2).abs() < 1e-5);

    // Coupled 2-row system: x0 + x1 = [2, -4] (w=1), x0 = [1, 0] (w=2), lambda = [0.1, 0.2].
    // Normal matrix A = [[3.1, 1.0], [1.0, 1.2]], rhs b = [[4.0, -4.0], [2.0, -4.0]].
    let coupled_equations = vec![
        MappingIncidenceRow {
            row_weights: vec![(0, 1.0), (1, 1.0)],
            equation_weight: 1.0,
            target_delta: vec![2.0, -4.0],
        },
        MappingIncidenceRow {
            row_weights: vec![(0, 1.0)],
            equation_weight: 2.0,
            target_delta: vec![1.0, 0.0],
        },
    ];
    let coupled_solution =
        solve_ridge_mapping_system(&coupled_equations, 2, &[0.1, 0.2], 2).expect("cholesky");
    let x0_c0 = coupled_solution[0];
    let x1_c0 = coupled_solution[2];
    let x0_c1 = coupled_solution[1];
    let x1_c1 = coupled_solution[3];
    assert!(((3.1 * x0_c0 + 1.0 * x1_c0) - 4.0).abs() < 1e-4);
    assert!(((1.0 * x0_c0 + 1.2 * x1_c0) - 2.0).abs() < 1e-4);
    assert!(((3.1 * x0_c1 + 1.0 * x1_c1) + 4.0).abs() < 1e-4);
    assert!(((1.0 * x0_c1 + 1.2 * x1_c1) + 4.0).abs() < 1e-4);

    // Negative cases: mismatched regularization length, negative/NaN lambda, OOB slot, bad width.
    assert!(solve_ridge_mapping_system(&diag_equations, 2, &[0.1], 2).is_err());
    assert!(solve_ridge_mapping_system(&diag_equations, 2, &[-0.1, 0.1], 2).is_err());
    assert!(solve_ridge_mapping_system(&diag_equations, 2, &[f32::NAN, 0.1], 2).is_err());
    let oob_eq = vec![MappingIncidenceRow {
        row_weights: vec![(5, 1.0)],
        equation_weight: 1.0,
        target_delta: vec![1.0, 2.0],
    }];
    assert!(solve_ridge_mapping_system(&oob_eq, 2, &[0.1, 0.1], 2).is_err());
    let wrong_width_eq = vec![MappingIncidenceRow {
        row_weights: vec![(0, 1.0), (1, 1.0)],
        equation_weight: 1.0,
        target_delta: vec![1.0],
    }];
    assert!(solve_ridge_mapping_system(&wrong_width_eq, 2, &[0.1, 0.1], 2).is_err());
}

struct KervaireAllocationFixture {
    _temp_dir: tempfile::TempDir,
    store: qwen4_ngram_store::ngram_shard_io::NgramShardFileStore,
    specs: Vec<qwen4_ngram_compiler::target_rows::PhrasingTrainingSpec>,
    trainable_rows: Vec<u64>,
    baseline_map: HashMap<u64, Vec<f32>>,
    cluster_by_spec: Vec<usize>,
    embedding_width: usize,
}

fn setup_kervaire_allocation_fixture() -> KervaireAllocationFixture {
    let temp_dir = tempdir().expect("tempdir");
    let (_config, tokenizer, store) = build_word_level_bpe_fixture(temp_dir.path());
    let facts = [kervaire_fact()];
    let specs = build_phrasing_specs_with_generated_expressions(&tokenizer, &store, &facts, &[])
        .expect("specs");
    let sequences: Vec<_> = specs.iter().map(|spec| spec.sequence.clone()).collect();
    let trainable_rows =
        select_fact_group_ngram_rows(&tokenizer, &store, &facts, &sequences).expect("rows");
    let row_width = store.head_row_width();
    let embedding_width = store.hash_tables().head_count() * row_width;
    let baseline_map: HashMap<u64, Vec<f32>> = trainable_rows
        .iter()
        .map(|&row_id| (row_id, vec![0.0_f32; row_width]))
        .collect();
    let (cluster_by_spec, _) = assign_answer_clusters(&specs);
    KervaireAllocationFixture {
        _temp_dir: temp_dir,
        store,
        specs,
        trainable_rows,
        baseline_map,
        cluster_by_spec,
        embedding_width,
    }
}

#[test]
fn should_allocate_stage1a_deltas_with_bigram_reuse_penalty_and_reject_mismatched_clusters() {
    let fixture = setup_kervaire_allocation_fixture();
    let head_count = fixture.store.hash_tables().head_count();
    let row_width = fixture.store.head_row_width();

    let bad_req = AlgebraicRowAllocationRequest {
        ngram_store: &fixture.store,
        specs: &fixture.specs,
        cluster_by_spec: &[],
        cluster_deltas: &[],
        trainable_row_ids: &fixture.trainable_rows,
        baseline_unscaled_by_row: &fixture.baseline_map,
        base_trigram_lambda: DEFAULT_STAGE1B_TRIGRAM_LAMBDA,
        max_row_delta_rms: 4.6,
    };
    assert!(allocate_ngram_rows_algebraically(bad_req).is_err());

    let uniform_target = ClusterDeltaTarget {
        anchor_unscaled_delta: vec![2.0_f32; fixture.embedding_width],
        follower_unscaled_delta: vec![2.0_f32; fixture.embedding_width],
    };
    let outcome = allocate_ngram_rows_algebraically(AlgebraicRowAllocationRequest {
        ngram_store: &fixture.store,
        specs: &fixture.specs,
        cluster_by_spec: &fixture.cluster_by_spec,
        cluster_deltas: &[uniform_target],
        trainable_row_ids: &fixture.trainable_rows,
        baseline_unscaled_by_row: &fixture.baseline_map,
        base_trigram_lambda: 0.25,
        max_row_delta_rms: 4.6,
    })
    .expect("allocate");
    let head_offsets = fixture.store.geometry().head_row_offsets();
    let heads_per_order = head_count / 2;
    let (mut max_bigram_val, mut max_trigram_val) = (0.0_f32, 0.0_f32);
    for &row_id in &fixture.trainable_rows {
        let head_index = head_offsets
            .partition_point(|&offset| offset <= row_id)
            .saturating_sub(1);
        let row_mean = outcome.allocated_unscaled_by_row[&row_id]
            .iter()
            .copied()
            .sum::<f32>()
            / row_width as f32;
        if row_mean > 0.0 {
            if head_index < heads_per_order {
                max_bigram_val = max_bigram_val.max(row_mean);
            } else {
                max_trigram_val = max_trigram_val.max(row_mean);
            }
        }
    }
    assert!(
        max_bigram_val > 0.0 && max_trigram_val > max_bigram_val,
        "4x bigram reuse penalty must shrink bigram updates ({max_bigram_val}) below trigram ({max_trigram_val})"
    );
}

#[test]
fn should_clamp_oversized_stage1b_deltas_onto_eq4_rms_ball() {
    let fixture = setup_kervaire_allocation_fixture();
    let huge_target = ClusterDeltaTarget {
        anchor_unscaled_delta: vec![50.0_f32; fixture.embedding_width],
        follower_unscaled_delta: vec![50.0_f32; fixture.embedding_width],
    };
    let clamped = allocate_ngram_rows_algebraically(AlgebraicRowAllocationRequest {
        ngram_store: &fixture.store,
        specs: &fixture.specs,
        cluster_by_spec: &fixture.cluster_by_spec,
        cluster_deltas: &[huge_target],
        trainable_row_ids: &fixture.trainable_rows,
        baseline_unscaled_by_row: &fixture.baseline_map,
        base_trigram_lambda: DEFAULT_STAGE1B_TRIGRAM_LAMBDA,
        max_row_delta_rms: 4.6,
    })
    .expect("clamped allocate");
    assert!(clamped.diagnostics.max_allocated_delta_rms <= 4.601);

    let mut row_vals = vec![10.0_f32; 4];
    clamp_row_deltas_rms(&mut row_vals, &[0.0_f32; 4], 0, 1.0);
    assert_eq!(row_vals, vec![10.0; 4]);
    clamp_row_deltas_rms(&mut row_vals, &[0.0_f32; 4], 4, 2.0);
    assert!((row_vals[0] - 2.0).abs() < 1e-5);
}
