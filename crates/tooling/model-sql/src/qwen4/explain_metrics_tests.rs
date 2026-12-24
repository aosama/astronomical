use qwen35::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use qwen35::qwen4_exp::ngram_table_geometry::NgramTableGeometry;

use super::explain_metrics::{
    build_brin_join_stats, map_ngram_row_ids_to_shards, rank_top_k_logits,
    summarize_deltanet_gate_values,
};

fn test_qwen4_architecture() -> Qwen4ExpArchitecture {
    Qwen4ExpArchitecture {
        ngram_size: 3,
        ngram_heads_per_order: 2,
        ngram_table_shard_count: 4,
        ngram_vocabulary_size_base: 100,
        ngram_vocabulary_size_alignment: 16,
        indexer_token_budget: 2_048,
        indexer_compress_ratio: 4,
        ..Qwen4ExpArchitecture::default()
    }
}

#[test]
fn should_rank_top_k_logits_with_stable_softmax_probabilities() {
    let logits = [1.0_f32, 10.0, 10.0, 2.0, 12.0];
    let ranked = rank_top_k_logits(&logits, 3, |token_id| format!("tok_{token_id}"));

    assert_eq!(ranked.len(), 3);
    assert_eq!(ranked[0].rank, 1);
    assert_eq!(ranked[0].token_id, 4);
    assert_eq!(ranked[0].decoded_text, "tok_4");
    assert!(ranked[0].probability > 0.7);
    // Equal logits tie-break deterministically by smaller token ID.
    assert_eq!(ranked[1].token_id, 1);
    assert_eq!(ranked[2].token_id, 2);
}

#[test]
fn should_return_empty_predictions_for_empty_logits_or_zero_top_k() {
    assert!(rank_top_k_logits(&[], 5, |_| String::new()).is_empty());
    assert!(rank_top_k_logits(&[1.0, 2.0], 0, |_| String::new()).is_empty());
}

#[test]
fn should_summarize_deltanet_gates_and_reject_mismatched_lengths() {
    let stats = summarize_deltanet_gate_values(&[0.5, 0.9, 1.0], &[0.1, 0.2, 0.6])
        .expect("matching vectors should summarize");
    assert_eq!(stats.head_count, 3);
    assert!((stats.retention_min - 0.5).abs() < 1e-6);
    assert!((stats.retention_max - 1.0).abs() < 1e-6);
    assert!((stats.retention_mean - 0.8).abs() < 1e-6);
    assert!((stats.write_beta_max - 0.6).abs() < 1e-6);

    assert!(summarize_deltanet_gate_values(&[], &[]).is_err());
    assert!(summarize_deltanet_gate_values(&[0.5], &[0.1, 0.2]).is_err());
}

#[test]
fn should_detect_brin_pruning_only_past_indexer_block_budget() {
    let architecture = test_qwen4_architecture();
    let within_budget = build_brin_join_stats(2_048, &architecture);
    assert!(!within_budget.brin_pruning_engaged);
    assert_eq!(within_budget.blocks_kept, 512);

    let past_budget = build_brin_join_stats(4_096, &architecture);
    assert!(past_budget.brin_pruning_engaged);
    assert_eq!(past_budget.complete_blocks_available, 1_024);
    assert_eq!(past_budget.blocks_kept, 512);
}

#[test]
fn should_map_ngram_row_ids_to_physical_shards_and_orders() {
    let architecture = test_qwen4_architecture();
    let geometry = NgramTableGeometry::for_architecture(&architecture);
    let mapped = map_ngram_row_ids_to_shards(&[5, 110, 220, 330], 2, &geometry);

    assert_eq!(mapped.len(), 4);
    assert_eq!(mapped[0].ngram_order, 2);
    assert_eq!(mapped[1].ngram_order, 2);
    assert_eq!(mapped[2].ngram_order, 3);
    assert_eq!(mapped[3].ngram_order, 3);
}
