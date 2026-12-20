use super::{ArchiveKvBank, BankedAttentionContext, OnlineMergeMode, attended_with_banked_context};
use crate::documents::decoder_layer::causal_attention::AttentionSizes;
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::graph_interface::GraphFeature;

fn sample_sizes(token_count: usize) -> AttentionSizes {
    AttentionSizes {
        group_count: 1,
        queries_per_group: 2,
        head_dimension: 4,
        token_count,
    }
}

fn reshaped_input(
    graph: &mut MilGraph,
    name: &str,
    channels: usize,
    width: usize,
    target_shape: &[usize],
) -> GraphValue {
    let raw = graph.input(GraphFeature::new(name, channels, width).expect("feature"));
    graph.reshape(&raw, target_shape).expect("reshaped input")
}

#[test]
fn should_build_online_banked_attention_for_log_sum_exp_and_direct_exp_modes() {
    for merge_mode in [OnlineMergeMode::LogSumExp, OnlineMergeMode::DirectExp] {
        for token_count in [1_usize, 3_usize] {
            let mut graph = MilGraph::new();
            let sizes = sample_sizes(token_count);
            let new_scores = reshaped_input(
                &mut graph,
                "new_scores",
                token_count * 2,
                token_count,
                &[1, token_count, 2, token_count],
            );
            let new_values = reshaped_input(
                &mut graph,
                "new_values",
                4,
                token_count,
                &[1, 4, token_count],
            );
            let query_columns = reshaped_input(
                &mut graph,
                "queries",
                4,
                2 * token_count,
                &[1, 4, 2 * token_count],
            );
            let active_mask = graph.input(GraphFeature::new("active_mask", 8, 1).unwrap());
            let archive_bank_mask = graph.input(GraphFeature::new("archive_mask", 2, 1).unwrap());
            let context = BankedAttentionContext {
                active_keys: reshaped_input(&mut graph, "active_k", 8, 4, &[1, 8, 4]),
                active_values: reshaped_input(&mut graph, "active_v", 8, 4, &[1, 8, 4]),
                active_mask,
                archive_banks: vec![
                    ArchiveKvBank {
                        keys: reshaped_input(&mut graph, "arch0_k", 8, 4, &[1, 8, 4]),
                        values: reshaped_input(&mut graph, "arch0_v", 8, 4, &[1, 8, 4]),
                    },
                    ArchiveKvBank {
                        keys: reshaped_input(&mut graph, "arch1_k", 8, 4, &[1, 8, 4]),
                        values: reshaped_input(&mut graph, "arch1_v", 8, 4, &[1, 8, 4]),
                    },
                ],
                archive_bank_mask: Some(archive_bank_mask),
                merge_mode,
            };

            let attended = attended_with_banked_context(
                &mut graph,
                &context,
                (&new_scores, &new_values),
                &query_columns,
                sizes,
            )
            .expect("banked online attention should build");
            assert_eq!(attended.dimensions(), [1, 4, 2 * token_count]);
        }
    }
}

#[test]
fn should_reject_archive_banks_without_an_archive_bank_mask() {
    let mut graph = MilGraph::new();
    let sizes = sample_sizes(1);
    let new_scores = reshaped_input(&mut graph, "new_scores", 2, 1, &[1, 1, 2, 1]);
    let new_values = reshaped_input(&mut graph, "new_values", 4, 1, &[1, 4, 1]);
    let query_columns = reshaped_input(&mut graph, "queries", 4, 2, &[1, 4, 2]);
    let active_mask = graph.input(GraphFeature::new("active_mask", 8, 1).unwrap());
    let context = BankedAttentionContext {
        active_keys: reshaped_input(&mut graph, "active_k", 8, 4, &[1, 8, 4]),
        active_values: reshaped_input(&mut graph, "active_v", 8, 4, &[1, 8, 4]),
        active_mask,
        archive_banks: vec![ArchiveKvBank {
            keys: reshaped_input(&mut graph, "arch0_k", 8, 4, &[1, 8, 4]),
            values: reshaped_input(&mut graph, "arch0_v", 8, 4, &[1, 8, 4]),
        }],
        archive_bank_mask: None,
        merge_mode: OnlineMergeMode::LogSumExp,
    };

    let error = attended_with_banked_context(
        &mut graph,
        &context,
        (&new_scores, &new_values),
        &query_columns,
        sizes,
    );
    assert!(matches!(
        error,
        Err(DecoderLayerError::MissingArchiveBankMask {
            archive_bank_count: 1
        })
    ));
}
