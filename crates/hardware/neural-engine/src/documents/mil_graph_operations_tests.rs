use super::{BinaryOperation, Reduction, UnaryOperation};
use crate::documents::mil_graph::{GraphValue, MilGraph, MilGraphError};
use crate::documents::mil_graph_shapes::GraphShapeError;
use crate::documents::model_interface::ModelDocumentError;
use crate::graph_interface::GraphFeature;
use crate::weights::shared_lookup_tables::SharedLookupTables;

fn graph_with_input(channel_count: usize, width: usize) -> (MilGraph, GraphValue) {
    let mut graph = MilGraph::new();
    let hidden_states =
        graph.input(GraphFeature::new("hidden_states", channel_count, width).expect("valid"));
    (graph, hidden_states)
}

fn count_operator_occurrences(model_document: &[u8], operator_name: &str) -> usize {
    let needle = operator_name.as_bytes();
    model_document
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

fn finish_slice_operator_counts(
    mut graph: MilGraph,
    output_name: &str,
    output_tensor: &GraphValue,
) -> (usize, usize) {
    graph
        .output(output_name, output_tensor)
        .expect("valid feature output");
    let (_interface, contents) = graph.finish().expect("valid MIL program");
    (
        count_operator_occurrences(&contents.model_document, "slice_by_size"),
        count_operator_occurrences(&contents.model_document, "transpose"),
    )
}

#[test]
fn should_preserve_and_transform_shapes_across_elementwise_reduction_and_attention_ops() {
    let (mut graph, hidden_states) = graph_with_input(2048, 8);
    let scaled = graph.scale(&hidden_states, 0.5).expect("scalar broadcasts");
    assert_eq!(scaled.dimensions(), &[1, 2048, 1, 8]);

    let activated = graph
        .unary(UnaryOperation::Silu, &scaled)
        .expect("unary keeps shape");
    assert_eq!(activated.dimensions(), &[1, 2048, 1, 8]);

    let mean_square = graph
        .reduce(Reduction::Mean, &activated, &[1])
        .expect("channel axis reduces");
    assert_eq!(mean_square.dimensions(), &[1, 1, 1, 8]);

    let normalized = graph
        .layer_norm(&hidden_states, &[1], 1e-6)
        .expect("layer_norm keeps shape");
    let running_sum = graph
        .cumulative_sum(&normalized, 3)
        .expect("cumulative_sum keeps shape");
    assert_eq!(running_sum.dimensions(), &[1, 2048, 1, 8]);

    let heads = graph
        .reshape(&hidden_states, &[16, 128, 8])
        .expect("same element count");
    let scores = graph
        .matmul(&heads, &heads, true, false)
        .expect("batched head contraction");
    assert_eq!(scores.dimensions(), &[16, 8, 8]);

    let (mut conv_graph, token_states) = graph_with_input(16, 8);
    let depthwise_kernel = conv_graph
        .fp16_constant(&[16, 1, 1, 4], &[0; 64])
        .expect("depthwise kernel");
    let convolved = conv_graph
        .convolution(&token_states, &depthwise_kernel, [0, 0, 3, 0], 16)
        .expect("causal depthwise convolution");
    assert_eq!(convolved.dimensions(), &[1, 16, 1, 8]);
}

#[test]
fn should_slice_concatenate_and_split_axes_and_skip_single_part_split() {
    let (mut slice_graph, qkv_states) = graph_with_input(6144, 8);
    let query_states = slice_graph
        .slice_axis(&qkv_states, 1, 0, 2048)
        .expect("query slice");
    let value_states = slice_graph
        .slice_axis(&qkv_states, 1, 4096, 2048)
        .expect("value slice");
    let joined_states = slice_graph
        .concat(&[&query_states, &value_states], 1)
        .expect("concat along channel axis");
    assert_eq!(joined_states.dimensions(), &[1, 4096, 1, 8]);

    let (mut split_graph, hidden_states) = graph_with_input(16, 8);
    let single_parts = split_graph
        .split(&hidden_states, 1, 1)
        .expect("single-part split is a no-op");
    assert_eq!(single_parts, vec![hidden_states.clone()]);
    assert_eq!(split_graph.operation_count(), 0);

    let split_parts = split_graph
        .split(&hidden_states, 1, 4)
        .expect("four equal channel parts");
    assert_eq!(split_parts.len(), 4);
    for split_part in &split_parts {
        assert_eq!(split_part.dimensions(), &[1, 4, 1, 8]);
    }
}

#[test]
fn should_encode_lookup_tables_and_fp16_weight_blobs_and_reject_malformed_weights() {
    let mut lut_graph = MilGraph::new();
    let valid_tables =
        SharedLookupTables::from_fp16_weights(&[0x3c00; 32 * 8], 32, 8, 16).expect("even rows");
    let kernel_weight = lut_graph
        .lookup_table_weight(&valid_tables)
        .expect("pointwise kernel lookup weight");
    assert_eq!(kernel_weight.dimensions(), &[32, 8, 1, 1]);

    // Rank 2 so a matmul reads it directly without a reshape the Neural Engine refuses.
    let matrix_weight = lut_graph
        .lookup_table_matrix(&valid_tables)
        .expect("rank-2 lookup matrix");
    assert_eq!(matrix_weight.dimensions(), &[32, 8]);

    let mut broken_tables = valid_tables;
    broken_tables.rows_per_table = 0;
    assert!(matches!(
        lut_graph.lookup_table_weight(&broken_tables),
        Err(MilGraphError::Weights(
            ModelDocumentError::UnevenLookupTableRows { .. }
        ))
    ));
    assert!(matches!(
        lut_graph.lookup_table_matrix(&broken_tables),
        Err(MilGraphError::Weights(
            ModelDocumentError::UnevenLookupTableRows { .. }
        ))
    ));
    assert!(matches!(
        lut_graph.fp16_weight_blob(&[2, 2, 1, 1], &[0x3c00; 3]),
        Err(MilGraphError::ConstantValueCount {
            expected: 4,
            actual: 3,
            ..
        })
    ));

    let (mut blob_graph, hidden_states) = graph_with_input(2, 1);
    let blob_weight = blob_graph
        .fp16_weight_blob(&[1, 2, 1, 1], &[0x3c00, 0xc100])
        .expect("two weights match shape");
    let projected = blob_graph
        .convolution(&hidden_states, &blob_weight, [0, 0, 0, 0], 1)
        .expect("pointwise projection");
    blob_graph.output("projected", &projected).expect("output");
    let (_interface, contents) = blob_graph.finish().expect("program finishes");
    assert!(contents.weight_blob_file.len() >= 128 + 4);
    assert_eq!(
        &contents.weight_blob_file[128..132],
        &[0x00, 0x3c, 0x00, 0xc1]
    );
}

#[test]
fn should_reject_out_of_range_axes_mismatched_shapes_and_oversized_int32_parameters() {
    let (mut graph, hidden_states) = graph_with_input(16, 8);

    assert!(matches!(
        graph.softmax(&hidden_states, 4),
        Err(MilGraphError::Shape(GraphShapeError::AxisOutOfRange { .. }))
    ));
    assert!(matches!(
        graph.slice_axis(&hidden_states, 4, 0, 1),
        Err(MilGraphError::Shape(GraphShapeError::AxisOutOfRange {
            axis: 4,
            rank: 4,
            ..
        }))
    ));
    assert!(matches!(
        graph.split(&hidden_states, 4, 2),
        Err(MilGraphError::Shape(GraphShapeError::AxisOutOfRange { .. }))
    ));

    let non_broadcast_operand = graph
        .fp16_constant(&[1, 3, 1, 1], &[0x3c00, 0x4000, 0x4200])
        .expect("three constants");
    assert!(
        graph
            .binary(BinaryOperation::Add, &hidden_states, &non_broadcast_operand)
            .is_err()
    );
    assert!(matches!(
        graph.concat(&[], 0),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
    assert!(matches!(
        graph.transpose(&hidden_states, &[0, 2, 1]),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
    for invalid_part_count in [0, 3] {
        assert!(matches!(
            graph.split(&hidden_states, 1, invalid_part_count),
            Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
        ));
    }
    for (invalid_begin, invalid_size) in [
        (&[0, 0, 0, 6][..], &[1, 16, 1, 3][..]),
        (&[0, 0, 0, 4][..], &[1, 16, 1, 0][..]),
        (&[0, 0, 0][..], &[1, 16, 1][..]),
    ] {
        assert!(matches!(
            graph.slice(&hidden_states, invalid_begin, invalid_size),
            Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
        ));
    }

    let one_past_int32 = i32::MAX as usize + 1;
    assert_eq!(
        graph.size_list_constant(&[1, one_past_int32]),
        Err(MilGraphError::ParameterTooLarge(one_past_int32))
    );
    assert!(graph.size_scalar_constant(i32::MAX as usize).is_ok());
}

#[test]
fn should_lower_zero_and_nonzero_trailing_axis_slices_with_minimal_transposes() {
    let (mut direct_graph, direct_input) = graph_with_input(8, 12);
    let direct_slice = direct_graph
        .slice(&direct_input, &[0, 2, 0, 0], &[1, 4, 1, 6])
        .expect("zero last-axis begin stays direct");
    assert_eq!(direct_slice.dimensions(), &[1, 4, 1, 6]);
    assert_eq!(
        finish_slice_operator_counts(direct_graph, "sliced", &direct_slice),
        (1, 0)
    );

    let (mut last_axis_graph, last_axis_input) = graph_with_input(8, 12);
    let last_axis_slice = last_axis_graph
        .slice_axis(&last_axis_input, 3, 5, 4)
        .expect("nonzero last-axis slice lowers via transpose");
    assert_eq!(last_axis_slice.dimensions(), &[1, 8, 1, 4]);
    assert_eq!(
        finish_slice_operator_counts(last_axis_graph, "sliced", &last_axis_slice),
        (1, 2)
    );

    let (mut dual_graph, dual_input) = graph_with_input(16, 12);
    let reshaped_grid = dual_graph
        .reshape(&dual_input, &[1, 4, 4, 12])
        .expect("4x4x12 view");
    let dual_slice = dual_graph
        .slice(&reshaped_grid, &[0, 0, 2, 5], &[1, 4, 2, 4])
        .expect("dual trailing nonzero slice");
    assert_eq!(dual_slice.dimensions(), &[1, 4, 2, 4]);
    let flattened_dual = dual_graph
        .reshape(&dual_slice, &[1, 8, 1, 4])
        .expect("feature view");
    assert_eq!(
        finish_slice_operator_counts(dual_graph, "sliced", &flattened_dual),
        (2, 2)
    );

    let (mut rank_one_graph, rank_one_input) = graph_with_input(1, 8);
    let vector_view = rank_one_graph
        .reshape(&rank_one_input, &[8])
        .expect("rank-1 vector");
    let tail_element = rank_one_graph
        .slice(&vector_view, &[7], &[1])
        .expect("rank-1 boundary slice");
    assert_eq!(tail_element.dimensions(), &[1]);
    let feature_tail = rank_one_graph
        .reshape(&tail_element, &[1, 1, 1, 1])
        .expect("feature output shape");
    assert_eq!(
        finish_slice_operator_counts(rank_one_graph, "tail", &feature_tail),
        (1, 0)
    );
}
