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

#[test]
fn should_broadcast_a_scale_over_every_element() {
    let (mut graph, hidden_states) = graph_with_input(2048, 8);

    let scaled = graph
        .scale(&hidden_states, 0.5)
        .expect("a scalar broadcasts");

    assert_eq!(scaled.dimensions(), &[1, 2048, 1, 8]);
}

#[test]
fn should_keep_the_shape_through_unary_operations() {
    let (mut graph, hidden_states) = graph_with_input(16, 4);

    let activated = graph
        .unary(UnaryOperation::Silu, &hidden_states)
        .expect("unary keeps shape");

    assert_eq!(activated.dimensions(), hidden_states.dimensions());
}

#[test]
fn should_reduce_the_channel_axis_to_one() {
    let (mut graph, hidden_states) = graph_with_input(2048, 8);

    let mean_square = graph
        .reduce(Reduction::Mean, &hidden_states, &[1])
        .expect("axis 1 exists");

    assert_eq!(mean_square.dimensions(), &[1, 1, 1, 8]);
}

#[test]
fn should_refuse_a_softmax_axis_outside_the_rank() {
    let (mut graph, hidden_states) = graph_with_input(4, 4);

    let softmax_result = graph.softmax(&hidden_states, 4);

    assert!(matches!(
        softmax_result,
        Err(MilGraphError::Shape(GraphShapeError::AxisOutOfRange { .. }))
    ));
}

#[test]
fn should_reshape_heads_and_multiply_them_batched() {
    let (mut graph, hidden_states) = graph_with_input(2048, 8);
    let heads = graph
        .reshape(&hidden_states, &[16, 128, 8])
        .expect("same element count");

    let scores = graph
        .matmul(&heads, &heads, true, false)
        .expect("inner sizes agree");

    assert_eq!(scores.dimensions(), &[16, 8, 8]);
}

#[test]
fn should_slice_one_axis_and_concatenate_it_back() {
    let (mut graph, hidden_states) = graph_with_input(6144, 8);
    let query = graph
        .slice_axis(&hidden_states, 1, 0, 2048)
        .expect("in range");
    let value = graph
        .slice_axis(&hidden_states, 1, 4096, 2048)
        .expect("in range");

    let joined = graph
        .concat(&[&query, &value], 1)
        .expect("other axes agree");

    assert_eq!(joined.dimensions(), &[1, 4096, 1, 8]);
}

#[test]
fn should_convolve_a_causal_depthwise_kernel_over_tokens() {
    let (mut graph, hidden_states) = graph_with_input(16, 8);
    let kernel = graph
        .fp16_constant(&[16, 1, 1, 4], &[0; 64])
        .expect("a full kernel");

    let convolved = graph
        .convolution(&hidden_states, &kernel, [0, 0, 3, 0], 16)
        .expect("a depthwise kernel fits");

    assert_eq!(convolved.dimensions(), &[1, 16, 1, 8]);
}

#[test]
fn should_shape_a_lookup_table_weight_as_a_pointwise_kernel() {
    let mut graph = MilGraph::new();
    let tables =
        SharedLookupTables::from_fp16_weights(&[0x3c00; 32 * 8], 32, 8, 16).expect("even rows");

    let weight = graph
        .lookup_table_weight(&tables)
        .expect("valid tables encode");

    assert_eq!(weight.dimensions(), &[32, 8, 1, 1]);
}

#[test]
fn should_shape_a_lookup_table_matrix_as_outputs_by_inputs() {
    let mut graph = MilGraph::new();
    let tables =
        SharedLookupTables::from_fp16_weights(&[0x3c00; 32 * 8], 32, 8, 16).expect("even rows");

    let matrix = graph
        .lookup_table_matrix(&tables)
        .expect("valid tables encode");

    // Rank 2, so a matmul reads it with no reshape, which the Neural Engine refuses.
    assert_eq!(matrix.dimensions(), &[32, 8]);
}

#[test]
fn should_refuse_a_lookup_table_matrix_whose_rows_do_not_divide_the_outputs() {
    let mut graph = MilGraph::new();
    let mut tables =
        SharedLookupTables::from_fp16_weights(&[0x3c00; 32 * 8], 32, 8, 16).expect("even rows");
    tables.rows_per_table = 0;

    assert!(matches!(
        graph.lookup_table_matrix(&tables),
        Err(MilGraphError::Weights(
            ModelDocumentError::UnevenLookupTableRows { .. }
        ))
    ));
}

#[test]
fn should_refuse_lookup_tables_whose_rows_do_not_divide_the_outputs() {
    let mut graph = MilGraph::new();
    let mut tables =
        SharedLookupTables::from_fp16_weights(&[0x3c00; 32 * 8], 32, 8, 16).expect("even rows");
    tables.rows_per_table = 0;

    assert!(matches!(
        graph.lookup_table_weight(&tables),
        Err(MilGraphError::Weights(
            ModelDocumentError::UnevenLookupTableRows { .. }
        ))
    ));
}

#[test]
fn should_keep_the_shape_through_layer_norm_and_cumulative_sum() {
    let (mut graph, hidden_states) = graph_with_input(64, 8);

    let normalized = graph
        .layer_norm(&hidden_states, &[1], 1e-6)
        .expect("axis 1 exists");
    let running_sum = graph.cumulative_sum(&normalized, 3).expect("axis 3 exists");

    assert_eq!(running_sum.dimensions(), &[1, 64, 1, 8]);
}

#[test]
fn should_refuse_operands_that_do_not_broadcast() {
    let (mut graph, hidden_states) = graph_with_input(8, 4);
    let other = graph
        .fp16_constant(&[1, 3, 1, 1], &[0x3c00, 0x4000, 0x4200])
        .expect("three values for three elements");

    assert!(
        graph
            .binary(BinaryOperation::Add, &hidden_states, &other)
            .is_err()
    );
}

#[test]
fn should_refuse_to_concatenate_nothing() {
    let mut graph = MilGraph::new();

    assert!(matches!(
        graph.concat(&[], 0),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
}

#[test]
fn should_refuse_a_permutation_of_the_wrong_rank() {
    let (mut graph, hidden_states) = graph_with_input(8, 4);

    assert!(matches!(
        graph.transpose(&hidden_states, &[0, 2, 1]),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
}

#[test]
fn should_name_the_axis_when_slicing_outside_the_rank() {
    let (mut graph, hidden_states) = graph_with_input(8, 8);

    assert!(matches!(
        graph.slice_axis(&hidden_states, 4, 0, 1),
        Err(MilGraphError::Shape(GraphShapeError::AxisOutOfRange {
            axis: 4,
            rank: 4,
            ..
        }))
    ));
}

#[test]
fn should_refuse_a_parameter_larger_than_int32() {
    let mut graph = MilGraph::new();
    let one_past_int32 = i32::MAX as usize + 1;

    assert_eq!(
        graph.size_list_constant(&[1, one_past_int32]),
        Err(MilGraphError::ParameterTooLarge(one_past_int32))
    );
    assert!(graph.size_scalar_constant(i32::MAX as usize).is_ok());
}

#[test]
fn should_split_channels_into_equal_parts_and_skip_single_part_split() {
    let (mut graph, hidden_states) = graph_with_input(16, 8);
    let single_parts = graph
        .split(&hidden_states, 1, 1)
        .expect("single-part split is a no-op");
    assert_eq!(single_parts, vec![hidden_states.clone()]);
    assert_eq!(graph.operation_count(), 0);

    let split_parts = graph
        .split(&hidden_states, 1, 4)
        .expect("four equal channel parts");
    assert_eq!(split_parts.len(), 4);
    for split_part in &split_parts {
        assert_eq!(split_part.dimensions(), &[1, 4, 1, 8]);
    }
}

#[test]
fn should_refuse_splitting_into_zero_or_uneven_parts() {
    let (mut graph, hidden_states) = graph_with_input(16, 8);

    assert!(matches!(
        graph.split(&hidden_states, 1, 0),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
    assert!(matches!(
        graph.split(&hidden_states, 1, 3),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
    assert!(matches!(
        graph.split(&hidden_states, 4, 2),
        Err(MilGraphError::Shape(GraphShapeError::AxisOutOfRange { .. }))
    ));
}

#[test]
fn should_store_small_fp16_weight_blobs_in_the_blob_file() {
    let (mut graph, hidden_states) = graph_with_input(2, 1);
    let weight = graph
        .fp16_weight_blob(&[1, 2, 1, 1], &[0x3c00, 0xc100])
        .expect("two weights match shape");
    let projected = graph
        .convolution(&hidden_states, &weight, [0, 0, 0, 0], 1)
        .expect("1x1 conv fits");
    graph.output("projected", &projected).expect("valid output");
    let (_interface, contents) = graph.finish().expect("valid program");

    assert!(contents.weight_blob_file.len() >= 128 + 4);
    assert_eq!(
        &contents.weight_blob_file[128..132],
        &[0x00, 0x3c, 0x00, 0xc1]
    );
}

#[test]
fn should_refuse_fp16_weight_blob_with_mismatched_element_count() {
    let mut graph = MilGraph::new();

    assert!(matches!(
        graph.fp16_weight_blob(&[2, 2, 1, 1], &[0x3c00; 3]),
        Err(MilGraphError::ConstantValueCount {
            expected: 4,
            actual: 3,
            ..
        })
    ));
}

fn count_operator_occurrences(model_document: &[u8], operator_name: &str) -> usize {
    let needle = operator_name.as_bytes();
    model_document
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

#[test]
fn should_emit_direct_slice_without_transpose_when_last_axis_begin_is_zero() {
    let (mut graph, hidden_states) = graph_with_input(8, 12);
    let sliced = graph
        .slice(&hidden_states, &[0, 2, 0, 0], &[1, 4, 1, 6])
        .expect("zero last-axis begin stays direct");
    assert_eq!(sliced.dimensions(), &[1, 4, 1, 6]);
    graph.output("sliced", &sliced).expect("valid output");
    let (_interface, contents) = graph.finish().expect("valid program");

    assert_eq!(
        count_operator_occurrences(&contents.model_document, "slice_by_size"),
        1
    );
    assert_eq!(
        count_operator_occurrences(&contents.model_document, "transpose"),
        0
    );
}

#[test]
fn should_route_nonzero_last_axis_slice_through_transpose_and_zero_offset_slice() {
    let (mut graph, hidden_states) = graph_with_input(8, 12);
    let sliced = graph
        .slice_axis(&hidden_states, 3, 5, 4)
        .expect("nonzero last-axis slice lowers cleanly");
    assert_eq!(sliced.dimensions(), &[1, 8, 1, 4]);
    graph.output("sliced", &sliced).expect("valid output");
    let (_interface, contents) = graph.finish().expect("valid program");

    assert_eq!(
        count_operator_occurrences(&contents.model_document, "slice_by_size"),
        1
    );
    assert_eq!(
        count_operator_occurrences(&contents.model_document, "transpose"),
        2
    );
}

#[test]
fn should_lower_dual_trailing_nonzero_slice_in_two_zero_last_axis_steps() {
    let (mut graph, hidden_states) = graph_with_input(16, 12);
    let reshaped = graph
        .reshape(&hidden_states, &[1, 4, 4, 12])
        .expect("reshape to 4x4x12");
    let sliced = graph
        .slice(&reshaped, &[0, 0, 2, 5], &[1, 4, 2, 4])
        .expect("dual trailing nonzero slice lowers cleanly");
    assert_eq!(sliced.dimensions(), &[1, 4, 2, 4]);
    let flattened = graph
        .reshape(&sliced, &[1, 8, 1, 4])
        .expect("reshape back to feature layout");
    graph.output("sliced", &flattened).expect("valid output");
    let (_interface, contents) = graph.finish().expect("valid program");

    assert_eq!(
        count_operator_occurrences(&contents.model_document, "slice_by_size"),
        2
    );
    assert_eq!(
        count_operator_occurrences(&contents.model_document, "transpose"),
        2
    );
}

#[test]
fn should_lower_rank_one_nonzero_slice_via_two_dimensional_view() {
    let (mut graph, hidden_states) = graph_with_input(1, 8);
    let vector = graph.reshape(&hidden_states, &[8]).expect("rank-1 vector");
    let tail = graph
        .slice(&vector, &[7], &[1])
        .expect("last-element boundary slice lowers cleanly");
    assert_eq!(tail.dimensions(), &[1]);
    let output = graph
        .reshape(&tail, &[1, 1, 1, 1])
        .expect("feature output shape");
    graph.output("tail", &output).expect("valid output");
    let (_interface, contents) = graph.finish().expect("valid program");

    assert_eq!(
        count_operator_occurrences(&contents.model_document, "slice_by_size"),
        1
    );
    assert_eq!(
        count_operator_occurrences(&contents.model_document, "transpose"),
        0
    );
}

#[test]
fn should_refuse_invalid_last_axis_slices_before_lowering() {
    let (mut graph, hidden_states) = graph_with_input(4, 8);

    assert!(matches!(
        graph.slice(&hidden_states, &[0, 0, 0, 6], &[1, 4, 1, 3]),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
    assert!(matches!(
        graph.slice(&hidden_states, &[0, 0, 0, 4], &[1, 4, 1, 0]),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
    assert!(matches!(
        graph.slice(&hidden_states, &[0, 0, 0], &[1, 4, 1]),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
}
