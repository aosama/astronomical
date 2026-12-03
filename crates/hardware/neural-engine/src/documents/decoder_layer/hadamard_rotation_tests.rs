use super::{hadamard_rotated, signed_hadamard_blocks};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;
use crate::weights::half_precision::f32_to_f16_bits;

#[test]
fn should_fold_each_blocks_signs_into_the_columns_of_the_hadamard_matrix() {
    // H₂ = [[1, 1], [1, −1]]; block 0 negates column 1, block 1 column 0.
    let positive = f32_to_f16_bits(1.0);
    let negative = f32_to_f16_bits(-1.0);

    let signed_blocks = signed_hadamard_blocks(&[1.0, -1.0, -1.0, 1.0], 2).expect("unit signs");

    assert_eq!(
        signed_blocks,
        [
            positive, negative, positive, positive, negative, positive, negative, negative
        ]
    );
}

#[test]
fn should_rotate_into_the_same_shape() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 3).expect("feature"));
    let operation_count = graph.operation_count();

    let rotated = hadamard_rotated(&mut graph, &x, &[1.0; 8], 4).expect("rotation builds");

    assert_eq!(rotated.dimensions(), [1, 8, 1, 3]);
    assert!(graph.operation_count() > operation_count);
}

#[test]
fn should_refuse_a_sign_that_is_not_plus_or_minus_one() {
    let refused = signed_hadamard_blocks(&[1.0, 0.5, -1.0, 1.0], 2);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::RotationSignNotUnit { sign_index: 1, .. })
    ));
}

#[test]
fn should_refuse_channels_that_do_not_fill_whole_blocks() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 6, 1).expect("feature"));

    let refused = hadamard_rotated(&mut graph, &x, &[1.0; 6], 4);

    assert!(matches!(
        refused,
        Err(DecoderLayerError::UnevenRotationBlocks {
            channel_count: 6,
            block_size: 4
        })
    ));
}

#[test]
fn should_refuse_a_sign_count_that_differs_from_the_channels() {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 1).expect("feature"));

    assert!(matches!(
        hadamard_rotated(&mut graph, &x, &[1.0; 4], 4),
        Err(DecoderLayerError::WeightLength {
            expected: 8,
            actual: 4,
            ..
        })
    ));
}
