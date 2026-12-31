use super::{
    DEFAULT_CONTRACTION_PART_WIDTH, LinearProjectionEncoding, LinearProjectionError,
    LinearWeightSource, append_linear_projection, equal_contraction_part_count,
};
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

#[test]
fn should_choose_aligned_equal_contraction_parts_for_wide_projections() {
    assert_eq!(equal_contraction_part_count(2_048, 2_048), 1);
    assert_eq!(equal_contraction_part_count(4_096, 2_048), 2);
    assert_eq!(equal_contraction_part_count(4_352, 2_048), 4);
    assert_eq!(equal_contraction_part_count(4_608, 2_048), 3);
    assert_eq!(equal_contraction_part_count(512, 0), 1);
}

#[test]
fn should_reject_zero_dimensions_or_mismatched_weight_lengths() {
    let mut graph = MilGraph::new();
    let input = graph
        .input(GraphFeature::new("x", 64, 16).expect("valid feature"))
        .clone();
    let weights = vec![0.0_f32; 64 * 64];

    assert!(matches!(
        append_linear_projection(
            &mut graph,
            &input,
            LinearWeightSource::F32(&weights),
            0,
            64,
            LinearProjectionEncoding::DynamicW8A8,
            DEFAULT_CONTRACTION_PART_WIDTH,
        ),
        Err(LinearProjectionError::InvalidShape { .. })
    ));
    assert!(matches!(
        append_linear_projection(
            &mut graph,
            &input,
            LinearWeightSource::F32(&weights),
            64,
            64,
            LinearProjectionEncoding::DynamicW8A8,
            0,
        ),
        Err(LinearProjectionError::InvalidShape { .. })
    ));
    assert!(matches!(
        append_linear_projection(
            &mut graph,
            &input,
            LinearWeightSource::F32(&weights[..10]),
            64,
            64,
            LinearProjectionEncoding::DynamicW8A8,
            DEFAULT_CONTRACTION_PART_WIDTH,
        ),
        Err(LinearProjectionError::WeightLengthMismatch {
            expected: 4_096,
            actual: 10,
            ..
        })
    ));
}

#[test]
fn should_emit_dynamic_w8a8_and_fp16_linear_stages_with_split_contraction() {
    for encoding in [
        LinearProjectionEncoding::DenseFp16,
        LinearProjectionEncoding::DynamicW8A8,
    ] {
        let mut graph = MilGraph::new();
        let input = graph.input(GraphFeature::new("x", 128, 16).expect("input"));
        let weights = vec![0.01_f32; 64 * 128];
        let output = append_linear_projection(
            &mut graph,
            &input,
            LinearWeightSource::F32(&weights),
            64,
            128,
            encoding,
            64,
        )
        .expect("emit split linear stage");
        graph.output("y", &output).expect("register output");
        let (_interface, package) = graph.finish().expect("serialize package");
        assert!(!package.model_document.is_empty());
        assert!(!package.weight_blob_file.is_empty());
    }
}
