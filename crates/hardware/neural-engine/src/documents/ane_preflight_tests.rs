use super::{
    ANE_SEGMENT_BLOBFILE_BUDGET, ANE_SEGMENT_BLOBFILE_BUDGET_WITH_SCALAR_OPS,
    ANE_SRAM_COMFORT_BYTES, AnePreflightSummary, MAX_ANE_AXIS_EXTENT, MAX_ANE_FUNCTION_PORTS,
    MAX_ANE_TENSOR_RANK, MAX_PRE_A16_SPATIAL_AXIS_EXTENT, SINGLE_TILE_MATMUL_MAC_CEILING,
    matmul_mac_count, tensor_byte_size, validate_function_port_count,
    validate_tensor_shape_for_ane,
};
use crate::documents::mil_graph::{MilGraph, MilGraphError};
use crate::graph_interface::GraphFeature;
use crate::wire::mil_program::MilDataType;
use crate::wire::weight_blob::WeightBlobFile;

#[test]
fn should_accept_shapes_and_ports_at_the_exact_ane_ceilings() {
    assert!(validate_tensor_shape_for_ane("reshape", &[1, 2, 3, 4, 5]).is_ok());
    assert!(validate_tensor_shape_for_ane("reshape", &[1, MAX_ANE_AXIS_EXTENT, 1, 1]).is_ok());
    assert!(validate_function_port_count(MAX_ANE_FUNCTION_PORTS).is_ok());
}

#[test]
fn should_refuse_tensor_rank_above_five_and_axis_above_65536() {
    assert_eq!(
        validate_tensor_shape_for_ane("reshape", &[1, 1, 1, 1, 1, 1]),
        Err(MilGraphError::TensorRankExceeded {
            operation: "reshape".to_owned(),
            rank: 6,
            maximum_rank: MAX_ANE_TENSOR_RANK,
        })
    );
    assert_eq!(
        validate_tensor_shape_for_ane("concat", &[1, MAX_ANE_AXIS_EXTENT + 1, 1, 1]),
        Err(MilGraphError::AxisExtentExceeded {
            operation: "concat".to_owned(),
            axis: 1,
            extent: MAX_ANE_AXIS_EXTENT + 1,
            maximum_extent: MAX_ANE_AXIS_EXTENT,
        })
    );
}

#[test]
fn should_refuse_mil_function_exceeding_255_total_ports() {
    assert_eq!(
        validate_function_port_count(MAX_ANE_FUNCTION_PORTS + 1),
        Err(MilGraphError::FunctionPortLimitExceeded {
            port_count: 256,
            maximum_ports: MAX_ANE_FUNCTION_PORTS,
        })
    );

    let mut graph = MilGraph::new();
    let mut last_value = None;
    for port_index in 0..MAX_ANE_FUNCTION_PORTS {
        let input = graph
            .input(GraphFeature::new(&format!("in_{port_index}"), 1, 1).expect("valid feature"));
        last_value = Some(input);
    }
    graph
        .output("out_0", last_value.as_ref().expect("input declared"))
        .expect("valid output");

    assert_eq!(
        graph.finish().err(),
        Some(MilGraphError::FunctionPortLimitExceeded {
            port_count: 256,
            maximum_ports: MAX_ANE_FUNCTION_PORTS,
        })
    );
}

#[test]
fn should_reject_rank_six_reshape_and_oversize_concat_through_mil_graph() {
    let mut graph = MilGraph::new();
    let input = graph.input(GraphFeature::new("x", 16, 4).expect("valid"));

    assert!(matches!(
        graph.reshape(&input, &[1, 2, 2, 2, 2, 4]),
        Err(MilGraphError::TensorRankExceeded { rank: 6, .. })
    ));

    let wide_a = graph.input(GraphFeature::new("wide_a", 40_000, 1).expect("valid"));
    let wide_b = graph.input(GraphFeature::new("wide_b", 30_000, 1).expect("valid"));
    assert!(matches!(
        graph.concat(&[&wide_a, &wide_b], 1),
        Err(MilGraphError::AxisExtentExceeded {
            axis: 1,
            extent: 70_000,
            ..
        })
    ));
}

#[test]
fn should_compute_matmul_macs_and_report_preflight_summary() {
    let macs = matmul_mac_count(&[4, 128, 64], &[4, 128, 32], false);
    assert_eq!(macs, 4 * 128 * 32 * 64);

    let transposed_macs = matmul_mac_count(&[2, 64, 128], &[2, 128, 32], true);
    assert_eq!(transposed_macs, 2 * 128 * 32 * 64);

    let mut graph = MilGraph::new();
    let lhs = graph.input(GraphFeature::new("lhs", 2048, 128).expect("valid"));
    let rhs = graph.input(GraphFeature::new("rhs", 128, 64).expect("valid"));
    let lhs_2d = graph.reshape(&lhs, &[2048, 128]).expect("2d");
    let rhs_2d = graph.reshape(&rhs, &[128, 64]).expect("2d");
    let product = graph
        .matmul(&lhs_2d, &rhs_2d, false, false)
        .expect("matmul");
    let output = graph.reshape(&product, &[1, 2048, 1, 64]).expect("out");
    graph.output("y", &output).expect("output");

    let summary: AnePreflightSummary = graph.preflight_summary();
    assert_eq!(summary.maximum_rank, 4);
    assert_eq!(summary.maximum_axis_extent, 2048);
    assert_eq!(summary.largest_matmul_macs, 2048 * 64 * 128);
    assert_eq!(summary.function_port_count, 3);
    assert_eq!(summary.largest_activation_bytes, 2048 * 128 * 2);
    assert_eq!(
        summary.estimated_peak_working_set_bytes,
        (2048 * 128 + 128 * 64 + 2048 * 64) * 2
    );
    assert_eq!(summary.blobfile_tensor_count, 0);
    assert!(!summary.has_scalar_binary_ops);
    assert_eq!(
        summary.per_segment_blobfile_budget(),
        ANE_SEGMENT_BLOBFILE_BUDGET
    );
    assert_eq!(summary.estimated_ane_segment_count(), 1);
    assert!(!summary.exceeds_pre_a16_spatial_cap());
    assert!(!summary.exceeds_single_tile_matmul_macs());
    assert!(!summary.exceeds_ane_sram_comfort_zone());

    let large_summary = AnePreflightSummary {
        maximum_rank: 4,
        maximum_axis_extent: MAX_PRE_A16_SPATIAL_AXIS_EXTENT + 1,
        largest_matmul_macs: SINGLE_TILE_MATMUL_MAC_CEILING + 1,
        function_port_count: 10,
        largest_activation_bytes: ANE_SRAM_COMFORT_BYTES,
        estimated_peak_working_set_bytes: ANE_SRAM_COMFORT_BYTES + 1,
        blobfile_tensor_count: 16,
        has_scalar_binary_ops: true,
    };
    assert!(large_summary.exceeds_pre_a16_spatial_cap());
    assert!(large_summary.exceeds_single_tile_matmul_macs());
    assert!(large_summary.exceeds_ane_sram_comfort_zone());
    assert_eq!(
        large_summary.per_segment_blobfile_budget(),
        ANE_SEGMENT_BLOBFILE_BUDGET_WITH_SCALAR_OPS
    );
    assert_eq!(large_summary.estimated_ane_segment_count(), 2);
}

#[test]
fn should_estimate_sram_comfort_boundary_and_tensor_byte_sizes() {
    assert_eq!(
        tensor_byte_size(MilDataType::Float16, &[1, 2048, 1, 256]),
        1_048_576
    );
    assert_eq!(tensor_byte_size(MilDataType::Int32, &[4]), 16);
    assert_eq!(tensor_byte_size(MilDataType::UnsignedInt8, &[10]), 10);
    assert_eq!(tensor_byte_size(MilDataType::UnsignedInt4, &[5]), 3);
    assert_eq!(tensor_byte_size(MilDataType::UnsignedInt2, &[5]), 2);
    assert_eq!(tensor_byte_size(MilDataType::UnsignedInt1, &[9]), 2);
    assert_eq!(tensor_byte_size(MilDataType::UnsignedInt3, &[3]), 2);
    assert_eq!(tensor_byte_size(MilDataType::UnsignedInt6, &[4]), 3);
    assert_eq!(tensor_byte_size(MilDataType::String, &[1]), 0);

    let at_boundary = AnePreflightSummary {
        estimated_peak_working_set_bytes: ANE_SRAM_COMFORT_BYTES,
        ..AnePreflightSummary::default()
    };
    assert!(!at_boundary.exceeds_ane_sram_comfort_zone());

    // Self-add (`x + x`) should count `x` once plus output (2 * size(x)), not 3x.
    let mut graph = MilGraph::new();
    let activation = graph.input(GraphFeature::new("x", 4096, 2048).expect("16 MiB fp16"));
    let doubled = graph
        .binary(
            crate::documents::mil_graph_operations::BinaryOperation::Add,
            &activation,
            &activation,
        )
        .expect("self add");
    let summary_at_32_mib = graph.preflight_summary();
    assert_eq!(summary_at_32_mib.largest_activation_bytes, 16 * 1024 * 1024);
    assert_eq!(
        summary_at_32_mib.estimated_peak_working_set_bytes,
        ANE_SRAM_COMFORT_BYTES
    );
    assert!(!summary_at_32_mib.exceeds_ane_sram_comfort_zone());

    // Adding a distinct 16 MiB input produces 48 MiB concurrent working set (> 32 MiB).
    let other = graph.input(GraphFeature::new("z", 4096, 2048).expect("16 MiB fp16"));
    let _sum = graph
        .binary(
            crate::documents::mil_graph_operations::BinaryOperation::Add,
            &doubled,
            &other,
        )
        .expect("distinct add");
    let spilled = graph.preflight_summary();
    assert_eq!(spilled.estimated_peak_working_set_bytes, 48 * 1024 * 1024);
    assert!(spilled.exceeds_ane_sram_comfort_zone());
}

#[test]
fn should_count_blobfile_references_and_segment_splits_with_and_without_scalar_ops() {
    // Shared deduplicated blob file: second function still counts its own BLOBFILE refs.
    let mut shared_blobs = WeightBlobFile::new_deduplicated();
    let identical_weight = vec![0x3c00_u16; 128];
    shared_blobs.append_fp16(&identical_weight);
    shared_blobs.append_fp16(&identical_weight);
    assert_eq!(shared_blobs.blob_count(), 1);
    assert_eq!(shared_blobs.blob_reference_count(), 2);

    let mut graph = MilGraph::with_weight_blob_file(shared_blobs);
    let x = graph.input(GraphFeature::new("x", 16, 1).expect("valid"));
    for _ in 0..16 {
        graph
            .fp16_weight_blob(&[16, 8], &identical_weight)
            .expect("blob");
    }
    let before_scalar = graph.preflight_summary();
    assert_eq!(before_scalar.blobfile_tensor_count, 16);
    assert!(!before_scalar.has_scalar_binary_ops);
    assert_eq!(before_scalar.per_segment_blobfile_budget(), 16);
    assert_eq!(before_scalar.estimated_ane_segment_count(), 1);

    // Adding a scalar scale drops the per-segment budget from 16 to 15 -> 2 segments.
    let _scaled = graph.scale(&x, 0.5).expect("scale");
    let after_scalar = graph.preflight_summary();
    assert!(after_scalar.has_scalar_binary_ops);
    assert_eq!(after_scalar.per_segment_blobfile_budget(), 15);
    assert_eq!(after_scalar.estimated_ane_segment_count(), 2);
}
