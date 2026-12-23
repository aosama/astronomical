use super::{
    AnePreflightSummary, MAX_ANE_AXIS_EXTENT, MAX_ANE_FUNCTION_PORTS, MAX_ANE_TENSOR_RANK,
    MAX_PRE_A16_SPATIAL_AXIS_EXTENT, SINGLE_TILE_MATMUL_MAC_CEILING, matmul_mac_count,
    validate_function_port_count, validate_tensor_shape_for_ane,
};
use crate::documents::mil_graph::{MilGraph, MilGraphError};
use crate::graph_interface::GraphFeature;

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
    assert!(!summary.exceeds_pre_a16_spatial_cap());
    assert!(!summary.exceeds_single_tile_matmul_macs());

    let large_summary = AnePreflightSummary {
        maximum_rank: 4,
        maximum_axis_extent: MAX_PRE_A16_SPATIAL_AXIS_EXTENT + 1,
        largest_matmul_macs: SINGLE_TILE_MATMUL_MAC_CEILING + 1,
        function_port_count: 10,
    };
    assert!(large_summary.exceeds_pre_a16_spatial_cap());
    assert!(large_summary.exceeds_single_tile_matmul_macs());
}
