use super::*;
use crate::graph_interface::GraphFeature;

const FP16_LARGEST_VALUE: f32 = 65_504.0;

fn exact_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The arithmetic the graph writes, in f32.
fn bounded_silu(x: f32) -> f32 {
    x / (1.0 + (-x).min(LARGEST_EXPONENT).exp())
}

fn input(graph: &mut MilGraph) -> GraphValue {
    graph.input(GraphFeature::new("pre_activations", 8, 3).expect("feature"))
}

#[test]
fn should_keep_the_exponential_inside_fp16s_range() {
    assert!(1.0 + LARGEST_EXPONENT.exp() < FP16_LARGEST_VALUE);
    assert!((LARGEST_EXPONENT + 1.0).exp() > FP16_LARGEST_VALUE);
}

#[test]
fn should_equal_silu_wherever_the_bound_is_not_reached() {
    for x in [-11.0_f32, -3.9, -1.278, -1.0e-3, 0.0, 1.0e-3, 3.5, 40.0] {
        assert_eq!(bounded_silu(x), exact_silu(x), "at {x}");
    }
}

#[test]
fn should_stay_within_the_documented_error_past_the_bound() {
    let mut largest_error = 0.0_f32;
    let mut x = -LARGEST_EXPONENT;
    while x >= -64.0 {
        largest_error = largest_error.max((bounded_silu(x) - exact_silu(x)).abs());
        x -= 0.25;
    }
    assert!(largest_error < 1.1e-3, "largest error {largest_error}");
}

#[test]
fn should_keep_the_shape_of_what_each_activation_reads() {
    let mut graph = MilGraph::new();
    let x = input(&mut graph);
    let silu = accurate_silu(&mut graph, &x).expect("silu builds");
    let sigmoid = accurate_sigmoid(&mut graph, &x).expect("sigmoid builds");
    let softplus = accurate_softplus(&mut graph, &x).expect("softplus builds");
    assert_eq!(silu.dimensions(), x.dimensions());
    assert_eq!(sigmoid.dimensions(), x.dimensions());
    assert_eq!(softplus.dimensions(), x.dimensions());
}

#[test]
fn should_never_write_fewer_operations_than_the_form_needs() {
    let mut graph = MilGraph::new();
    let x = input(&mut graph);
    let before = graph.operation_count();
    accurate_silu(&mut graph, &x).expect("silu builds");
    // Negate, bound, exp, add one, divide: a single `silu` would be one.
    assert!(graph.operation_count() - before >= 5);
}
