//! Rung 3 of issue #2900: the forms that were inexact on the Neural Engine,
//! beside the ones that replaced them, each alone over the real layer's
//! values. This journey only prints: it is the evidence for why a Bonsai
//! layer is written as it is. The activations read the MLP gate's real
//! pre-activations; the recurrence and the projections read what they read
//! in the layer.

use std::error::Error;

use astronomical_neural_engine_research::deltanet_layer_reference::{
    causal_convolution as exact_convolution, silu,
};
use neural_engine::documents::decoder_layer::accurate_activations::{
    accurate_sigmoid, accurate_silu,
};
use neural_engine::documents::decoder_layer::ternary_projection::lookup_table_projection;
use neural_engine::documents::mil_graph::{GraphValue, MilGraph, MilGraphError};
use neural_engine::documents::mil_graph_operations::{BinaryOperation, UnaryOperation};
use neural_engine::weights::half_precision::f32_slice_to_f16_bits;
use serial_test::serial;

use crate::support::bonsai_layer_values::{BonsaiLayerValues, fp16_rounded_values};
use crate::support::bonsai_layer_weights::{
    BonsaiDeltaNetLayer, DELTANET_MIXER_SHAPE, INTERMEDIATE_CHANNELS, bonsai_reference_shape,
};
use crate::support::bonsai_primitive_cases::*;
use crate::support::primitive_case::{PrimitiveCase, primitive_input, run_primitive_case};

fn output_projection_without_gain(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    output_projection_case(values, layer, lookup_table_projection)
}

fn down_projection_without_gain(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    down_projection_case(values, layer, lookup_table_projection)
}

/// The same recurrence reading the model's own queries, of length `1/√D`.
fn recurrence_at_the_models_scale(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    recurrence_case(values, 1.0, 1.0)
}

fn recurrence_with_unit_queries_only(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    recurrence_case(values, (HEAD_CHANNELS as f32).sqrt(), 1.0)
}

/// Rung 3, one step lower still: the forms that were inexact beside the ones
/// that replaced them. The activations read the MLP gate's real
/// pre-activations; the recurrence and the projections read what they read in
/// the layer.
#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_compare_inexact_forms_with_their_replacements_on_the_neural_engine()
-> Result<(), Box<dyn Error>> {
    let (layer, layer_values) = exact_layer_values()?;
    let directory = tempfile::tempdir()?;
    for (form_name, build_case) in COMPARED_FORMS {
        let case = build_case(&layer_values, &layer)?;
        let outcome = run_primitive_case(form_name, case, directory.path(), LOG_LABEL)?;
        print_verdicts(&[outcome]);
    }
    Ok(())
}

const COMPARED_FORMS: [(&str, CaseBuilder); 13] = [
    ("silu_operation", silu_operation),
    ("silu_as_x_times_sigmoid", silu_as_x_times_sigmoid),
    ("silu_by_tanh", silu_by_tanh),
    ("accurate_silu_primitive", accurate_silu_primitive),
    ("sigmoid_operation", sigmoid_operation),
    ("sigmoid_by_tanh", sigmoid_by_tanh),
    ("accurate_sigmoid_primitive", accurate_sigmoid_primitive),
    ("convolution_without_silu", convolution_without_silu),
    (
        "recurrence_at_the_models_scale",
        recurrence_at_the_models_scale,
    ),
    (
        "recurrence_with_unit_queries_only",
        recurrence_with_unit_queries_only,
    ),
    ("chunked_recurrence", chunked_recurrence),
    (
        "output_projection_without_gain",
        output_projection_without_gain,
    ),
    ("down_projection_without_gain", down_projection_without_gain),
];

type ActivationForm = fn(&mut MilGraph, &GraphValue) -> Result<GraphValue, MilGraphError>;

/// The MLP gate's pre-activations through `form`, against `exact`.
fn activation_case(
    values: &BonsaiLayerValues,
    form: ActivationForm,
    exact: fn(f32) -> f32,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let gate_values = INTERMEDIATE_CHANNELS * TOKEN_COUNT;
    let rounded_input = fp16_rounded_values(&values.gate_and_up[..gate_values]);
    let (mut lowest, mut highest) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut exact_output = Vec::with_capacity(gate_values);
    for pre_activation in &rounded_input {
        lowest = lowest.min(*pre_activation);
        highest = highest.max(*pre_activation);
        exact_output.push(exact(*pre_activation));
    }
    eprintln!("[{LOG_LABEL}] pre-activations span {lowest:.2} to {highest:.2}");
    let mut graph = MilGraph::new();
    let x = primitive_input(&mut graph, INPUT_NAME, INTERMEDIATE_CHANNELS, TOKEN_COUNT)?;
    let activated = form(&mut graph, &x)?;
    graph.output(OUTPUT_NAME, &activated)?;
    Ok(single_output_case(graph, rounded_input, exact_output))
}

fn exact_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu_operation_form(graph: &mut MilGraph, x: &GraphValue) -> Result<GraphValue, MilGraphError> {
    graph.unary(UnaryOperation::Silu, x)
}

fn sigmoid_operation_form(
    graph: &mut MilGraph,
    x: &GraphValue,
) -> Result<GraphValue, MilGraphError> {
    graph.unary(UnaryOperation::Sigmoid, x)
}

/// `σ(x) = ½ + ½ tanh(x/2)`.
fn sigmoid_by_tanh_form(graph: &mut MilGraph, x: &GraphValue) -> Result<GraphValue, MilGraphError> {
    let halved = graph.scale(x, 0.5)?;
    let hyperbolic_tangent = graph.unary(UnaryOperation::Tanh, &halved)?;
    let half_tangent = graph.scale(&hyperbolic_tangent, 0.5)?;
    let one_half = graph.fp16_scalar(0.5);
    graph.binary(BinaryOperation::Add, &half_tangent, &one_half)
}

fn silu_as_x_times_sigmoid_form(
    graph: &mut MilGraph,
    x: &GraphValue,
) -> Result<GraphValue, MilGraphError> {
    let sigmoid = graph.unary(UnaryOperation::Sigmoid, x)?;
    graph.binary(BinaryOperation::Multiply, x, &sigmoid)
}

fn accurate_sigmoid_form(
    graph: &mut MilGraph,
    x: &GraphValue,
) -> Result<GraphValue, MilGraphError> {
    accurate_sigmoid(graph, x)
}

fn silu_by_tanh_form(graph: &mut MilGraph, x: &GraphValue) -> Result<GraphValue, MilGraphError> {
    let sigmoid = sigmoid_by_tanh_form(graph, x)?;
    graph.binary(BinaryOperation::Multiply, x, &sigmoid)
}

fn silu_operation(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    activation_case(values, silu_operation_form, silu)
}

fn silu_as_x_times_sigmoid(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    activation_case(values, silu_as_x_times_sigmoid_form, silu)
}

fn accurate_silu_primitive(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    activation_case(values, accurate_silu, silu)
}

fn silu_by_tanh(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    activation_case(values, silu_by_tanh_form, silu)
}

fn sigmoid_operation(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    activation_case(values, sigmoid_operation_form, exact_sigmoid)
}

fn accurate_sigmoid_primitive(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    activation_case(values, accurate_sigmoid_form, exact_sigmoid)
}

fn sigmoid_by_tanh(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    activation_case(values, sigmoid_by_tanh_form, exact_sigmoid)
}

/// The causal depthwise convolution alone, with no activation after it.
fn convolution_without_silu(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let channels = DELTANET_MIXER_SHAPE.convolution_channels();
    let kernel_width = DELTANET_MIXER_SHAPE.convolution_kernel_width;
    let window_width = DELTANET_MIXER_SHAPE.convolution_window_width();
    let convolution_weight = layer.weights().mixer.convolution_weight;
    let mut graph = MilGraph::new();
    let mixed_inputs = primitive_input(&mut graph, INPUT_NAME, channels, TOKEN_COUNT)?;
    let window = primitive_input(&mut graph, "convolution_window", channels, window_width)?;
    let window_and_tokens = graph.concat(&[&window, &mixed_inputs], 3)?;
    let depthwise_taps = graph.fp16_constant(
        &[channels, 1, 1, kernel_width],
        &f32_slice_to_f16_bits(convolution_weight),
    )?;
    let convolved = graph.convolution(&window_and_tokens, &depthwise_taps, [0; 4], channels)?;
    graph.output(OUTPUT_NAME, &convolved)?;
    let rounded_input = fp16_rounded_values(&values.projected[..channels * TOKEN_COUNT]);
    let exact_output = exact_convolution(
        &rounded_input,
        convolution_weight,
        bonsai_reference_shape(TOKEN_COUNT),
    );
    let mut case = single_output_case(graph, rounded_input, exact_output);
    case.inputs
        .push(("convolution_window", vec![0.0; channels * window_width]));
    Ok(case)
}
