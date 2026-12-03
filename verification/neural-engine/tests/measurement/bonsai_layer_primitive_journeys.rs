//! Rung 3 of issue #2900, one step below the whole layer: every primitive a
//! Bonsai 2B DeltaNet layer is assembled from, each as its own Neural Engine
//! program over the real layer's exact values on the coding fixture.
//!
//! A primitive that is not wholly on the Neural Engine, or that bends a
//! small vector, is named here by itself, where a whole-layer cosine can only
//! say that something in 600 operations went wrong. Each is held to a bar.
//! `bonsai_inexact_form_journeys` holds the forms that were tried and found
//! inexact.

use std::error::Error;
use std::time::Instant;

use astronomical_neural_engine_research::deltanet_layer_reference::{
    causal_silu_convolution, per_head_l2_normalized,
};
use neural_engine::documents::decoder_layer::decoder_mlp::gated_intermediate;
use neural_engine::documents::decoder_layer::deltanet_mixer::{
    causal_convolution, gated_head_norm, normalized_heads, update_rates_and_log_decays,
};
use neural_engine::documents::decoder_layer::ternary_projection::{
    amplified_lookup_table_projection, lookup_table_projection,
};
use neural_engine::documents::gated_delta_layout::{
    KEYS_NAME, LOG_DECAYS_NAME, QUERIES_NAME, UPDATE_RATES_NAME, VALUES_NAME,
};
use neural_engine::documents::mil_graph::MilGraph;
use serial_test::serial;

use crate::support::bonsai_layer_values::{
    BonsaiLayerValues, exact_gated_head_norm, exact_gated_intermediate, exact_gates,
    exact_query_scale, fp16_rounded_values,
};
use crate::support::bonsai_layer_weights::{
    BonsaiDeltaNetLayer, DELTANET_MIXER_SHAPE, HIDDEN_CHANNELS, INTERMEDIATE_CHANNELS,
    bonsai_reference_shape,
};
use crate::support::bonsai_primitive_cases::*;
use crate::support::primitive_case::{
    ExpectedOutput, PrimitiveCase, primitive_input, run_primitive_case,
};

const PRIMITIVE_CASES: [(&str, CaseBuilder); 16] = [
    ("input_rms_norm", input_rms_norm),
    ("hidden_rotation", hidden_rotation),
    (
        "query_key_value_gate_projection",
        query_key_value_gate_projection,
    ),
    ("causal_convolution_silu", causal_convolution_silu),
    ("head_l2_norms", head_l2_norms),
    ("update_and_decay_gates", update_and_decay_gates),
    ("chunked_recurrence", chunked_recurrence),
    ("gated_head_rms_norm", gated_head_rms_norm),
    ("value_rotation", value_rotation),
    ("output_projection", output_projection),
    ("post_mixer_rms_norm", post_mixer_rms_norm),
    ("post_mixer_rotation", post_mixer_rotation),
    ("gate_and_up_projection", gate_and_up_projection),
    ("gated_intermediate_product", gated_intermediate_product),
    ("intermediate_rotation", intermediate_rotation),
    ("down_projection", down_projection),
];

#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_run_each_bonsai_layer_primitive_on_the_neural_engine() -> Result<(), Box<dyn Error>> {
    let started_at = Instant::now();
    let (layer, layer_values) = exact_layer_values()?;
    eprintln!(
        "[{LOG_LABEL}] exact values of layer {DELTANET_LAYER_INDEX} over {TOKEN_COUNT} fixture tokens ready after {:.1} s",
        started_at.elapsed().as_secs_f64()
    );
    let directory = tempfile::tempdir()?;
    let mut outcomes = Vec::with_capacity(PRIMITIVE_CASES.len());
    for (case_index, (primitive_name, build_case)) in PRIMITIVE_CASES.iter().enumerate() {
        let case = build_case(&layer_values, &layer)?;
        let outcome = run_primitive_case(primitive_name, case, directory.path(), LOG_LABEL)?;
        eprintln!(
            "[{LOG_LABEL}] progress: {} of {} primitives, {:.0} s elapsed",
            case_index + 1,
            PRIMITIVE_CASES.len(),
            started_at.elapsed().as_secs_f64()
        );
        outcomes.push(outcome);
    }
    let failed_count = print_verdicts(&outcomes);
    assert_eq!(failed_count, 0, "{failed_count} primitives failed");
    Ok(())
}

fn input_rms_norm(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    rms_norm_case(&values.hidden_states, layer.weights().input_norm_gain)
}

fn post_mixer_rms_norm(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    rms_norm_case(
        &values.mixer_residual,
        layer.weights().mlp.post_mixer_norm_gain,
    )
}

fn hidden_rotation(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    rotation_case(&values.normalized, layer.weights().mixer.hidden_signs)
}

fn value_rotation(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    rotation_case(&values.gated, layer.weights().mixer.value_signs)
}

fn post_mixer_rotation(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    rotation_case(
        &values.post_mixer_normalized,
        layer.weights().mlp.hidden_signs,
    )
}

fn intermediate_rotation(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    rotation_case(
        &values.gated_intermediate,
        layer.weights().mlp.intermediate_signs,
    )
}

fn query_key_value_gate_projection(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    projection_case(
        &values.rotated,
        layer.weights().mixer.query_key_value_and_gate,
        layer.reference_weights().query_key_value_and_gate,
        lookup_table_projection,
    )
}

fn output_projection(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    output_projection_case(values, layer, amplified_lookup_table_projection)
}

fn gate_and_up_projection(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    projection_case(
        &values.post_mixer_rotated,
        layer.weights().mlp.gate_and_up,
        layer.reference_weights().gate_and_up,
        lookup_table_projection,
    )
}

fn down_projection(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    down_projection_case(values, layer, amplified_lookup_table_projection)
}

/// Queries, keys and values through the causal convolution from an empty window.
fn causal_convolution_silu(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let convolution_channels = DELTANET_MIXER_SHAPE.convolution_channels();
    let window_width = DELTANET_MIXER_SHAPE.convolution_window_width();
    let convolution_weight = layer.weights().mixer.convolution_weight;
    let mut graph = MilGraph::new();
    let mixed_inputs = primitive_input(&mut graph, INPUT_NAME, convolution_channels, TOKEN_COUNT)?;
    let window = primitive_input(
        &mut graph,
        "convolution_window",
        convolution_channels,
        window_width,
    )?;
    let convolved = causal_convolution(
        &mut graph,
        &mixed_inputs,
        &window,
        convolution_weight,
        DELTANET_MIXER_SHAPE,
    )?;
    graph.output(QUERIES_NAME, &convolved.queries)?;
    graph.output(KEYS_NAME, &convolved.keys)?;
    graph.output(VALUES_NAME, &convolved.values)?;
    let rounded_input =
        fp16_rounded_values(&values.projected[..convolution_channels * TOKEN_COUNT]);
    let exact_convolved = causal_silu_convolution(
        &rounded_input,
        convolution_weight,
        bonsai_reference_shape(TOKEN_COUNT),
    );
    let head_values = HIDDEN_CHANNELS * TOKEN_COUNT;
    let mut expected_outputs = Vec::with_capacity(3);
    for (output_index, output_name) in [QUERIES_NAME, KEYS_NAME, VALUES_NAME]
        .into_iter()
        .enumerate()
    {
        expected_outputs.push(ExpectedOutput {
            output_name,
            exact_values: exact_convolved
                [output_index * head_values..(output_index + 1) * head_values]
                .to_vec(),
            group_channels: HEAD_CHANNELS,
        });
    }
    Ok(PrimitiveCase {
        graph,
        inputs: vec![
            (INPUT_NAME, rounded_input),
            (
                "convolution_window",
                vec![0.0; convolution_channels * window_width],
            ),
        ],
        expected_outputs,
        token_count: TOKEN_COUNT,
    })
}

/// The query and key normalizations per head.
fn head_l2_norms(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let shape = bonsai_reference_shape(TOKEN_COUNT);
    let heads = DELTANET_MIXER_SHAPE.heads;
    let key_dimension = heads.key_dimension as f32;
    let head_values = HIDDEN_CHANNELS * TOKEN_COUNT;
    let rounded_queries = fp16_rounded_values(&values.convolved[..head_values]);
    let rounded_keys = fp16_rounded_values(&values.convolved[head_values..2 * head_values]);
    let mut graph = MilGraph::new();
    let queries = primitive_input(
        &mut graph,
        "convolved_queries",
        HIDDEN_CHANNELS,
        TOKEN_COUNT,
    )?;
    let keys = primitive_input(&mut graph, "convolved_keys", HIDDEN_CHANNELS, TOKEN_COUNT)?;
    let epsilon = shape.rms_norm_epsilon;
    let normalized_queries =
        normalized_heads(&mut graph, &queries, heads, (1.0 / key_dimension, epsilon))?;
    let normalized_keys = normalized_heads(
        &mut graph,
        &keys,
        heads,
        (1.0 / key_dimension.sqrt(), epsilon),
    )?;
    graph.output(QUERIES_NAME, &normalized_queries)?;
    graph.output(KEYS_NAME, &normalized_keys)?;
    let expected_outputs = vec![
        ExpectedOutput {
            output_name: QUERIES_NAME,
            exact_values: per_head_l2_normalized(&rounded_queries, exact_query_scale(shape), shape),
            group_channels: HEAD_CHANNELS,
        },
        ExpectedOutput {
            output_name: KEYS_NAME,
            exact_values: per_head_l2_normalized(&rounded_keys, 1.0, shape),
            group_channels: HEAD_CHANNELS,
        },
    ];
    Ok(PrimitiveCase {
        graph,
        inputs: vec![
            ("convolved_queries", rounded_queries),
            ("convolved_keys", rounded_keys),
        ],
        expected_outputs,
        token_count: TOKEN_COUNT,
    })
}

/// `β` and `log g` from the unrotated normalized stream.
fn update_and_decay_gates(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let mut graph = MilGraph::new();
    let normalized = primitive_input(&mut graph, INPUT_NAME, HIDDEN_CHANNELS, TOKEN_COUNT)?;
    let (update_rates, log_decays) = update_rates_and_log_decays(
        &mut graph,
        &normalized,
        &layer.weights().mixer,
        DELTANET_MIXER_SHAPE.heads,
    )?;
    graph.output(UPDATE_RATES_NAME, &update_rates)?;
    graph.output(LOG_DECAYS_NAME, &log_decays)?;
    let rounded_input = fp16_rounded_values(&values.normalized);
    let (exact_update_rates, exact_log_decays) = exact_gates(
        &rounded_input,
        &layer.reference_weights(),
        bonsai_reference_shape(TOKEN_COUNT),
    )?;
    // One gate a head: a group is a token's gates across the heads.
    let expected_outputs = vec![
        ExpectedOutput {
            output_name: UPDATE_RATES_NAME,
            exact_values: exact_update_rates,
            group_channels: HEAD_COUNT,
        },
        ExpectedOutput {
            output_name: LOG_DECAYS_NAME,
            exact_values: exact_log_decays,
            group_channels: HEAD_COUNT,
        },
    ];
    Ok(PrimitiveCase {
        graph,
        inputs: vec![(INPUT_NAME, rounded_input)],
        expected_outputs,
        token_count: TOKEN_COUNT,
    })
}

/// `rms_norm_head(o) · gain · silu(z)`.
fn gated_head_rms_norm(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let shape = bonsai_reference_shape(TOKEN_COUNT);
    let heads = DELTANET_MIXER_SHAPE.heads;
    let gate_start = DELTANET_MIXER_SHAPE.convolution_channels() * TOKEN_COUNT;
    let rounded_outputs = fp16_rounded_values(&values.recurrence_outputs);
    let rounded_gate = fp16_rounded_values(&values.projected[gate_start..]);
    let mut graph = MilGraph::new();
    let recurrence_outputs = primitive_input(
        &mut graph,
        "recurrence_values",
        HEAD_COUNT * HEAD_CHANNELS,
        TOKEN_COUNT,
    )?;
    let output_gate = primitive_input(
        &mut graph,
        "output_gate",
        HEAD_COUNT * HEAD_CHANNELS,
        TOKEN_COUNT,
    )?;
    let gated = gated_head_norm(
        &mut graph,
        &recurrence_outputs,
        &output_gate,
        layer.weights().mixer.head_norm_gain,
        (heads, shape.rms_norm_epsilon),
    )?;
    graph.output(OUTPUT_NAME, &gated)?;
    let exact_output = exact_gated_head_norm(
        &rounded_outputs,
        &rounded_gate,
        &layer.reference_weights(),
        shape,
    );
    Ok(head_grouped_case(
        graph,
        vec![
            ("recurrence_values", rounded_outputs),
            ("output_gate", rounded_gate),
        ],
        (OUTPUT_NAME, exact_output),
    ))
}

/// `silu(gate) · up`.
fn gated_intermediate_product(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let mut graph = MilGraph::new();
    let gate_and_up = primitive_input(
        &mut graph,
        INPUT_NAME,
        2 * INTERMEDIATE_CHANNELS,
        TOKEN_COUNT,
    )?;
    let gated = gated_intermediate(&mut graph, &gate_and_up, INTERMEDIATE_CHANNELS)?;
    graph.output(OUTPUT_NAME, &gated)?;
    let rounded_input = fp16_rounded_values(&values.gate_and_up);
    let exact_output = exact_gated_intermediate(&rounded_input);
    Ok(single_output_case(graph, rounded_input, exact_output))
}
