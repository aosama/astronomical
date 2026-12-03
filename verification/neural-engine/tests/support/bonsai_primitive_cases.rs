//! What the Bonsai 2B primitive journeys share (issue #2900, rung 3): the
//! real layer's exact values, the cases for the primitives that come in
//! several sizes (norms, rotations, projections, the recurrence), and the
//! bar every primitive is held to.

use std::error::Error;
use std::time::Instant;

use astronomical_neural_engine_research::deltanet_layer_reference::{
    RecurrenceInputValues, channel_rms_norm, hadamard_rotated as exact_rotation, project,
    recurrence_from_empty_state,
};
use neural_engine::documents::decoder_layer::deltanet_mixer::VALUE_GAIN;
use neural_engine::documents::decoder_layer::hadamard_rotation::hadamard_rotated;
use neural_engine::documents::decoder_layer::layer_error::DecoderLayerError;
use neural_engine::documents::decoder_layer::root_mean_square_norm::weighted_root_mean_square_norm;
use neural_engine::documents::gated_delta_chunked::chunked_gated_delta_graph;
use neural_engine::documents::gated_delta_layout::{
    GatedDeltaChunking, INITIAL_STATE_NAME, KEYS_NAME, LOG_DECAYS_NAME, QUERIES_NAME,
    RECURRENCE_OUTPUTS_NAME, UPDATE_RATES_NAME, VALUES_NAME,
};
use neural_engine::documents::mil_graph::{GraphValue, MilGraph};
use neural_engine::weights::shared_lookup_tables::SharedLookupTables;

use super::bonsai_gpu_reference::BonsaiGpuReference;
use super::bonsai_layer_values::{BonsaiLayerValues, fp16_rounded_values};
use super::bonsai_layer_weights::{
    BonsaiDeltaNetLayer, DELTANET_MIXER_SHAPE, HIDDEN_CHANNELS, RECURRENCE_CHUNK_TOKEN_COUNT,
    bonsai_layer_shape, bonsai_reference_shape,
};
use super::primitive_case::{
    ExpectedOutput, PrimitiveCase, PrimitiveOutcome, primitive_input, run_primitive_case,
};
use super::ternary_checkpoint::TernaryCheckpoint;

pub(crate) const LOG_LABEL: &str = "bonsai-primitive";

pub(crate) const DELTANET_LAYER_INDEX: usize = 0;

pub(crate) const TOKEN_COUNT: usize = 512;

pub(crate) const CHANNEL_AXIS: usize = 1;

pub(crate) const HEAD_CHANNELS: usize = 128;

pub(crate) const HEAD_COUNT: usize = 16;

pub(crate) const INPUT_NAME: &str = "primitive_input";

pub(crate) const OUTPUT_NAME: &str = "primitive_output";

/// The bar for a primitive's overall error and for its typical vector's:
/// about four fp16 rounding steps. The inexact forms sat ten to a hundred
/// times above it.
pub(crate) const LARGEST_ACCEPTED_ERROR: f64 = 2.0e-3;

pub(crate) type CaseBuilder =
    fn(&BonsaiLayerValues, &BonsaiDeltaNetLayer) -> Result<PrimitiveCase, Box<dyn Error>>;

/// Layer 0's weights and its exact values over the coding fixture's first
/// `TOKEN_COUNT` tokens, from the GPU engine's embeddings.
pub(crate) fn exact_layer_values()
-> Result<(BonsaiDeltaNetLayer, BonsaiLayerValues), Box<dyn Error>> {
    let reference = BonsaiGpuReference::load();
    let tokens = reference.fixture_tokens(TOKEN_COUNT);
    let mut residual_streams = reference.residual_streams(&tokens, DELTANET_LAYER_INDEX);
    drop(reference);
    let hidden_states = residual_streams.swap_remove(0);
    let mut checkpoint = TernaryCheckpoint::open();
    let layer = BonsaiDeltaNetLayer::read(&mut checkpoint, DELTANET_LAYER_INDEX);
    let layer_values = BonsaiLayerValues::exact(
        bonsai_reference_shape(TOKEN_COUNT),
        &layer.reference_weights(),
        &hidden_states,
    )?;
    Ok((layer, layer_values))
}

/// A primitive's name and the function building its case from a layer's
/// exact values and weights.
pub(crate) type NamedCase<Values, Layer> = (
    &'static str,
    fn(&Values, &Layer) -> Result<PrimitiveCase, Box<dyn Error>>,
);

/// Builds and runs every case in turn, printing progress, and returns how
/// many primitives are off the Neural Engine or inexact.
pub(crate) fn run_primitive_cases<Values, Layer>(
    cases: &[NamedCase<Values, Layer>],
    values: &Values,
    layer: &Layer,
    started_at: Instant,
) -> Result<usize, Box<dyn Error>> {
    let directory = tempfile::tempdir()?;
    let mut outcomes = Vec::with_capacity(cases.len());
    for (case_index, (primitive_name, build_case)) in cases.iter().enumerate() {
        let case = build_case(values, layer)?;
        let outcome = run_primitive_case(primitive_name, case, directory.path(), LOG_LABEL)?;
        eprintln!(
            "[{LOG_LABEL}] progress: {} of {} primitives, {:.0} s elapsed",
            case_index + 1,
            cases.len(),
            started_at.elapsed().as_secs_f64()
        );
        outcomes.push(outcome);
    }
    Ok(print_verdicts(&outcomes))
}

/// One line a primitive, and how many are off the Neural Engine or inexact.
pub(crate) fn print_verdicts(outcomes: &[PrimitiveOutcome]) -> usize {
    let mut failed_count = 0;
    for outcome in outcomes {
        let error = &outcome.worst_output;
        let is_accurate =
            error.overall <= LARGEST_ACCEPTED_ERROR && error.median_group <= LARGEST_ACCEPTED_ERROR;
        if !(is_accurate && outcome.is_wholly_on_neural_engine) {
            failed_count += 1;
        }
        eprintln!(
            "[{LOG_LABEL}] verdict {}: {} | {} | overall {:.2e}, typical vector {:.2e}, worst vector {:.2e} | {:.2} ms",
            outcome.primitive_name,
            if outcome.is_wholly_on_neural_engine {
                "all on the Neural Engine"
            } else {
                "NOT all on the Neural Engine"
            },
            if is_accurate {
                "accurate"
            } else {
                "INACCURATE"
            },
            error.overall,
            error.median_group,
            error.worst_group,
            outcome.median_milliseconds
        );
    }
    failed_count
}

/// A case with one input and one output, both `[1, channels, 1, tokens]`.
pub(crate) fn single_output_case(
    graph: MilGraph,
    rounded_input: Vec<f32>,
    exact_output: Vec<f32>,
) -> PrimitiveCase {
    head_grouped_case(
        graph,
        vec![(INPUT_NAME, rounded_input)],
        (OUTPUT_NAME, exact_output),
    )
}

/// A case with one output, its error read a head of channels at a time.
pub(crate) fn head_grouped_case(
    graph: MilGraph,
    inputs: Vec<(&'static str, Vec<f32>)>,
    (output_name, exact_values): (&'static str, Vec<f32>),
) -> PrimitiveCase {
    PrimitiveCase {
        graph,
        inputs,
        expected_outputs: vec![ExpectedOutput {
            output_name,
            exact_values,
            group_channels: HEAD_CHANNELS,
        }],
        token_count: TOKEN_COUNT,
    }
}

pub(crate) fn rms_norm_case(
    exact_input: &[f32],
    gain: &[f32],
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let shape = bonsai_reference_shape(TOKEN_COUNT);
    let mut graph = MilGraph::new();
    let x = primitive_input(&mut graph, INPUT_NAME, HIDDEN_CHANNELS, TOKEN_COUNT)?;
    let normalized =
        weighted_root_mean_square_norm(&mut graph, &x, CHANNEL_AXIS, gain, shape.rms_norm_epsilon)?;
    graph.output(OUTPUT_NAME, &normalized)?;
    let rounded_input = fp16_rounded_values(exact_input);
    let exact_output = channel_rms_norm(&rounded_input, gain, shape);
    Ok(single_output_case(graph, rounded_input, exact_output))
}

pub(crate) fn rotation_case(
    exact_input: &[f32],
    signs: &[f32],
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let block_size = bonsai_layer_shape(TOKEN_COUNT).rotation_block_size;
    let mut graph = MilGraph::new();
    let x = primitive_input(&mut graph, INPUT_NAME, signs.len(), TOKEN_COUNT)?;
    let rotated = hadamard_rotated(&mut graph, &x, signs, block_size)?;
    graph.output(OUTPUT_NAME, &rotated)?;
    let rounded_input = fp16_rounded_values(exact_input);
    let exact_output = exact_rotation(&rounded_input, signs, block_size, TOKEN_COUNT);
    Ok(single_output_case(graph, rounded_input, exact_output))
}

pub(crate) type ProjectionForm = fn(
    &mut MilGraph,
    &GraphValue,
    &'static str,
    &[SharedLookupTables],
    usize,
) -> Result<GraphValue, DecoderLayerError>;

pub(crate) fn projection_case(
    exact_input: &[f32],
    contraction_parts: &[SharedLookupTables],
    dense_weight: &[f32],
    projection_form: ProjectionForm,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let output_channels = contraction_parts[0].output_channels;
    let input_channels = exact_input.len() / TOKEN_COUNT;
    let mut graph = MilGraph::new();
    let x = primitive_input(&mut graph, INPUT_NAME, input_channels, TOKEN_COUNT)?;
    let projected = projection_form(
        &mut graph,
        &x,
        "primitive projection",
        contraction_parts,
        output_channels,
    )?;
    graph.output(OUTPUT_NAME, &projected)?;
    let rounded_input = fp16_rounded_values(exact_input);
    let mut input_energy = 0.0_f64;
    for input_value in &rounded_input {
        input_energy += f64::from(*input_value) * f64::from(*input_value);
    }
    eprintln!(
        "[{LOG_LABEL}] projection input rms {:.3e}",
        (input_energy / rounded_input.len() as f64).sqrt()
    );
    let exact_output = project(
        dense_weight,
        &rounded_input,
        output_channels,
        bonsai_reference_shape(TOKEN_COUNT),
    )?;
    Ok(single_output_case(graph, rounded_input, exact_output))
}

/// The chunked recurrence as the layer feeds it: unit-length queries and
/// amplified values, from an empty state.
pub(crate) fn chunked_recurrence(
    values: &BonsaiLayerValues,
    _layer: &BonsaiDeltaNetLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    recurrence_case(values, (HEAD_CHANNELS as f32).sqrt(), VALUE_GAIN)
}

pub(crate) fn recurrence_case(
    values: &BonsaiLayerValues,
    query_scale: f32,
    value_scale: f32,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let heads = DELTANET_MIXER_SHAPE.heads;
    let chunking = GatedDeltaChunking::new(
        heads,
        RECURRENCE_CHUNK_TOKEN_COUNT,
        TOKEN_COUNT / RECURRENCE_CHUNK_TOKEN_COUNT,
    )?;
    let exact_inputs = &values.recurrence_inputs;
    let mut scaled_queries = exact_inputs.queries.clone();
    for query_value in &mut scaled_queries {
        *query_value *= query_scale;
    }
    let mut scaled_values = exact_inputs.values.clone();
    for value in &mut scaled_values {
        *value *= value_scale;
    }
    let rounded_inputs = RecurrenceInputValues {
        queries: fp16_rounded_values(&scaled_queries),
        keys: fp16_rounded_values(&exact_inputs.keys),
        values: fp16_rounded_values(&scaled_values),
        log_decays: fp16_rounded_values(&exact_inputs.log_decays),
        update_rates: fp16_rounded_values(&exact_inputs.update_rates),
    };
    let exact_outputs =
        recurrence_from_empty_state(&rounded_inputs, bonsai_reference_shape(TOKEN_COUNT))?;
    Ok(head_grouped_case(
        chunked_gated_delta_graph(chunking)?,
        vec![
            (QUERIES_NAME, rounded_inputs.queries),
            (KEYS_NAME, rounded_inputs.keys),
            (VALUES_NAME, rounded_inputs.values),
            (LOG_DECAYS_NAME, rounded_inputs.log_decays),
            (UPDATE_RATES_NAME, rounded_inputs.update_rates),
            (
                INITIAL_STATE_NAME,
                vec![0.0; heads.value_channels() * heads.key_dimension],
            ),
        ],
        (RECURRENCE_OUTPUTS_NAME, exact_outputs),
    ))
}

/// The DeltaNet mixer's output projection over its real input, written as `form`.
pub(crate) fn output_projection_case(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
    form: ProjectionForm,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let exact_weight = layer.reference_weights().output_projection;
    projection_case(
        &values.rotated_gated,
        layer.weights().mixer.output_projection,
        exact_weight,
        form,
    )
}

/// The MLP's down projection over its real input, written as `form`.
pub(crate) fn down_projection_case(
    values: &BonsaiLayerValues,
    layer: &BonsaiDeltaNetLayer,
    form: ProjectionForm,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let exact_weight = layer.reference_weights().down;
    projection_case(
        &values.rotated_intermediate,
        layer.weights().mlp.down,
        exact_weight,
        form,
    )
}
