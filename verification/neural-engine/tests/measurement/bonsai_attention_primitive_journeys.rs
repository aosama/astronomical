//! Rung 3b of issue #2900, one step below the whole layer: every primitive
//! Bonsai 2B's full attention adds to the ones a DeltaNet layer already
//! proved, each as its own Neural Engine program over layer 3's exact values
//! on the coding fixture, and each held to the same bar.

use std::error::Error;
use std::time::Instant;

use astronomical_neural_engine_research::attention_layer_reference::{
    causal_attention, gated_attention as exact_gated_attention,
    rotary_applied as exact_rotary_applied,
};
use astronomical_neural_engine_research::deltanet_layer_reference::per_head_rms_norm;
use neural_engine::documents::decoder_layer::attention_mixer::gated_attention;
use neural_engine::documents::decoder_layer::causal_attention::{
    AttentionContext, AttentionOperands, MASKED_SCORE, attended_values,
};
use neural_engine::documents::decoder_layer::root_mean_square_norm::weighted_root_mean_square_norm;
use neural_engine::documents::decoder_layer::rotary_position::{rotary_applied, rotary_tables};
use neural_engine::documents::decoder_layer::ternary_projection::{
    amplified_lookup_table_projection, lookup_table_projection,
};
use neural_engine::documents::mil_graph::{GraphValue, MilGraph};
use serial_test::serial;

use crate::support::bonsai_attention_layer::{
    ATTENTION_HEAD_DIMENSION, BonsaiAttentionLayer, ROTARY_BASE, bonsai_attention_reference_shape,
    bonsai_attention_shape,
};
use crate::support::bonsai_attention_values::BonsaiAttentionValues;
use crate::support::bonsai_gpu_reference::BonsaiGpuReference;
use crate::support::bonsai_layer_values::fp16_rounded_values;
use crate::support::bonsai_layer_weights::RMS_NORM_EPSILON;
use crate::support::bonsai_primitive_cases::{
    HEAD_CHANNELS, INPUT_NAME, LOG_LABEL, OUTPUT_NAME, TOKEN_COUNT, head_grouped_case,
    projection_case, rotation_case, run_primitive_cases, single_output_case,
};
use crate::support::primitive_case::{ExpectedOutput, PrimitiveCase, primitive_input};
use crate::support::ternary_checkpoint::TernaryCheckpoint;

const ATTENTION_LAYER_INDEX: usize = 3;
const CONTEXT_SLOT_COUNT: usize = 1024;
/// Tokens the context case reads as new; the rest of the fixture's 512 are in the slots.
const NEW_TOKEN_COUNT: usize = 64;
const HEAD_DIMENSION_AXIS: usize = 2;
const QUERIES_NAME: &str = "queries";
const KEYS_NAME: &str = "keys";
const VALUES_NAME: &str = "values";

type AttentionCaseBuilder =
    fn(&BonsaiAttentionValues, &BonsaiAttentionLayer) -> Result<PrimitiveCase, Box<dyn Error>>;

const ATTENTION_PRIMITIVE_CASES: [(&str, AttentionCaseBuilder); 8] = [
    (
        "query_gate_key_value_projection",
        query_gate_key_value_projection,
    ),
    ("query_head_rms_norm", query_head_rms_norm),
    ("query_rotary_turn", query_rotary_turn),
    ("prompt_attention", prompt_attention),
    ("attention_over_context", attention_over_context),
    ("output_gate", output_gate),
    ("attended_rotation", attended_rotation),
    ("attention_output_projection", attention_output_projection),
];

#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_run_each_bonsai_attention_primitive_on_the_neural_engine() -> Result<(), Box<dyn Error>> {
    let started_at = Instant::now();
    let reference = BonsaiGpuReference::load();
    let tokens = reference.fixture_tokens(TOKEN_COUNT);
    let mut residual_streams = reference.residual_streams(&tokens, ATTENTION_LAYER_INDEX - 1);
    drop(reference);
    let hidden_states = residual_streams.swap_remove(ATTENTION_LAYER_INDEX);
    let mut checkpoint = TernaryCheckpoint::open();
    let layer = BonsaiAttentionLayer::read(&mut checkpoint, ATTENTION_LAYER_INDEX);
    let layer_values = BonsaiAttentionValues::exact(
        bonsai_attention_reference_shape(TOKEN_COUNT),
        &layer.reference_weights(),
        &hidden_states,
    )?;
    eprintln!(
        "[{LOG_LABEL}] exact values of layer {ATTENTION_LAYER_INDEX} over {TOKEN_COUNT} fixture tokens ready after {:.1} s",
        started_at.elapsed().as_secs_f64()
    );

    let failed_count = run_primitive_cases(
        &ATTENTION_PRIMITIVE_CASES,
        &layer_values,
        &layer,
        started_at,
    )?;

    assert_eq!(failed_count, 0, "{failed_count} primitives failed");
    Ok(())
}

fn query_gate_key_value_projection(
    values: &BonsaiAttentionValues,
    layer: &BonsaiAttentionLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    projection_case(
        &values.rotated,
        layer.weights().mixer.query_key_value,
        layer.reference_weights().query_key_value,
        lookup_table_projection,
    )
}

/// `[1, channels, 1, tokens]` as `[1, heads, head_dimension, tokens]`.
fn as_heads(
    graph: &mut MilGraph,
    channels: &GraphValue,
    token_count: usize,
) -> Result<GraphValue, Box<dyn Error>> {
    let head_count = channels.dimensions()[1] / ATTENTION_HEAD_DIMENSION;
    Ok(graph.reshape(
        channels,
        &[1, head_count, ATTENTION_HEAD_DIMENSION, token_count],
    )?)
}

/// `[1, heads, head_dimension, tokens]` as the program's `[1, channels, 1, tokens]` output.
fn output_heads(graph: &mut MilGraph, heads: &GraphValue) -> Result<(), Box<dyn Error>> {
    let dimensions = heads.dimensions();
    let channels = graph.reshape(heads, &[1, dimensions[1] * dimensions[2], 1, dimensions[3]])?;
    graph.output(OUTPUT_NAME, &channels)?;
    Ok(())
}

/// The eight query heads' norm over each head's 256 dimensions.
fn query_head_rms_norm(
    values: &BonsaiAttentionValues,
    layer: &BonsaiAttentionLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let shape = bonsai_attention_reference_shape(TOKEN_COUNT);
    let gain = layer.weights().mixer.query_norm_gain;
    let mut graph = MilGraph::new();
    let x = primitive_input(&mut graph, INPUT_NAME, shape.query_channels(), TOKEN_COUNT)?;
    let heads = as_heads(&mut graph, &x, TOKEN_COUNT)?;
    let normalized = weighted_root_mean_square_norm(
        &mut graph,
        &heads,
        HEAD_DIMENSION_AXIS,
        gain,
        RMS_NORM_EPSILON,
    )?;
    output_heads(&mut graph, &normalized)?;
    let rounded_input = fp16_rounded_values(&values.projections.queries);
    let exact_output = per_head_rms_norm(
        &rounded_input,
        gain,
        shape.helper_shape(shape.query_head_count),
    );
    Ok(single_output_case(graph, rounded_input, exact_output))
}

/// The normalized queries turned to positions `0..512`.
fn query_rotary_turn(
    values: &BonsaiAttentionValues,
    _layer: &BonsaiAttentionLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let shape = bonsai_attention_reference_shape(TOKEN_COUNT);
    let pair_count = bonsai_attention_shape(0).rotary_pair_count();
    let mut graph = MilGraph::new();
    let x = primitive_input(&mut graph, INPUT_NAME, shape.query_channels(), TOKEN_COUNT)?;
    let cosines = primitive_input(&mut graph, "cosines", pair_count, TOKEN_COUNT)?;
    let sines = primitive_input(&mut graph, "sines", pair_count, TOKEN_COUNT)?;
    let heads = as_heads(&mut graph, &x, TOKEN_COUNT)?;
    let turned = rotary_applied(&mut graph, &heads, &cosines, &sines)?;
    output_heads(&mut graph, &turned)?;
    let rounded_input = fp16_rounded_values(&values.normalized_queries);
    let tables = rotary_tables(0, TOKEN_COUNT, pair_count, ROTARY_BASE);
    let exact_output = exact_rotary_applied(&rounded_input, 0, shape);
    Ok(head_grouped_case(
        graph,
        vec![
            (INPUT_NAME, rounded_input),
            ("cosines", tables.cosines),
            ("sines", tables.sines),
        ],
        (OUTPUT_NAME, exact_output),
    ))
}

/// Declares the queries, keys and values of `token_count` tokens as heads.
fn attention_inputs(
    graph: &mut MilGraph,
    token_count: usize,
) -> Result<(GraphValue, GraphValue, GraphValue), Box<dyn Error>> {
    let mixer_shape = bonsai_attention_shape(0);
    let key_value_channels = mixer_shape.key_value_channels();
    let queries = primitive_input(
        graph,
        QUERIES_NAME,
        mixer_shape.query_channels(),
        token_count,
    )?;
    let keys = primitive_input(graph, KEYS_NAME, key_value_channels, token_count)?;
    let values = primitive_input(graph, VALUES_NAME, key_value_channels, token_count)?;
    Ok((
        as_heads(graph, &queries, token_count)?,
        as_heads(graph, &keys, token_count)?,
        as_heads(graph, &values, token_count)?,
    ))
}

/// 512 tokens reading each other causally, with no context.
fn prompt_attention(
    values: &BonsaiAttentionValues,
    _layer: &BonsaiAttentionLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let mut graph = MilGraph::new();
    let (queries, keys, value_heads) = attention_inputs(&mut graph, TOKEN_COUNT)?;
    let attended = attended_values(
        &mut graph,
        AttentionOperands {
            queries: &queries,
            keys: &keys,
            values: &value_heads,
        },
        None,
        bonsai_attention_shape(0),
    )?;
    graph.output(OUTPUT_NAME, &attended)?;
    let rounded_queries = fp16_rounded_values(&values.positioned_queries);
    let rounded_keys = fp16_rounded_values(&values.positioned_keys);
    let rounded_values = fp16_rounded_values(&values.projections.values);
    let exact_output = causal_attention(
        &rounded_queries,
        &rounded_keys,
        &rounded_values,
        bonsai_attention_reference_shape(TOKEN_COUNT),
    )?;
    Ok(head_grouped_case(
        graph,
        vec![
            (QUERIES_NAME, rounded_queries),
            (KEYS_NAME, rounded_keys),
            (VALUES_NAME, rounded_values),
        ],
        (OUTPUT_NAME, exact_output),
    ))
}

/// The last 64 fixture tokens over 1,024 context slots, 448 of them holding
/// the tokens before: the context's own arithmetic (its mask, its scores and
/// its share of the attended values) beside the new tokens'.
///
/// One reply token would be the natural case, but alone it is so small a
/// program that Core ML places all of it on the CPU, where fp16 matmuls sum in
/// fp16 and come out 0.5 % off. Inside a whole layer the one-token attention
/// runs on the Neural Engine, which the layer journey measures.
fn attention_over_context(
    values: &BonsaiAttentionValues,
    _layer: &BonsaiAttentionLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let mixer_shape = bonsai_attention_shape(CONTEXT_SLOT_COUNT);
    let key_value_channels = mixer_shape.key_value_channels();
    let held_token_count = TOKEN_COUNT - NEW_TOKEN_COUNT;
    let mut graph = MilGraph::new();
    let (queries, keys, value_heads) = attention_inputs(&mut graph, NEW_TOKEN_COUNT)?;
    let context = AttentionContext {
        keys: primitive_input(
            &mut graph,
            "context_keys",
            key_value_channels,
            CONTEXT_SLOT_COUNT,
        )?,
        values: primitive_input(
            &mut graph,
            "context_values",
            key_value_channels,
            CONTEXT_SLOT_COUNT,
        )?,
        mask: primitive_input(&mut graph, "context_mask", CONTEXT_SLOT_COUNT, 1)?,
        keys_and_values_are_slot_major: false,
    };
    let attended = attended_values(
        &mut graph,
        AttentionOperands {
            queries: &queries,
            keys: &keys,
            values: &value_heads,
        },
        Some(&context),
        mixer_shape,
    )?;
    graph.output(OUTPUT_NAME, &attended)?;
    let rounded_queries = trailing_tokens(&fp16_rounded_values(&values.positioned_queries));
    let rounded_keys = fp16_rounded_values(&values.positioned_keys);
    let rounded_values = fp16_rounded_values(&values.projections.values);
    let exact_output = causal_attention(
        &rounded_queries,
        &rounded_keys,
        &rounded_values,
        bonsai_attention_reference_shape(NEW_TOKEN_COUNT),
    )?;
    let mut mask = vec![0.0; held_token_count];
    mask.resize(CONTEXT_SLOT_COUNT, MASKED_SCORE);
    Ok(PrimitiveCase {
        graph,
        inputs: vec![
            (QUERIES_NAME, rounded_queries),
            (KEYS_NAME, trailing_tokens(&rounded_keys)),
            (VALUES_NAME, trailing_tokens(&rounded_values)),
            ("context_keys", leading_tokens_in_slots(&rounded_keys)),
            ("context_values", leading_tokens_in_slots(&rounded_values)),
            ("context_mask", mask),
        ],
        expected_outputs: vec![ExpectedOutput {
            output_name: OUTPUT_NAME,
            exact_values: exact_output,
            group_channels: HEAD_CHANNELS,
        }],
        token_count: NEW_TOKEN_COUNT,
    })
}

/// The last `NEW_TOKEN_COUNT` of `TOKEN_COUNT` tokens of each channel.
fn trailing_tokens(channel_major: &[f32]) -> Vec<f32> {
    let channel_count = channel_major.len() / TOKEN_COUNT;
    let mut trailing = Vec::with_capacity(channel_count * NEW_TOKEN_COUNT);
    for channel_values in channel_major.as_chunks::<TOKEN_COUNT>().0 {
        trailing.extend_from_slice(&channel_values[TOKEN_COUNT - NEW_TOKEN_COUNT..]);
    }
    trailing
}

/// Each channel's tokens before the new ones, then zeros up to the slots.
fn leading_tokens_in_slots(channel_major: &[f32]) -> Vec<f32> {
    let held_token_count = TOKEN_COUNT - NEW_TOKEN_COUNT;
    let channel_count = channel_major.len() / TOKEN_COUNT;
    let mut slots = Vec::with_capacity(channel_count * CONTEXT_SLOT_COUNT);
    for channel_values in channel_major.as_chunks::<TOKEN_COUNT>().0 {
        slots.extend_from_slice(&channel_values[..held_token_count]);
        slots.resize(slots.len() + CONTEXT_SLOT_COUNT - held_token_count, 0.0);
    }
    slots
}

/// `a · σ(g)`.
fn output_gate(
    values: &BonsaiAttentionValues,
    _layer: &BonsaiAttentionLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    let query_channels = bonsai_attention_shape(0).query_channels();
    let mut graph = MilGraph::new();
    let attended = primitive_input(&mut graph, "attended", query_channels, TOKEN_COUNT)?;
    let gate = primitive_input(&mut graph, "gate", query_channels, TOKEN_COUNT)?;
    let gated = gated_attention(&mut graph, &attended, &gate)?;
    graph.output(OUTPUT_NAME, &gated)?;
    let rounded_attended = fp16_rounded_values(&values.attended);
    let rounded_gate = fp16_rounded_values(&values.projections.output_gate);
    let exact_output = exact_gated_attention(&rounded_attended, &rounded_gate);
    Ok(head_grouped_case(
        graph,
        vec![("attended", rounded_attended), ("gate", rounded_gate)],
        (OUTPUT_NAME, exact_output),
    ))
}

fn attended_rotation(
    values: &BonsaiAttentionValues,
    layer: &BonsaiAttentionLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    rotation_case(&values.gated, layer.weights().mixer.attended_signs)
}

fn attention_output_projection(
    values: &BonsaiAttentionValues,
    layer: &BonsaiAttentionLayer,
) -> Result<PrimitiveCase, Box<dyn Error>> {
    projection_case(
        &values.rotated_gated,
        layer.weights().mixer.output_projection,
        layer.reference_weights().output_projection,
        amplified_lookup_table_projection,
    )
}
