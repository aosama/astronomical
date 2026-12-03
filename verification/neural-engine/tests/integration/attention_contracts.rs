//! The causal attention and rotary position programs of a full-attention
//! layer (issue #2900), compiled by the real Core ML and run on the CPU at
//! small shapes, against the exact fp32 reference. The CPU keeps the contract
//! independent of the Neural Engine, so it holds on any Mac; the Bonsai
//! attention journeys check the Neural Engine at the 2B's shapes.

use astronomical_neural_engine_research::attention_layer_reference::{
    AttentionLayerReferenceShape, causal_attention, rotary_applied as exact_rotary_applied,
};
use astronomical_neural_engine_research::numerical_comparison::compare_values;
use neural_engine::documents::decoder_layer::causal_attention::{
    AttentionContext, AttentionOperands, CONTEXT_KEYS_NAME, CONTEXT_MASK_NAME, CONTEXT_VALUES_NAME,
    MASKED_SCORE, attended_values,
};
use neural_engine::documents::decoder_layer::layer_shape::AttentionMixerShape;
use neural_engine::documents::decoder_layer::rotary_position::{rotary_applied, rotary_tables};
use neural_engine::documents::mil_graph::{GraphValue, MilGraph};
use neural_engine::graph_interface::GraphFeature;
use neural_engine::weights::half_precision::{
    f16_bits_slice_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits,
};
use test_harness::{PlatformRequirement, skip_without};

use crate::support::gated_delta_cases::read_named_output;
use crate::support::graph_program_loading::loaded_on_the_cpu;
use crate::support::synthetic_values::synthetic_fp16_values;

// fp16 inputs against an fp32 reference: the rung's bar from #2900.
const MINIMUM_COSINE: f64 = 0.9999;
const ROTARY_BASE: f32 = 10_000.0;
const QUERIES_NAME: &str = "queries";
const KEYS_NAME: &str = "keys";
const VALUES_NAME: &str = "values";
const ATTENDED_NAME: &str = "attended";

/// Four query heads of 8 over two key-value heads, 4 dimensions turning.
fn small_mixer_shape(context_token_count: usize) -> AttentionMixerShape {
    AttentionMixerShape {
        query_head_count: 4,
        key_value_head_count: 2,
        head_dimension: 8,
        rotary_dimension: 4,
        context_token_count,
    }
}

fn reference_shape(token_count: usize) -> AttentionLayerReferenceShape {
    let mixer_shape = small_mixer_shape(0);
    AttentionLayerReferenceShape {
        hidden_channels: 32,
        intermediate_channels: 32,
        query_head_count: mixer_shape.query_head_count,
        key_value_head_count: mixer_shape.key_value_head_count,
        head_dimension: mixer_shape.head_dimension,
        rotary_dimension: mixer_shape.rotary_dimension,
        rotary_base: ROTARY_BASE,
        rotation_block_size: 32,
        rms_norm_epsilon: 1.0e-6,
        token_count,
    }
}

/// The attention program over `token_count` tokens and the shape's context slots.
fn attention_graph(mixer_shape: AttentionMixerShape, token_count: usize) -> MilGraph {
    let mut graph = MilGraph::new();
    let key_value_channels = mixer_shape.key_value_channels();
    let queries = column_input(
        &mut graph,
        QUERIES_NAME,
        mixer_shape.query_channels(),
        token_count,
    );
    let keys = column_input(&mut graph, KEYS_NAME, key_value_channels, token_count);
    let values = column_input(&mut graph, VALUES_NAME, key_value_channels, token_count);
    let context = AttentionContext::inputs(&mut graph, mixer_shape).expect("the inputs declare");
    let operands = AttentionOperands {
        queries: &queries,
        keys: &keys,
        values: &values,
    };
    let attended = attended_values(&mut graph, operands, context.as_ref(), mixer_shape)
        .expect("attention builds");
    graph.output(ATTENDED_NAME, &attended).expect("output");
    graph
}

fn column_input(
    graph: &mut MilGraph,
    name: &str,
    channels: usize,
    token_count: usize,
) -> GraphValue {
    graph.input(GraphFeature::new(name, channels, token_count).expect("feature"))
}

/// Queries, keys and values of `token_count` tokens, as fp16 bits.
struct AttentionCase {
    queries: Vec<u16>,
    keys: Vec<u16>,
    values: Vec<u16>,
}

fn synthetic_case(token_count: usize, seed: u64) -> AttentionCase {
    let mixer_shape = small_mixer_shape(0);
    AttentionCase {
        queries: synthetic_fp16_values(mixer_shape.query_channels() * token_count, 2.0, seed),
        keys: synthetic_fp16_values(
            mixer_shape.key_value_channels() * token_count,
            2.0,
            seed + 1,
        ),
        values: synthetic_fp16_values(
            mixer_shape.key_value_channels() * token_count,
            0.5,
            seed + 2,
        ),
    }
}

/// Column `token_index` of channel-major `[channels][token_count]` values.
fn token_column(channel_major: &[u16], token_count: usize, token_index: usize) -> Vec<u16> {
    let mut column = Vec::with_capacity(channel_major.len() / token_count);
    for channel_values in channel_major.chunks_exact(token_count) {
        column.push(channel_values[token_index]);
    }
    column
}

/// The first `kept_token_count` tokens of each channel, then zeros up to `slot_count`.
fn context_slots(
    channel_major: &[u16],
    token_count: usize,
    kept_token_count: usize,
    slot_count: usize,
) -> Vec<u16> {
    let mut slots = Vec::with_capacity(channel_major.len() / token_count * slot_count);
    for channel_values in channel_major.chunks_exact(token_count) {
        slots.extend_from_slice(&channel_values[..kept_token_count]);
        slots.resize(slots.len() + slot_count - kept_token_count, 0);
    }
    slots
}

/// `[slot_count]` mask values: 0 for the first `held_slot_count`, masked after.
fn context_mask(held_slot_count: usize, slot_count: usize) -> Vec<u16> {
    let mut mask = vec![f32_to_f16_bits(0.0); held_slot_count];
    mask.resize(slot_count, f32_to_f16_bits(MASKED_SCORE));
    mask
}

#[test]
fn should_match_the_fp32_attention_over_a_prompt() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_match_the_fp32_attention_over_a_prompt",
    ) {
        return;
    }
    let token_count = 6;
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let graph = attention_graph(small_mixer_shape(0), token_count);
    let mut program = loaded_on_the_cpu(graph, model_directory.path(), "prompt_attention");
    let case = synthetic_case(token_count, 21);
    let exact_attended = causal_attention(
        &f16_bits_slice_to_f32(&case.queries),
        &f16_bits_slice_to_f32(&case.keys),
        &f16_bits_slice_to_f32(&case.values),
        reference_shape(token_count),
    )
    .expect("the reference runs");

    program
        .write_input(QUERIES_NAME, &case.queries)
        .expect("written");
    program.write_input(KEYS_NAME, &case.keys).expect("written");
    program
        .write_input(VALUES_NAME, &case.values)
        .expect("written");
    program.predict().expect("the program runs");
    let attended = read_named_output(&mut program, ATTENDED_NAME).expect("read");

    let comparison = compare_values(&exact_attended, &attended).expect("same length");
    assert!(
        comparison.cosine_similarity >= MINIMUM_COSINE,
        "{comparison}"
    );
    assert_eq!(comparison.non_finite_candidate_count, 0);
}

#[test]
fn should_match_the_fp32_attention_for_a_reply_token_over_partly_empty_slots() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_match_the_fp32_attention_for_a_reply_token_over_partly_empty_slots",
    ) {
        return;
    }
    // Six tokens: five in the context's eight slots, the sixth is the reply.
    let (token_count, slot_count) = (6, 8);
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let graph = attention_graph(small_mixer_shape(slot_count), 1);
    let mut program = loaded_on_the_cpu(graph, model_directory.path(), "reply_attention");
    let case = synthetic_case(token_count, 22);
    let last_token = token_count - 1;
    let reply_queries = token_column(&case.queries, token_count, last_token);
    let exact_attended = causal_attention(
        &f16_bits_slice_to_f32(&reply_queries),
        &f16_bits_slice_to_f32(&case.keys),
        &f16_bits_slice_to_f32(&case.values),
        reference_shape(1),
    )
    .expect("the reference runs");

    program
        .write_input(QUERIES_NAME, &reply_queries)
        .expect("written");
    program
        .write_input(
            KEYS_NAME,
            &token_column(&case.keys, token_count, last_token),
        )
        .expect("written");
    program
        .write_input(
            VALUES_NAME,
            &token_column(&case.values, token_count, last_token),
        )
        .expect("written");
    program
        .write_input(
            CONTEXT_KEYS_NAME,
            &context_slots(&case.keys, token_count, last_token, slot_count),
        )
        .expect("written");
    program
        .write_input(
            CONTEXT_VALUES_NAME,
            &context_slots(&case.values, token_count, last_token, slot_count),
        )
        .expect("written");
    program
        .write_input(CONTEXT_MASK_NAME, &context_mask(last_token, slot_count))
        .expect("written");
    program.predict().expect("the program runs");
    let attended = read_named_output(&mut program, ATTENDED_NAME).expect("read");

    let comparison = compare_values(&exact_attended, &attended).expect("same length");
    assert!(
        comparison.cosine_similarity >= MINIMUM_COSINE,
        "{comparison}"
    );
    assert_eq!(comparison.non_finite_candidate_count, 0);
}

#[test]
fn should_return_the_tokens_own_values_when_every_slot_is_empty() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_return_the_tokens_own_values_when_every_slot_is_empty",
    ) {
        return;
    }
    let slot_count = 4;
    let mixer_shape = small_mixer_shape(slot_count);
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let graph = attention_graph(mixer_shape, 1);
    let mut program = loaded_on_the_cpu(graph, model_directory.path(), "empty_context");
    let case = synthetic_case(1, 23);
    // Slots that hold stale numbers but are masked must not be read.
    let stale_slots = synthetic_fp16_values(mixer_shape.key_value_channels() * slot_count, 3.0, 24);

    program
        .write_input(QUERIES_NAME, &case.queries)
        .expect("written");
    program.write_input(KEYS_NAME, &case.keys).expect("written");
    program
        .write_input(VALUES_NAME, &case.values)
        .expect("written");
    program
        .write_input(CONTEXT_KEYS_NAME, &stale_slots)
        .expect("written");
    program
        .write_input(CONTEXT_VALUES_NAME, &stale_slots)
        .expect("written");
    program
        .write_input(CONTEXT_MASK_NAME, &context_mask(0, slot_count))
        .expect("written");
    program.predict().expect("the program runs");
    let attended = read_named_output(&mut program, ATTENDED_NAME).expect("read");

    // Each query head reads its key-value head's values unchanged.
    let own_values = f16_bits_slice_to_f32(&case.values);
    let head_dimension = mixer_shape.head_dimension;
    for (channel_index, attended_value) in attended.iter().enumerate() {
        let query_head = channel_index / head_dimension;
        let key_value_head = query_head / mixer_shape.queries_per_key_value_head();
        let own_value =
            own_values[key_value_head * head_dimension + channel_index % head_dimension];
        assert!(
            (attended_value - own_value).abs() < 1.0e-3,
            "channel {channel_index}: {attended_value} is not {own_value}"
        );
    }
}

#[test]
fn should_turn_heads_as_the_fp32_rotary_embedding_does_at_a_later_position() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_turn_heads_as_the_fp32_rotary_embedding_does_at_a_later_position",
    ) {
        return;
    }
    let (token_count, first_position) = (5, 37);
    let mixer_shape = small_mixer_shape(0);
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let mut graph = MilGraph::new();
    let heads_input = graph.input(
        GraphFeature::new("heads", mixer_shape.query_channels(), token_count).expect("feature"),
    );
    let pair_count = mixer_shape.rotary_pair_count();
    let cosines =
        graph.input(GraphFeature::new("cosines", pair_count, token_count).expect("feature"));
    let sines = graph.input(GraphFeature::new("sines", pair_count, token_count).expect("feature"));
    let heads = graph
        .reshape(
            &heads_input,
            &[
                1,
                mixer_shape.query_head_count,
                mixer_shape.head_dimension,
                token_count,
            ],
        )
        .expect("reshape");
    let turned = rotary_applied(&mut graph, &heads, &cosines, &sines).expect("the turn builds");
    let turned = graph
        .reshape(&turned, &[1, mixer_shape.query_channels(), 1, token_count])
        .expect("reshape");
    graph.output("turned", &turned).expect("output");
    let mut program = loaded_on_the_cpu(graph, model_directory.path(), "rotary");
    let head_values = synthetic_fp16_values(mixer_shape.query_channels() * token_count, 2.0, 25);
    let tables = rotary_tables(first_position, token_count, pair_count, ROTARY_BASE);
    let exact_turned = exact_rotary_applied(
        &f16_bits_slice_to_f32(&head_values),
        first_position,
        reference_shape(token_count),
    );

    program.write_input("heads", &head_values).expect("written");
    program
        .write_input("cosines", &f32_slice_to_f16_bits(&tables.cosines))
        .expect("written");
    program
        .write_input("sines", &f32_slice_to_f16_bits(&tables.sines))
        .expect("written");
    program.predict().expect("the program runs");
    let turned_values = read_named_output(&mut program, "turned").expect("read");

    let comparison = compare_values(&exact_turned, &turned_values).expect("same length");
    assert!(
        comparison.cosine_similarity >= MINIMUM_COSINE,
        "{comparison}"
    );
    assert!(comparison.maximum_absolute_error < 5.0e-3, "{comparison}");
}
