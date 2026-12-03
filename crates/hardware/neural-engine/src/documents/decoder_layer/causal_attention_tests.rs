use super::{AttentionContext, AttentionOperands, MASKED_SCORE, attended_values};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::layer_shape::AttentionMixerShape;
use crate::documents::decoder_layer::test_layer_weights::tiny_attention_shape;
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::graph_interface::GraphFeature;
use crate::weights::half_precision::f32_to_f16_bits;

/// Queries, keys and values of the tiny shape over `token_count` tokens.
fn tiny_operands(
    graph: &mut MilGraph,
    mixer_shape: AttentionMixerShape,
    token_count: usize,
) -> (GraphValue, GraphValue, GraphValue) {
    let key_value_channels = mixer_shape.key_value_channels();
    let mut operands = Vec::new();
    for (name, channels) in [
        ("queries", mixer_shape.query_channels()),
        ("keys", key_value_channels),
        ("values", key_value_channels),
    ] {
        operands
            .push(graph.input(GraphFeature::new(name, channels, token_count).expect("feature")));
    }
    let values = operands.pop().expect("values");
    let keys = operands.pop().expect("keys");
    (operands.pop().expect("queries"), keys, values)
}

#[test]
fn should_return_every_query_heads_channels_for_a_prompt() {
    let mixer_shape = tiny_attention_shape(0);
    let mut graph = MilGraph::new();
    let (queries, keys, values) = tiny_operands(&mut graph, mixer_shape, 3);

    let attended = attended_values(
        &mut graph,
        AttentionOperands {
            queries: &queries,
            keys: &keys,
            values: &values,
        },
        None,
        mixer_shape,
    )
    .expect("attention builds");

    assert_eq!(attended.dimensions(), [1, 8, 1, 3]);
}

#[test]
fn should_read_one_reply_token_over_the_context_slots() {
    let mixer_shape = tiny_attention_shape(5);
    let mut graph = MilGraph::new();
    let (queries, keys, values) = tiny_operands(&mut graph, mixer_shape, 1);
    let context = AttentionContext::inputs(&mut graph, mixer_shape)
        .expect("the inputs declare")
        .expect("a context");
    let operation_count_before = graph.operation_count();

    let attended = attended_values(
        &mut graph,
        AttentionOperands {
            queries: &queries,
            keys: &keys,
            values: &values,
        },
        Some(&context),
        mixer_shape,
    )
    .expect("attention builds");

    assert_eq!(attended.dimensions(), [1, 8, 1, 1]);
    assert!(graph.operation_count() > operation_count_before);
}

#[test]
fn should_refuse_query_heads_that_do_not_split_over_the_key_value_heads() {
    let mixer_shape = AttentionMixerShape {
        query_head_count: 3,
        key_value_head_count: 2,
        ..tiny_attention_shape(0)
    };
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 12, 2).expect("feature"));

    let refused = attended_values(
        &mut graph,
        AttentionOperands {
            queries: &x,
            keys: &x,
            values: &x,
        },
        None,
        mixer_shape,
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::UnevenQueryGroups {
            query_head_count: 3,
            key_value_head_count: 2,
        })
    ));
}

#[test]
fn should_refuse_no_key_value_heads() {
    let mixer_shape = AttentionMixerShape {
        key_value_head_count: 0,
        ..tiny_attention_shape(0)
    };
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", 8, 2).expect("feature"));

    let refused = attended_values(
        &mut graph,
        AttentionOperands {
            queries: &x,
            keys: &x,
            values: &x,
        },
        None,
        mixer_shape,
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::UnevenQueryGroups { .. })
    ));
}

#[test]
fn should_mask_with_a_score_fp16_holds_and_softmax_ignores() {
    let fp16_bits = f32_to_f16_bits(MASKED_SCORE);

    // Finite in fp16 (the exponent bits are not all ones) and far below a real score.
    assert_ne!(fp16_bits & 0x7c00, 0x7c00);
    assert!(MASKED_SCORE.exp() == 0.0);
}

#[test]
fn should_declare_no_context_inputs_for_a_program_without_slots() {
    let mut graph = MilGraph::new();

    let context =
        AttentionContext::inputs(&mut graph, tiny_attention_shape(0)).expect("nothing to declare");

    assert!(context.is_none());
}

#[test]
fn should_declare_one_mask_value_a_context_slot() {
    let mut graph = MilGraph::new();

    let context = AttentionContext::inputs(&mut graph, tiny_attention_shape(5))
        .expect("the inputs declare")
        .expect("a context");

    assert_eq!(context.keys.dimensions(), [1, 4, 1, 5]);
    assert_eq!(context.values.dimensions(), [1, 4, 1, 5]);
    assert_eq!(context.mask.dimensions(), [1, 5, 1, 1]);
}
