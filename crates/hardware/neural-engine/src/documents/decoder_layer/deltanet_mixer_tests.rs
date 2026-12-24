use super::{DeltaNetMixerState, VALUE_GAIN, deltanet_mixer, gated_head_norm, recurrence_gain};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::test_layer_weights::{
    HIDDEN, TINY_MIXER_SHAPE, TinyLayer, tiny_layer_shape,
};
use crate::documents::gated_delta_layout::GatedDeltaHeads;
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

fn empty_state(graph: &mut MilGraph) -> DeltaNetMixerState {
    DeltaNetMixerState {
        convolution_window: graph.input(GraphFeature::new("window", 12, 1).expect("feature")),
        recurrent_state: graph.input(GraphFeature::new("recurrent_state", 4, 4).expect("feature")),
    }
}

#[test]
fn should_hand_on_the_window_the_next_program_reads() {
    let tiny_layer = TinyLayer::new();
    let mut graph = MilGraph::new();
    let normalized = graph.input(GraphFeature::new("normalized", HIDDEN, 4).expect("feature"));
    let state = empty_state(&mut graph);

    let mixer_outputs = deltanet_mixer(
        &mut graph,
        &normalized,
        &state,
        &tiny_layer.weights().mixer,
        (tiny_layer_shape(4), TINY_MIXER_SHAPE),
    )
    .expect("the mixer builds");

    assert_eq!(mixer_outputs.mixed.dimensions(), [1, HIDDEN, 1, 4]);
    assert_eq!(
        mixer_outputs.next_convolution_window.dimensions(),
        [1, 12, 1, 1]
    );
    assert_eq!(mixer_outputs.recurrence_outputs.dimensions(), [1, 4, 1, 4]);
}

#[test]
fn should_refuse_a_decay_rate_per_head_that_is_missing() {
    let mut tiny_layer = TinyLayer::new();
    tiny_layer.head_values.clear();
    let mut graph = MilGraph::new();
    let normalized = graph.input(GraphFeature::new("normalized", HIDDEN, 2).expect("feature"));
    let state = empty_state(&mut graph);

    let refused = deltanet_mixer(
        &mut graph,
        &normalized,
        &state,
        &tiny_layer.weights().mixer,
        (tiny_layer_shape(2), TINY_MIXER_SHAPE),
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength {
            expected: 1,
            actual: 0,
            ..
        })
    ));
}

#[test]
fn should_carry_the_query_and_value_gains_in_the_recurrence_gain() {
    let heads = GatedDeltaHeads {
        head_count: 16,
        key_dimension: 64,
        value_dimension: 128,
    };

    // Unit-length queries are √64 = 8 times the model's.
    assert_eq!(recurrence_gain(heads), 8.0 * VALUE_GAIN);
    assert_eq!(VALUE_GAIN.log2().fract(), 0.0);
}

#[test]
fn should_keep_the_channels_through_the_gated_head_norm() {
    let heads = GatedDeltaHeads {
        head_count: 2,
        key_dimension: 4,
        value_dimension: 4,
    };
    let mut graph = MilGraph::new();
    let recurrence_outputs = graph.input(GraphFeature::new("outputs", 8, 3).expect("feature"));
    let output_gate = graph.input(GraphFeature::new("gate", 8, 3).expect("feature"));

    let gated = gated_head_norm(
        &mut graph,
        &recurrence_outputs,
        &output_gate,
        &[1.0; 4],
        (heads, 1.0e-6),
    )
    .expect("the norm builds");

    assert_eq!(gated.dimensions(), [1, 8, 1, 3]);
}

#[test]
fn should_refuse_a_head_norm_gain_of_the_wrong_length() {
    let heads = GatedDeltaHeads {
        head_count: 2,
        key_dimension: 4,
        value_dimension: 4,
    };
    let mut graph = MilGraph::new();
    let recurrence_outputs = graph.input(GraphFeature::new("outputs", 8, 3).expect("feature"));
    let output_gate = graph.input(GraphFeature::new("gate", 8, 3).expect("feature"));

    let refused = gated_head_norm(
        &mut graph,
        &recurrence_outputs,
        &output_gate,
        &[1.0; 3],
        (heads, 1.0e-6),
    );

    assert!(matches!(
        refused,
        Err(DecoderLayerError::WeightLength { .. })
    ));
}

fn grouped_deltanet_shape(
    value_head_count: usize,
    key_head_count: usize,
) -> crate::documents::decoder_layer::layer_shape::DeltaNetMixerShape {
    crate::documents::decoder_layer::layer_shape::DeltaNetMixerShape {
        heads: GatedDeltaHeads {
            head_count: value_head_count,
            key_dimension: 4,
            value_dimension: 4,
        },
        key_head_count,
        convolution_kernel_width: 2,
        recurrence_chunk_token_count: 2,
    }
}

#[test]
fn should_build_grouped_deltanet_mixer_with_fewer_key_heads_than_value_heads() {
    let grouped_shape = grouped_deltanet_shape(2, 1);
    assert_eq!(grouped_shape.convolution_key_channels(), 4);
    assert_eq!(grouped_shape.convolution_channels(), 16);
    assert_eq!(grouped_shape.key_head_repeat_factor().unwrap(), 2);

    let mut graph = MilGraph::new();
    let normalized = graph.input(GraphFeature::new("normalized", HIDDEN, 2).expect("feature"));
    let state = DeltaNetMixerState {
        convolution_window: graph.input(GraphFeature::new("window", 16, 1).expect("feature")),
        recurrent_state: graph.input(GraphFeature::new("recurrent_state", 8, 4).expect("feature")),
    };
    let mixer_inputs =
        [crate::documents::decoder_layer::test_layer_weights::ternary_tables(24, HIDDEN)];
    let out_proj = [crate::documents::decoder_layer::test_layer_weights::ternary_tables(HIDDEN, 8)];
    let weights = super::DeltaNetMixerWeights {
        query_key_value_and_gate: &mixer_inputs,
        update_logit_weight: &[0.125; 2 * HIDDEN],
        decay_input_weight: &[0.125; 2 * HIDDEN],
        decay_rate_logarithm: &[0.25; 2],
        decay_interval_bias: &[0.25; 2],
        convolution_weight: &[0.5; 16 * 2],
        head_norm_gain: &[1.0; 4],
        output_projection: &out_proj,
        hidden_signs: &[1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
        value_signs: &[1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
    };

    let outputs = deltanet_mixer(
        &mut graph,
        &normalized,
        &state,
        &weights,
        (tiny_layer_shape(2), grouped_shape),
    )
    .expect("grouped deltanet mixer builds");

    assert_eq!(outputs.mixed.dimensions(), [1, HIDDEN, 1, 2]);
    assert_eq!(outputs.next_convolution_window.dimensions(), [1, 16, 1, 1]);
    assert_eq!(outputs.recurrence_outputs.dimensions(), [1, 8, 1, 2]);
    assert_eq!(outputs.recurrence_inputs.queries.dimensions(), [1, 8, 1, 2]);
    assert_eq!(outputs.recurrence_inputs.keys.dimensions(), [1, 8, 1, 2]);
}

#[test]
fn should_refuse_uneven_or_zero_deltanet_key_head_groups() {
    let uneven_shape = grouped_deltanet_shape(3, 2);
    assert!(matches!(
        uneven_shape.key_head_repeat_factor(),
        Err(DecoderLayerError::UnevenDeltaNetKeyGroups {
            value_head_count: 3,
            key_head_count: 2
        })
    ));

    let zero_key_heads = grouped_deltanet_shape(3, 0);
    assert!(matches!(
        zero_key_heads.key_head_repeat_factor(),
        Err(DecoderLayerError::UnevenDeltaNetKeyGroups {
            key_head_count: 0,
            ..
        })
    ));
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_repeat_interleave_grouped_deltanet_queries_and_keys_on_coreml() {
    let grouped_shape = grouped_deltanet_shape(4, 2);
    let mut graph = MilGraph::new();
    let input = graph.input(GraphFeature::new("k_in", 8, 2).expect("feature"));
    let expanded = super::normalized_and_expanded_key_heads(
        &mut graph,
        &input,
        grouped_shape,
        2,
        (0.5, 1.0e-6),
    )
    .expect("expanded heads build");
    graph.output("k_out", &expanded).expect("output");
    let dir = tempfile::tempdir().expect("tempdir");
    let (interface, contents) = graph.finish().expect("finish");
    let pkg =
        crate::documents::package_layout::write_named_ml_package(dir.path(), "gdn_rep", &contents)
            .expect("pkg");
    let mut program = crate::core_ml::CoreMlGraphProgram::load(
        &pkg,
        interface,
        crate::core_ml::CoreMlComputeUnits::CpuOnly,
    )
    .expect("load");
    // Two distinct key heads (head 0: [1,2,3,4], head 1: [-2,1,-1,3]) across 2 tokens.
    let raw: Vec<f32> = vec![
        1.0, 0.5, 2.0, -1.0, 3.0, 1.5, 4.0, -0.5, // key head 0 (4 dims × 2 tokens)
        -2.0, 3.0, 1.0, 0.25, -1.0, -2.0, 3.0, 1.0, // key head 1 (4 dims × 2 tokens)
    ];
    program
        .write_input(
            "k_in",
            &crate::weights::half_precision::f32_slice_to_f16_bits(&raw),
        )
        .expect("write");
    program.predict().expect("predict");
    let mut out_fp16 = vec![0_u16; 16 * 2];
    program.read_output("k_out", &mut out_fp16).expect("read");
    let out = crate::weights::half_precision::f16_bits_slice_to_f32(&out_fp16);
    // Repeat-interleave: value head 0 == value head 1 (from key head 0),
    // and value head 2 == value head 3 (from key head 1), while head 0 != head 2.
    assert_eq!(&out[0..8], &out[8..16]);
    assert_eq!(&out[16..24], &out[24..32]);
    assert_ne!(&out[0..8], &out[16..24]);
}
