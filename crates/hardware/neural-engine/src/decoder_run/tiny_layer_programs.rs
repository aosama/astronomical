//! Tiny layer programs compiled by the real Core ML for the CPU, and the
//! residual streams the runners' tests feed them.

use std::path::Path;

use super::layer_program_run::RotaryPositions;
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use crate::documents::decoder_layer::attention_layer::attention_layer_graph;
use crate::documents::decoder_layer::deltanet_layer::{LayerStageOutputs, deltanet_layer_graph};
use crate::documents::decoder_layer::test_layer_weights::{
    HIDDEN, TINY_MIXER_SHAPE, TinyAttentionLayer, TinyLayer, tiny_attention_shape, tiny_layer_shape,
};
use crate::documents::mil_graph::MilGraph;
use crate::documents::package_layout::write_named_ml_package;
use crate::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

pub(crate) const ROTARY: RotaryPositions = RotaryPositions { base: 100.0 };
/// Two fp16 routes to one number, on values near one.
pub(crate) const SAME_RESULT_TOLERANCE: f32 = 2.0e-2;

pub(crate) fn loaded_on_the_cpu(
    graph: MilGraph,
    directory: &Path,
    stem: &str,
) -> CoreMlGraphProgram {
    let (interface, contents) = graph.finish().expect("a complete program");
    let package_path = write_named_ml_package(directory, stem, &contents).expect("written");
    CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)
        .expect("Core ML compiles and loads the program")
}

pub(crate) fn deltanet_program(directory: &Path, token_count: usize) -> CoreMlGraphProgram {
    let tiny_layer = TinyLayer::new();
    let graph = deltanet_layer_graph(
        tiny_layer_shape(token_count),
        TINY_MIXER_SHAPE,
        &tiny_layer.weights(),
        LayerStageOutputs::LayerOnly,
    )
    .expect("the layer builds");
    loaded_on_the_cpu(graph, directory, &format!("deltanet_{token_count}"))
}

pub(crate) fn attention_program(
    directory: &Path,
    token_count: usize,
    slot_count: usize,
) -> CoreMlGraphProgram {
    let tiny_layer = TinyAttentionLayer::new();
    let graph = attention_layer_graph(
        tiny_layer_shape(token_count),
        tiny_attention_shape(slot_count),
        &tiny_layer.weights(),
    )
    .expect("the layer builds");
    loaded_on_the_cpu(
        graph,
        directory,
        &format!("attention_{token_count}_{slot_count}"),
    )
}

/// `[HIDDEN][token_count]` values that differ by channel and by token.
pub(crate) fn residual_stream(token_count: usize) -> Vec<f32> {
    let mut stream_values = Vec::with_capacity(HIDDEN * token_count);
    for channel_index in 0..HIDDEN {
        for token_index in 0..token_count {
            let wave = ((channel_index * 7 + token_index * 3) % 11) as f32;
            stream_values.push(0.25 * wave - 1.25);
        }
    }
    stream_values
}

/// Tokens `first_token..first_token + token_count` of a channel-major stream.
pub(crate) fn token_block(
    stream_values: &[f32],
    stream_token_count: usize,
    first_token: usize,
    token_count: usize,
) -> Vec<u16> {
    let mut block_values = Vec::with_capacity(HIDDEN * token_count);
    for channel_values in stream_values.chunks_exact(stream_token_count) {
        block_values.extend_from_slice(&channel_values[first_token..first_token + token_count]);
    }
    f32_slice_to_f16_bits(&block_values)
}

/// The last token's `[HIDDEN]` column of a channel-major fp16 output, as f32.
pub(crate) fn last_token_column(layer_outputs: &[u16], token_count: usize) -> Vec<f32> {
    f16_bits_slice_to_f32(&crate::decoder_run::decoder_stack::last_token_column(
        layer_outputs,
        token_count,
    ))
}

pub(crate) fn assert_same_column(whole_run: &[f32], split_run: &[f32]) {
    assert_eq!(whole_run.len(), split_run.len());
    for (channel_index, (whole_value, split_value)) in whole_run.iter().zip(split_run).enumerate() {
        assert!(
            (whole_value - split_value).abs() <= SAME_RESULT_TOLERANCE,
            "channel {channel_index}: {whole_value} in one run, {split_value} in several"
        );
    }
}
