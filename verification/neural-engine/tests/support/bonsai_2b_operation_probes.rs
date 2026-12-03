//! Rung 1 of issue #2900: each kind of operation Ternary-Bonsai-2-2B needs, as
//! its own small program at the model's shapes, so a refusal by the Neural
//! Engine is pinned to one operation before any layer is built.
//!
//! Shapes: hidden 2,048; DeltaNet 16 heads of 128 for keys and values, a
//! 6,144-channel query/key/value block, a kernel-4 causal convolution and a
//! 64-token chunk; attention 8 query heads and 2 key/value heads of 256 over a
//! 2,048-token context; MLP 6,144 wide; Hadamard blocks of 512.

use neural_engine::documents::mil_graph::{GraphValue, MilGraph, MilGraphError};
use neural_engine::documents::mil_graph_operations::{BinaryOperation, Reduction, UnaryOperation};
use neural_engine::documents::rotated_mlp::normalized_hadamard_fp16;
use neural_engine::graph_interface::GraphFeature;
use neural_engine::weights::half_precision::f32_to_f16_bits;
use neural_engine::weights::shared_lookup_tables::SharedLookupTables;

use super::graph_probe::InputRange;
use super::synthetic_values::{next_unit_sample, synthetic_fp16_values};

pub(crate) const HIDDEN_CHANNELS: usize = 2048;
pub(crate) const DELTANET_HEAD_COUNT: usize = 16;
pub(crate) const DELTANET_HEAD_DIMENSION: usize = 128;
pub(crate) const DELTANET_PROJECTION_CHANNELS: usize = 6144;
pub(crate) const CHUNK_TOKEN_COUNT: usize = 64;
pub(crate) const ATTENTION_KEY_VALUE_HEAD_COUNT: usize = 2;
pub(crate) const ATTENTION_HEAD_DIMENSION: usize = 256;
pub(crate) const ATTENTION_QUERIES_PER_KEY_VALUE_HEAD: usize = 4;
pub(crate) const ATTENTION_CONTEXT_TOKEN_COUNT: usize = 2048;
pub(crate) const MLP_INTERMEDIATE_CHANNELS: usize = 6144;
pub(crate) const HADAMARD_BLOCK_SIZE: usize = 512;
pub(crate) const ROWS_PER_LOOKUP_TABLE: usize = 16;
const RMS_NORM_EPSILON: f32 = 1.0e-6;

pub(crate) type ProbeBuilder = fn() -> Result<(MilGraph, Vec<InputRange>), MilGraphError>;

const SIGNED_UNIT: InputRange = InputRange {
    lowest: -1.0,
    highest: 1.0,
};
const SIGNED_SMALL: InputRange = InputRange {
    lowest: -0.25,
    highest: 0.25,
};

/// Every probe, by name, in the order the journey runs them.
pub(crate) const OPERATION_PROBES: [(&str, ProbeBuilder); 15] = [
    ("pointwise_activations", pointwise_activations),
    ("rms_norm_by_reduction", rms_norm_by_reduction),
    ("rms_norm_by_layer_norm", rms_norm_by_layer_norm),
    ("per_head_l2_norm", per_head_l2_norm),
    ("chunk_key_products", chunk_key_products),
    ("attention_over_context", attention_over_context),
    ("chunk_decay_running_sum", chunk_decay_running_sum),
    (
        "chunk_decay_running_sum_by_matmul",
        chunk_decay_running_sum_by_matmul,
    ),
    ("causal_depthwise_convolution", causal_depthwise_convolution),
    ("grouped_hadamard_convolution", grouped_hadamard_convolution),
    (
        "ternary_lookup_table_projection",
        ternary_lookup_table_projection,
    ),
    ("single_token_state_update", single_token_state_update),
    ("ternary_lookup_table_matmul", ternary_lookup_table_matmul),
    ("hadamard_block_matmul", hadamard_block_matmul),
    ("dense_constant_matmul", dense_constant_matmul),
];

fn feature(name: &str, channel_count: usize, width: usize) -> GraphFeature {
    GraphFeature::new(name, channel_count, width).expect("probe features are valid")
}

/// SiLU, sigmoid, softplus and exp: the gates of DeltaNet and the MLP.
fn pointwise_activations() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let x = graph.input(feature(
        "x",
        DELTANET_PROJECTION_CHANNELS,
        CHUNK_TOKEN_COUNT,
    ));
    let silu = graph.unary(UnaryOperation::Silu, &x)?;
    let sigmoid = graph.unary(UnaryOperation::Sigmoid, &x)?;
    let softplus = graph.unary(UnaryOperation::Softplus, &x)?;
    let exponential = graph.unary(UnaryOperation::Exp, &x)?;
    graph.output("silu", &silu)?;
    graph.output("sigmoid", &sigmoid)?;
    graph.output("softplus", &softplus)?;
    graph.output("exponential", &exponential)?;
    Ok((graph, vec![SIGNED_UNIT]))
}

/// `x · rsqrt(mean(x²) + ε) · gain`, reduced over channels.
fn rms_norm_by_reduction() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let x = graph.input(feature("x", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let squared = graph.unary(UnaryOperation::Square, &x)?;
    let mean_square = graph.reduce(Reduction::Mean, &squared, &[1])?;
    let inverse_rms = graph.rsqrt(&mean_square, RMS_NORM_EPSILON)?;
    let normalized = graph.binary(BinaryOperation::Multiply, &x, &inverse_rms)?;
    let gain = channel_gain(&mut graph, HIDDEN_CHANNELS)?;
    let scaled = graph.binary(BinaryOperation::Multiply, &normalized, &gain)?;
    graph.output("normalized", &scaled)?;
    Ok((
        graph,
        vec![InputRange {
            lowest: -4.0,
            highest: 4.0,
        }],
    ))
}

/// Anemll's form: layer norm over `[x, −x]` has mean zero, so it is RMS norm.
fn rms_norm_by_layer_norm() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let x = graph.input(feature("x", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let negated = graph.scale(&x, -1.0)?;
    let mirrored = graph.concat(&[&x, &negated], 1)?;
    let layer_normalized = graph.layer_norm(&mirrored, &[1], RMS_NORM_EPSILON)?;
    let normalized = graph.slice_axis(&layer_normalized, 1, 0, HIDDEN_CHANNELS)?;
    let gain = channel_gain(&mut graph, HIDDEN_CHANNELS)?;
    let scaled = graph.binary(BinaryOperation::Multiply, &normalized, &gain)?;
    graph.output("normalized", &scaled)?;
    Ok((
        graph,
        vec![InputRange {
            lowest: -4.0,
            highest: 4.0,
        }],
    ))
}

fn channel_gain(graph: &mut MilGraph, channel_count: usize) -> Result<GraphValue, MilGraphError> {
    let mut fp16_gain = Vec::with_capacity(channel_count);
    for channel_index in 0..channel_count {
        fp16_gain.push(f32_to_f16_bits(0.5 + (channel_index % 7) as f32 * 0.1));
    }
    graph.fp16_constant(&[1, channel_count, 1, 1], &fp16_gain)
}

/// DeltaNet's query and key normalization: each 128-wide head to unit length.
fn per_head_l2_norm() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let keys = graph.input(feature("keys", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let heads = graph.reshape(
        &keys,
        &[
            1,
            DELTANET_HEAD_COUNT,
            DELTANET_HEAD_DIMENSION,
            CHUNK_TOKEN_COUNT,
        ],
    )?;
    let squared = graph.unary(UnaryOperation::Square, &heads)?;
    let squared_length = graph.reduce(Reduction::Sum, &squared, &[2])?;
    let inverse_length = graph.rsqrt(&squared_length, RMS_NORM_EPSILON)?;
    let unit_heads = graph.binary(BinaryOperation::Multiply, &heads, &inverse_length)?;
    let unit_keys = graph.reshape(&unit_heads, &[1, HIDDEN_CHANNELS, 1, CHUNK_TOKEN_COUNT])?;
    graph.output("unit_keys", &unit_keys)?;
    Ok((graph, vec![SIGNED_UNIT]))
}

/// `KᵀK` and `V (KᵀK)` per head over one chunk, with each token's key and value
/// as a column: the chunked delta rule's products of two activations, which the
/// Neural Engine has no weights for.
fn chunk_key_products() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let keys = graph.input(feature("keys", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let values = graph.input(feature("values", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let head_shape = [
        DELTANET_HEAD_COUNT,
        DELTANET_HEAD_DIMENSION,
        CHUNK_TOKEN_COUNT,
    ];
    let key_heads = graph.reshape(&keys, &head_shape)?;
    let value_heads = graph.reshape(&values, &head_shape)?;
    // [heads, tokens, tokens]
    let key_similarity = graph.matmul(&key_heads, &key_heads, true, false)?;
    // [heads, dimension, tokens] = V · (KᵀK)
    let mixed_values = graph.matmul(&value_heads, &key_similarity, false, false)?;
    let mixed = graph.reshape(&mixed_values, &[1, HIDDEN_CHANNELS, 1, CHUNK_TOKEN_COUNT])?;
    graph.output("mixed_values", &mixed)?;
    Ok((graph, vec![SIGNED_SMALL, SIGNED_SMALL]))
}

/// One query chunk attending to a 2,048-token key/value store, grouped four
/// query heads to each key/value head.
fn attention_over_context() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let query_channels = ATTENTION_KEY_VALUE_HEAD_COUNT
        * ATTENTION_QUERIES_PER_KEY_VALUE_HEAD
        * ATTENTION_HEAD_DIMENSION;
    let key_value_channels = ATTENTION_KEY_VALUE_HEAD_COUNT * ATTENTION_HEAD_DIMENSION;
    let queries = graph.input(feature("queries", query_channels, CHUNK_TOKEN_COUNT));
    let keys = graph.input(feature(
        "keys",
        key_value_channels,
        ATTENTION_CONTEXT_TOKEN_COUNT,
    ));
    let values = graph.input(feature(
        "values",
        key_value_channels,
        ATTENTION_CONTEXT_TOKEN_COUNT,
    ));
    let grouped_queries = grouped_query_heads(&mut graph, &queries)?;
    let store_shape = [
        ATTENTION_KEY_VALUE_HEAD_COUNT,
        ATTENTION_HEAD_DIMENSION,
        ATTENTION_CONTEXT_TOKEN_COUNT,
    ];
    let key_heads = graph.reshape(&keys, &store_shape)?;
    let value_heads = graph.reshape(&values, &store_shape)?;
    // [kv heads, queries · tokens, context]
    let scores = graph.matmul(&grouped_queries, &key_heads, true, false)?;
    let scaled_scores = graph.scale(&scores, 1.0 / (ATTENTION_HEAD_DIMENSION as f32).sqrt())?;
    let weights = graph.softmax(&scaled_scores, -1)?;
    // [kv heads, dimension, queries · tokens]
    let attended = graph.matmul(&value_heads, &weights, false, true)?;
    let attended_output = ungrouped_query_heads(&mut graph, &attended)?;
    graph.output("attended", &attended_output)?;
    Ok((graph, vec![SIGNED_UNIT, SIGNED_UNIT, SIGNED_UNIT]))
}

/// `[1, kv·group·dim, 1, T]` → `[kv, dim, group·T]`, query heads side by side.
fn grouped_query_heads(
    graph: &mut MilGraph,
    queries: &GraphValue,
) -> Result<GraphValue, MilGraphError> {
    let per_head = graph.reshape(
        queries,
        &[
            ATTENTION_KEY_VALUE_HEAD_COUNT,
            ATTENTION_QUERIES_PER_KEY_VALUE_HEAD,
            ATTENTION_HEAD_DIMENSION,
            CHUNK_TOKEN_COUNT,
        ],
    )?;
    let dimension_first = graph.transpose(&per_head, &[0, 2, 1, 3])?;
    graph.reshape(
        &dimension_first,
        &[
            ATTENTION_KEY_VALUE_HEAD_COUNT,
            ATTENTION_HEAD_DIMENSION,
            ATTENTION_QUERIES_PER_KEY_VALUE_HEAD * CHUNK_TOKEN_COUNT,
        ],
    )
}

fn ungrouped_query_heads(
    graph: &mut MilGraph,
    attended: &GraphValue,
) -> Result<GraphValue, MilGraphError> {
    let per_head = graph.reshape(
        attended,
        &[
            ATTENTION_KEY_VALUE_HEAD_COUNT,
            ATTENTION_HEAD_DIMENSION,
            ATTENTION_QUERIES_PER_KEY_VALUE_HEAD,
            CHUNK_TOKEN_COUNT,
        ],
    )?;
    let head_first = graph.transpose(&per_head, &[0, 2, 1, 3])?;
    graph.reshape(
        &head_first,
        &[
            1,
            ATTENTION_KEY_VALUE_HEAD_COUNT
                * ATTENTION_QUERIES_PER_KEY_VALUE_HEAD
                * ATTENTION_HEAD_DIMENSION,
            1,
            CHUNK_TOKEN_COUNT,
        ],
    )
}

/// The running sum of log-decays across a chunk's tokens.
fn chunk_decay_running_sum() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let log_decays = graph.input(feature(
        "log_decays",
        DELTANET_HEAD_COUNT,
        CHUNK_TOKEN_COUNT,
    ));
    let running_sum = graph.cumulative_sum(&log_decays, 3)?;
    graph.output("running_sum", &running_sum)?;
    Ok((
        graph,
        vec![InputRange {
            lowest: -0.2,
            highest: 0.0,
        }],
    ))
}

/// The same running sum as a product with an upper-triangular matrix of ones
/// (ones on and above the diagonal), so column `t` of the product sums tokens
/// `0..=t`, because the Neural Engine refuses `cumsum` (rung 1 of #2900).
fn chunk_decay_running_sum_by_matmul() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let log_decays = graph.input(feature(
        "log_decays",
        DELTANET_HEAD_COUNT,
        CHUNK_TOKEN_COUNT,
    ));
    let mut fp16_ones_on_and_above_diagonal =
        Vec::with_capacity(CHUNK_TOKEN_COUNT * CHUNK_TOKEN_COUNT);
    for source_token in 0..CHUNK_TOKEN_COUNT {
        for summed_token in 0..CHUNK_TOKEN_COUNT {
            let is_included = source_token <= summed_token;
            fp16_ones_on_and_above_diagonal.push(f32_to_f16_bits(if is_included {
                1.0
            } else {
                0.0
            }));
        }
    }
    let prefix_matrix = graph.fp16_constant(
        &[1, 1, CHUNK_TOKEN_COUNT, CHUNK_TOKEN_COUNT],
        &fp16_ones_on_and_above_diagonal,
    )?;
    // [1, heads, 1, tokens] · [1, 1, tokens, tokens]: row t of the result sums tokens 0..=t.
    let running_sum = graph.matmul(&log_decays, &prefix_matrix, false, false)?;
    graph.output("running_sum", &running_sum)?;
    Ok((
        graph,
        vec![InputRange {
            lowest: -0.2,
            highest: 0.0,
        }],
    ))
}

/// DeltaNet's kernel-4 causal convolution over the query/key/value block.
fn causal_depthwise_convolution() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let mixed = graph.input(feature(
        "mixed",
        DELTANET_PROJECTION_CHANNELS,
        CHUNK_TOKEN_COUNT,
    ));
    let kernel = graph.fp16_constant(
        &[DELTANET_PROJECTION_CHANNELS, 1, 1, 4],
        &synthetic_fp16_values(DELTANET_PROJECTION_CHANNELS * 4, 0.5, 11),
    )?;
    let convolved =
        graph.convolution(&mixed, &kernel, [0, 0, 3, 0], DELTANET_PROJECTION_CHANNELS)?;
    let activated = graph.unary(UnaryOperation::Silu, &convolved)?;
    graph.output("convolved", &activated)?;
    Ok((graph, vec![SIGNED_UNIT]))
}

/// Prism's input rotation: a 512-block Hadamard as one grouped 1×1 convolution.
fn grouped_hadamard_convolution() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let x = graph.input(feature("x", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let block_count = HIDDEN_CHANNELS / HADAMARD_BLOCK_SIZE;
    let mut fp16_kernel = Vec::with_capacity(HIDDEN_CHANNELS * HADAMARD_BLOCK_SIZE);
    for _ in 0..block_count {
        fp16_kernel.extend(normalized_hadamard_fp16(HADAMARD_BLOCK_SIZE));
    }
    let kernel =
        graph.fp16_constant(&[HIDDEN_CHANNELS, HADAMARD_BLOCK_SIZE, 1, 1], &fp16_kernel)?;
    let rotated = graph.convolution(&x, &kernel, [0; 4], block_count)?;
    graph.output("rotated", &rotated)?;
    Ok((graph, vec![SIGNED_UNIT]))
}

/// A 2,048 → 6,144 ternary projection decoded from 16-row lookup tables.
fn ternary_lookup_table_projection() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let x = graph.input(feature("x", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let weight = graph.lookup_table_weight(&synthetic_ternary_tables()?)?;
    let projected = graph.convolution(&x, &weight, [0; 4], 1)?;
    graph.output("projected", &projected)?;
    Ok((graph, vec![SIGNED_UNIT]))
}

/// The same projection as a matmul, which sums wider than a convolution
/// (rung 3): the weight decoded as `[6144, 2048]`, the tokens reshaped to
/// `[2048, 64]`.
fn ternary_lookup_table_matmul() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let x = graph.input(feature("x", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let weight_matrix = graph.lookup_table_matrix(&synthetic_ternary_tables()?)?;
    let input_matrix = graph.reshape(&x, &[HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT])?;
    let projected = graph.matmul(&weight_matrix, &input_matrix, false, false)?;
    let projected_feature = graph.reshape(
        &projected,
        &[1, MLP_INTERMEDIATE_CHANNELS, 1, CHUNK_TOKEN_COUNT],
    )?;
    graph.output("projected", &projected_feature)?;
    Ok((graph, vec![SIGNED_UNIT]))
}

/// The Hadamard rotation as one batched matmul of ±1 blocks over `[4, 512, 64]`.
fn hadamard_block_matmul() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let x = graph.input(feature("x", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let block_count = HIDDEN_CHANNELS / HADAMARD_BLOCK_SIZE;
    let mut fp16_blocks = Vec::with_capacity(HIDDEN_CHANNELS * HADAMARD_BLOCK_SIZE);
    for _ in 0..block_count {
        for entry_bits in normalized_hadamard_fp16(HADAMARD_BLOCK_SIZE) {
            // ±1/√512 to ±1: keep the sign bit, set the magnitude to 1.0.
            fp16_blocks.push((entry_bits & 0x8000) | 0x3c00);
        }
    }
    let blocks_weight = graph.fp16_constant(
        &[block_count, HADAMARD_BLOCK_SIZE, HADAMARD_BLOCK_SIZE],
        &fp16_blocks,
    )?;
    let blocks = graph.reshape(&x, &[block_count, HADAMARD_BLOCK_SIZE, CHUNK_TOKEN_COUNT])?;
    let rotated_blocks = graph.matmul(&blocks_weight, &blocks, false, false)?;
    let rotated = graph.reshape(&rotated_blocks, &[1, HIDDEN_CHANNELS, 1, CHUNK_TOKEN_COUNT])?;
    let scaled = graph.scale(&rotated, 1.0 / (HADAMARD_BLOCK_SIZE as f32).sqrt())?;
    graph.output("rotated", &scaled)?;
    Ok((graph, vec![SIGNED_UNIT]))
}

/// DeltaNet's 2,048 → 16 dense gate projection as a matmul.
fn dense_constant_matmul() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let x = graph.input(feature("x", HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT));
    let weight = graph.fp16_constant(
        &[DELTANET_HEAD_COUNT, HIDDEN_CHANNELS],
        &synthetic_fp16_values(DELTANET_HEAD_COUNT * HIDDEN_CHANNELS, 0.1, 0x0de5),
    )?;
    let input_matrix = graph.reshape(&x, &[HIDDEN_CHANNELS, CHUNK_TOKEN_COUNT])?;
    let projected = graph.matmul(&weight, &input_matrix, false, false)?;
    let projected_feature =
        graph.reshape(&projected, &[1, DELTANET_HEAD_COUNT, 1, CHUNK_TOKEN_COUNT])?;
    graph.output("projected", &projected_feature)?;
    Ok((graph, vec![SIGNED_UNIT]))
}

/// A synthetic 6,144 × 2,048 ternary weight as 16-row lookup tables.
fn synthetic_ternary_tables() -> Result<SharedLookupTables, MilGraphError> {
    let mut generator_state = 0x5151_u64;
    let mut fp16_weights = Vec::with_capacity(MLP_INTERMEDIATE_CHANNELS * HIDDEN_CHANNELS);
    for row_index in 0..MLP_INTERMEDIATE_CHANNELS {
        let row_scale = 0.01 + (row_index % 5) as f32 * 0.002;
        for _ in 0..HIDDEN_CHANNELS {
            let ternary_code = (next_unit_sample(&mut generator_state) * 3.0).floor() - 1.0;
            fp16_weights.push(f32_to_f16_bits(row_scale * ternary_code));
        }
    }
    let tables = SharedLookupTables::from_fp16_weights(
        &fp16_weights,
        MLP_INTERMEDIATE_CHANNELS,
        HIDDEN_CHANNELS,
        ROWS_PER_LOOKUP_TABLE,
    )?;
    Ok(tables)
}

/// One reply token's DeltaNet state step: `S += (v − S k) kᵀ` for 16 heads.
fn single_token_state_update() -> Result<(MilGraph, Vec<InputRange>), MilGraphError> {
    let mut graph = MilGraph::new();
    let state = graph.input(feature(
        "recurrent_state",
        DELTANET_HEAD_COUNT * DELTANET_HEAD_DIMENSION,
        DELTANET_HEAD_DIMENSION,
    ));
    let key = graph.input(feature("key", HIDDEN_CHANNELS, 1));
    let value = graph.input(feature("value", HIDDEN_CHANNELS, 1));
    let column_shape = [DELTANET_HEAD_COUNT, DELTANET_HEAD_DIMENSION, 1];
    let state_heads = graph.reshape(
        &state,
        &[
            DELTANET_HEAD_COUNT,
            DELTANET_HEAD_DIMENSION,
            DELTANET_HEAD_DIMENSION,
        ],
    )?;
    let key_column = graph.reshape(&key, &column_shape)?;
    let value_column = graph.reshape(&value, &column_shape)?;
    let recalled = graph.matmul(&state_heads, &key_column, false, false)?;
    let correction = graph.binary(BinaryOperation::Subtract, &value_column, &recalled)?;
    let outer_update = graph.matmul(&correction, &key_column, false, true)?;
    let next_state_heads = graph.binary(BinaryOperation::Add, &state_heads, &outer_update)?;
    let next_state = graph.reshape(
        &next_state_heads,
        &[
            1,
            DELTANET_HEAD_COUNT * DELTANET_HEAD_DIMENSION,
            1,
            DELTANET_HEAD_DIMENSION,
        ],
    )?;
    graph.output("next_state", &next_state)?;
    Ok((graph, vec![SIGNED_SMALL, SIGNED_SMALL, SIGNED_SMALL]))
}
