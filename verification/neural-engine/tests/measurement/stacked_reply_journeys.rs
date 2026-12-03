//! Where a Bonsai 2B reply layer spends its time on the Neural Engine.
//! Synthetic weights, the model's shapes. Four layers against one, the four
//! ternary projections against the whole layer, and a lookup-table weight
//! against the same weight stored as dense fp16. A four-over-one ratio near 4
//! means the time is the work inside the layer; a ratio near 1 means the time
//! is launching a prediction.

use std::path::Path;
use std::time::{Duration, Instant};

use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::decoder_run::layer_program_run::RotaryPositions;
use neural_engine::decoder_run::layer_run_state::LayerRunState;
use neural_engine::decoder_run::stacked_layer_run::run_stacked_layers;
use neural_engine::documents::decoder_layer::deltanet_layer::{
    LayerStageOutputs, deltanet_layer_graph_rotating_by_matmul,
    deltanet_layer_graph_rotating_in_stages,
};
use neural_engine::documents::decoder_layer::hadamard_rotation::{
    hadamard_rotated_by_matmul, hadamard_rotated_in_stages,
};
use neural_engine::documents::decoder_layer::stacked_decoder::{
    StackedDecoderLayer, StackedDeltaNetLayer, stacked_decoder_graph,
};
use neural_engine::documents::decoder_layer::ternary_projection::lookup_table_projection;
use neural_engine::documents::mil_graph::{GraphValue, MilGraph};
use neural_engine::graph_interface::GraphFeature;
use neural_engine::weights::half_precision::f32_slice_to_f16_bits;
use neural_engine::weights::shared_lookup_tables::SharedLookupTables;
use serial_test::serial;

use crate::support::bonsai_attention_layer::ROTARY_BASE;
use crate::support::bonsai_layer_weights::{
    DELTANET_MIXER_SHAPE, HIDDEN_CHANNELS, INTERMEDIATE_CHANNELS, ROTATION_BLOCK_SIZE,
    bonsai_layer_shape,
};
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::synthetic_bonsai_layer::{SyntheticBonsaiLayer, unit_signs};

const WARMUP_ROUNDS: usize = 3;
const MEASURED_ROUNDS: usize = 10;
const ROTARY: RotaryPositions = RotaryPositions { base: ROTARY_BASE };
/// Repeated across every input. All zeros would let a sparse fast path hide
/// the matmul, and these stay small enough that the exponent and the MLP
/// remain inside fp16.
const INPUT_PATTERN: [f32; 4] = [0.1, -0.1, 0.25, -0.25];

struct TimedSpread {
    low_ms: f64,
    median_ms: f64,
    high_ms: f64,
}

#[test]
#[serial(neural_engine)]
#[ignore = "loads a one-layer and a four-layer Bonsai-shaped DeltaNet reply program on the Neural Engine"]
fn should_time_stacked_bonsai_reply_layers_against_one_layer_each() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let started_at = Instant::now();
    let weights = SyntheticBonsaiLayer::build();
    let mut one_layer = loaded_deltanet(&weights, 1, true, directory.path());
    let mut four_layers = loaded_deltanet(&weights, 4, true, directory.path());
    let mut without_recurrence_output = loaded_deltanet(&weights, 1, false, directory.path());
    let mut lookup_projection = load_graph(
        lookup_gate_up_graph(&weights),
        "lookup_gate_up",
        directory.path(),
    );
    let mut dense_projection = load_graph(dense_gate_up_graph(), "dense_gate_up", directory.path());
    let mut four_projections = load_graph(
        four_projection_graph(&weights),
        "four_projections",
        directory.path(),
    );
    write_pattern_inputs(&mut one_layer);
    write_pattern_inputs(&mut four_layers);
    write_pattern_inputs(&mut without_recurrence_output);
    write_pattern_inputs(&mut lookup_projection);
    write_pattern_inputs(&mut dense_projection);
    write_pattern_inputs(&mut four_projections);
    report_operator_costs("one_layer", &mut one_layer);
    report_interleaved(
        "one_layer",
        &mut one_layer,
        "four_layers",
        &mut four_layers,
        "four layers over one",
    );
    let (lookup_ms, dense_ms) = report_interleaved(
        "lookup_gate_up",
        &mut lookup_projection,
        "dense_gate_up",
        &mut dense_projection,
        "dense over lookup",
    );
    print_dense_read_rate("lookup_gate_up", lookup_ms);
    print_dense_read_rate("dense_gate_up", dense_ms);
    report_interleaved(
        "one_layer",
        &mut one_layer,
        "four_projections",
        &mut four_projections,
        "four projections over one layer",
    );
    report_interleaved(
        "one_layer",
        &mut one_layer,
        "no_recurrence_output",
        &mut without_recurrence_output,
        "without the recurrence output over with it",
    );
    report_stitch("one_layer", &mut one_layer, &deltanet_states(1));
    report_stitch("four_layers", &mut four_layers, &deltanet_states(4));
    eprintln!(
        "[stacked-reply] packages on disk {:.3} GB, finished in {:.0} s",
        directory_bytes(directory.path()) as f64 / 1_073_741_824.0,
        started_at.elapsed().as_secs_f64()
    );
}

fn loaded_deltanet(
    weights: &SyntheticBonsaiLayer,
    layer_count: usize,
    publish_recurrence_output: bool,
    directory: &Path,
) -> CoreMlGraphProgram {
    let mut layers = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        layers.push(deltanet_spec(weights, publish_recurrence_output));
    }
    let label = if publish_recurrence_output {
        format!("deltanet_{layer_count}")
    } else {
        format!("deltanet_{layer_count}_no_recurrence_output")
    };
    load_stack(&layers, &label, directory)
}

/// One round predicts A then B, the next B then A, so neither program is always last.
fn report_interleaved(
    first_label: &str,
    first: &mut CoreMlGraphProgram,
    second_label: &str,
    second: &mut CoreMlGraphProgram,
    ratio_label: &str,
) -> (f64, f64) {
    let mut first_samples_ms = Vec::with_capacity(MEASURED_ROUNDS);
    let mut second_samples_ms = Vec::with_capacity(MEASURED_ROUNDS);
    for round_index in 0..WARMUP_ROUNDS + MEASURED_ROUNDS {
        if round_index.is_multiple_of(2) {
            record_predict(first, &mut first_samples_ms, round_index);
            record_predict(second, &mut second_samples_ms, round_index);
        } else {
            record_predict(second, &mut second_samples_ms, round_index);
            record_predict(first, &mut first_samples_ms, round_index);
        }
    }
    let first_spread = spread(&mut first_samples_ms);
    let second_spread = spread(&mut second_samples_ms);
    eprintln!(
        "[stacked-reply] interleaved Core ML predict on a non-zero pattern: {first_label} {} , {second_label} {} , {ratio_label} {:.2}×",
        format_spread(&first_spread),
        format_spread(&second_spread),
        second_spread.median_ms / first_spread.median_ms
    );
    (first_spread.median_ms, second_spread.median_ms)
}

fn record_predict(program: &mut CoreMlGraphProgram, samples_ms: &mut Vec<f64>, round_index: usize) {
    let elapsed = program.predict().expect("measured prediction");
    if round_index >= WARMUP_ROUNDS {
        samples_ms.push(elapsed.as_secs_f64() * 1_000.0);
    }
}

fn deltanet_spec(
    weights: &SyntheticBonsaiLayer,
    publish_recurrence_output: bool,
) -> StackedDecoderLayer<'_> {
    StackedDecoderLayer::DeltaNet(StackedDeltaNetLayer {
        mixer_shape: DELTANET_MIXER_SHAPE,
        weights: weights.deltanet_weights(),
        stage_outputs: LayerStageOutputs::LayerOnly,
        publish_recurrence_output,
    })
}

fn deltanet_states(layer_count: usize) -> Vec<LayerRunState> {
    let mut states = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        states.push(LayerRunState::empty_deltanet(DELTANET_MIXER_SHAPE));
    }
    states
}

fn load_stack(
    layers: &[StackedDecoderLayer<'_>],
    label: &str,
    directory: &Path,
) -> CoreMlGraphProgram {
    load_graph(stacked_graph(layers), label, directory)
}

fn load_graph(graph: MilGraph, label: &str, directory: &Path) -> CoreMlGraphProgram {
    loaded_on_the_neural_engine(
        graph,
        directory,
        label,
        "stacked-reply",
        Duration::from_secs(120),
    )
    .expect("the program loads")
}

/// The MLP's gate and up projection, 12,288 by 2,048, one token. The largest
/// single matmul in a Bonsai 2B layer.
fn lookup_gate_up_graph(weights: &SyntheticBonsaiLayer) -> MilGraph {
    let mut graph = MilGraph::new();
    let hidden = hidden_input(&mut graph);
    let projected = lookup_table_projection(
        &mut graph,
        &hidden,
        "gate and up",
        weights.gate_and_up_tables(),
        2 * INTERMEDIATE_CHANNELS,
    )
    .expect("the lookup projection builds");
    graph
        .output("projected", &projected)
        .expect("the projection is an output");
    graph
}

fn dense_gate_up_graph() -> MilGraph {
    let output_channels = 2 * INTERMEDIATE_CHANNELS;
    let mut graph = MilGraph::new();
    let hidden = hidden_input(&mut graph);
    let weight = graph
        .fp16_constant(
            &[output_channels, HIDDEN_CHANNELS],
            &repeated_pattern(
                &f32_slice_to_f16_bits(&INPUT_PATTERN),
                output_channels * HIDDEN_CHANNELS,
            ),
        )
        .expect("the dense weight builds");
    let input_column = graph
        .reshape(&hidden, &[HIDDEN_CHANNELS, 1])
        .expect("the input is a column");
    let product = graph
        .matmul(&weight, &input_column, false, false)
        .expect("the dense matmul builds");
    let projected = graph
        .reshape(&product, &[1, output_channels, 1, 1])
        .expect("the product is a feature");
    graph
        .output("projected", &projected)
        .expect("the projection is an output");
    graph
}

/// The layer's four ternary projections and nothing else, so their time can be
/// set against the whole layer.
fn four_projection_graph(weights: &SyntheticBonsaiLayer) -> MilGraph {
    let mut graph = MilGraph::new();
    let hidden = hidden_input(&mut graph);
    let mixer = DELTANET_MIXER_SHAPE;
    project_output(
        &mut graph,
        &hidden,
        "qkv_and_gate",
        "query key value and gate",
        weights.query_key_value_and_gate_tables(),
        mixer.convolution_channels() + mixer.heads.value_channels(),
    );
    project_output(
        &mut graph,
        &hidden,
        "mixer_output",
        "output projection",
        weights.output_projection_tables(),
        HIDDEN_CHANNELS,
    );
    project_output(
        &mut graph,
        &hidden,
        "gate_and_up",
        "gate and up",
        weights.gate_and_up_tables(),
        2 * INTERMEDIATE_CHANNELS,
    );
    let intermediate = graph.input(
        GraphFeature::new("intermediate", INTERMEDIATE_CHANNELS, 1).expect("a feature name"),
    );
    project_output(
        &mut graph,
        &intermediate,
        "down_projection",
        "down projection",
        weights.down_projection_tables(),
        HIDDEN_CHANNELS,
    );
    graph
}

fn project_output(
    graph: &mut MilGraph,
    source: &GraphValue,
    output_name: &str,
    weight_name: &'static str,
    tables: &[SharedLookupTables],
    output_channels: usize,
) {
    let projected = lookup_table_projection(graph, source, weight_name, tables, output_channels)
        .expect("a projection builds");
    graph
        .output(output_name, &projected)
        .expect("a projection is an output");
}

fn hidden_input(graph: &mut MilGraph) -> GraphValue {
    graph.input(GraphFeature::new("hidden_states", HIDDEN_CHANNELS, 1).expect("a feature name"))
}

fn stacked_graph(layers: &[StackedDecoderLayer<'_>]) -> MilGraph {
    stacked_decoder_graph(bonsai_layer_shape(1), layers).expect("the stacked reply graph builds")
}

/// The stitch writes each layer's state and a zero residual, so its prediction
/// is a different input from the pattern timing above. Both numbers are printed.
fn report_stitch(label: &str, program: &mut CoreMlGraphProgram, states: &[LayerRunState]) {
    let hidden = vec![0_u16; HIDDEN_CHANNELS];
    let mut stitch_samples_ms = Vec::with_capacity(MEASURED_ROUNDS);
    for round_index in 0..WARMUP_ROUNDS + MEASURED_ROUNDS {
        let mut round_states = states.to_vec();
        let started_at = Instant::now();
        run_stacked_layers(program, &mut round_states, &hidden, ROTARY).expect("the stitch runs");
        if round_index >= WARMUP_ROUNDS {
            stitch_samples_ms.push(started_at.elapsed().as_secs_f64() * 1_000.0);
        }
    }
    let mut predict_samples_ms = Vec::with_capacity(MEASURED_ROUNDS);
    for round_index in 0..WARMUP_ROUNDS + MEASURED_ROUNDS {
        record_predict(program, &mut predict_samples_ms, round_index);
    }
    eprintln!(
        "[stacked-reply] {label}: full stitch {} , predict on the stitch's own inputs {}",
        format_spread(&spread(&mut stitch_samples_ms)),
        format_spread(&spread(&mut predict_samples_ms))
    );
}

fn write_pattern_inputs(program: &mut CoreMlGraphProgram) {
    let pattern = f32_slice_to_f16_bits(&INPUT_PATTERN);
    let mut input_sizes = Vec::new();
    for feature in program.interface().inputs() {
        input_sizes.push((feature.name().to_owned(), feature.element_count()));
    }
    for (feature_name, element_count) in input_sizes {
        program
            .write_input(&feature_name, &repeated_pattern(&pattern, element_count))
            .expect("the patterned input fits");
    }
}

fn repeated_pattern(pattern: &[u16], element_count: usize) -> Vec<u16> {
    let mut values = Vec::with_capacity(element_count);
    for element_index in 0..element_count {
        values.push(pattern[element_index % pattern.len()]);
    }
    values
}

fn spread(samples_ms: &mut [f64]) -> TimedSpread {
    samples_ms.sort_by(f64::total_cmp);
    TimedSpread {
        low_ms: samples_ms[0],
        median_ms: samples_ms[samples_ms.len() / 2],
        high_ms: samples_ms[samples_ms.len() - 1],
    }
}

fn format_spread(samples: &TimedSpread) -> String {
    format!(
        "median {:.2} ms (low {:.2}, high {:.2})",
        samples.median_ms, samples.low_ms, samples.high_ms
    )
}

struct OperatorCost {
    operator_name: String,
    operation_count: usize,
    cost_share: f64,
}

fn report_operator_costs(label: &str, program: &mut CoreMlGraphProgram) {
    let placement = program.placement_report().expect("a placement report");
    let mut costs = Vec::new();
    for operation in &placement.operations {
        add_operator_cost(
            &mut costs,
            &operation.operator_name,
            operation.estimated_cost_share,
        );
    }
    costs.sort_by(|left, right| right.cost_share.total_cmp(&left.cost_share));
    eprintln!("[stacked-reply] {label}: estimated cost by operator");
    for operator in costs.iter().take(8) {
        eprintln!(
            "[stacked-reply]   {} count {} share {:.1}%",
            operator.operator_name,
            operator.operation_count,
            operator.cost_share * 100.0
        );
    }
}

fn add_operator_cost(costs: &mut Vec<OperatorCost>, operator_name: &str, cost_share: f64) {
    for operator in costs.iter_mut() {
        if operator.operator_name == operator_name {
            operator.operation_count += 1;
            operator.cost_share += cost_share;
            return;
        }
    }
    costs.push(OperatorCost {
        operator_name: operator_name.to_owned(),
        operation_count: 1,
        cost_share,
    });
}

/// Bytes of the expanded fp16 weight, divided by the prediction time.
fn print_dense_read_rate(label: &str, median_ms: f64) {
    let dense_bytes = (2 * INTERMEDIATE_CHANNELS * HIDDEN_CHANNELS * 2) as f64;
    let gigabytes_per_second = dense_bytes / (median_ms / 1_000.0) / 1_073_741_824.0;
    eprintln!(
        "[stacked-reply] {label}: {gigabytes_per_second:.1} GB/s if it read {:.3} GB of dense fp16 weight once",
        dense_bytes / 1_073_741_824.0
    );
}

fn directory_bytes(path: &Path) -> u64 {
    let mut total_bytes = 0;
    let entries = std::fs::read_dir(path).expect("the package directory lists");
    for entry in entries {
        let entry = entry.expect("a directory entry");
        let file_type = entry.file_type().expect("a file type");
        if file_type.is_dir() {
            total_bytes += directory_bytes(&entry.path());
        } else {
            total_bytes += entry.metadata().expect("file metadata").len();
        }
    }
    total_bytes
}

/// The four rotations one DeltaNet reply layer performs: three of the hidden
/// width and one of the intermediate width.
#[test]
#[serial(neural_engine)]
#[ignore = "times those four Hadamard rotations as a matmul and as add/subtract stages, at 1 token and at 512"]
fn should_time_staged_hadamard_against_the_matmul() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    time_rotations(1, directory.path());
    time_rotations(512, directory.path());
}

fn time_rotations(token_count: usize, directory: &Path) {
    let mut staged = load_graph(
        layer_rotations_graph(true, token_count),
        &format!("staged_{token_count}"),
        directory,
    );
    let mut matmul = load_graph(
        layer_rotations_graph(false, token_count),
        &format!("matmul_{token_count}"),
        directory,
    );
    write_pattern_inputs(&mut staged);
    write_pattern_inputs(&mut matmul);
    report_interleaved(
        &format!("staged_{token_count}"),
        &mut staged,
        &format!("matmul_{token_count}"),
        &mut matmul,
        "matmul over stages",
    );
}

fn layer_rotations_graph(in_stages: bool, token_count: usize) -> MilGraph {
    let mut graph = MilGraph::new();
    write_rotation(
        &mut graph,
        "mixer_input",
        HIDDEN_CHANNELS,
        token_count,
        in_stages,
    );
    write_rotation(
        &mut graph,
        "values",
        HIDDEN_CHANNELS,
        token_count,
        in_stages,
    );
    write_rotation(
        &mut graph,
        "mlp_input",
        HIDDEN_CHANNELS,
        token_count,
        in_stages,
    );
    write_rotation(
        &mut graph,
        "intermediate",
        INTERMEDIATE_CHANNELS,
        token_count,
        in_stages,
    );
    graph
}

fn write_rotation(
    graph: &mut MilGraph,
    feature_name: &str,
    channel_count: usize,
    token_count: usize,
    in_stages: bool,
) {
    let activations = graph.input(
        GraphFeature::new(feature_name, channel_count, token_count).expect("a feature name"),
    );
    let signs = unit_signs(channel_count);
    let rotated = if in_stages {
        hadamard_rotated_in_stages(graph, &activations, &signs, ROTATION_BLOCK_SIZE)
            .expect("the staged rotation builds")
    } else {
        hadamard_rotated_by_matmul(graph, &activations, &signs, ROTATION_BLOCK_SIZE)
            .expect("the matmul rotation builds")
    };
    let output_name = format!("{feature_name}_rotated");
    graph
        .output(&output_name, &rotated)
        .expect("the rotation is an output");
}

/// One whole DeltaNet layer, so the rotation's placement is the one a reply
/// or a prompt block actually gets, not the placement of the rotation alone.
#[test]
#[serial(neural_engine)]
#[ignore = "times one Bonsai-shaped DeltaNet layer with matmul rotations against add/subtract rotations, at 1 token and at 512"]
fn should_time_a_deltanet_layer_with_staged_hadamard_against_the_matmul() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let weights = SyntheticBonsaiLayer::build();
    time_whole_layer(&weights, 1, directory.path());
    time_whole_layer(&weights, 512, directory.path());
}

fn time_whole_layer(weights: &SyntheticBonsaiLayer, token_count: usize, directory: &Path) {
    let mut matmul_layer = load_whole_layer(weights, token_count, false, directory);
    let mut staged_layer = load_whole_layer(weights, token_count, true, directory);
    write_pattern_inputs(&mut matmul_layer);
    write_pattern_inputs(&mut staged_layer);
    report_interleaved(
        &format!("matmul_layer_{token_count}"),
        &mut matmul_layer,
        &format!("staged_layer_{token_count}"),
        &mut staged_layer,
        "stages over matmul",
    );
}

fn load_whole_layer(
    weights: &SyntheticBonsaiLayer,
    token_count: usize,
    staged_hadamard: bool,
    directory: &Path,
) -> CoreMlGraphProgram {
    let shape = bonsai_layer_shape(token_count);
    let layer_weights = weights.deltanet_weights();
    let graph = if staged_hadamard {
        deltanet_layer_graph_rotating_in_stages(
            shape,
            DELTANET_MIXER_SHAPE,
            &layer_weights,
            LayerStageOutputs::LayerOnly,
        )
    } else {
        deltanet_layer_graph_rotating_by_matmul(
            shape,
            DELTANET_MIXER_SHAPE,
            &layer_weights,
            LayerStageOutputs::LayerOnly,
        )
    }
    .expect("the layer builds");
    let label = format!(
        "layer_{token_count}_{}",
        if staged_hadamard { "staged" } else { "matmul" }
    );
    load_graph(graph, &label, directory)
}
