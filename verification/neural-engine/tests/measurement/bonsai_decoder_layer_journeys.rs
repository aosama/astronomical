//! Rung 3 of issue #2900: one real Ternary-Bonsai-2-2B decoder layer as one
//! Neural Engine program, on the coding fixture's first tokens, against
//! today's GPU engine running the same layer from the same input.
//!
//! The prompt program reads 512 tokens from an empty state; the reply program
//! then writes token 513 from the state and convolution window the prompt
//! program handed on, which is the one-token step fused into a whole layer.
//! Both allow only the CPU and the Neural Engine, so the placement report
//! names anything left off the Neural Engine.

use std::error::Error;
use std::path::Path;
use std::time::{Duration, Instant};

use astronomical_neural_engine_research::deltanet_layer_reference::deltanet_layer_reference;
use astronomical_neural_engine_research::numerical_comparison::{
    NumericalComparison, compare_values,
};
use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::documents::decoder_layer::deltanet_layer::{
    CONVOLUTION_WINDOW_NAME, HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME, LayerStageOutputs,
    NEXT_CONVOLUTION_WINDOW_NAME, deltanet_layer_graph,
};
use neural_engine::documents::gated_delta_layout::{FINAL_STATE_NAME, INITIAL_STATE_NAME};
use neural_engine::weights::half_precision::f32_slice_to_f16_bits;
use serial_test::serial;

use crate::support::bonsai_gpu_reference::BonsaiGpuReference;
use crate::support::bonsai_layer_weights::{
    BonsaiDeltaNetLayer, DELTANET_MIXER_SHAPE, HIDDEN_CHANNELS, bonsai_layer_shape,
    bonsai_reference_shape,
};
use crate::support::gated_delta_cases::{leading_token_block, read_named_output, token_column};
use crate::support::graph_probe::time_predictions;
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::ternary_checkpoint::TernaryCheckpoint;

const LOG_LABEL: &str = "bonsai-layer";
const DELTANET_LAYER_INDEX: usize = 0;
const PROMPT_TOKEN_COUNT: usize = 512;
const EXPECTED_COMPILE_DURATION: Duration = Duration::from_secs(90);
const MINIMUM_COSINE_SIMILARITY: f64 = 0.999;

/// What the prompt program hands the reply program.
struct PromptCarry {
    convolution_window: Vec<f32>,
    recurrent_state: Vec<f32>,
}

#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_run_one_bonsai_deltanet_layer_on_the_neural_engine() -> Result<(), Box<dyn Error>> {
    let started_at = Instant::now();
    let reference = BonsaiGpuReference::load();
    let tokens = reference.fixture_tokens(PROMPT_TOKEN_COUNT + 1);
    let residual_streams = reference.residual_streams(&tokens, DELTANET_LAYER_INDEX);
    drop(reference);
    let (layer_input, gpu_layer_output) = (&residual_streams[0], &residual_streams[1]);
    eprintln!(
        "[{LOG_LABEL}] GPU reference ready after {:.1} s: largest |x| into layer {DELTANET_LAYER_INDEX} {:.1}, out of it {:.1}",
        started_at.elapsed().as_secs_f64(),
        largest_magnitude(layer_input),
        largest_magnitude(gpu_layer_output),
    );
    let mut checkpoint = TernaryCheckpoint::open();
    let layer = BonsaiDeltaNetLayer::read(&mut checkpoint, DELTANET_LAYER_INDEX);
    eprintln!(
        "[{LOG_LABEL}] layer {DELTANET_LAYER_INDEX} weights encoded after {:.1} s; {} weights merged by full lookup tables",
        started_at.elapsed().as_secs_f64(),
        layer.merged_weight_count
    );
    let token_count = PROMPT_TOKEN_COUNT + 1;
    let reference_stages = deltanet_layer_reference(
        bonsai_reference_shape(token_count),
        &layer.reference_weights(),
        layer_input,
    )?;
    print_comparison(
        "GPU against the fp32 reference, 513 tokens",
        &compare_values(&reference_stages.layer_outputs, gpu_layer_output)?,
    );
    let directory = tempfile::tempdir()?;
    let prompt_input = leading_token_block(
        layer_input,
        HIDDEN_CHANNELS,
        token_count,
        PROMPT_TOKEN_COUNT,
    );
    let prompt_reference = leading_token_block(
        gpu_layer_output,
        HIDDEN_CHANNELS,
        token_count,
        PROMPT_TOKEN_COUNT,
    );
    let (prompt_cosine, carry) =
        measure_prompt_program(&layer, directory.path(), &prompt_input, &prompt_reference)?;
    let reply_input = token_column(
        layer_input,
        HIDDEN_CHANNELS,
        token_count,
        PROMPT_TOKEN_COUNT,
    );
    let reply_reference = token_column(
        gpu_layer_output,
        HIDDEN_CHANNELS,
        token_count,
        PROMPT_TOKEN_COUNT,
    );
    let reply_cosine = measure_reply_program(
        &layer,
        directory.path(),
        &reply_input,
        &reply_reference,
        &carry,
    )?;
    eprintln!(
        "[{LOG_LABEL}] verdict: prompt cosine {prompt_cosine:.6}, reply cosine {reply_cosine:.6} (bar {MINIMUM_COSINE_SIMILARITY}); {:.1} s in all",
        started_at.elapsed().as_secs_f64()
    );
    assert!(
        prompt_cosine >= MINIMUM_COSINE_SIMILARITY && reply_cosine >= MINIMUM_COSINE_SIMILARITY
    );
    Ok(())
}

/// Loads, runs and times the 512-token program from an empty state.
fn measure_prompt_program(
    layer: &BonsaiDeltaNetLayer,
    directory: &Path,
    layer_input: &[f32],
    gpu_layer_output: &[f32],
) -> Result<(f64, PromptCarry), Box<dyn Error>> {
    let graph = deltanet_layer_graph(
        bonsai_layer_shape(PROMPT_TOKEN_COUNT),
        DELTANET_MIXER_SHAPE,
        &layer.weights(),
        LayerStageOutputs::LayerOnly,
    )?;
    let mut program = loaded_on_the_neural_engine(
        graph,
        directory,
        "bonsai_deltanet_layer_prompt",
        LOG_LABEL,
        EXPECTED_COMPILE_DURATION,
    )?;
    let heads = DELTANET_MIXER_SHAPE.heads;
    let empty_carry = PromptCarry {
        convolution_window: vec![
            0.0;
            DELTANET_MIXER_SHAPE.convolution_channels()
                * DELTANET_MIXER_SHAPE.convolution_window_width()
        ],
        recurrent_state: vec![0.0; heads.value_channels() * heads.key_dimension],
    };
    let comparison = run_layer(&mut program, layer_input, &empty_carry, gpu_layer_output)?;
    print_comparison("prompt, 512 tokens", &comparison);
    print_timing(&mut program, "prompt, 512 tokens", PROMPT_TOKEN_COUNT)?;
    let carry = PromptCarry {
        convolution_window: read_named_output(&mut program, NEXT_CONVOLUTION_WINDOW_NAME)?,
        recurrent_state: read_named_output(&mut program, FINAL_STATE_NAME)?,
    };
    Ok((comparison.cosine_similarity, carry))
}

/// Loads, runs and times the one-token program continuing the prompt.
fn measure_reply_program(
    layer: &BonsaiDeltaNetLayer,
    directory: &Path,
    layer_input: &[f32],
    gpu_layer_output: &[f32],
    carry: &PromptCarry,
) -> Result<f64, Box<dyn Error>> {
    let graph = deltanet_layer_graph(
        bonsai_layer_shape(1),
        DELTANET_MIXER_SHAPE,
        &layer.weights(),
        LayerStageOutputs::LayerOnly,
    )?;
    let mut program = loaded_on_the_neural_engine(
        graph,
        directory,
        "bonsai_deltanet_layer_reply",
        LOG_LABEL,
        EXPECTED_COMPILE_DURATION,
    )?;
    let comparison = run_layer(&mut program, layer_input, carry, gpu_layer_output)?;
    print_comparison("reply token 513", &comparison);
    print_timing(&mut program, "reply token 513", 1)?;
    Ok(comparison.cosine_similarity)
}

/// One prediction from `carry`, compared with the GPU's layer output.
fn run_layer(
    program: &mut CoreMlGraphProgram,
    layer_input: &[f32],
    carry: &PromptCarry,
    gpu_layer_output: &[f32],
) -> Result<NumericalComparison, Box<dyn Error>> {
    program.write_input(HIDDEN_STATES_NAME, &f32_slice_to_f16_bits(layer_input))?;
    program.write_input(
        CONVOLUTION_WINDOW_NAME,
        &f32_slice_to_f16_bits(&carry.convolution_window),
    )?;
    program.write_input(
        INITIAL_STATE_NAME,
        &f32_slice_to_f16_bits(&carry.recurrent_state),
    )?;
    program.predict()?;
    let layer_output = read_named_output(program, LAYER_OUTPUTS_NAME)?;
    Ok(compare_values(gpu_layer_output, &layer_output)?)
}

fn print_comparison(case_name: &str, comparison: &NumericalComparison) {
    eprintln!("[{LOG_LABEL}] {case_name}: {comparison}");
}

fn print_timing(
    program: &mut CoreMlGraphProgram,
    case_name: &str,
    token_count: usize,
) -> Result<(), Box<dyn Error>> {
    let timing = time_predictions(program)?;
    eprintln!(
        "[{LOG_LABEL}] {case_name}: median {:.2} ms a run, {:.0} tokens a second for this layer",
        timing.median.as_secs_f64() * 1000.0,
        token_count as f64 / timing.median.as_secs_f64()
    );
    Ok(())
}

fn largest_magnitude(stream_values: &[f32]) -> f32 {
    let mut largest = 0.0_f32;
    for stream_value in stream_values {
        largest = largest.max(stream_value.abs());
    }
    largest
}
