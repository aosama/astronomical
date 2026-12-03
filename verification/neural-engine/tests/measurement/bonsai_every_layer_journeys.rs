//! Rung 4 of issue #2900, first half: every one of Ternary-Bonsai-2-2B's 24
//! decoder layers as the programs the whole model runs, each measured alone
//! against today's GPU engine on the coding fixture's first 1,025 tokens.
//!
//! Each layer reads the GPU's own output of the layer before, so no error is
//! carried in from below. Its prompt program reads two blocks of 512 tokens,
//! the second from the state the first left (and, for attention, over the
//! first's keys and values in the context slots); its reply program then
//! reads token 1,025. That is every way the whole model uses a layer.
//!
//! The 24 layers are split over three journeys so each stays a short run.

use std::error::Error;
use std::ops::Range;
use std::path::Path;
use std::time::{Duration, Instant};

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::decoder_run::layer_program_run::run_layer_program;
use neural_engine::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};
use serial_test::serial;

use crate::support::bonsai_gpu_reference::BonsaiGpuReference;
use crate::support::bonsai_layer_journey::{
    MINIMUM_COSINE_SIMILARITY, largest_magnitude, token_block,
};
use crate::support::bonsai_layer_programs::{
    BonsaiLayer, PROMPT_BLOCK_TOKEN_COUNT, ROTARY_POSITIONS, empty_layer_state,
};
use crate::support::graph_probe::time_predictions;
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::ternary_checkpoint::TernaryCheckpoint;

const LOG_LABEL: &str = "bonsai-every-layer";
const PROMPT_BLOCK_COUNT: usize = 2;
const TOKEN_COUNT: usize = PROMPT_BLOCK_COUNT * PROMPT_BLOCK_TOKEN_COUNT + 1;
const EXPECTED_COMPILE_DURATION: Duration = Duration::from_secs(90);

/// What one layer's programs did, for the table.
struct LayerVerdict {
    layer_index: usize,
    kind_name: &'static str,
    placement: String,
    /// Weights the shared lookup tables moved to their nearest neighbour.
    merged_weight_count: usize,
    lowest_cosine: f64,
    non_finite_count: usize,
    largest_input_magnitude: f32,
    prompt_block_milliseconds: f64,
    reply_token_milliseconds: f64,
    load_seconds: f64,
}

#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_match_the_gpu_on_bonsai_layers_0_to_7() -> Result<(), Box<dyn Error>> {
    measure_layers(0..8)
}

#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_match_the_gpu_on_bonsai_layers_8_to_15() -> Result<(), Box<dyn Error>> {
    measure_layers(8..16)
}

#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_match_the_gpu_on_bonsai_layers_16_to_23() -> Result<(), Box<dyn Error>> {
    measure_layers(16..24)
}

fn measure_layers(layer_indices: Range<usize>) -> Result<(), Box<dyn Error>> {
    let started_at = Instant::now();
    let reference = BonsaiGpuReference::load();
    let tokens = reference.fixture_tokens(TOKEN_COUNT);
    let residual_streams = reference.residual_streams(&tokens, layer_indices.end - 1);
    drop(reference);
    eprintln!(
        "[{LOG_LABEL}] GPU reference for layers {layer_indices:?} ready after {:.1} s",
        started_at.elapsed().as_secs_f64()
    );
    let mut checkpoint = TernaryCheckpoint::open();
    let directory = tempfile::tempdir()?;
    let layer_count = layer_indices.len();
    let mut verdicts = Vec::with_capacity(layer_count);
    for (finished_layer_count, layer_index) in layer_indices.enumerate() {
        let verdict = measure_layer(
            &mut checkpoint,
            directory.path(),
            layer_index,
            (
                &residual_streams[layer_index],
                &residual_streams[layer_index + 1],
            ),
        )?;
        print_verdict(&verdict);
        verdicts.push(verdict);
        let elapsed_seconds = started_at.elapsed().as_secs_f64();
        let done_layer_count = finished_layer_count + 1;
        eprintln!(
            "[{LOG_LABEL}] progress: {done_layer_count} of {layer_count} layers ({:.0}%), {elapsed_seconds:.0} s elapsed, about {:.0} s left",
            100.0 * done_layer_count as f64 / layer_count as f64,
            elapsed_seconds / done_layer_count as f64 * (layer_count - done_layer_count) as f64
        );
    }
    for verdict in &verdicts {
        assert!(
            verdict.lowest_cosine >= MINIMUM_COSINE_SIMILARITY && verdict.non_finite_count == 0,
            "layer {} is below the bar: cosine {:.6}, {} non-finite values",
            verdict.layer_index,
            verdict.lowest_cosine,
            verdict.non_finite_count
        );
    }
    Ok(())
}

/// Runs one layer's two prompt blocks and its reply token from the GPU's
/// input, and compares each output with the GPU's.
fn measure_layer(
    checkpoint: &mut TernaryCheckpoint,
    directory: &Path,
    layer_index: usize,
    (layer_input, gpu_layer_output): (&[f32], &[f32]),
) -> Result<LayerVerdict, Box<dyn Error>> {
    let layer = BonsaiLayer::read(checkpoint, layer_index);
    let load_started_at = Instant::now();
    let mut prompt_program = loaded_layer_program(&layer, directory, layer_index, "prompt")?;
    let mut reply_program = loaded_layer_program(&layer, directory, layer_index, "reply")?;
    let load_seconds = load_started_at.elapsed().as_secs_f64();
    let placement = format!(
        "prompt {}; reply {}",
        prompt_program.placement_report()?.summary(),
        reply_program.placement_report()?.summary()
    );
    let mut state = empty_layer_state(layer_index);
    let mut lowest_cosine = f64::INFINITY;
    let mut non_finite_count = 0;
    let mut first_token = 0;
    for block_token_count in [PROMPT_BLOCK_TOKEN_COUNT, PROMPT_BLOCK_TOKEN_COUNT, 1] {
        let program = if block_token_count == 1 {
            &mut reply_program
        } else {
            &mut prompt_program
        };
        let block_input = token_block(layer_input, TOKEN_COUNT, first_token, block_token_count);
        let block_output = run_layer_program(
            program,
            &mut state,
            &f32_slice_to_f16_bits(&block_input),
            ROTARY_POSITIONS,
        )?;
        let comparison = compare_values(
            &token_block(
                gpu_layer_output,
                TOKEN_COUNT,
                first_token,
                block_token_count,
            ),
            &f16_bits_slice_to_f32(&block_output),
        )?;
        lowest_cosine = lowest_cosine.min(comparison.cosine_similarity);
        non_finite_count += comparison.non_finite_candidate_count;
        first_token += block_token_count;
    }
    Ok(LayerVerdict {
        layer_index,
        kind_name: layer.kind_name(),
        merged_weight_count: layer.merged_weight_count(),
        placement,
        lowest_cosine,
        non_finite_count,
        largest_input_magnitude: largest_magnitude(layer_input),
        prompt_block_milliseconds: median_milliseconds(&mut prompt_program)?,
        reply_token_milliseconds: median_milliseconds(&mut reply_program)?,
        load_seconds,
    })
}

fn loaded_layer_program(
    layer: &BonsaiLayer,
    directory: &Path,
    layer_index: usize,
    program_role: &str,
) -> Result<CoreMlGraphProgram, Box<dyn Error>> {
    let token_count = if program_role == "reply" {
        1
    } else {
        PROMPT_BLOCK_TOKEN_COUNT
    };
    loaded_on_the_neural_engine(
        layer.graph(token_count)?,
        directory,
        &format!("bonsai_layer_{layer_index}_{program_role}"),
        LOG_LABEL,
        EXPECTED_COMPILE_DURATION,
    )
}

fn median_milliseconds(program: &mut CoreMlGraphProgram) -> Result<f64, Box<dyn Error>> {
    Ok(time_predictions(program)?.median.as_secs_f64() * 1000.0)
}

fn print_verdict(verdict: &LayerVerdict) {
    eprintln!(
        "[{LOG_LABEL}] verdict layer {} ({}): lowest cosine {:.6} | non-finite {} | merged weights {} | largest |x| in {:.1} | prompt block {:.2} ms, reply token {:.2} ms | both programs loaded in {:.1} s | {}",
        verdict.layer_index,
        verdict.kind_name,
        verdict.lowest_cosine,
        verdict.non_finite_count,
        verdict.merged_weight_count,
        verdict.largest_input_magnitude,
        verdict.prompt_block_milliseconds,
        verdict.reply_token_milliseconds,
        verdict.load_seconds,
        verdict.placement,
    );
}
