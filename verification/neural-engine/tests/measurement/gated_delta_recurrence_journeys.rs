//! Rung 2 of issue #2900: one Gated DeltaNet recurrence at Ternary-Bonsai-2-2B's
//! shapes (16 heads, keys and values of 128, chunks of 64 tokens), on the Neural
//! Engine, from synthetic inputs, against the exact fp32 recurrence.
//!
//! Every program allows only the CPU and the Neural Engine, so the placement
//! report names anything the Neural Engine refuses instead of hiding it on the
//! GPU. The cases are the ones the chunked form could get wrong: a nonzero
//! starting state, repeated keys at `β ≈ 1`, complete decays inside and at the
//! edges of chunks, no update at all, and 2,048 tokens of accumulated drift.

use std::error::Error;
use std::path::Path;
use std::time::{Duration, Instant};

use astronomical_neural_engine_research::gated_delta_reference::{
    GatedDeltaShape, gated_delta_reference,
};
use astronomical_neural_engine_research::numerical_comparison::compare_values;
use astronomical_neural_engine_research::timing_summary::TimingSummary;
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use neural_engine::documents::{
    gated_delta_chunked::chunked_gated_delta_graph,
    gated_delta_layout::{GatedDeltaChunking, GatedDeltaHeads},
    gated_delta_step::single_token_gated_delta_graph,
    mil_graph::MilGraph,
    package_layout::write_named_ml_package,
};
use neural_engine::graph_interface::GraphFeature;
use neural_engine::weights::half_precision::f16_bits_to_f32;
use serial_test::serial;

use crate::support::gated_delta_cases::{
    GatedDeltaCaseValues, MODEL_LIKE_RANGES, RecurrenceComparison, compare_program_with_reference,
    run_program, single_token_case, synthetic_case, with_repeated_keys, with_resets,
};
use crate::support::progress_ticker::ProgressTicker;

const BONSAI_2B_DELTANET_HEADS: GatedDeltaHeads = GatedDeltaHeads {
    head_count: 16,
    key_dimension: 128,
    value_dimension: 128,
};
const CHUNK_TOKEN_COUNT: usize = 64;
const SHORT_PROMPT_CHUNK_COUNT: usize = 8;
const LONG_PROMPT_CHUNK_COUNT: usize = 32;
const CHAINED_REPLY_TOKEN_COUNT: usize = 64;
const MEASURED_PREDICTION_COUNT: usize = 10;
const EXPECTED_COMPILE_DURATION: Duration = Duration::from_secs(60);

/// One part of the journey: it measures and returns its lowest cosine.
type MeasuredPart = fn(&Path) -> Result<f64, Box<dyn Error>>;

fn reference_shape(token_count: usize) -> GatedDeltaShape {
    GatedDeltaShape {
        head_count: BONSAI_2B_DELTANET_HEADS.head_count,
        key_dimension: BONSAI_2B_DELTANET_HEADS.key_dimension,
        value_dimension: BONSAI_2B_DELTANET_HEADS.value_dimension,
        token_count,
    }
}

/// Writes, compiles and loads `graph` for the CPU and the Neural Engine, and
/// reports its placement and load phases.
fn loaded_on_the_neural_engine(
    graph: MilGraph,
    directory: &Path,
    program_name: &str,
) -> Result<CoreMlGraphProgram, Box<dyn Error>> {
    let operation_count = graph.operation_count();
    let (interface, contents) = graph.finish()?;
    let package_path = write_named_ml_package(directory, program_name, &contents)?;
    let ticker = ProgressTicker::start(
        &format!("compiling and loading {program_name}"),
        EXPECTED_COMPILE_DURATION,
    );
    let mut program = CoreMlGraphProgram::load(
        &package_path,
        interface,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )?;
    drop(ticker);
    let load_phases = program.load_phase_seconds();
    let placement = program.placement_report()?;
    eprintln!(
        "[gated-delta] {program_name}: {operation_count} written operations; {} | compile {:.2} s, load {:.2} s",
        placement.summary(),
        load_phases.compile_seconds,
        load_phases.model_load_seconds,
    );
    for operation in placement.operations_off_neural_engine() {
        eprintln!(
            "[gated-delta] {program_name}:   off the Neural Engine: {} -> {} on {:?} (Neural Engine {}, {:.1}% of cost)",
            operation.operator_name,
            operation.output_name,
            operation.placement,
            if operation.is_neural_engine_supported {
                "could run it"
            } else {
                "refuses it"
            },
            operation.estimated_cost_share * 100.0
        );
    }
    if placement.has_operation_on_gpu() {
        return Err(format!("{program_name} has an operation on the GPU").into());
    }
    Ok(program)
}

fn print_comparison(case_name: &str, comparison: &RecurrenceComparison) {
    for (part_name, part) in [
        ("outputs", &comparison.outputs),
        ("final state", &comparison.final_state),
    ] {
        eprintln!(
            "[gated-delta] {case_name}: {part_name} cosine {:.6}, max abs {:.3e}, max/rms {:.3e}, non-finite {}",
            part.cosine_similarity,
            part.maximum_absolute_error,
            part.maximum_error_relative_to_reference_rms,
            part.non_finite_candidate_count
        );
    }
}

fn median_prediction(program: &mut CoreMlGraphProgram) -> Result<Duration, Box<dyn Error>> {
    let mut prediction_durations = Vec::with_capacity(MEASURED_PREDICTION_COUNT);
    for _ in 0..MEASURED_PREDICTION_COUNT {
        prediction_durations.push(program.predict()?);
    }
    match TimingSummary::from_samples(&prediction_durations) {
        Some(timing_summary) => Ok(timing_summary.median),
        None => Err("no timing samples".into()),
    }
}

/// The short prompt's cases, each a variation on the model-like inputs.
fn short_prompt_cases(shape: GatedDeltaShape) -> Vec<(&'static str, GatedDeltaCaseValues)> {
    let model_like = synthetic_case(shape, MODEL_LIKE_RANGES, 21);
    let mut from_zero_state = synthetic_case(shape, MODEL_LIKE_RANGES, 22);
    from_zero_state.initial_state.fill(0.0);
    let mut repeated_keys = synthetic_case(shape, MODEL_LIKE_RANGES, 23);
    with_repeated_keys(&mut repeated_keys, shape);
    let mut resets = synthetic_case(shape, MODEL_LIKE_RANGES, 24);
    with_resets(&mut resets, shape, &[0, 31, 63, 64, 200, 511]);
    let mut every_token_resets = synthetic_case(shape, MODEL_LIKE_RANGES, 25);
    every_token_resets.log_decays.fill(-20.0);
    let mut no_update = synthetic_case(shape, MODEL_LIKE_RANGES, 26);
    no_update.update_rates.fill(0.0);
    vec![
        ("model-like inputs from a nonzero state", model_like),
        ("model-like inputs from a zero state", from_zero_state),
        (
            "one repeated key per head, beta 0.999, no decay",
            repeated_keys,
        ),
        ("complete decays at tokens 0, 31, 63, 64, 200, 511", resets),
        ("a complete decay at every token", every_token_resets),
        ("no update (beta 0)", no_update),
    ]
}

fn measure_short_prompt(directory: &Path) -> Result<f64, Box<dyn Error>> {
    let chunking = GatedDeltaChunking::new(
        BONSAI_2B_DELTANET_HEADS,
        CHUNK_TOKEN_COUNT,
        SHORT_PROMPT_CHUNK_COUNT,
    )?;
    let mut program = loaded_on_the_neural_engine(
        chunked_gated_delta_graph(chunking)?,
        directory,
        "chunked_512_tokens",
    )?;
    let shape = reference_shape(chunking.token_count());
    let mut lowest_cosine = 1.0_f64;
    for (case_name, case_values) in short_prompt_cases(shape) {
        let comparison = compare_program_with_reference(&mut program, shape, &case_values)?;
        print_comparison(case_name, &comparison);
        lowest_cosine = lowest_cosine.min(comparison.lowest_cosine());
    }
    let median = median_prediction(&mut program)?;
    eprintln!(
        "[gated-delta] chunked_512_tokens: median {:.3} ms a prediction, {:.0} tokens/s",
        median.as_secs_f64() * 1000.0,
        chunking.token_count() as f64 / median.as_secs_f64()
    );
    Ok(lowest_cosine)
}

fn measure_long_prompt(directory: &Path) -> Result<f64, Box<dyn Error>> {
    let chunking = GatedDeltaChunking::new(
        BONSAI_2B_DELTANET_HEADS,
        CHUNK_TOKEN_COUNT,
        LONG_PROMPT_CHUNK_COUNT,
    )?;
    let mut program = loaded_on_the_neural_engine(
        chunked_gated_delta_graph(chunking)?,
        directory,
        "chunked_2048_tokens",
    )?;
    let shape = reference_shape(chunking.token_count());
    let case_values = synthetic_case(shape, MODEL_LIKE_RANGES, 31);
    let comparison = compare_program_with_reference(&mut program, shape, &case_values)?;
    print_comparison("2,048 model-like tokens (drift)", &comparison);
    let median = median_prediction(&mut program)?;
    eprintln!(
        "[gated-delta] chunked_2048_tokens: median {:.3} ms a prediction, {:.0} tokens/s",
        median.as_secs_f64() * 1000.0,
        chunking.token_count() as f64 / median.as_secs_f64()
    );
    Ok(comparison.lowest_cosine())
}

/// 64 reply tokens through the one-token program, each starting from the fp16
/// state the previous one wrote, against the fp32 recurrence over all 64.
fn measure_chained_reply(directory: &Path) -> Result<f64, Box<dyn Error>> {
    let mut program = loaded_on_the_neural_engine(
        single_token_gated_delta_graph(BONSAI_2B_DELTANET_HEADS)?,
        directory,
        "one_token_step",
    )?;
    let shape = reference_shape(CHAINED_REPLY_TOKEN_COUNT);
    let case_values = synthetic_case(shape, MODEL_LIKE_RANGES, 41);
    let value_channels = BONSAI_2B_DELTANET_HEADS.value_channels();
    let mut chained_outputs = vec![0.0_f32; value_channels * CHAINED_REPLY_TOKEN_COUNT];
    let mut state = case_values.initial_state.clone();
    let mut step_durations = Vec::with_capacity(CHAINED_REPLY_TOKEN_COUNT);
    for token_index in 0..CHAINED_REPLY_TOKEN_COUNT {
        let step_values = single_token_case(&case_values, shape, token_index, &state);
        let step_started_at = Instant::now();
        let (step_outputs, next_state) = run_program(&mut program, &step_values)?;
        step_durations.push(step_started_at.elapsed());
        for (value_channel, output_value) in step_outputs.iter().enumerate() {
            chained_outputs[value_channel * CHAINED_REPLY_TOKEN_COUNT + token_index] =
                *output_value;
        }
        state = next_state;
    }
    let reference = gated_delta_reference(shape, &case_values.as_reference_inputs())?;
    let comparison = RecurrenceComparison {
        outputs: compare_values(&reference.outputs, &chained_outputs)?,
        final_state: compare_values(&reference.final_state, &state)?,
    };
    print_comparison("64 chained reply tokens", &comparison);
    let median = median_prediction(&mut program)?;
    let step_with_copies = match TimingSummary::from_samples(&step_durations) {
        Some(timing_summary) => timing_summary.median,
        None => Duration::ZERO,
    };
    eprintln!(
        "[gated-delta] one_token_step: median {:.3} ms a prediction; {:.3} ms a step with the input and state copies",
        median.as_secs_f64() * 1000.0,
        step_with_copies.as_secs_f64() * 1000.0
    );
    Ok(comparison.lowest_cosine())
}

#[test]
#[serial(neural_engine)]
#[ignore = "compiles three Gated DeltaNet programs at the 2B's shapes for the real Neural Engine; 10 to 25 seconds"]
fn should_measure_the_gated_delta_recurrence_on_the_neural_engine() {
    let program_directory = tempfile::tempdir().expect("a scratch directory");
    let journey_started_at = Instant::now();
    let measured_parts: [(&str, MeasuredPart); 3] = [
        ("short prompt", measure_short_prompt),
        ("long prompt", measure_long_prompt),
        ("chained reply", measure_chained_reply),
    ];
    let mut lowest_cosine = 1.0_f64;
    for (part_index, (part_name, measure_part)) in measured_parts.iter().enumerate() {
        match measure_part(program_directory.path()) {
            Ok(part_lowest_cosine) => lowest_cosine = lowest_cosine.min(part_lowest_cosine),
            Err(part_error) => panic!("{part_name} failed: {part_error}"),
        }
        let finished_count = part_index + 1;
        let elapsed_seconds = journey_started_at.elapsed().as_secs_f64();
        eprintln!(
            "[gated-delta] progress {finished_count}/{} ({:.0}%), {elapsed_seconds:.0} s spent, about {:.0} s left",
            measured_parts.len(),
            finished_count as f64 * 100.0 / measured_parts.len() as f64,
            elapsed_seconds / finished_count as f64
                * (measured_parts.len() - finished_count) as f64
        );
    }
    eprintln!("[gated-delta] lowest cosine across every case: {lowest_cosine:.6}");
    // The rung's bar from #2900; the numbers above are the result either way.
    assert!(lowest_cosine >= 0.999, "lowest cosine {lowest_cosine:.6}");
}

const ACCUMULATION_TERM_COUNT: usize = 2048;
const ACCUMULATION_ROW_COUNT: usize = 256;

/// Sums 2,048 copies of `1 + 2⁻¹⁰` with a matmul. The exact sum is 2,050. An
/// fp16 accumulator stalls at 2,048, because past 1,024 each term rounds to a
/// whole one, and past 2,048 adding one rounds back to the same even value. The
/// program is large enough that Core ML gives it to the Neural Engine.
#[test]
#[serial(neural_engine)]
#[ignore = "compiles one matmul program for the real Neural Engine; seconds"]
fn should_report_the_neural_engine_matmul_accumulation_width() {
    let program_directory = tempfile::tempdir().expect("a scratch directory");
    let mut graph = MilGraph::new();
    let terms = graph.input(
        GraphFeature::new("terms", ACCUMULATION_ROW_COUNT, ACCUMULATION_TERM_COUNT).expect("valid"),
    );
    let term_rows = graph
        .reshape(
            &terms,
            &[1, 1, ACCUMULATION_ROW_COUNT, ACCUMULATION_TERM_COUNT],
        )
        .expect("same element count");
    let fp16_ones = vec![0x3c00_u16; ACCUMULATION_TERM_COUNT * ACCUMULATION_ROW_COUNT];
    let ones = graph
        .fp16_constant(
            &[1, 1, ACCUMULATION_TERM_COUNT, ACCUMULATION_ROW_COUNT],
            &fp16_ones,
        )
        .expect("a full constant");
    let sums = graph
        .matmul(&term_rows, &ones, false, false)
        .expect("inner sizes agree");
    let sums_feature = graph
        .reshape(
            &sums,
            &[1, ACCUMULATION_ROW_COUNT, 1, ACCUMULATION_ROW_COUNT],
        )
        .expect("same element count");
    graph.output("sums", &sums_feature).expect("feature shaped");
    let mut program =
        loaded_on_the_neural_engine(graph, program_directory.path(), "accumulation_width")
            .expect("the program loads without the GPU");
    // 1 + 2⁻¹⁰ is exactly representable in fp16.
    let one_and_a_bit = 0x3c01_u16;
    program
        .write_input(
            "terms",
            &vec![one_and_a_bit; ACCUMULATION_ROW_COUNT * ACCUMULATION_TERM_COUNT],
        )
        .expect("the terms fit");

    program.predict().expect("the prediction runs");

    let mut fp16_sums = vec![0_u16; ACCUMULATION_ROW_COUNT * ACCUMULATION_ROW_COUNT];
    program
        .read_output("sums", &mut fp16_sums)
        .expect("the sums fit");
    let first_sum = f16_bits_to_f32(fp16_sums[0]);
    eprintln!(
        "[gated-delta] 2,048 terms of 1 + 2^-10 sum to {first_sum} (exact 2,050; an fp16 accumulator gives 2,048)"
    );
    assert!(first_sum.is_finite());
}
