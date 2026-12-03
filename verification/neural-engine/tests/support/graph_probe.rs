//! Runs one written graph program on the CPU alone and on the CPU with the
//! Neural Engine, from the same synthetic inputs, and gathers what issue #2900
//! asks of every rung: where each operation was placed, how far the Neural
//! Engine's outputs sit from the CPU's, and how long one prediction takes.
//!
//! The GPU is never allowed, so an operation the Neural Engine refuses falls to
//! the CPU, where the placement report names it, instead of hiding on the GPU.

use std::error::Error;
use std::path::Path;
use std::time::Duration;

use astronomical_neural_engine_research::numerical_comparison::{
    NumericalComparison, compare_values,
};
use astronomical_neural_engine_research::timing_summary::TimingSummary;
use neural_engine::core_ml::{
    CoreMlComputeUnits, CoreMlGraphProgram, GraphLoadPhaseSeconds, GraphPlacementReport,
};
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::graph_interface::GraphInterface;
use neural_engine::weights::half_precision::{f16_bits_slice_to_f32, f32_to_f16_bits};

use super::synthetic_values::next_unit_sample;

const WARM_UP_PREDICTION_COUNT: usize = 3;
const MEASURED_PREDICTION_COUNT: usize = 10;

/// Uniform synthetic values in `[lowest, highest]` for one input.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InputRange {
    pub lowest: f32,
    pub highest: f32,
}

/// How far one output of the Neural Engine run sits from the CPU run's.
pub(crate) struct OutputComparison {
    pub output_name: String,
    pub comparison: NumericalComparison,
}

pub(crate) struct GraphProbeOutcome {
    pub placement: GraphPlacementReport,
    pub output_comparisons: Vec<OutputComparison>,
    pub neural_engine_timing: TimingSummary,
    pub load_phase_seconds: GraphLoadPhaseSeconds,
}

impl GraphProbeOutcome {
    /// The worst output's cosine. A NaN cosine is the lowest of all, so an
    /// output full of non-finite values can never read as a match.
    #[must_use]
    pub fn lowest_cosine(&self) -> f64 {
        let mut lowest_cosine = 1.0_f64;
        for output_comparison in &self.output_comparisons {
            let cosine = output_comparison.comparison.cosine_similarity;
            if cosine.is_nan() {
                return f64::NAN;
            }
            lowest_cosine = lowest_cosine.min(cosine);
        }
        lowest_cosine
    }

    /// Non-finite values across every Neural Engine output.
    #[must_use]
    pub fn non_finite_output_count(&self) -> usize {
        let mut non_finite_output_count = 0;
        for output_comparison in &self.output_comparisons {
            non_finite_output_count += output_comparison.comparison.non_finite_candidate_count;
        }
        non_finite_output_count
    }
}

/// Writes `graph` into `directory`, runs it on both device sets with inputs drawn
/// from `input_ranges` (one per input, in declaration order), and compares.
pub(crate) fn run_graph_probe(
    probe_name: &str,
    graph: MilGraph,
    input_ranges: &[InputRange],
    directory: &Path,
) -> Result<GraphProbeOutcome, Box<dyn Error>> {
    let (interface, contents) = graph.finish()?;
    let package_path = write_named_ml_package(directory, probe_name, &contents)?;
    let input_values = synthetic_inputs(&interface, input_ranges)?;
    let mut cpu_program = CoreMlGraphProgram::load(
        &package_path,
        interface.clone(),
        CoreMlComputeUnits::CpuOnly,
    )?;
    let cpu_outputs = predict_once(&mut cpu_program, &input_values)?;
    let mut neural_engine_program = CoreMlGraphProgram::load(
        &package_path,
        interface.clone(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )?;
    let load_phase_seconds = neural_engine_program.load_phase_seconds();
    let neural_engine_outputs = predict_once(&mut neural_engine_program, &input_values)?;
    let mut output_comparisons = Vec::new();
    for (output_index, output) in interface.outputs().iter().enumerate() {
        output_comparisons.push(OutputComparison {
            output_name: output.name().to_owned(),
            comparison: compare_values(
                &cpu_outputs[output_index],
                &neural_engine_outputs[output_index],
            )?,
        });
    }
    let neural_engine_timing = time_predictions(&mut neural_engine_program)?;
    let placement = neural_engine_program.placement_report()?;
    Ok(GraphProbeOutcome {
        placement,
        output_comparisons,
        neural_engine_timing,
        load_phase_seconds,
    })
}

fn synthetic_inputs(
    interface: &GraphInterface,
    input_ranges: &[InputRange],
) -> Result<Vec<Vec<u16>>, Box<dyn Error>> {
    if input_ranges.len() != interface.inputs().len() {
        return Err(format!(
            "{} input ranges for {} inputs",
            input_ranges.len(),
            interface.inputs().len()
        )
        .into());
    }
    let mut generator_state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut input_values = Vec::new();
    for (input, range) in interface.inputs().iter().zip(input_ranges) {
        let mut fp16_values = Vec::with_capacity(input.element_count());
        for _ in 0..input.element_count() {
            let unit_sample = next_unit_sample(&mut generator_state);
            fp16_values.push(f32_to_f16_bits(
                range.lowest + (range.highest - range.lowest) * unit_sample,
            ));
        }
        input_values.push(fp16_values);
    }
    Ok(input_values)
}

fn predict_once(
    program: &mut CoreMlGraphProgram,
    input_values: &[Vec<u16>],
) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
    let interface = program.interface().clone();
    for (input, fp16_values) in interface.inputs().iter().zip(input_values) {
        program.write_input(input.name(), fp16_values)?;
    }
    program.predict()?;
    let mut output_values = Vec::new();
    for output in interface.outputs() {
        let mut fp16_values = vec![0_u16; output.element_count()];
        program.read_output(output.name(), &mut fp16_values)?;
        output_values.push(f16_bits_slice_to_f32(&fp16_values));
    }
    Ok(output_values)
}

fn time_predictions(program: &mut CoreMlGraphProgram) -> Result<TimingSummary, Box<dyn Error>> {
    for _ in 0..WARM_UP_PREDICTION_COUNT {
        program.predict()?;
    }
    let mut prediction_durations: Vec<Duration> = Vec::with_capacity(MEASURED_PREDICTION_COUNT);
    for _ in 0..MEASURED_PREDICTION_COUNT {
        prediction_durations.push(program.predict()?);
    }
    TimingSummary::from_samples(&prediction_durations).ok_or_else(no_timing_samples)
}

fn no_timing_samples() -> Box<dyn Error> {
    "no timing samples".into()
}

pub(crate) fn print_probe_outcome(probe_name: &str, outcome: &GraphProbeOutcome) {
    eprintln!(
        "[graph-probe] {probe_name}: {} | lowest cosine {:.6} | non-finite {} | median {:.3} ms | compile {:.2} s, load {:.2} s",
        outcome.placement.summary(),
        outcome.lowest_cosine(),
        outcome.non_finite_output_count(),
        outcome.neural_engine_timing.median.as_secs_f64() * 1000.0,
        outcome.load_phase_seconds.compile_seconds,
        outcome.load_phase_seconds.model_load_seconds,
    );
    for operation in outcome.placement.operations_off_neural_engine() {
        eprintln!(
            "[graph-probe] {probe_name}:   off the Neural Engine: {} -> {} on {:?} ({}, {:.1}% of cost)",
            operation.operator_name,
            operation.output_name,
            operation.placement,
            if operation.is_neural_engine_supported {
                "Neural Engine could run it"
            } else {
                "Neural Engine refuses it"
            },
            operation.estimated_cost_share * 100.0
        );
    }
    for OutputComparison {
        output_name,
        comparison,
    } in &outcome.output_comparisons
    {
        eprintln!(
            "[graph-probe] {probe_name}:   {output_name}: cosine {:.6}, max abs {:.4e}, max/rms {:.4e}, non-finite {}",
            comparison.cosine_similarity,
            comparison.maximum_absolute_error,
            comparison.maximum_error_relative_to_reference_rms,
            comparison.non_finite_candidate_count
        );
    }
}
