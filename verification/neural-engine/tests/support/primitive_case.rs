//! One primitive of a decoder layer as its own Neural Engine program (issue
//! #2900, rung 3): the design primitives a layer is assembled from are each
//! proved alone, on real values, before any of them is trusted in a layer.
//!
//! A case names the program's inputs and the exact fp32 result of the same
//! primitive over those inputs as the program reads them (rounded to fp16),
//! so what is measured is the primitive's own arithmetic on the Neural Engine
//! and nothing carried in from the primitive before it.

use std::error::Error;
use std::path::Path;
use std::time::Duration;

use astronomical_neural_engine_research::grouped_error::{
    GroupedRelativeError, channel_group_errors, grouped_relative_error,
};
use neural_engine::documents::mil_graph::{GraphValue, MilGraph};
use neural_engine::graph_interface::GraphFeature;
use neural_engine::weights::half_precision::f32_slice_to_f16_bits;

use neural_engine::core_ml::CoreMlGraphProgram;

use super::gated_delta_cases::read_named_output;
use super::graph_probe::time_predictions;
use super::graph_program_loading::loaded_on_the_neural_engine;

/// Bonsai 2B has 16 DeltaNet heads; wider outputs are not profiled by head.
const MOST_PROFILED_GROUPS: usize = 16;
const EXPECTED_COMPILE_DURATION: Duration = Duration::from_secs(30);

pub(crate) struct ExpectedOutput {
    pub(crate) output_name: &'static str,
    pub(crate) exact_values: Vec<f32>,
    /// Channels of one vector a later normalization would treat as a unit.
    pub(crate) group_channels: usize,
}

pub(crate) struct PrimitiveCase {
    pub(crate) graph: MilGraph,
    /// Each input's name and the fp16-rounded values written to it.
    pub(crate) inputs: Vec<(&'static str, Vec<f32>)>,
    pub(crate) expected_outputs: Vec<ExpectedOutput>,
    pub(crate) token_count: usize,
}

/// What one primitive did alone on the Neural Engine.
pub(crate) struct PrimitiveOutcome {
    pub(crate) primitive_name: &'static str,
    pub(crate) is_wholly_on_neural_engine: bool,
    /// The worst output's errors.
    pub(crate) worst_output: GroupedRelativeError,
    pub(crate) median_milliseconds: f64,
}

/// Declares a `[1, channels, 1, tokens]` input.
pub(crate) fn primitive_input(
    graph: &mut MilGraph,
    input_name: &str,
    channel_count: usize,
    token_count: usize,
) -> Result<GraphValue, Box<dyn Error>> {
    Ok(graph.input(GraphFeature::new(input_name, channel_count, token_count)?))
}

/// Loads the case for the CPU and the Neural Engine, runs it and compares
/// every expected output.
pub(crate) fn run_primitive_case(
    primitive_name: &'static str,
    case: PrimitiveCase,
    directory: &Path,
    log_label: &str,
) -> Result<PrimitiveOutcome, Box<dyn Error>> {
    let PrimitiveCase {
        graph,
        inputs,
        expected_outputs,
        token_count,
    } = case;
    let mut program = loaded_on_the_neural_engine(
        graph,
        directory,
        primitive_name,
        log_label,
        EXPECTED_COMPILE_DURATION,
    )?;
    let is_wholly_on_neural_engine = program
        .placement_report()?
        .operations_off_neural_engine()
        .is_empty();
    for (input_name, rounded_values) in &inputs {
        program.write_input(input_name, &f32_slice_to_f16_bits(rounded_values))?;
    }
    program.predict()?;
    let worst_output = worst_output_error(
        primitive_name,
        (&expected_outputs, token_count),
        &mut program,
        log_label,
    )?;
    let timing = time_predictions(&mut program)?;
    Ok(PrimitiveOutcome {
        primitive_name,
        is_wholly_on_neural_engine,
        worst_output,
        median_milliseconds: timing.median.as_secs_f64() * 1000.0,
    })
}

/// Prints every expected output's errors and returns the worst output's.
fn worst_output_error(
    primitive_name: &str,
    expected_outputs_and_token_count: (&[ExpectedOutput], usize),
    program: &mut CoreMlGraphProgram,
    log_label: &str,
) -> Result<GroupedRelativeError, Box<dyn Error>> {
    let (expected_outputs, token_count) = expected_outputs_and_token_count;
    let mut worst_output: Option<GroupedRelativeError> = None;
    for expected in expected_outputs {
        let program_values = read_named_output(program, expected.output_name)?;
        let error = grouped_relative_error(
            &expected.exact_values,
            &program_values,
            token_count,
            expected.group_channels,
        )?;
        eprintln!(
            "[{log_label}] {primitive_name}.{}: overall error {:.2e}, typical vector {:.2e}, worst vector {:.2e} (channel {}, token {})",
            expected.output_name,
            error.overall,
            error.median_group,
            error.worst_group,
            error.worst_group_first_channel,
            error.worst_group_token
        );
        print_head_profile(
            primitive_name,
            expected,
            &program_values,
            token_count,
            log_label,
        )?;
        let is_worse = match &worst_output {
            Some(worst_so_far) => error.worst_group > worst_so_far.worst_group,
            None => true,
        };
        if is_worse {
            worst_output = Some(error);
        }
    }
    worst_output.ok_or_else(no_expected_output)
}

fn no_expected_output() -> Box<dyn Error> {
    "the case expects no output".into()
}

/// One line of each head's error and loudness, for an output of at most
/// `MOST_PROFILED_GROUPS` heads.
fn print_head_profile(
    primitive_name: &str,
    expected: &ExpectedOutput,
    program_values: &[f32],
    token_count: usize,
    log_label: &str,
) -> Result<(), Box<dyn Error>> {
    let group_count = expected.exact_values.len() / (token_count * expected.group_channels);
    if !(2..=MOST_PROFILED_GROUPS).contains(&group_count) {
        return Ok(());
    }
    let profile = channel_group_errors(
        &expected.exact_values,
        program_values,
        token_count,
        expected.group_channels,
    )?;
    let mut profile_text = String::new();
    for group_error in &profile {
        profile_text.push_str(&format!(
            " {:.1e}@{:.1e}",
            group_error.relative_error, group_error.reference_rms
        ));
    }
    eprintln!(
        "[{log_label}] {primitive_name}.{} by head, error@reference rms:{profile_text}",
        expected.output_name
    );
    Ok(())
}
