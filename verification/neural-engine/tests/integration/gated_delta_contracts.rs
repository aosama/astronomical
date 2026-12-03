//! The chunked and one-token Gated DeltaNet programs (issue #2900), compiled by
//! the real Core ML and run on the CPU at small shapes, against the exact fp32
//! recurrence. The CPU keeps the contract independent of the Neural Engine, so it
//! holds on any Mac; the journey `gated_delta_recurrence` checks the Neural
//! Engine at the 2B's shapes.

use std::path::Path;

use astronomical_neural_engine_research::gated_delta_reference::GatedDeltaShape;
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use neural_engine::documents::gated_delta_chunked::chunked_gated_delta_graph;
use neural_engine::documents::gated_delta_layout::{GatedDeltaChunking, GatedDeltaHeads};
use neural_engine::documents::gated_delta_step::single_token_gated_delta_graph;
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::package_layout::write_named_ml_package;
use test_harness::{PlatformRequirement, skip_without};

use astronomical_neural_engine_research::gated_delta_reference::gated_delta_reference;
use astronomical_neural_engine_research::numerical_comparison::compare_values;

use crate::support::gated_delta_cases::{
    GatedDeltaCaseValues, MODEL_LIKE_RANGES, compare_program_with_reference, leading_tokens,
    run_program, single_token_case, synthetic_case, token_column,
};

// fp16 inputs and state against an fp32 reference: the rung's bar from #2900.
const MINIMUM_COSINE: f64 = 0.999;
const SMALL_HEADS: GatedDeltaHeads = GatedDeltaHeads {
    head_count: 2,
    key_dimension: 8,
    value_dimension: 4,
};

fn loaded_on_the_cpu(graph: MilGraph, directory: &Path, stem: &str) -> CoreMlGraphProgram {
    let (interface, contents) = graph.finish().expect("a complete program");
    let package_path = write_named_ml_package(directory, stem, &contents).expect("written");
    CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)
        .expect("Core ML compiles and loads the program")
}

fn reference_shape(token_count: usize) -> GatedDeltaShape {
    GatedDeltaShape {
        head_count: SMALL_HEADS.head_count,
        key_dimension: SMALL_HEADS.key_dimension,
        value_dimension: SMALL_HEADS.value_dimension,
        token_count,
    }
}

/// Runs the case through `program` and requires the rung's cosine and no
/// non-finite value.
fn assert_matches_the_recurrence(
    program: &mut CoreMlGraphProgram,
    shape: GatedDeltaShape,
    case_values: &GatedDeltaCaseValues,
) {
    let comparison =
        compare_program_with_reference(program, shape, case_values).expect("the program runs");

    assert!(
        comparison.lowest_cosine() >= MINIMUM_COSINE,
        "outputs {:?}, final state {:?}",
        comparison.outputs,
        comparison.final_state
    );
    assert_eq!(comparison.outputs.non_finite_candidate_count, 0);
    assert_eq!(comparison.final_state.non_finite_candidate_count, 0);
}

#[test]
fn should_match_the_fp32_recurrence_across_three_chunks_from_a_nonzero_state() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_match_the_fp32_recurrence_across_three_chunks_from_a_nonzero_state",
    ) {
        return;
    }
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let chunking = GatedDeltaChunking::new(SMALL_HEADS, 4, 3).expect("valid");
    let graph = chunked_gated_delta_graph(chunking).expect("the program builds");
    let mut program = loaded_on_the_cpu(graph, model_directory.path(), "chunked");
    let shape = reference_shape(chunking.token_count());
    let case_values = synthetic_case(shape, MODEL_LIKE_RANGES, 7);

    assert_matches_the_recurrence(&mut program, shape, &case_values);
}

#[test]
fn should_match_the_fp32_recurrence_for_one_reply_token() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_match_the_fp32_recurrence_for_one_reply_token",
    ) {
        return;
    }
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let graph = single_token_gated_delta_graph(SMALL_HEADS).expect("the program builds");
    let mut program = loaded_on_the_cpu(graph, model_directory.path(), "one_token");
    let shape = reference_shape(1);
    let case_values = synthetic_case(shape, MODEL_LIKE_RANGES, 8);

    assert_matches_the_recurrence(&mut program, shape, &case_values);
}

#[test]
fn should_wipe_the_state_when_every_token_decays_completely() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_wipe_the_state_when_every_token_decays_completely",
    ) {
        return;
    }
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let chunking = GatedDeltaChunking::new(SMALL_HEADS, 4, 2).expect("valid");
    let graph = chunked_gated_delta_graph(chunking).expect("the program builds");
    let mut program = loaded_on_the_cpu(graph, model_directory.path(), "full_decay");
    let shape = reference_shape(chunking.token_count());
    let mut case_values = synthetic_case(shape, MODEL_LIKE_RANGES, 9);
    // Far below the programs' floor of −20, which must clamp it without NaN.
    case_values.log_decays.fill(-1000.0);

    assert_matches_the_recurrence(&mut program, shape, &case_values);
}

#[test]
fn should_match_the_fp32_recurrence_for_a_single_chunk() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_match_the_fp32_recurrence_for_a_single_chunk",
    ) {
        return;
    }
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let chunking = GatedDeltaChunking::new(SMALL_HEADS, 4, 1).expect("valid");
    let graph = chunked_gated_delta_graph(chunking).expect("the program builds");
    let mut program = loaded_on_the_cpu(graph, model_directory.path(), "single_chunk");
    let shape = reference_shape(chunking.token_count());
    let case_values = synthetic_case(shape, MODEL_LIKE_RANGES, 10);

    assert_matches_the_recurrence(&mut program, shape, &case_values);
}

/// The prompt program's final state is the reply program's starting state, so a
/// reply token after an 8-token prompt must match the recurrence over 9 tokens.
#[test]
fn should_continue_a_reply_from_the_prompt_programs_final_state() {
    if skip_without(
        PlatformRequirement::CoreMl,
        "should_continue_a_reply_from_the_prompt_programs_final_state",
    ) {
        return;
    }
    let model_directory = tempfile::tempdir().expect("a scratch directory");
    let chunking = GatedDeltaChunking::new(SMALL_HEADS, 4, 2).expect("valid");
    let prompt_token_count = chunking.token_count();
    let mut prompt_program = loaded_on_the_cpu(
        chunked_gated_delta_graph(chunking).expect("the program builds"),
        model_directory.path(),
        "prompt",
    );
    let mut reply_program = loaded_on_the_cpu(
        single_token_gated_delta_graph(SMALL_HEADS).expect("the program builds"),
        model_directory.path(),
        "reply",
    );
    let shape = reference_shape(prompt_token_count + 1);
    let case_values = synthetic_case(shape, MODEL_LIKE_RANGES, 11);

    let prompt_values = leading_tokens(&case_values, shape, prompt_token_count);
    let (_, prompt_final_state) =
        run_program(&mut prompt_program, &prompt_values).expect("the prompt runs");
    let reply_values =
        single_token_case(&case_values, shape, prompt_token_count, &prompt_final_state);
    let (reply_output, reply_final_state) =
        run_program(&mut reply_program, &reply_values).expect("the reply runs");

    let reference = gated_delta_reference(shape, &case_values.as_reference_inputs())
        .expect("the reference runs");
    let reference_reply_output = token_column(
        &reference.outputs,
        SMALL_HEADS.value_channels(),
        shape.token_count,
        prompt_token_count,
    );
    let output_comparison =
        compare_values(&reference_reply_output, &reply_output).expect("same lengths");
    let state_comparison =
        compare_values(&reference.final_state, &reply_final_state).expect("same lengths");
    assert!(
        output_comparison.cosine_similarity >= MINIMUM_COSINE
            && state_comparison.cosine_similarity >= MINIMUM_COSINE,
        "reply output {output_comparison:?}, final state {state_comparison:?}"
    );
}
