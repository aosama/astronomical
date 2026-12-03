//! Rung 3b of issue #2900: one real Ternary-Bonsai-2-2B full-attention layer
//! (layer 3) as one Neural Engine program, on the coding fixture's first
//! tokens, against today's GPU engine running the same layer from the same
//! input.
//!
//! The prompt program reads 512 tokens with no context. The reply program
//! then writes token 513 over a context of 1,024 slots, 512 of them holding
//! the keys and values the prompt program returned: the fixed-size key-value
//! state of #2900. Both allow only the CPU and the Neural Engine, so the
//! placement report names anything left off the Neural Engine.

use std::error::Error;
use std::path::Path;
use std::time::{Duration, Instant};

use astronomical_neural_engine_research::attention_layer_reference::attention_layer_reference;
use astronomical_neural_engine_research::numerical_comparison::compare_values;
use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::documents::decoder_layer::attention_context_slots::AttentionContextSlots;
use neural_engine::documents::decoder_layer::attention_layer::{
    CONTEXT_KEYS_NAME, CONTEXT_MASK_NAME, CONTEXT_VALUES_NAME, NEW_KEYS_NAME, NEW_VALUES_NAME,
    ROTARY_COSINES_NAME, ROTARY_SINES_NAME, attention_layer_graph,
};
use neural_engine::documents::decoder_layer::layer_interface::{
    HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME,
};
use neural_engine::documents::decoder_layer::rotary_position::rotary_tables;
use neural_engine::weights::half_precision::f32_slice_to_f16_bits;
use serial_test::serial;

use crate::support::bonsai_attention_layer::{
    BonsaiAttentionLayer, ROTARY_BASE, bonsai_attention_reference_shape, bonsai_attention_shape,
};
use crate::support::bonsai_gpu_reference::BonsaiGpuReference;
use crate::support::bonsai_layer_journey::{
    PromptAndReplyStreams, assert_layer_verdict, print_layer_timing,
};
use crate::support::bonsai_layer_weights::bonsai_layer_shape;
use crate::support::gated_delta_cases::read_named_output;
use crate::support::graph_program_loading::loaded_on_the_neural_engine;
use crate::support::ternary_checkpoint::TernaryCheckpoint;

const LOG_LABEL: &str = "bonsai-attention";
const ATTENTION_LAYER_INDEX: usize = 3;
const PROMPT_TOKEN_COUNT: usize = 512;
const REPLY_CONTEXT_SLOT_COUNT: usize = 1024;
const EXPECTED_COMPILE_DURATION: Duration = Duration::from_secs(90);

#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_run_one_bonsai_attention_layer_on_the_neural_engine() -> Result<(), Box<dyn Error>> {
    let started_at = Instant::now();
    let token_count = PROMPT_TOKEN_COUNT + 1;
    let reference = BonsaiGpuReference::load();
    let tokens = reference.fixture_tokens(token_count);
    let residual_streams = reference.residual_streams(&tokens, ATTENTION_LAYER_INDEX);
    drop(reference);
    let layer_input = &residual_streams[ATTENTION_LAYER_INDEX];
    let gpu_layer_output = &residual_streams[ATTENTION_LAYER_INDEX + 1];
    let mut checkpoint = TernaryCheckpoint::open();
    let layer = BonsaiAttentionLayer::read(&mut checkpoint, ATTENTION_LAYER_INDEX);
    eprintln!(
        "[{LOG_LABEL}] GPU reference and layer {ATTENTION_LAYER_INDEX} weights ready after {:.1} s; {} weights merged by full lookup tables",
        started_at.elapsed().as_secs_f64(),
        layer.merged_weight_count
    );
    let reference_stages = attention_layer_reference(
        bonsai_attention_reference_shape(token_count),
        &layer.reference_weights(),
        layer_input,
    )?;
    eprintln!(
        "[{LOG_LABEL}] GPU against the fp32 reference, 513 tokens: {}",
        compare_values(&reference_stages.layer_outputs, gpu_layer_output)?
    );
    let directory = tempfile::tempdir()?;
    let streams = PromptAndReplyStreams::split(layer_input, gpu_layer_output, PROMPT_TOKEN_COUNT);
    let (prompt_cosine, context) = measure_prompt_program(&layer, directory.path(), &streams)?;
    let reply_cosine = measure_reply_program(&layer, directory.path(), &streams, &context)?;
    assert_layer_verdict(LOG_LABEL, prompt_cosine, reply_cosine, started_at);
    Ok(())
}

/// Loads, runs and times the 512-token program with no context, and returns
/// its cosine with the context its keys and values fill.
fn measure_prompt_program(
    layer: &BonsaiAttentionLayer,
    directory: &Path,
    streams: &PromptAndReplyStreams,
) -> Result<(f64, AttentionContextSlots), Box<dyn Error>> {
    let mixer_shape = bonsai_attention_shape(0);
    let graph = attention_layer_graph(
        bonsai_layer_shape(PROMPT_TOKEN_COUNT),
        mixer_shape,
        &layer.weights(),
    )?;
    let mut program = loaded_on_the_neural_engine(
        graph,
        directory,
        "bonsai_attention_layer_prompt",
        LOG_LABEL,
        EXPECTED_COMPILE_DURATION,
    )?;
    write_tokens(&mut program, &streams.prompt_input, 0, PROMPT_TOKEN_COUNT)?;
    program.predict()?;
    let layer_output = read_named_output(&mut program, LAYER_OUTPUTS_NAME)?;
    let comparison = compare_values(&streams.prompt_reference, &layer_output)?;
    eprintln!("[{LOG_LABEL}] prompt, 512 tokens: {comparison}");
    print_layer_timing(
        &mut program,
        (LOG_LABEL, "prompt, 512 tokens"),
        PROMPT_TOKEN_COUNT,
    )?;
    let key_value_values = mixer_shape.key_value_channels() * PROMPT_TOKEN_COUNT;
    let mut new_keys = vec![0_u16; key_value_values];
    let mut new_values = vec![0_u16; key_value_values];
    program.read_output(NEW_KEYS_NAME, &mut new_keys)?;
    program.read_output(NEW_VALUES_NAME, &mut new_values)?;
    let mut context =
        AttentionContextSlots::empty(mixer_shape.key_value_channels(), REPLY_CONTEXT_SLOT_COUNT);
    context.append(&new_keys, &new_values)?;
    Ok((comparison.cosine_similarity, context))
}

/// Loads, runs and times the one-token program over the prompt's context.
fn measure_reply_program(
    layer: &BonsaiAttentionLayer,
    directory: &Path,
    streams: &PromptAndReplyStreams,
    context: &AttentionContextSlots,
) -> Result<f64, Box<dyn Error>> {
    let graph = attention_layer_graph(
        bonsai_layer_shape(1),
        bonsai_attention_shape(REPLY_CONTEXT_SLOT_COUNT),
        &layer.weights(),
    )?;
    let mut program = loaded_on_the_neural_engine(
        graph,
        directory,
        "bonsai_attention_layer_reply",
        LOG_LABEL,
        EXPECTED_COMPILE_DURATION,
    )?;
    write_tokens(
        &mut program,
        &streams.reply_input,
        context.held_token_count(),
        1,
    )?;
    program.write_input(CONTEXT_KEYS_NAME, context.keys())?;
    program.write_input(CONTEXT_VALUES_NAME, context.values())?;
    program.write_input(CONTEXT_MASK_NAME, context.mask())?;
    program.predict()?;
    let layer_output = read_named_output(&mut program, LAYER_OUTPUTS_NAME)?;
    let comparison = compare_values(&streams.reply_reference, &layer_output)?;
    eprintln!("[{LOG_LABEL}] reply token 513 over 1,024 slots: {comparison}");
    print_layer_timing(
        &mut program,
        (LOG_LABEL, "reply token 513 over 1,024 slots"),
        1,
    )?;
    Ok(comparison.cosine_similarity)
}

/// Writes the residual stream of `token_count` tokens and the rotary tables
/// of their positions, which start at `first_position`.
fn write_tokens(
    program: &mut CoreMlGraphProgram,
    layer_input: &[f32],
    first_position: usize,
    token_count: usize,
) -> Result<(), Box<dyn Error>> {
    let tables = rotary_tables(
        first_position,
        token_count,
        bonsai_attention_shape(0).rotary_pair_count(),
        ROTARY_BASE,
    );
    program.write_input(HIDDEN_STATES_NAME, &f32_slice_to_f16_bits(layer_input))?;
    program.write_input(ROTARY_COSINES_NAME, &f32_slice_to_f16_bits(&tables.cosines))?;
    program.write_input(ROTARY_SINES_NAME, &f32_slice_to_f16_bits(&tables.sines))?;
    Ok(())
}
