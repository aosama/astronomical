//! Core ML contracts for multifunction ML Programs sharing one weight blob,
//! persistent `MLState` shared across functions, in-place `slice_update` state
//! writes, and zero-copy IOSurface chaining across sequential programs.

use std::error::Error;

use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, compile_model_to};
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::mil_graph_operations::BinaryOperation;
use neural_engine::documents::mil_multi_function::MilMultiFunctionProgram;
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::graph_interface::{GraphFeature, GraphInt32Input, GraphState};
use neural_engine::weights::half_precision::{
    f16_bits_slice_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits,
};

fn build_accumulating_function(
    mut graph: MilGraph,
    token_count: usize,
    scale_weights: &[u16],
) -> Result<MilGraph, Box<dyn Error>> {
    let activations = graph.input(GraphFeature::new("activations", 4, token_count)?);
    let running_sum = graph.state(GraphState::new("running_sum", 4, 1)?);
    let weight = graph.fp16_weight_blob(&[4, 4, 1, 1], scale_weights)?;
    let scaled = graph.convolution(&activations, &weight, [0, 0, 0, 0], 1)?;
    let current = graph.read_state(&running_sum);
    let summed = graph.binary(BinaryOperation::Add, &scaled, &current)?;
    let last_token = graph.slice_axis(&summed, 3, token_count - 1, 1)?;
    graph.write_state(&running_sum, &last_token)?;
    graph.output("projected", &summed)?;
    Ok(graph)
}

fn identity_4x4_fp16() -> Vec<u16> {
    let mut matrix = vec![0.0_f32; 16];
    for channel_index in 0..4 {
        matrix[channel_index * 4 + channel_index] = 1.0;
    }
    f32_slice_to_f16_bits(&matrix)
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_share_weights_and_ml_state_across_multifunction_package() -> Result<(), Box<dyn Error>> {
    let shared_identity = identity_4x4_fp16();
    let mut multi = MilMultiFunctionProgram::new();
    let prompt_graph = build_accumulating_function(multi.start_function(), 3, &shared_identity)?;
    multi.commit_function("prompt_3", prompt_graph)?;
    let reply_graph = build_accumulating_function(multi.start_function(), 1, &shared_identity)?;
    multi.commit_function("reply_1", reply_graph)?;
    assert_eq!(multi.weight_blob_count(), 1);
    let (interfaces, contents) = multi.finish("reply_1")?;

    let directory = tempfile::tempdir()?;
    let package_path = write_named_ml_package(directory.path(), "stateful_multi", &contents)?;
    let compiled_path = directory.path().join("stateful_multi.mlmodelc");
    compile_model_to(&package_path, &compiled_path)?;

    let prompt_interface = interfaces.interface("prompt_3").unwrap().clone();
    let reply_interface = interfaces.interface("reply_1").unwrap().clone();
    let single_graph = build_slice_update_function(MilGraph::new(), 2, 6, 3)?;
    let (single_interface, single_contents) = single_graph.finish()?;
    let single_pkg = write_named_ml_package(directory.path(), "single_slice", &single_contents)?;
    let _single_prog =
        CoreMlGraphProgram::load(&single_pkg, single_interface, CoreMlComputeUnits::CpuOnly)?;

    let mut prompt_program = CoreMlGraphProgram::load_function(
        &compiled_path,
        Some("prompt_3"),
        prompt_interface,
        CoreMlComputeUnits::CpuOnly,
    )?;
    let mut reply_program = CoreMlGraphProgram::load_function(
        &compiled_path,
        Some("reply_1"),
        reply_interface,
        CoreMlComputeUnits::CpuOnly,
    )?;

    let mut shared_state = prompt_program.new_state()?;
    // Channel-major [4][3]: last column (token 2) is [1, 2, 3, 4].
    let prompt_input = f32_slice_to_f16_bits(&[
        0.0, 0.0, 1.0, //
        0.0, 0.0, 2.0, //
        0.0, 0.0, 3.0, //
        0.0, 0.0, 4.0,
    ]);
    prompt_program.write_input("activations", &prompt_input)?;
    prompt_program.predict_with_state(&mut shared_state)?;

    // Now run reply_1 with the SAME MLState and input [10, 20, 30, 40];
    // state should carry [1, 2, 3, 4] -> output [11, 22, 33, 44].
    let reply_input = f32_slice_to_f16_bits(&[10.0, 20.0, 30.0, 40.0]);
    reply_program.write_input("activations", &reply_input)?;
    reply_program.predict_with_state(&mut shared_state)?;

    let mut reply_output = vec![0_u16; 4];
    reply_program.read_output("projected", &mut reply_output)?;
    assert_eq!(
        f16_bits_slice_to_f32(&reply_output),
        vec![11.0, 22.0, 33.0, 44.0]
    );

    let mut stored_state = vec![0_u16; 4];
    shared_state.read_fp16("running_sum", &mut stored_state)?;
    assert_eq!(
        f16_bits_slice_to_f32(&stored_state),
        vec![11.0, 22.0, 33.0, 44.0]
    );

    // Zeroing state resets the next reply back to [10, 20, 30, 40].
    shared_state.zero_all()?;
    reply_program.predict_with_state(&mut shared_state)?;
    reply_program.read_output("projected", &mut reply_output)?;
    assert_eq!(
        f16_bits_slice_to_f32(&reply_output),
        vec![10.0, 20.0, 30.0, 40.0]
    );
    Ok(())
}

fn build_slice_update_function(
    mut graph: MilGraph,
    channel_count: usize,
    slot_count: usize,
    token_count: usize,
) -> Result<MilGraph, Box<dyn Error>> {
    let incoming = graph.input(GraphFeature::new("incoming", channel_count, token_count)?);
    let slot_start = graph.int32_input(GraphInt32Input::new("slot_start", 1)?);
    let slot_store = graph.state(GraphState::new("slot_store", channel_count, slot_count)?);
    let ones = graph.fp16_weight_blob(
        &[1, channel_count, 1, 1],
        &f32_slice_to_f16_bits(&vec![1.0; channel_count]),
    )?;
    let scaled_incoming = graph.binary(BinaryOperation::Multiply, &incoming, &ones)?;
    let current_slots = graph.read_state(&slot_store);
    let updated_slots =
        graph.slice_update_axis(&current_slots, &scaled_incoming, 3, &slot_start)?;
    graph.write_state(&slot_store, &updated_slots)?;
    let slot_sum = graph.reduce(
        neural_engine::documents::mil_graph_operations::Reduction::Sum,
        &updated_slots,
        &[3],
    )?;
    graph.output("slot_sum", &slot_sum)?;
    Ok(graph)
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_update_state_slots_in_place_with_slice_update() -> Result<(), Box<dyn Error>> {
    let mut multi = MilMultiFunctionProgram::new();
    let prompt_graph = build_slice_update_function(multi.start_function(), 2, 6, 3)?;
    multi.commit_function("prompt_3", prompt_graph)?;
    let reply_graph = build_slice_update_function(multi.start_function(), 2, 6, 1)?;
    multi.commit_function("reply_1", reply_graph)?;
    let (interfaces, contents) = multi.finish("reply_1")?;

    let directory = tempfile::tempdir()?;
    let package_path = write_named_ml_package(directory.path(), "slice_state", &contents)?;
    let compiled_path = directory.path().join("slice_state.mlmodelc");
    compile_model_to(&package_path, &compiled_path)?;

    let mut prompt_program = CoreMlGraphProgram::load_function(
        &compiled_path,
        Some("prompt_3"),
        interfaces.interface("prompt_3").unwrap().clone(),
        CoreMlComputeUnits::CpuOnly,
    )?;
    let mut reply_program = CoreMlGraphProgram::load_function(
        &compiled_path,
        Some("reply_1"),
        interfaces.interface("reply_1").unwrap().clone(),
        CoreMlComputeUnits::CpuOnly,
    )?;

    let mut state = prompt_program.new_state()?;
    // Write 3 tokens into slots 0..3.
    prompt_program.write_input(
        "incoming",
        &f32_slice_to_f16_bits(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0]),
    )?;
    prompt_program.write_int32_input("slot_start", &[0])?;
    prompt_program.predict_with_state(&mut state)?;

    // Write 1 token into slot 3..4.
    reply_program.write_input("incoming", &f32_slice_to_f16_bits(&[4.0, 40.0]))?;
    reply_program.write_int32_input("slot_start", &[3])?;
    reply_program.predict_with_state(&mut state)?;

    let mut slot_sum = vec![0_u16; 2];
    reply_program.read_output("slot_sum", &mut slot_sum)?;
    assert_eq!(f16_bits_slice_to_f32(&slot_sum), vec![10.0, 100.0]);

    let mut slots = vec![0_u16; 12];
    state.read_fp16("slot_store", &mut slots)?;
    assert_eq!(
        f16_bits_slice_to_f32(&slots),
        vec![
            1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 0.0, 0.0
        ]
    );
    Ok(())
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_update_slot_major_kv_state_at_arbitrary_odd_offsets_on_core_ml()
-> Result<(), Box<dyn Error>> {
    let directory = tempfile::tempdir()?;
    let mut kv_graph = MilGraph::new();
    let incoming_kv = kv_graph.input(GraphFeature::new("incoming_kv", 64, 1)?);
    let slot_start = kv_graph.int32_input(GraphInt32Input::new("slot_start", 1)?);
    let kv_rows = kv_graph.state(GraphState::new("kv_rows", 16, 64)?);
    let existing_rows = kv_graph.read_state(&kv_rows);
    let incoming_row = kv_graph.reshape(&incoming_kv, &[1, 1, 1, 64])?;
    let updated_rows = kv_graph.slice_update_axis(&existing_rows, &incoming_row, 1, &slot_start)?;
    kv_graph.write_state(&kv_rows, &updated_rows)?;
    let row_sum = kv_graph.reduce(
        neural_engine::documents::mil_graph_operations::Reduction::Sum,
        &updated_rows,
        &[1],
    )?;
    kv_graph.output("row_sum", &row_sum)?;

    let (interface, contents) = kv_graph.finish()?;
    let package_path = write_named_ml_package(directory.path(), "slot_major_kv", &contents)?;
    let mut program =
        CoreMlGraphProgram::load(&package_path, interface, CoreMlComputeUnits::CpuOnly)?;
    let mut state = program.new_state()?;
    for (offset, fill_value) in [(0_i32, 1.5_f32), (1, 2.5), (7, 3.5), (15, 4.5)] {
        program.write_input("incoming_kv", &[f32_to_f16_bits(fill_value); 64])?;
        program.write_int32_input("slot_start", &[offset])?;
        program.predict_with_state(&mut state)?;
    }
    let mut stored_rows = vec![0_u16; 16 * 64];
    state.read_fp16("kv_rows", &mut stored_rows)?;
    let stored_f32 = f16_bits_slice_to_f32(&stored_rows);
    assert_eq!(stored_f32[0], 1.5);
    assert_eq!(stored_f32[64], 2.5);
    assert_eq!(stored_f32[7 * 64], 3.5);
    assert_eq!(stored_f32[15 * 64], 4.5);
    assert_eq!(stored_f32[2 * 64], 0.0);
    Ok(())
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_chain_two_programs_through_one_shared_iosurface_without_copying()
-> Result<(), Box<dyn Error>> {
    let directory = tempfile::tempdir()?;
    let mut producer_graph = MilGraph::new();
    let producer_input = producer_graph.input(GraphFeature::new("x", 4, 2)?);
    let doubled = producer_graph.scale(&producer_input, 2.0)?;
    producer_graph.output("y", &doubled)?;
    let (producer_interface, producer_contents) = producer_graph.finish()?;
    let producer_pkg = write_named_ml_package(directory.path(), "producer", &producer_contents)?;

    let mut consumer_graph = MilGraph::new();
    let consumer_input = consumer_graph.input(GraphFeature::new("y_in", 4, 2)?);
    let plus_one = consumer_graph.fp16_scalar(1.0);
    let shifted = consumer_graph.binary(BinaryOperation::Add, &consumer_input, &plus_one)?;
    consumer_graph.output("z", &shifted)?;
    let (consumer_interface, consumer_contents) = consumer_graph.finish()?;
    let consumer_pkg = write_named_ml_package(directory.path(), "consumer", &consumer_contents)?;

    let mut producer = CoreMlGraphProgram::load(
        &producer_pkg,
        producer_interface,
        CoreMlComputeUnits::CpuOnly,
    )?;
    let mut consumer = CoreMlGraphProgram::load(
        &consumer_pkg,
        consumer_interface,
        CoreMlComputeUnits::CpuOnly,
    )?;

    consumer.alias_input_to_output("y_in", &producer, "y")?;
    producer.write_input(
        "x",
        &f32_slice_to_f16_bits(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
    )?;
    producer.predict()?;
    // No write_input on consumer: it reads producer's output surface directly.
    consumer.predict()?;
    let mut consumer_output = vec![0_u16; 8];
    consumer.read_output("z", &mut consumer_output)?;
    assert_eq!(
        f16_bits_slice_to_f32(&consumer_output),
        vec![3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0]
    );
    Ok(())
}
