use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlProgramError};
use crate::documents::mil_graph::MilGraph;
use crate::documents::mil_graph_operations::{BinaryOperation, Reduction};
use crate::documents::package_layout::write_named_ml_package;
use crate::graph_interface::{GraphFeature, GraphState};
use crate::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

fn load_single_state_program(
    directory: &std::path::Path,
    stem: &str,
    state_name: &str,
    rows: usize,
) -> CoreMlGraphProgram {
    let mut graph = MilGraph::new();
    let incoming = graph.input(GraphFeature::new("incoming", rows, 64).unwrap());
    let state = graph.state(GraphState::new(state_name, rows, 64).unwrap());
    let current = graph.read_state(&state);
    let updated = graph
        .binary(BinaryOperation::Add, &current, &incoming)
        .unwrap();
    graph.write_state(&state, &updated).unwrap();
    let row_sum = graph.reduce(Reduction::Sum, &updated, &[1]).unwrap();
    graph.output("row_sum", &row_sum).unwrap();
    let (interface, contents) = graph.finish().unwrap();
    let pkg = write_named_ml_package(directory, stem, &contents).unwrap();
    CoreMlGraphProgram::load(&pkg, interface, CoreMlComputeUnits::CpuOnly).unwrap()
}

#[test]
fn should_copy_state_rows_within_packed_pairs_and_across_states_on_cpu() {
    let temp_dir = tempfile::tempdir().unwrap();
    let bank_prog = load_single_state_program(temp_dir.path(), "single_bank", "active_kv", 16);
    let pair_prog = load_single_state_program(temp_dir.path(), "packed_pair", "archive_pair", 32);

    let mut bank_state = bank_prog.new_state().unwrap();
    let mut pair_state = pair_prog.new_state().unwrap();

    let bank_zero_values: Vec<f32> = (0..16 * 64)
        .map(|element_index| (element_index % 17) as f32 * 0.5)
        .collect();
    let bank_one_values: Vec<f32> = (0..16 * 64)
        .map(|element_index| 10.0 + (element_index % 13) as f32 * 0.25)
        .collect();

    // Cross-state copy into lower half [0..16] and upper half [16..32] of packed pair.
    bank_state
        .write_fp16("active_kv", &f32_slice_to_f16_bits(&bank_zero_values))
        .unwrap();
    pair_state
        .copy_rows_from(&bank_state, "active_kv", 0, "archive_pair", 0, 16)
        .unwrap();
    bank_state
        .write_fp16("active_kv", &f32_slice_to_f16_bits(&bank_one_values))
        .unwrap();
    pair_state
        .copy_rows_from(&bank_state, "active_kv", 0, "archive_pair", 16, 16)
        .unwrap();

    let mut packed_out = vec![0_u16; 32 * 64];
    pair_state
        .read_fp16("archive_pair", &mut packed_out)
        .unwrap();
    let packed_f32 = f16_bits_slice_to_f32(&packed_out);
    assert_eq!(&packed_f32[..16 * 64], &bank_zero_values[..]);
    assert_eq!(&packed_f32[16 * 64..], &bank_one_values[..]);

    // Same-state copy_rows_within: copy lower half [0..16] into upper half [16..32].
    pair_state
        .copy_rows_within("archive_pair", 0, "archive_pair", 16, 16)
        .unwrap();
    pair_state
        .read_fp16("archive_pair", &mut packed_out)
        .unwrap();
    let duplicated_f32 = f16_bits_slice_to_f32(&packed_out);
    assert_eq!(&duplicated_f32[..16 * 64], &bank_zero_values[..]);
    assert_eq!(&duplicated_f32[16 * 64..], &bank_zero_values[..]);

    // Selective zero_named clears bank_state without disturbing pair_state.
    bank_state.zero_named(&["active_kv"]).unwrap();
    let mut cleared_bank = vec![0_u16; 16 * 64];
    bank_state
        .read_fp16("active_kv", &mut cleared_bank)
        .unwrap();
    assert!(cleared_bank.iter().all(|&bits| bits == 0));

    // Negative cases: unknown state name, zero rows, and out-of-bounds offset.
    assert!(matches!(
        pair_state.copy_rows_within("missing", 0, "archive_pair", 0, 16),
        Err(CoreMlProgramError::UnknownFeature(_))
    ));
    assert!(matches!(
        pair_state.copy_rows_within("archive_pair", 0, "archive_pair", 0, 0),
        Err(CoreMlProgramError::StateAccess(_))
    ));
    assert!(matches!(
        pair_state.copy_rows_within("archive_pair", 0, "archive_pair", 17, 16),
        Err(CoreMlProgramError::StateAccess(_))
    ));
}

#[test]
fn should_read_and_write_fp16_row_slices_without_disturbing_neighbor_rows() {
    let temp_dir = tempfile::tempdir().unwrap();
    let pair_prog = load_single_state_program(temp_dir.path(), "slice_pair", "archive_pair", 32);
    let mut pair_state = pair_prog.new_state().unwrap();

    let middle_slice_f32: Vec<f32> = (0..6 * 64)
        .map(|element_index| 2.0 + (element_index % 19) as f32 * 0.5)
        .collect();
    let middle_slice_fp16 = f32_slice_to_f16_bits(&middle_slice_f32);

    pair_state
        .write_fp16_rows("archive_pair", 13, 6, &middle_slice_fp16)
        .unwrap();

    let mut read_back = vec![0_u16; 6 * 64];
    pair_state
        .read_fp16_rows("archive_pair", 13, 6, &mut read_back)
        .unwrap();
    assert_eq!(read_back, middle_slice_fp16);

    let mut before_row = vec![0xFFFF_u16; 64];
    let mut after_row = vec![0xFFFF_u16; 64];
    pair_state
        .read_fp16_rows("archive_pair", 12, 1, &mut before_row)
        .unwrap();
    pair_state
        .read_fp16_rows("archive_pair", 19, 1, &mut after_row)
        .unwrap();
    assert!(before_row.iter().all(|&bits| bits == 0));
    assert!(after_row.iter().all(|&bits| bits == 0));

    assert!(matches!(
        pair_state.read_fp16_rows("missing", 0, 1, &mut before_row),
        Err(CoreMlProgramError::UnknownFeature(_))
    ));
    assert!(matches!(
        pair_state.write_fp16_rows("archive_pair", 0, 0, &[]),
        Err(CoreMlProgramError::StateAccess(_))
    ));
    assert!(matches!(
        pair_state.write_fp16_rows("archive_pair", 27, 6, &middle_slice_fp16),
        Err(CoreMlProgramError::StateAccess(_))
    ));
    assert!(matches!(
        pair_state.read_fp16_rows("archive_pair", 0, 2, &mut before_row),
        Err(CoreMlProgramError::ElementCountMismatch { .. })
    ));
}
