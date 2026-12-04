//! A model whose experts stream from the SSD must give the rows of the same
//! model holding every expert, whatever its `astro_expert_cache` may hold:
//! everything, a slot or two a layer, or nothing at all.

use std::path::Path;

use model_primitives::synthetic_weights_test_support::initialize_test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::ExpertPlacement;
use super::LanguageModel;
use super::experts::LayerExpertSources;
use super::language_model_tests::{
    SEQUENCE_TOKENS, assert_same_rows, fresh_rows, looped_shape, unlooped_shape,
};
use super::synthetic_pack::{SyntheticShape, write_synthetic_pack};

fn loaded_placing_experts(
    runtime: &MlxRuntime,
    pack_directory: &Path,
    expert_placement: ExpertPlacement,
) -> LanguageModel {
    let model = LanguageModel::load_placing_experts(runtime, pack_directory, expert_placement)
        .expect("the synthetic pack loads");
    model
        .materialize(runtime)
        .expect("its held weights are read");
    model
}

/// The rows of one sequence fed whole, in two chunks and a token at a time.
fn rows_however_fed(runtime: &MlxRuntime, model: &LanguageModel) -> [Vec<f32>; 3] {
    [
        fresh_rows(runtime, model, &[SEQUENCE_TOKENS]),
        fresh_rows(runtime, model, &[5, SEQUENCE_TOKENS - 5]),
        fresh_rows(runtime, model, &[1; SEQUENCE_TOKENS]),
    ]
}

fn assert_streaming_gives_the_held_rows(
    shape: &SyntheticShape,
    folder_name: &str,
    held_share_of_the_experts: (u64, u64),
) {
    let runtime = initialize_test_runtime();
    let pack_directory = write_synthetic_pack(&runtime, shape, folder_name);
    let holding_model =
        loaded_placing_experts(&runtime, &pack_directory, ExpertPlacement::InMemory);
    let (share_numerator, share_denominator) = held_share_of_the_experts;
    let held_expert_bytes =
        holding_model.expert_payload_bytes() * share_numerator / share_denominator;
    let streaming_model = loaded_placing_experts(
        &runtime,
        &pack_directory,
        ExpertPlacement::StreamedFromSsd { held_expert_bytes },
    );
    assert_eq!(
        streaming_model.expert_payload_bytes(),
        holding_model.expert_payload_bytes(),
        "the pack's headers and its loaded tensors state the same expert bytes"
    );
    let held_rows = rows_however_fed(&runtime, &holding_model);
    let streamed_rows = rows_however_fed(&runtime, &streaming_model);
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    for (feeding_index, feeding) in ["whole", "two chunks", "a token at a time"]
        .into_iter()
        .enumerate()
    {
        assert_same_rows(
            &held_rows[feeding_index],
            &streamed_rows[feeding_index],
            feeding,
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs MLX's GPU: gather_qmm global scale"
)]
fn should_give_the_held_rows_when_the_tables_can_hold_every_expert() {
    assert_streaming_gives_the_held_rows(&looped_shape(), "inkling2-streamed-all", (1, 1));
}

#[test]
#[file_serial]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs MLX's GPU: gather_qmm global scale"
)]
fn should_give_the_held_rows_when_the_tables_hold_a_quarter_of_the_experts() {
    assert_streaming_gives_the_held_rows(&looped_shape(), "inkling2-streamed-quarter", (1, 4));
}

#[test]
#[file_serial]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs MLX's GPU: gather_qmm global scale"
)]
fn should_give_the_held_rows_when_the_tables_may_hold_nothing() {
    assert_streaming_gives_the_held_rows(&looped_shape(), "inkling2-streamed-none", (0, 1));
}

#[test]
#[file_serial]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs MLX's GPU: gather_qmm global scale"
)]
fn should_give_the_held_rows_for_a_pack_without_a_loop() {
    assert_streaming_gives_the_held_rows(&unlooped_shape(), "inkling2-streamed-no-loop", (1, 4));
}

#[test]
#[file_serial]
fn should_refuse_a_pack_whose_layer_has_no_expert_tensors() {
    let runtime = initialize_test_runtime();
    let pack_directory =
        write_synthetic_pack(&runtime, &looped_shape(), "inkling2-streamed-absent");
    let weight_file_names: Vec<String> = std::fs::read_dir(&pack_directory)
        .expect("the pack folder lists")
        .filter_map(|folder_entry| folder_entry.ok()?.file_name().into_string().ok())
        .filter(|file_name| file_name.ends_with(".safetensors"))
        .collect();
    let absent_layer = LayerExpertSources::read_all(
        &pack_directory,
        &weight_file_names,
        &["model.language_model.layers.99".to_owned()],
    );
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    let Err(refusal) = absent_layer else {
        panic!("a layer the pack does not have must be refused");
    };
    assert!(refusal.to_string().contains("has no tensor"), "{refusal}");
}
