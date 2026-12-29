//! A model whose experts stream from the SSD must give the rows of the same
//! model holding every expert, whatever its `astro_expert_cache` may hold.

use std::path::Path;

use model_primitives::synthetic_weights_test_support::initialize_test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::ExpertPlacement;
use super::LanguageModel;
use super::experts::LayerExpertSources;
use super::language_model_tests::{SEQUENCE_TOKENS, assert_same_rows, fresh_rows, looped_shape};
use super::synthetic_pack::write_synthetic_pack;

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

fn assert_missing_expert_layer_refused(pack_directory: &Path) {
    let weight_file_names: Vec<String> = std::fs::read_dir(pack_directory)
        .expect("the pack folder lists")
        .filter_map(|folder_entry| folder_entry.ok()?.file_name().into_string().ok())
        .filter(|file_name| file_name.ends_with(".safetensors"))
        .collect();
    let absent_layer_error = match LayerExpertSources::read_all(
        pack_directory,
        &weight_file_names,
        &["model.language_model.layers.99".to_owned()],
    ) {
        Ok(_) => panic!("absent layer must be refused"),
        Err(read_error) => read_error,
    };
    assert!(absent_layer_error.to_string().contains("has no tensor"));
}

#[test]
#[file_serial]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs MLX's GPU: gather_qmm global scale"
)]
fn should_match_in_memory_rows_when_streaming_experts_and_refuse_missing_layers() {
    let runtime = initialize_test_runtime();
    let pack_directory = write_synthetic_pack(&runtime, &looped_shape(), "inkling2-streamed");
    let holding_model =
        loaded_placing_experts(&runtime, &pack_directory, ExpertPlacement::InMemory);
    let held_whole = fresh_rows(&runtime, &holding_model, &[SEQUENCE_TOKENS]);
    let held_tokens = fresh_rows(&runtime, &holding_model, &[1; SEQUENCE_TOKENS]);

    // Check both partial `astro_expert_cache` residency (1/4) and zero residency (0/1)
    // against the same on-disk pack so we do not quantize five duplicate packs.
    for (share_numerator, share_denominator, label) in [(1_u64, 4_u64, "quarter"), (0, 1, "none")] {
        let held_expert_bytes =
            holding_model.expert_payload_bytes() * share_numerator / share_denominator;
        let streaming_model = loaded_placing_experts(
            &runtime,
            &pack_directory,
            ExpertPlacement::StreamedFromSsd { held_expert_bytes },
        );
        assert_eq!(
            streaming_model.expert_payload_bytes(),
            holding_model.expert_payload_bytes()
        );
        assert_same_rows(
            &held_whole,
            &fresh_rows(&runtime, &streaming_model, &[SEQUENCE_TOKENS]),
            label,
        );
        assert_same_rows(
            &held_tokens,
            &fresh_rows(&runtime, &streaming_model, &[1; SEQUENCE_TOKENS]),
            label,
        );
    }

    assert_missing_expert_layer_refused(&pack_directory);
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
}
