use engine_core::AstroDecoderStateCacheTensorDtype;

use crate::qwen3_5_core::decoder::{
    Qwen3_5AstroDecoderStateCacheLayerDtypes, qwen3_5_astro_decoder_state_cache_layout,
};
use crate::qwen3_5_core::qwen4_exp_config_test_support::{
    frozen_flash_next_config, frozen_qwen4_35b_a3b_config,
};

use super::{
    QWEN4_INDEXER_KEYS_ROLE, QWEN4_NGRAM_CONTEXT_ROLE, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE,
    persistence_layout_from_live_layout, qwen4_persisted_tensor_name,
};

fn bfloat16_layer_dtypes(
    config: &crate::qwen3_5_core::configuration::Qwen3_5Config,
) -> Vec<Qwen3_5AstroDecoderStateCacheLayerDtypes> {
    (0..config.layer_count() as usize)
        .map(|layer_index| {
            if config.decoder_layer_is_full_attention(layer_index) {
                Qwen3_5AstroDecoderStateCacheLayerDtypes::FullAttention {
                    keys: AstroDecoderStateCacheTensorDtype::BFloat16,
                    values: AstroDecoderStateCacheTensorDtype::BFloat16,
                }
            } else {
                Qwen3_5AstroDecoderStateCacheLayerDtypes::LinearAttention {
                    convolution: AstroDecoderStateCacheTensorDtype::BFloat16,
                }
            }
        })
        .collect()
}

#[test]
fn should_add_indexer_sequence_and_ngram_boundary_tensors_to_qwen4_persistence_layout() {
    let config = frozen_qwen4_35b_a3b_config();
    let dtypes = bfloat16_layer_dtypes(&config);
    let live_layout = qwen3_5_astro_decoder_state_cache_layout(&config, 256, &dtypes)
        .expect("live layout builds");
    let persisted_layout = persistence_layout_from_live_layout(&config, &live_layout)
        .expect("persisted layout builds");

    // 10 full-attention layers each gain 1 indexer sequence tensor (20 -> 30).
    assert_eq!(
        persisted_layout.sequence_tensor_count(),
        live_layout.sequence_tensor_count() + 10
    );
    // 1 n-gram layer gains 2 boundary tensors (60 -> 62).
    assert_eq!(
        persisted_layout.boundary_tensor_count(),
        live_layout.boundary_tensor_count() + 2
    );

    let sequence_names: Vec<String> = persisted_layout
        .sequence_tensor_layouts()
        .into_iter()
        .map(|entry| entry.persistent_tensor_name())
        .collect();
    assert!(sequence_names.contains(&qwen4_persisted_tensor_name(3, QWEN4_INDEXER_KEYS_ROLE)));
    assert!(sequence_names.contains(&qwen4_persisted_tensor_name(39, QWEN4_INDEXER_KEYS_ROLE)));

    let boundary_names: Vec<String> = persisted_layout
        .boundary_tensor_layouts()
        .into_iter()
        .map(|entry| entry.persistent_tensor_name())
        .collect();
    let ngram_layer = config
        .qwen4_exp_architecture()
        .expect("qwen4 architecture")
        .ngram_layer_index as usize;
    assert!(boundary_names.contains(&qwen4_persisted_tensor_name(
        ngram_layer,
        QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE
    )));
    assert!(boundary_names.contains(&qwen4_persisted_tensor_name(
        ngram_layer,
        QWEN4_NGRAM_CONTEXT_ROLE
    )));
}

#[test]
fn should_build_valid_persistence_layout_for_flash_next_too() {
    let config = frozen_flash_next_config();
    let dtypes = bfloat16_layer_dtypes(&config);
    let live_layout = qwen3_5_astro_decoder_state_cache_layout(&config, 256, &dtypes)
        .expect("live layout builds");
    let persisted_layout = persistence_layout_from_live_layout(&config, &live_layout)
        .expect("persisted layout builds");

    assert!(persisted_layout.sequence_tensor_count() > live_layout.sequence_tensor_count());
    assert_eq!(
        persisted_layout.boundary_tensor_count(),
        live_layout.boundary_tensor_count() + 2
    );
}

#[cfg(feature = "direct-mlx")]
mod direct_mlx_round_trip_tests {
    use std::collections::HashMap;

    use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
    use serial_test::file_serial;
    use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;

    use crate::qwen4_exp::growing_sequence::GrowingSequence;
    use crate::qwen4_exp::persistence::{
        QWEN4_INDEXER_KEYS_ROLE, QWEN4_NGRAM_CONTEXT_ROLE, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE,
        qwen4_persisted_tensor_name,
    };
    use crate::qwen4_exp::request_state::{IndexerLayerState, Qwen4ExpRequestState};

    #[test]
    #[file_serial]
    fn should_round_trip_qwen4_indexer_blocks_and_ngram_boundary_state() {
        let runtime = test_runtime();
        let mut source =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], vec![42, 99]);
        let window_values: Vec<f32> = (0..18).map(|index| index as f32 * 0.5).collect();
        source.ngram_convolution_window = Some(
            runtime
                .array_from_f32(&window_values, &[1, 9, 2])
                .expect("window"),
        );
        let key_values: Vec<f32> = (0..32).map(|index| index as f32).collect();
        let keys_array = runtime
            .array_from_f32(&key_values, &[1, 8, 4])
            .expect("keys");
        source.indexer_by_layer[3] = Some(IndexerLayerState {
            keys: GrowingSequence::starting_with(&runtime, &keys_array, 1).expect("growing"),
            block_keys: None,
        });

        let first_block = source
            .astro_ssd_prompt_cache_sequence_tensors(&runtime, 0, 4)
            .expect("first block");
        let second_block = source
            .astro_ssd_prompt_cache_sequence_tensors(&runtime, 4, 8)
            .expect("second block");
        let boundary = source
            .astro_ssd_prompt_cache_boundary_tensors(&runtime)
            .expect("boundary");

        let mut restored =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], vec![0, 0]);
        restored
            .restore_astro_ssd_prompt_cache_sequence(&runtime, &[first_block, second_block], 8)
            .expect("restore sequence");
        restored
            .absorb_astro_ssd_prompt_cache_boundary(&runtime, &boundary)
            .expect("restore boundary");

        assert_eq!(restored.ngram_context, vec![42, 99]);
        let restored_window = restored
            .ngram_convolution_window
            .expect("restored window")
            .to_vec_f32()
            .expect("window vec");
        assert_eq!(restored_window, window_values);
        let restored_keys = restored.indexer_by_layer[3]
            .as_ref()
            .expect("restored indexer")
            .keys
            .used(&runtime)
            .expect("used keys")
            .to_vec_f32()
            .expect("keys vec");
        assert_eq!(restored_keys, key_values);
    }

    #[test]
    #[file_serial]
    fn should_reject_missing_or_negative_qwen4_persisted_tensors() {
        let runtime = test_runtime();
        let mut target = Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], vec![0, 0]);
        assert!(
            target
                .restore_astro_ssd_prompt_cache_sequence(&runtime, &[], 4)
                .is_err(),
            "empty block list must fail closed"
        );
        let mut bad_boundary = HashMap::new();
        bad_boundary.insert(
            qwen4_persisted_tensor_name(1, QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE),
            runtime.array_from_f32(&[0.0; 18], &[1, 9, 2]).expect("win"),
        );
        bad_boundary.insert(
            qwen4_persisted_tensor_name(1, QWEN4_NGRAM_CONTEXT_ROLE),
            runtime.array_from_i32(&[-1, 5], &[2]).expect("neg ctx"),
        );
        assert!(
            target
                .absorb_astro_ssd_prompt_cache_boundary(&runtime, &bad_boundary)
                .is_err(),
            "negative token id in restored n-gram context must fail closed"
        );
        let wrong_length_block = HashMap::from([(
            qwen4_persisted_tensor_name(3, QWEN4_INDEXER_KEYS_ROLE),
            runtime
                .array_from_f32(&[0.0; 12], &[1, 3, 4])
                .expect("keys"),
        )]);
        assert!(
            target
                .restore_astro_ssd_prompt_cache_sequence(&runtime, &[wrong_length_block], 4)
                .is_err(),
            "mismatched token count in restored indexer keys must fail closed"
        );
    }
}
