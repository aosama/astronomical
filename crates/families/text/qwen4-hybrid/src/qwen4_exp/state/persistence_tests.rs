use engine_core::AstroDecoderStateCacheTensorDtype;

use crate::qwen3_5_core::decoder::{
    Qwen3_5AstroDecoderStateCacheLayerDtypes, qwen3_5_astro_decoder_state_cache_layout,
};
use qwen_format::qwen4_exp_config_test_support::{
    frozen_flash_next_config, frozen_qwen4_35b_a3b_config,
};

use super::{
    QWEN4_INDEXER_BLOCK_KEYS_ROLE, QWEN4_INDEXER_TAIL_KEYS_ROLE, QWEN4_NGRAM_CONTEXT_ROLE,
    QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE, persistence_layout_from_live_layout,
    qwen4_persisted_tensor_name,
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
fn should_add_indexer_block_sequence_and_tail_plus_ngram_boundary_tensors_to_qwen4_layout() {
    let config = frozen_qwen4_35b_a3b_config();
    let dtypes = bfloat16_layer_dtypes(&config);
    let live_layout = qwen3_5_astro_decoder_state_cache_layout(&config, 256, &dtypes)
        .expect("live layout builds");
    let persisted_layout = persistence_layout_from_live_layout(&config, &live_layout)
        .expect("persisted layout builds");

    // 10 full-attention layers each gain 1 block-compressed indexer sequence tensor (20 -> 30).
    assert_eq!(
        persisted_layout.sequence_tensor_count(),
        live_layout.sequence_tensor_count() + 10
    );
    // 10 full-attention layers each gain 1 fixed-shape tail tensor + 2 n-gram boundary tensors (60 -> 72).
    assert_eq!(
        persisted_layout.boundary_tensor_count(),
        live_layout.boundary_tensor_count() + 12
    );

    let sequence_tensors = persisted_layout.sequence_tensor_layouts();
    let layer3_indexer = sequence_tensors
        .iter()
        .find(|entry| {
            entry.persistent_tensor_name()
                == qwen4_persisted_tensor_name(3, QWEN4_INDEXER_BLOCK_KEYS_ROLE)
        })
        .expect("layer 3 indexer block keys present");
    assert_eq!(
        layer3_indexer.tensor_layout().tokens_per_sequence_element(),
        4
    );
    assert_eq!(
        layer3_indexer
            .tensor_layout()
            .sequence_payload_byte_count_per_token()
            .expect("bytes per token"),
        64
    );

    let boundary_names: Vec<String> = persisted_layout
        .boundary_tensor_layouts()
        .into_iter()
        .map(|entry| entry.persistent_tensor_name())
        .collect();
    assert!(boundary_names.contains(&qwen4_persisted_tensor_name(
        3,
        QWEN4_INDEXER_TAIL_KEYS_ROLE
    )));
    assert!(boundary_names.contains(&qwen4_persisted_tensor_name(
        39,
        QWEN4_INDEXER_TAIL_KEYS_ROLE
    )));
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

    let full_attention_layers = (0..config.layer_count() as usize)
        .filter(|&layer_index| config.decoder_layer_is_full_attention(layer_index))
        .count();
    assert_eq!(
        persisted_layout.sequence_tensor_count(),
        live_layout.sequence_tensor_count() + full_attention_layers
    );
    assert_eq!(
        persisted_layout.boundary_tensor_count(),
        live_layout.boundary_tensor_count() + full_attention_layers + 2
    );
}

#[test]
fn should_keep_qwen4_indexer_tensors_unquantized_when_kv_cache_is_quantized() {
    use crate::qwen3_5_core::decoder::astro_decoder_state_cache_layout::qwen3_5_astro_decoder_state_cache_layout_with_kv_format;
    use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;

    let config = frozen_qwen4_35b_a3b_config();
    let dtypes = bfloat16_layer_dtypes(&config);
    for kv_format in [
        AstroDecoderStateCacheKvFormat::Int8,
        AstroDecoderStateCacheKvFormat::K8V5,
        AstroDecoderStateCacheKvFormat::Kv4,
    ] {
        let live_layout = qwen3_5_astro_decoder_state_cache_layout_with_kv_format(
            &config, 256, &dtypes, kv_format,
        )
        .expect("quantized live layout builds");
        let persisted_layout = persistence_layout_from_live_layout(&config, &live_layout)
            .expect("quantized persisted layout builds");
        let layer3_indexer = persisted_layout
            .sequence_tensor_layouts()
            .into_iter()
            .find(|entry| {
                entry.persistent_tensor_name()
                    == qwen4_persisted_tensor_name(3, QWEN4_INDEXER_BLOCK_KEYS_ROLE)
            })
            .expect("indexer block keys present");
        assert_eq!(
            layer3_indexer.tensor_layout().dtype(),
            AstroDecoderStateCacheTensorDtype::BFloat16,
            "{kv_format:?}: Qwen4 indexer block keys must remain unquantized BFloat16"
        );
        let layer3_tail = persisted_layout
            .boundary_tensor_layouts()
            .into_iter()
            .find(|entry| {
                entry.persistent_tensor_name()
                    == qwen4_persisted_tensor_name(3, QWEN4_INDEXER_TAIL_KEYS_ROLE)
            })
            .expect("indexer tail keys present");
        assert_eq!(
            layer3_tail.tensor_layout().dtype(),
            AstroDecoderStateCacheTensorDtype::BFloat16,
            "{kv_format:?}: Qwen4 indexer tail keys must remain unquantized BFloat16"
        );
    }
}

#[cfg(feature = "direct-mlx")]
mod direct_mlx_round_trip_tests {
    use std::collections::HashMap;

    use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
    use serial_test::file_serial;
    use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;

    use crate::qwen4_exp::growing_sequence::GrowingSequence;
    use crate::qwen4_exp::persistence::{
        QWEN4_INDEXER_BLOCK_KEYS_ROLE, QWEN4_INDEXER_TAIL_KEYS_ROLE, QWEN4_NGRAM_CONTEXT_ROLE,
        QWEN4_NGRAM_CONVOLUTION_WINDOW_ROLE, qwen4_persisted_tensor_name,
    };
    use crate::qwen4_exp::request_state::{IndexerLayerState, Qwen4ExpRequestState};

    fn synthetic_indexer_state(
        runtime: &runtime_integration::MlxRuntime,
        complete_blocks: i32,
        tail_token_count: i32,
        head_dimension: i32,
    ) -> IndexerLayerState {
        let block_keys = if complete_blocks == 0 {
            GrowingSequence::empty(
                runtime,
                &[1, 1, 0, head_dimension],
                mlx_bridge::MlxDtype::Float32,
                2,
            )
            .expect("empty block keys")
        } else {
            let values: Vec<f32> = (0..(complete_blocks * head_dimension))
                .map(|index| index as f32 + 1.0)
                .collect();
            let block_array = runtime
                .array_from_f32(&values, &[1, 1, complete_blocks, head_dimension])
                .expect("block keys");
            GrowingSequence::starting_with(runtime, &block_array, 2).expect("growing blocks")
        };
        // Fill unused tail slots with sentinel non-zero values so the test
        // also verifies that boundary extraction zeroes them deterministically.
        let mut tail_values = vec![999.0_f32; (4 * head_dimension) as usize];
        for (slot_index, tail_entry) in tail_values
            .iter_mut()
            .enumerate()
            .take((tail_token_count * head_dimension) as usize)
        {
            *tail_entry = 100.0 + slot_index as f32;
        }
        let tail_keys = runtime
            .array_from_f32(&tail_values, &[1, 4, head_dimension])
            .expect("tail keys");
        IndexerLayerState::with_synced_superblocks(
            runtime,
            block_keys,
            tail_keys,
            tail_token_count,
            complete_blocks * 4 + tail_token_count,
        )
        .expect("synced synthetic indexer state")
    }

    #[test]
    #[file_serial]
    fn should_round_trip_qwen4_indexer_block_keys_tails_and_ngram_boundary_state() {
        let runtime = test_runtime();
        let mut source =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], 4, vec![42, 99]);
        let window_values: Vec<f32> = (0..18).map(|index| index as f32 * 0.5).collect();
        source.ngram_convolution_window = Some(
            runtime
                .array_from_f32(&window_values, &[1, 9, 2])
                .expect("window"),
        );
        // 11 tokens = 2 complete 4-token blocks + 3 tail tokens (block 0: 0..4, block 1: 4..8, partial tail block 2: 8..11).
        source.indexer_by_layer[3] = Some(synthetic_indexer_state(&runtime, 2, 3, 2));

        let first_block = source
            .astro_ssd_prompt_cache_sequence_tensors(&runtime, 0, 4)
            .expect("first block");
        let second_block = source
            .astro_ssd_prompt_cache_sequence_tensors(&runtime, 4, 8)
            .expect("second block");
        let partial_tail_block = source
            .astro_ssd_prompt_cache_sequence_tensors(&runtime, 8, 11)
            .expect("partial tail block with zero complete indexer blocks");
        assert_eq!(
            partial_tail_block[&qwen4_persisted_tensor_name(3, QWEN4_INDEXER_BLOCK_KEYS_ROLE)]
                .shape(),
            vec![1, 1, 0, 2]
        );
        let boundary = source
            .astro_ssd_prompt_cache_boundary_tensors(&runtime)
            .expect("boundary");

        let mut restored =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], 4, vec![0, 0]);
        restored
            .restore_astro_ssd_prompt_cache_sequence(
                &runtime,
                &[first_block, second_block, partial_tail_block],
                11,
            )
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
        let restored_indexer = restored.indexer_by_layer[3]
            .as_ref()
            .expect("restored indexer");
        assert_eq!(restored_indexer.total_token_count, 11);
        assert_eq!(restored_indexer.tail_token_count, 3);
        assert_eq!(restored_indexer.block_keys.used_rows(), 2);
        assert_eq!(
            restored_indexer
                .block_keys
                .used(&runtime)
                .expect("used blocks")
                .to_vec_f32()
                .expect("block values"),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        // Valid 3 tail rows restored; unused 4th row deterministically zeroed.
        assert_eq!(
            restored_indexer
                .tail_keys
                .to_vec_f32()
                .expect("tail values"),
            vec![100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 0.0, 0.0]
        );
    }

    #[test]
    #[file_serial]
    fn should_round_trip_a_sub_block_prompt_with_zero_complete_indexer_blocks() {
        let runtime = test_runtime();
        let mut source =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], 4, vec![7, 8]);
        source.ngram_convolution_window = Some(
            runtime
                .array_from_f32(&[1.0; 18], &[1, 9, 2])
                .expect("window"),
        );
        source.indexer_by_layer[3] = Some(synthetic_indexer_state(&runtime, 0, 3, 2));

        let sub_block = source
            .astro_ssd_prompt_cache_sequence_tensors(&runtime, 0, 3)
            .expect("sub-block extraction");
        let boundary = source
            .astro_ssd_prompt_cache_boundary_tensors(&runtime)
            .expect("boundary extraction");

        let sub_blocks = [sub_block];
        let mut restored =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], 4, vec![0, 0]);
        restored
            .restore_astro_ssd_prompt_cache_sequence(&runtime, &sub_blocks, 3)
            .expect("restore zero-block sequence");
        restored
            .absorb_astro_ssd_prompt_cache_boundary(&runtime, &boundary)
            .expect("restore boundary");

        let restored_indexer = restored.indexer_by_layer[3]
            .as_ref()
            .expect("restored indexer");
        assert_eq!(restored_indexer.block_keys.used_rows(), 0);
        assert_eq!(restored_indexer.tail_token_count, 3);
        assert_eq!(restored_indexer.total_token_count, 3);

        // Also verify real on-disk safetensors round-trip through MLX's loader
        // when a sub-block partial tail carries a zero-row [1, 1, 0, d] tensor.
        let temp_dir = tempfile::tempdir().expect("temp dir");
        let seq_path = temp_dir.path().join("sub_block.safetensors");
        let host_tensors = engine_core::astro_ssd_prompt_cache::copy_state_tensors_to_host(
            &runtime,
            &sub_blocks[0],
        )
        .expect("copy zero-row tensor to host");
        engine_core::astro_ssd_prompt_cache::host_safetensors_writer::write_host_safetensors(
            std::fs::File::create(&seq_path).expect("create safetensors"),
            &host_tensors,
            &[],
        )
        .expect("write safetensors");
        let loaded_safetensors = runtime
            .load_safetensors(
                std::fs::File::open(&seq_path).expect("open safetensors"),
                None,
            )
            .expect("MLX loads zero-row [1, 1, 0, d] safetensors file");
        let block_tensor_name = qwen4_persisted_tensor_name(3, QWEN4_INDEXER_BLOCK_KEYS_ROLE);
        let loaded_from_disk = HashMap::from([(
            block_tensor_name.clone(),
            loaded_safetensors
                .tensor(&block_tensor_name)
                .expect("zero-row block tensor reads from safetensors"),
        )]);
        let mut disk_restored =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], 4, vec![0, 0]);
        disk_restored
            .restore_astro_ssd_prompt_cache_sequence(&runtime, &[loaded_from_disk], 3)
            .expect("restore zero-block sequence from disk");
        disk_restored
            .absorb_astro_ssd_prompt_cache_boundary(&runtime, &boundary)
            .expect("restore boundary after disk load");
        let disk_indexer = disk_restored.indexer_by_layer[3]
            .as_ref()
            .expect("disk indexer");
        assert_eq!(disk_indexer.block_keys.used_rows(), 0);
        assert_eq!(disk_indexer.tail_token_count, 3);
        assert_eq!(disk_indexer.total_token_count, 3);
    }

    #[test]
    #[file_serial]
    fn should_reject_missing_unaligned_or_mismatched_qwen4_persisted_tensors() {
        let runtime = test_runtime();
        let mut source =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], 4, vec![1, 2]);
        source.indexer_by_layer[3] = Some(synthetic_indexer_state(&runtime, 2, 0, 2));
        assert!(
            source
                .astro_ssd_prompt_cache_sequence_tensors(&runtime, 1, 5)
                .is_err(),
            "unaligned sequence block start must fail closed"
        );

        let mut target =
            Qwen4ExpRequestState::with_persistence_geometry(4, 1, vec![3], 4, vec![0, 0]);
        assert!(
            target
                .restore_astro_ssd_prompt_cache_sequence(&runtime, &[], 4)
                .is_err(),
            "empty block list must fail closed"
        );
        let wrong_length_block = HashMap::from([(
            qwen4_persisted_tensor_name(3, QWEN4_INDEXER_BLOCK_KEYS_ROLE),
            runtime
                .array_from_f32(&[0.0; 12], &[1, 1, 3, 4])
                .expect("blocks"),
        )]);
        assert!(
            target
                .restore_astro_ssd_prompt_cache_sequence(&runtime, &[wrong_length_block], 8)
                .is_err(),
            "mismatched block count in restored indexer block keys must fail closed"
        );
        let mismatched_geometry_blocks = [
            HashMap::from([(
                qwen4_persisted_tensor_name(3, QWEN4_INDEXER_BLOCK_KEYS_ROLE),
                runtime
                    .array_from_f32(&[0.0; 4], &[1, 1, 1, 4])
                    .expect("block a"),
            )]),
            HashMap::from([(
                qwen4_persisted_tensor_name(3, QWEN4_INDEXER_BLOCK_KEYS_ROLE),
                runtime
                    .array_from_f32(&[0.0; 2], &[1, 1, 1, 2])
                    .expect("block b"),
            )]),
        ];
        assert!(
            target
                .restore_astro_ssd_prompt_cache_sequence(&runtime, &mismatched_geometry_blocks, 8)
                .is_err(),
            "mismatched head dimension across blocks must fail closed"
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
        bad_boundary.insert(
            qwen4_persisted_tensor_name(3, QWEN4_INDEXER_TAIL_KEYS_ROLE),
            runtime.array_from_f32(&[0.0; 8], &[1, 4, 2]).expect("tail"),
        );
        assert!(
            target
                .absorb_astro_ssd_prompt_cache_boundary(&runtime, &bad_boundary)
                .is_err(),
            "negative token id in restored n-gram context must fail closed"
        );
    }
}
