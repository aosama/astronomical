use std::fs::{self, File};

use model_primitives::performance_attribution::PerformanceAttribution;

use super::write_host_safetensors;
use crate::astro_decoder_state_cache::AstroDecoderStateCachePersistedTensorLayout;
use crate::astro_ssd_prompt_cache::AstroSsdPromptCacheModelContract;
use crate::astro_ssd_prompt_cache::block_manifest::SEQUENCE_STATE_FILE_NAME;
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file::save_direct_safetensors_file_with_name;
use crate::astro_ssd_prompt_cache::host_state_tensor::{
    AstroSsdPromptCacheHostTensor, AstroSsdPromptCacheHostTensorElements,
    AstroSsdPromptCacheHostTensors,
};
use crate::astro_ssd_prompt_cache::persistent_safetensors_header::read_persistent_safetensors_header;
use crate::astro_ssd_prompt_cache::restore_support_tests_support::test_model_contract;

/// A partial tail's token count: real Ornith geometry, small payloads.
const TAIL_TOKEN_COUNT: usize = 8;

fn host_tensor_for_layout(
    persisted_tensor_layout: &AstroDecoderStateCachePersistedTensorLayout,
    block_token_count: usize,
) -> AstroSsdPromptCacheHostTensor {
    let tensor_layout = persisted_tensor_layout.tensor_layout();
    let mut shape = tensor_layout.dimensions().to_vec();
    if let Some(sequence_axis) = tensor_layout.sequence_axis() {
        shape[sequence_axis] = tensor_layout.sequence_element_count_for_tokens(block_token_count);
    }
    let element_count = shape.iter().product();
    let elements = match tensor_layout.dtype() {
        crate::AstroDecoderStateCacheTensorDtype::UInt8 => {
            AstroSsdPromptCacheHostTensorElements::UInt8(
                (0..element_count)
                    .map(|element_index| u8::try_from(element_index % 251).unwrap_or(0))
                    .collect(),
            )
        }
        crate::AstroDecoderStateCacheTensorDtype::Float16
        | crate::AstroDecoderStateCacheTensorDtype::BFloat16 => {
            AstroSsdPromptCacheHostTensorElements::SixteenBit(vec![0x3F80; element_count])
        }
        crate::AstroDecoderStateCacheTensorDtype::Float32 => {
            AstroSsdPromptCacheHostTensorElements::Float32(vec![1.0; element_count])
        }
        crate::AstroDecoderStateCacheTensorDtype::Int32 => {
            AstroSsdPromptCacheHostTensorElements::Int32(vec![7; element_count])
        }
    };
    AstroSsdPromptCacheHostTensor {
        safetensors_dtype_name: tensor_layout.dtype().safetensors_dtype_name(),
        shape,
        elements,
    }
}

fn ornith_sequence_state_tensors(
    model_contract: &AstroSsdPromptCacheModelContract,
    block_token_count: usize,
) -> AstroSsdPromptCacheHostTensors {
    model_contract
        .astro_decoder_state_cache_layout()
        .sequence_tensor_layouts()
        .iter()
        .map(|persisted_tensor_layout| {
            (
                persisted_tensor_layout.persistent_tensor_name(),
                host_tensor_for_layout(persisted_tensor_layout, block_token_count),
            )
        })
        .collect()
}

fn named_host_tensor(
    elements: AstroSsdPromptCacheHostTensorElements,
    shape: Vec<usize>,
) -> AstroSsdPromptCacheHostTensor {
    AstroSsdPromptCacheHostTensor {
        safetensors_dtype_name: "F32",
        shape,
        elements,
    }
}

#[test]
fn should_stage_a_sequence_state_file_at_the_contract_exact_size() {
    let model_contract = test_model_contract();
    let staging_directory = tempfile::tempdir().expect("a staging directory");
    let staged_file = save_direct_safetensors_file_with_name(
        staging_directory.path(),
        SEQUENCE_STATE_FILE_NAME,
        &ornith_sequence_state_tensors(&model_contract, TAIL_TOKEN_COUNT),
        TAIL_TOKEN_COUNT,
        &model_contract,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("the host-written file passes the header and layout validation");
    assert_eq!(
        staged_file.file_size_bytes,
        model_contract
            .sequence_state_file_bytes_for_block_token_count(TAIL_TOKEN_COUNT)
            .expect("the contract sizes a tail")
    );
}

#[test]
fn should_refuse_a_tensor_of_the_wrong_shape_and_leave_no_temporary_file() {
    let model_contract = test_model_contract();
    let staging_directory = tempfile::tempdir().expect("a staging directory");
    // Tensors shaped for one more token than the header records.
    let staging_outcome = save_direct_safetensors_file_with_name(
        staging_directory.path(),
        SEQUENCE_STATE_FILE_NAME,
        &ornith_sequence_state_tensors(&model_contract, TAIL_TOKEN_COUNT + 1),
        TAIL_TOKEN_COUNT,
        &model_contract,
        &mut PerformanceAttribution::disabled(),
    );
    assert!(matches!(
        staging_outcome,
        Err(AstroSsdPromptCacheDiskStoreError::ValidateBlock { .. })
    ));
    assert_eq!(
        fs::read_dir(staging_directory.path())
            .expect("the staging directory reads")
            .count(),
        0
    );
}

#[test]
fn should_lay_out_payloads_largest_first_then_by_name_in_little_endian_order() {
    let output_directory = tempfile::tempdir().expect("an output directory");
    let output_path = output_directory.path().join("ordered.safetensors");
    let mut host_tensors = AstroSsdPromptCacheHostTensors::new();
    host_tensors.insert(
        "b_small".to_owned(),
        named_host_tensor(
            AstroSsdPromptCacheHostTensorElements::Float32(vec![1.0]),
            vec![1],
        ),
    );
    host_tensors.insert(
        "a_small".to_owned(),
        named_host_tensor(
            AstroSsdPromptCacheHostTensorElements::Float32(vec![2.0]),
            vec![1],
        ),
    );
    host_tensors.insert(
        "large".to_owned(),
        named_host_tensor(
            AstroSsdPromptCacheHostTensorElements::Float32(vec![3.0, 4.0]),
            vec![2],
        ),
    );
    let written_byte_count = write_host_safetensors(
        File::create(&output_path).expect("the output file opens"),
        &host_tensors,
        &[("purpose", "test")],
    )
    .expect("the file writes");
    let header = read_persistent_safetensors_header(
        &File::open(&output_path).expect("the output file reopens"),
        &output_path,
    )
    .expect("the header parses");
    assert_eq!(header.tensor_views["large"].data_offsets, [0, 8]);
    assert_eq!(header.tensor_views["a_small"].data_offsets, [8, 12]);
    assert_eq!(header.tensor_views["b_small"].data_offsets, [12, 16]);
    assert_eq!(header.metadata["purpose"], "test");
    let file_bytes = fs::read(&output_path).expect("the file reads");
    assert_eq!(written_byte_count, file_bytes.len() as u64);
    let payload_start = file_bytes.len() - 16;
    assert_eq!(
        &file_bytes[payload_start..payload_start + 4],
        &3.0_f32.to_le_bytes()
    );
}

#[test]
fn should_write_an_empty_tensor_as_a_zero_length_payload() {
    let output_directory = tempfile::tempdir().expect("an output directory");
    let output_path = output_directory.path().join("empty.safetensors");
    let mut host_tensors = AstroSsdPromptCacheHostTensors::new();
    host_tensors.insert(
        "empty".to_owned(),
        named_host_tensor(
            AstroSsdPromptCacheHostTensorElements::Int32(Vec::new()),
            vec![0],
        ),
    );
    write_host_safetensors(
        File::create(&output_path).expect("the output file opens"),
        &host_tensors,
        &[],
    )
    .expect("the file writes");
    let header = read_persistent_safetensors_header(
        &File::open(&output_path).expect("the output file reopens"),
        &output_path,
    )
    .expect("the header parses");
    assert_eq!(header.tensor_views["empty"].data_offsets, [0, 0]);
    assert_eq!(header.data_section_start_bytes, header.file_size_bytes);
}

#[test]
fn should_write_and_validate_a_non_empty_int32_tensor() {
    let output_directory = tempfile::tempdir().expect("an output directory");
    let output_path = output_directory.path().join("int32.safetensors");
    let mut host_tensors = AstroSsdPromptCacheHostTensors::new();
    host_tensors.insert(
        "layer_1_qwen4.ngram_context".to_owned(),
        named_host_tensor(
            AstroSsdPromptCacheHostTensorElements::Int32(vec![42, 99]),
            vec![2],
        ),
    );
    write_host_safetensors(
        File::create(&output_path).expect("the output file opens"),
        &host_tensors,
        &[],
    )
    .expect("the file writes");
    let header = read_persistent_safetensors_header(
        &File::open(&output_path).expect("the output file reopens"),
        &output_path,
    )
    .expect("non-empty I32 tensor header should validate");
    assert_eq!(
        header.tensor_views["layer_1_qwen4.ngram_context"].data_offsets,
        [0, 8]
    );
}

#[test]
fn should_stage_a_grouped_sequence_tensor_at_exact_contract_size_including_zero_block_partial_tail()
{
    let grouped_layout = crate::AstroDecoderStateCacheLayout::new(vec![
        crate::AstroDecoderStateCacheLayerLayout::composite(vec![
            crate::AstroDecoderStateCacheLayerLayout::append_only_attention(
                crate::AstroDecoderStateCacheTensorLayout::sequence(
                    "attention.keys",
                    crate::AstroDecoderStateCacheTensorDtype::BFloat16,
                    vec![1, 2, 0, 8],
                    2,
                ),
                crate::AstroDecoderStateCacheTensorLayout::sequence(
                    "attention.values",
                    crate::AstroDecoderStateCacheTensorDtype::BFloat16,
                    vec![1, 2, 0, 8],
                    2,
                ),
                16,
            ),
            crate::AstroDecoderStateCacheLayerLayout::sequence_tensor(
                crate::AstroDecoderStateCacheTensorLayout::sequence_grouped(
                    "qwen4.indexer_block_keys",
                    crate::AstroDecoderStateCacheTensorDtype::BFloat16,
                    vec![1, 1, 0, 16],
                    2,
                    4,
                ),
            ),
        ]),
    ])
    .expect("grouped layout builds");
    let contract = AstroSsdPromptCacheModelContract::resolve(
        "qwen4-grouped-test".to_owned(),
        "rev1".to_owned(),
        grouped_layout,
        1024,
        1_073_741_824,
        1_073_741_824,
        Some(16),
        1,
    )
    .expect("contract resolves");

    // Check full block (16 tokens -> 4 indexer blocks), partial block (11 -> 2),
    // and sub-block partial tail (3 tokens -> 0 indexer blocks).
    for token_count in [16_usize, 11, 3] {
        let staging_directory = tempfile::tempdir().expect("staging dir");
        let staged_file = save_direct_safetensors_file_with_name(
            staging_directory.path(),
            SEQUENCE_STATE_FILE_NAME,
            &ornith_sequence_state_tensors(&contract, token_count),
            token_count,
            &contract,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("grouped sequence file validates");
        assert_eq!(
            staged_file.file_size_bytes,
            contract
                .sequence_state_file_bytes_for_block_token_count(token_count)
                .expect("exact size for token_count"),
            "token_count={token_count}"
        );
    }
}

fn quantized_k8v5_test_contract() -> AstroSsdPromptCacheModelContract {
    use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;

    // Asymmetric K8V5 test layout: packed UInt8 keys (36 B/head) and values
    // (24 B/head) alongside unquantized BF16 grouped indexer block keys.
    let quantized_layout = crate::AstroDecoderStateCacheLayout::new_with_contract_metadata(
        vec![crate::AstroDecoderStateCacheLayerLayout::composite(vec![
            crate::AstroDecoderStateCacheLayerLayout::append_only_attention(
                crate::AstroDecoderStateCacheTensorLayout::sequence(
                    "attention.keys",
                    crate::AstroDecoderStateCacheTensorDtype::UInt8,
                    vec![1, 2, 0, 36],
                    2,
                ),
                crate::AstroDecoderStateCacheTensorLayout::sequence(
                    "attention.values",
                    crate::AstroDecoderStateCacheTensorDtype::UInt8,
                    vec![1, 2, 0, 24],
                    2,
                ),
                16,
            ),
            crate::AstroDecoderStateCacheLayerLayout::sequence_tensor(
                crate::AstroDecoderStateCacheTensorLayout::sequence_grouped(
                    "qwen4.indexer_block_keys",
                    crate::AstroDecoderStateCacheTensorDtype::BFloat16,
                    vec![1, 1, 0, 16],
                    2,
                    4,
                ),
            ),
        ])],
        AstroDecoderStateCacheKvFormat::K8V5,
        "",
    )
    .expect("quantized K8V5 layout builds");
    AstroSsdPromptCacheModelContract::resolve(
        "qwen4-k8v5-test".to_owned(),
        "rev1".to_owned(),
        quantized_layout,
        1024,
        1_073_741_824,
        1_073_741_824,
        Some(16),
        1,
    )
    .expect("contract resolves")
}

#[test]
fn should_stage_and_round_trip_quantized_uint8_kv_block_at_exact_contract_size() {
    use crate::astro_ssd_prompt_cache::host_safetensors_reader::read_host_safetensors;

    let contract = quantized_k8v5_test_contract();
    // Verify full block (16) and partial tail (7) stage at exact contract size and read back identically.
    for token_count in [16_usize, 7] {
        let staging_directory = tempfile::tempdir().expect("staging dir");
        let expected_host_tensors = ornith_sequence_state_tensors(&contract, token_count);
        let staged_file = save_direct_safetensors_file_with_name(
            staging_directory.path(),
            SEQUENCE_STATE_FILE_NAME,
            &expected_host_tensors,
            token_count,
            &contract,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("quantized K8V5 block validates");
        assert_eq!(
            staged_file.file_size_bytes,
            contract
                .sequence_state_file_bytes_for_block_token_count(token_count)
                .expect("exact size for token_count"),
            "token_count={token_count}"
        );
        let expected_names: Vec<String> = expected_host_tensors.keys().cloned().collect();
        let reopened = File::open(&staged_file.file_path).expect("reopen staged block");
        let restored_host_tensors =
            read_host_safetensors(&reopened, &staged_file.file_path, &expected_names)
                .expect("read back quantized block");
        assert_eq!(restored_host_tensors, expected_host_tensors);
    }
}

#[test]
fn should_round_trip_an_empty_uint8_tensor() {
    use crate::astro_ssd_prompt_cache::host_safetensors_reader::read_host_safetensors;

    // Boundary: zero-element UInt8 tensor through the zero-copy writer fast path.
    let output_directory = tempfile::tempdir().expect("output directory");
    let output_path = output_directory.path().join("empty_u8.safetensors");
    let mut empty_uint8_tensors = AstroSsdPromptCacheHostTensors::new();
    empty_uint8_tensors.insert(
        "layer_0_attention.keys".to_owned(),
        AstroSsdPromptCacheHostTensor {
            safetensors_dtype_name: "U8",
            shape: vec![1, 2, 0, 36],
            elements: AstroSsdPromptCacheHostTensorElements::UInt8(Vec::new()),
        },
    );
    write_host_safetensors(
        File::create(&output_path).expect("create empty u8 file"),
        &empty_uint8_tensors,
        &[],
    )
    .expect("write empty u8 safetensors");
    let reopened = File::open(&output_path).expect("reopen empty u8 file");
    let restored_empty_tensors = read_host_safetensors(
        &reopened,
        &output_path,
        &["layer_0_attention.keys".to_owned()],
    )
    .expect("read back empty u8 tensor");
    assert_eq!(restored_empty_tensors, empty_uint8_tensors);
}

#[test]
fn should_reject_mismatched_dtype_on_quantized_uint8_contract() {
    // Negative: mismatched dtype (BF16 header on a UInt8 quantized contract) is rejected cleanly.
    let contract = quantized_k8v5_test_contract();
    let staging_directory = tempfile::tempdir().expect("staging dir");
    let mut wrong_dtype_tensors = ornith_sequence_state_tensors(&contract, 16);
    let corrupted_keys = wrong_dtype_tensors
        .get_mut("layer_0_attention.keys")
        .expect("keys tensor present");
    corrupted_keys.safetensors_dtype_name = "BF16";
    let staging_outcome = save_direct_safetensors_file_with_name(
        staging_directory.path(),
        SEQUENCE_STATE_FILE_NAME,
        &wrong_dtype_tensors,
        16,
        &contract,
        &mut PerformanceAttribution::disabled(),
    );
    assert!(matches!(
        staging_outcome,
        Err(AstroSsdPromptCacheDiskStoreError::ValidateBlock { .. })
    ));
    assert_eq!(
        fs::read_dir(staging_directory.path())
            .expect("staging dir reads")
            .count(),
        0
    );
}
