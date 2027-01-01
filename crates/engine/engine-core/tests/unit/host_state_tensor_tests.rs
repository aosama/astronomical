use engine_core::astro_ssd_prompt_cache::host_io::host_state_tensor::{
    AstroSsdPromptCacheHostTensor, AstroSsdPromptCacheHostTensorElements,
    AstroSsdPromptCacheHostTensors, host_tensors_payload_byte_count,
};

fn host_tensor(elements: AstroSsdPromptCacheHostTensorElements) -> AstroSsdPromptCacheHostTensor {
    AstroSsdPromptCacheHostTensor {
        safetensors_dtype_name: "BF16",
        shape: vec![2, 2],
        elements,
    }
}

#[test]
fn should_count_two_bytes_an_element_for_sixteen_bit_state() {
    let tensor = host_tensor(AstroSsdPromptCacheHostTensorElements::SixteenBit(vec![
        1, 2, 3, 4,
    ]));
    assert_eq!(tensor.payload_byte_count(), 8);
    assert_eq!(tensor.element_count(), 4);
}

#[test]
fn should_count_four_bytes_an_element_for_thirty_two_bit_state() {
    let float_tensor = host_tensor(AstroSsdPromptCacheHostTensorElements::Float32(vec![
        1.0, 2.0,
    ]));
    let integer_tensor = host_tensor(AstroSsdPromptCacheHostTensorElements::Int32(vec![7]));
    assert_eq!(float_tensor.payload_byte_count(), 8);
    assert_eq!(integer_tensor.payload_byte_count(), 4);
}

#[test]
fn should_append_little_endian_bytes_for_the_requested_elements_only() {
    let tensor = host_tensor(AstroSsdPromptCacheHostTensorElements::SixteenBit(vec![
        0x0102, 0x0304, 0x0506,
    ]));
    let mut payload_bytes = Vec::new();
    tensor.append_little_endian_bytes(1..3, &mut payload_bytes);
    assert_eq!(payload_bytes, vec![0x04, 0x03, 0x06, 0x05]);
}

#[test]
fn should_append_nothing_for_an_empty_element_range() {
    let tensor = host_tensor(AstroSsdPromptCacheHostTensorElements::Float32(vec![1.5]));
    let mut payload_bytes = vec![9];
    tensor.append_little_endian_bytes(1..1, &mut payload_bytes);
    assert_eq!(payload_bytes, vec![9]);
}

#[test]
fn should_count_one_byte_an_element_and_copy_requested_range_for_uint8_state() {
    let tensor = AstroSsdPromptCacheHostTensor {
        safetensors_dtype_name: "U8",
        shape: vec![1, 1, 2, 4],
        elements: AstroSsdPromptCacheHostTensorElements::UInt8(vec![
            0x00, 0x11, 0x22, 0x33, 0x7F, 0x80, 0xFE, 0xFF,
        ]),
    };
    assert_eq!(tensor.payload_byte_count(), 8);
    assert_eq!(tensor.element_count(), 8);
    let mut payload_bytes = Vec::new();
    tensor.append_little_endian_bytes(2..6, &mut payload_bytes);
    assert_eq!(payload_bytes, vec![0x22, 0x33, 0x7F, 0x80]);
    // Boundary: empty slice appends nothing.
    tensor.append_little_endian_bytes(6..6, &mut payload_bytes);
    assert_eq!(payload_bytes.len(), 4);
}

#[test]
fn should_sum_the_payload_of_every_tensor_and_zero_for_none() {
    let mut host_tensors = AstroSsdPromptCacheHostTensors::new();
    assert_eq!(host_tensors_payload_byte_count(&host_tensors), 0);
    host_tensors.insert(
        "keys".to_owned(),
        host_tensor(AstroSsdPromptCacheHostTensorElements::SixteenBit(vec![
            0;
            3
        ])),
    );
    host_tensors.insert(
        "quantized_values".to_owned(),
        AstroSsdPromptCacheHostTensor {
            safetensors_dtype_name: "U8",
            shape: vec![4],
            elements: AstroSsdPromptCacheHostTensorElements::UInt8(vec![1, 2, 3, 4]),
        },
    );
    host_tensors.insert(
        "state".to_owned(),
        host_tensor(AstroSsdPromptCacheHostTensorElements::Float32(vec![0.0; 2])),
    );
    assert_eq!(host_tensors_payload_byte_count(&host_tensors), 18);
}

#[cfg(feature = "direct-mlx")]
fn initialize_mlx_test_runtime() -> runtime_integration::MlxRuntime {
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};

    MlxRuntime::initialize(MlxMemoryLimits::new(1 << 28, 1 << 26).expect("limits"))
        .expect("MLX test runtime initializes")
}

#[cfg(feature = "direct-mlx")]
fn uint8_mlx_array(
    runtime: &runtime_integration::MlxRuntime,
    raw_bytes: &[u8],
    shape: &[i32],
) -> mlx_bridge::MlxArray {
    let widened_byte_values: Vec<i32> = raw_bytes.iter().copied().map(i32::from).collect();
    let integer_array = runtime
        .array_from_i32(&widened_byte_values, shape)
        .expect("i32 array");
    runtime
        .astype(&integer_array, mlx_bridge::MlxDtype::UInt8)
        .expect("cast to UInt8")
}

#[cfg(feature = "direct-mlx")]
#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_copy_uint8_mlx_tensors_to_host_and_reject_unsupported_mlx_dtypes() {
    use std::collections::HashMap;

    use mlx_bridge::MlxDtype;

    use engine_core::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
    use engine_core::astro_ssd_prompt_cache::host_io::host_state_tensor::copy_state_tensors_to_host;

    let runtime = initialize_mlx_test_runtime();
    let expected_bytes = vec![0_u8, 17, 128, 255, 42, 99, 7, 200];
    let mut state_tensors = HashMap::new();
    state_tensors.insert(
        "layer_0_attention.keys".to_owned(),
        uint8_mlx_array(&runtime, &expected_bytes, &[1, 1, 2, 4]),
    );

    let host_tensors =
        copy_state_tensors_to_host(&runtime, &state_tensors).expect("copy u8 to host");
    let copied_keys = &host_tensors["layer_0_attention.keys"];
    assert_eq!(copied_keys.safetensors_dtype_name, "U8");
    assert_eq!(copied_keys.shape, vec![1, 1, 2, 4]);
    assert_eq!(
        copied_keys.elements,
        AstroSsdPromptCacheHostTensorElements::UInt8(expected_bytes)
    );

    // Negative: truly unsupported dtype (Bool) must still be rejected cleanly.
    let unsupported_bool_tensor = runtime.zeros(&[2], MlxDtype::Bool).expect("bool array");
    let mut unsupported_state_tensors = HashMap::new();
    unsupported_state_tensors.insert("layer_0_bad".to_owned(), unsupported_bool_tensor);
    let unsupported_dtype_error = copy_state_tensors_to_host(&runtime, &unsupported_state_tensors)
        .expect_err("bool dtype must be rejected");
    assert!(matches!(
        unsupported_dtype_error,
        AstroSsdPromptCacheDiskStoreError::UnsupportedHostTensorDtype { .. }
    ));
}

#[cfg(feature = "direct-mlx")]
#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_round_trip_uint8_host_safetensors_through_mlx_loader() {
    use std::collections::HashMap;
    use std::fs::File;

    use mlx_bridge::MlxDtype;

    use engine_core::astro_ssd_prompt_cache::host_io::host_state_tensor::copy_state_tensors_to_host;
    use engine_core::astro_ssd_prompt_cache::host_safetensors_writer::write_host_safetensors;

    let runtime = initialize_mlx_test_runtime();
    let expected_bytes = vec![0_u8, 1, 63, 127, 128, 192, 254, 255];
    let mut state_tensors = HashMap::new();
    state_tensors.insert(
        "layer_0_attention.keys".to_owned(),
        uint8_mlx_array(&runtime, &expected_bytes, &[1, 1, 2, 4]),
    );
    let host_tensors =
        copy_state_tensors_to_host(&runtime, &state_tensors).expect("copy u8 to host");

    let staging_directory = tempfile::tempdir().expect("staging directory");
    let file_path = staging_directory.path().join("quantized_block.safetensors");
    let output_file = File::create(&file_path).expect("create safetensors");
    write_host_safetensors(output_file, &host_tensors, &[("kv_cache_format", "k8v5")])
        .expect("write safetensors");

    let input_file = File::open(&file_path).expect("reopen safetensors");
    let loaded_safetensors = runtime
        .load_safetensors(input_file, None)
        .expect("MLX loads U8 safetensors");
    let restored_keys_tensor = loaded_safetensors
        .tensor("layer_0_attention.keys")
        .expect("restored keys tensor");
    assert_eq!(restored_keys_tensor.dtype(), MlxDtype::UInt8);
    assert_eq!(restored_keys_tensor.shape(), vec![1, 1, 2, 4]);
    assert_eq!(
        restored_keys_tensor.to_vec_u8().expect("read u8 bytes"),
        expected_bytes
    );
}
