use std::fs::{File, OpenOptions};
use std::io::Write;

use engine_core::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use engine_core::astro_ssd_prompt_cache::host_io::host_safetensors_reader::read_host_safetensors;
use engine_core::astro_ssd_prompt_cache::host_safetensors_writer::write_host_safetensors;
use engine_core::astro_ssd_prompt_cache::host_state_tensor::{
    AstroSsdPromptCacheHostTensor, AstroSsdPromptCacheHostTensorElements,
    AstroSsdPromptCacheHostTensors,
};

#[test]
fn should_round_trip_u8_f16_bf16_f32_and_i32_host_tensors_losslessly() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let file_path = temp_dir.path().join("state.safetensors");
    let mut written = AstroSsdPromptCacheHostTensors::new();
    written.insert(
        "layer.0.quantized_kv".to_owned(),
        AstroSsdPromptCacheHostTensor {
            safetensors_dtype_name: "U8",
            shape: vec![1, 2, 2],
            elements: AstroSsdPromptCacheHostTensorElements::UInt8(vec![0, 1, 127, 255]),
        },
    );
    written.insert(
        "layer.0.ane_packed_kv".to_owned(),
        AstroSsdPromptCacheHostTensor {
            safetensors_dtype_name: "F16",
            shape: vec![2, 3],
            elements: AstroSsdPromptCacheHostTensorElements::SixteenBit(vec![
                0x3C00, 0x4000, 0xBC00, 0x0000, 0x7BFF, 0x0400,
            ]),
        },
    );
    written.insert(
        "layer.1.bf16_state".to_owned(),
        AstroSsdPromptCacheHostTensor {
            safetensors_dtype_name: "BF16",
            shape: vec![1, 2],
            elements: AstroSsdPromptCacheHostTensorElements::SixteenBit(vec![0x3F80, 0xBF80]),
        },
    );
    written.insert(
        "layer.2.fp32_state".to_owned(),
        AstroSsdPromptCacheHostTensor {
            safetensors_dtype_name: "F32",
            shape: vec![2],
            elements: AstroSsdPromptCacheHostTensorElements::Float32(vec![1.25, -42.5]),
        },
    );
    written.insert(
        "layer.3.i32_state".to_owned(),
        AstroSsdPromptCacheHostTensor {
            safetensors_dtype_name: "I32",
            shape: vec![3],
            elements: AstroSsdPromptCacheHostTensorElements::Int32(vec![-7, 0, 123_456]),
        },
    );
    let output_file = File::create(&file_path).expect("create safetensors");
    write_host_safetensors(output_file, &written, &[("format_version", "5")]).expect("write");

    let expected_names: Vec<String> = written.keys().cloned().collect();
    let input_file = File::open(&file_path).expect("open safetensors");
    let read_back = read_host_safetensors(&input_file, &file_path, &expected_names).expect("read");
    assert_eq!(read_back, written);

    // Boundary case: empty expected tensor list returns empty map cleanly.
    let empty = read_host_safetensors(&input_file, &file_path, &[]).expect("empty read");
    assert!(empty.is_empty());
}

#[test]
fn should_reject_missing_truncated_and_unsupported_dtype_host_safetensors() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let file_path = temp_dir.path().join("state.safetensors");
    let mut written = AstroSsdPromptCacheHostTensors::new();
    written.insert(
        "layer.0.ane_packed_kv".to_owned(),
        AstroSsdPromptCacheHostTensor {
            safetensors_dtype_name: "F16",
            shape: vec![2, 2],
            elements: AstroSsdPromptCacheHostTensorElements::SixteenBit(vec![1, 2, 3, 4]),
        },
    );
    let output_file = File::create(&file_path).expect("create");
    write_host_safetensors(output_file, &written, &[]).expect("write");

    // Negative: missing expected tensor.
    let input_file = File::open(&file_path).expect("open");
    let missing_err =
        read_host_safetensors(&input_file, &file_path, &["layer.99.missing".to_owned()])
            .expect_err("missing tensor must fail");
    assert!(matches!(
        missing_err,
        AstroSsdPromptCacheDiskStoreError::ReadSafetensorsHost { .. }
    ));

    // Negative: truncated payload bytes.
    let truncated_len = input_file.metadata().expect("metadata").len() - 2;
    drop(input_file);
    OpenOptions::new()
        .write(true)
        .open(&file_path)
        .expect("open for truncate")
        .set_len(truncated_len)
        .expect("truncate");
    let truncated_file = File::open(&file_path).expect("reopen truncated");
    let truncated_err = read_host_safetensors(
        &truncated_file,
        &file_path,
        &["layer.0.ane_packed_kv".to_owned()],
    )
    .expect_err("truncated payload must fail");
    assert!(matches!(
        truncated_err,
        AstroSsdPromptCacheDiskStoreError::ReadSafetensorsHost { .. }
    ));

    // Negative: unsupported dtype (`F64`) in header.
    let unsupported_path = temp_dir.path().join("f64.safetensors");
    let header_json = br#"{"bad":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#;
    let mut raw_file = File::create(&unsupported_path).expect("create f64");
    raw_file
        .write_all(&(header_json.len() as u64).to_le_bytes())
        .expect("write len");
    raw_file.write_all(header_json).expect("write header");
    raw_file
        .write_all(&1.0_f64.to_le_bytes())
        .expect("write bytes");
    drop(raw_file);
    let f64_file = File::open(&unsupported_path).expect("open f64");
    let dtype_err = read_host_safetensors(&f64_file, &unsupported_path, &["bad".to_owned()])
        .expect_err("F64 dtype must fail");
    assert!(matches!(
        dtype_err,
        AstroSsdPromptCacheDiskStoreError::UnsupportedHostTensorDtype { .. }
    ));
}
