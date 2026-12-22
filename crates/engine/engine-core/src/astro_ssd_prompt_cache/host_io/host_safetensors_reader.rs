//! Reads validated `astro_ssd_prompt_cache` safetensors block files directly
//! into host-owned tensors without touching MLX, so non-MLX engines (such as
//! pure Apple Neural Engine `bonsai-ane`) share the exact same on-disk block
//! store, quota manager, and header validation as MLX engines.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use memory_policy::safetensors::SafetensorsTensorView;

use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::host_state_tensor::{
    AstroSsdPromptCacheHostTensor, AstroSsdPromptCacheHostTensorElements,
    AstroSsdPromptCacheHostTensors,
};
use crate::astro_ssd_prompt_cache::persistent_safetensors_header::read_persistent_safetensors_header;

/// Reads every tensor listed in `expected_tensor_names` from `input_file` into
/// host memory using positional reads (`pread`), preserving the file offset.
///
/// Callers must validate the model-bound safetensors header before invoking
/// this reader so wrong-model geometry is rejected before allocating payload
/// buffers.
pub fn read_host_safetensors(
    input_file: &File,
    file_path: &Path,
    expected_tensor_names: &[String],
) -> Result<AstroSsdPromptCacheHostTensors, AstroSsdPromptCacheDiskStoreError> {
    let header = read_persistent_safetensors_header(input_file, file_path).map_err(|source| {
        AstroSsdPromptCacheDiskStoreError::ReadSafetensorsHost {
            block_file_path: file_path.to_path_buf(),
            reason: format!("failed to parse safetensors header: {source}"),
        }
    })?;
    let mut host_tensors =
        AstroSsdPromptCacheHostTensors::with_capacity(expected_tensor_names.len());
    for tensor_name in expected_tensor_names {
        let Some(tensor_view) = header.tensor_views.get(tensor_name) else {
            return Err(AstroSsdPromptCacheDiskStoreError::ReadSafetensorsHost {
                block_file_path: file_path.to_path_buf(),
                reason: format!("missing expected tensor {tensor_name:?} in safetensors header"),
            });
        };
        let host_tensor = read_single_host_tensor(
            input_file,
            file_path,
            tensor_name,
            tensor_view,
            header.data_section_start_bytes,
            header.file_size_bytes,
        )?;
        host_tensors.insert(tensor_name.clone(), host_tensor);
    }
    Ok(host_tensors)
}

fn read_single_host_tensor(
    input_file: &File,
    file_path: &Path,
    tensor_name: &str,
    tensor_view: &SafetensorsTensorView,
    data_section_start_bytes: u64,
    file_size_bytes: u64,
) -> Result<AstroSsdPromptCacheHostTensor, AstroSsdPromptCacheDiskStoreError> {
    let (safetensors_dtype_name, element_width_bytes) =
        resolve_supported_host_dtype(tensor_name, &tensor_view.dtype)?;
    let (file_start_offset, payload_byte_count) = validated_payload_range(
        file_path,
        tensor_name,
        tensor_view,
        data_section_start_bytes,
        file_size_bytes,
        element_width_bytes,
    )?;
    let mut raw_payload_bytes = vec![0_u8; payload_byte_count];
    input_file
        .read_exact_at(&mut raw_payload_bytes, file_start_offset)
        .map_err(
            |source| AstroSsdPromptCacheDiskStoreError::ReadSafetensorsHost {
                block_file_path: file_path.to_path_buf(),
                reason: format!("failed to read payload for tensor {tensor_name:?}: {source}"),
            },
        )?;
    let elements = decode_little_endian_elements(safetensors_dtype_name, raw_payload_bytes);
    Ok(AstroSsdPromptCacheHostTensor {
        safetensors_dtype_name,
        shape: tensor_view.shape.clone(),
        elements,
    })
}

fn resolve_supported_host_dtype(
    tensor_name: &str,
    dtype_name: &str,
) -> Result<(&'static str, usize), AstroSsdPromptCacheDiskStoreError> {
    match dtype_name {
        "U8" => Ok(("U8", 1)),
        "F16" => Ok(("F16", 2)),
        "BF16" => Ok(("BF16", 2)),
        "F32" => Ok(("F32", 4)),
        "I32" => Ok(("I32", 4)),
        unsupported => Err(
            AstroSsdPromptCacheDiskStoreError::UnsupportedHostTensorDtype {
                tensor_name: tensor_name.to_owned(),
                dtype_description: unsupported.to_owned(),
            },
        ),
    }
}

fn validated_payload_range(
    file_path: &Path,
    tensor_name: &str,
    tensor_view: &SafetensorsTensorView,
    data_section_start_bytes: u64,
    file_size_bytes: u64,
    element_width_bytes: usize,
) -> Result<(u64, usize), AstroSsdPromptCacheDiskStoreError> {
    let (file_start_offset, payload_byte_count) = validated_file_byte_bounds(
        file_path,
        tensor_name,
        tensor_view,
        data_section_start_bytes,
        file_size_bytes,
    )?;
    let expected_byte_count = validated_shape_byte_count(
        file_path,
        tensor_name,
        &tensor_view.shape,
        element_width_bytes,
    )?;
    if payload_byte_count != expected_byte_count {
        return Err(read_host_error(
            file_path,
            format!(
                "tensor {tensor_name:?} byte length {payload_byte_count} does not match shape/dtype bytes {expected_byte_count}"
            ),
        ));
    }
    Ok((file_start_offset, payload_byte_count))
}

fn validated_file_byte_bounds(
    file_path: &Path,
    tensor_name: &str,
    tensor_view: &SafetensorsTensorView,
    data_section_start_bytes: u64,
    file_size_bytes: u64,
) -> Result<(u64, usize), AstroSsdPromptCacheDiskStoreError> {
    let start_offset = tensor_view.data_start_offset();
    let end_offset = tensor_view.data_end_offset();
    let byte_length_u64 = end_offset.checked_sub(start_offset).ok_or_else(|| {
        read_host_error(
            file_path,
            format!(
                "tensor {tensor_name:?} has inverted data_offsets [{start_offset}, {end_offset}]"
            ),
        )
    })?;
    let file_start_offset = data_section_start_bytes
        .checked_add(start_offset)
        .ok_or_else(|| {
            read_host_error(
                file_path,
                format!("tensor {tensor_name:?} start offset overflowed"),
            )
        })?;
    let file_end_offset = data_section_start_bytes
        .checked_add(end_offset)
        .ok_or_else(|| {
            read_host_error(
                file_path,
                format!("tensor {tensor_name:?} end offset overflowed"),
            )
        })?;
    if file_end_offset > file_size_bytes {
        return Err(read_host_error(
            file_path,
            format!(
                "tensor {tensor_name:?} payload end {file_end_offset} exceeds file size {file_size_bytes}"
            ),
        ));
    }
    let payload_byte_count = usize::try_from(byte_length_u64).map_err(|_| {
        read_host_error(
            file_path,
            format!("tensor {tensor_name:?} byte length exceeds addressable host memory"),
        )
    })?;
    Ok((file_start_offset, payload_byte_count))
}

fn validated_shape_byte_count(
    file_path: &Path,
    tensor_name: &str,
    shape: &[usize],
    element_width_bytes: usize,
) -> Result<usize, AstroSsdPromptCacheDiskStoreError> {
    let expected_element_count = shape
        .iter()
        .try_fold(1_usize, |product, &dimension| {
            product.checked_mul(dimension)
        })
        .ok_or_else(|| {
            read_host_error(
                file_path,
                format!("tensor {tensor_name:?} shape element count overflowed"),
            )
        })?;
    expected_element_count
        .checked_mul(element_width_bytes)
        .ok_or_else(|| {
            read_host_error(
                file_path,
                format!("tensor {tensor_name:?} byte count overflowed"),
            )
        })
}

fn read_host_error(file_path: &Path, reason: String) -> AstroSsdPromptCacheDiskStoreError {
    AstroSsdPromptCacheDiskStoreError::ReadSafetensorsHost {
        block_file_path: file_path.to_path_buf(),
        reason,
    }
}

fn decode_little_endian_elements(
    safetensors_dtype_name: &'static str,
    raw_payload_bytes: Vec<u8>,
) -> AstroSsdPromptCacheHostTensorElements {
    match safetensors_dtype_name {
        // Move the owned byte buffer directly to avoid a second allocation and
        // copy when restoring packed quantized KV slabs.
        "U8" => AstroSsdPromptCacheHostTensorElements::UInt8(raw_payload_bytes),
        "F16" | "BF16" => {
            let elements = raw_payload_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes)
                .collect();
            AstroSsdPromptCacheHostTensorElements::SixteenBit(elements)
        }
        "F32" => {
            let elements = raw_payload_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            AstroSsdPromptCacheHostTensorElements::Float32(elements)
        }
        "I32" => {
            let elements = raw_payload_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect();
            AstroSsdPromptCacheHostTensorElements::Int32(elements)
        }
        _ => unreachable!("dtype was validated by resolve_supported_host_dtype"),
    }
}

#[cfg(test)]
#[path = "host_safetensors_reader_tests.rs"]
mod host_safetensors_reader_tests;
