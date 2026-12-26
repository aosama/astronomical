//! Validated foreign-call wrappers isolating all `unsafe` FFI boundaries for
//! the weak-linked `CoreAI.framework` Swift bridge.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::time::Duration;

use super::error::{CORE_AI_ERROR_CAPACITY, CoreAiError, DEFAULT_BOOKMARK_BUFFER_CAPACITY};
use super::ffi;

pub(super) fn c_string_from_text(text: &str) -> Result<CString, CoreAiError> {
    CString::new(text.as_bytes()).map_err(|_| CoreAiError::InteriorNul)
}

pub(super) fn c_string_from_path(path: &Path) -> Result<CString, CoreAiError> {
    c_string_from_text(&path.to_string_lossy())
}

pub(super) fn decode_error_buffer(buffer: &[c_char]) -> String {
    let nul_index = buffer
        .iter()
        .position(|&ch| ch == 0)
        .unwrap_or(buffer.len());
    let raw_bytes: Vec<u8> = buffer[..nul_index].iter().map(|&ch| ch as u8).collect();
    let message = String::from_utf8_lossy(&raw_bytes).trim().to_owned();
    if message.is_empty() {
        "unknown CoreAI bridge error".to_owned()
    } else {
        message
    }
}

pub(super) fn query_is_available() -> bool {
    // SAFETY: stateless C entry point taking no pointers.
    unsafe { ffi::astronomical_core_ai_is_available() != 0 }
}

pub(super) fn query_has_neural_engine_compute() -> bool {
    // SAFETY: stateless C entry point taking no pointers.
    unsafe { ffi::astronomical_core_ai_has_neural_engine_compute() != 0 }
}

pub(super) fn query_device_architecture_name() -> Option<String> {
    let mut buffer = [0 as c_char; 128];
    // SAFETY: `buffer` is writable for its full 128-byte capacity.
    let status = unsafe {
        ffi::astronomical_core_ai_device_architecture_name(
            buffer.as_mut_ptr(),
            u32::try_from(buffer.len()).unwrap_or(u32::MAX),
        )
    };
    if status != 0 {
        return None;
    }
    // SAFETY: the bridge NUL-terminates `buffer` on status == 0.
    let text = unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .trim()
        .to_owned();
    (!text.is_empty()).then_some(text)
}

pub(super) fn load_model_handle(
    model_path: &Path,
    prefer_neural_engine: bool,
) -> Result<NonNull<c_void>, CoreAiError> {
    let c_path = c_string_from_path(model_path)?;
    let mut error_buffer = [0 as c_char; CORE_AI_ERROR_CAPACITY];
    // SAFETY: `c_path` is NUL-terminated and `error_buffer` is writable for its capacity.
    let raw_handle = unsafe {
        ffi::astronomical_core_ai_load_model(
            c_path.as_ptr(),
            i32::from(prefer_neural_engine),
            error_buffer.as_mut_ptr(),
            CORE_AI_ERROR_CAPACITY as u32,
        )
    };
    NonNull::new(raw_handle).ok_or_else(|| CoreAiError::Load(decode_error_buffer(&error_buffer)))
}

pub(super) fn specialize_model_handle(
    model_path: &Path,
    app_group_id: Option<&str>,
    persistent_policy: bool,
    prefer_neural_engine: bool,
) -> Result<(NonNull<c_void>, Vec<u8>), CoreAiError> {
    let c_path = c_string_from_path(model_path)?;
    let c_group = app_group_id.map(c_string_from_text).transpose()?;
    let group_ptr = c_group.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
    let mut bookmark_buffer = vec![0_u8; DEFAULT_BOOKMARK_BUFFER_CAPACITY];
    let mut bookmark_length = 0_u64;
    let mut error_buffer = [0 as c_char; CORE_AI_ERROR_CAPACITY];
    // SAFETY: all pointers and capacities are valid for the duration of this synchronous call.
    let raw_handle = unsafe {
        ffi::astronomical_core_ai_specialize_model(
            c_path.as_ptr(),
            group_ptr,
            i32::from(persistent_policy),
            i32::from(prefer_neural_engine),
            bookmark_buffer.as_mut_ptr(),
            u32::try_from(bookmark_buffer.len()).unwrap_or(u32::MAX),
            &mut bookmark_length,
            error_buffer.as_mut_ptr(),
            CORE_AI_ERROR_CAPACITY as u32,
        )
    };
    let handle = NonNull::new(raw_handle)
        .ok_or_else(|| CoreAiError::Specialize(decode_error_buffer(&error_buffer)))?;
    let used_length = usize::try_from(bookmark_length).unwrap_or(0);
    bookmark_buffer.truncate(used_length);
    Ok((handle, bookmark_buffer))
}

pub(super) fn resolve_bookmark_handle(bookmark: &[u8]) -> Result<NonNull<c_void>, CoreAiError> {
    if bookmark.is_empty() {
        return Err(CoreAiError::Bookmark(
            "bookmark bytes cannot be empty".into(),
        ));
    }
    let mut error_buffer = [0 as c_char; CORE_AI_ERROR_CAPACITY];
    // SAFETY: `bookmark` slice and `error_buffer` remain valid across the call.
    let raw_handle = unsafe {
        ffi::astronomical_core_ai_resolve_bookmark(
            bookmark.as_ptr(),
            bookmark.len() as u64,
            error_buffer.as_mut_ptr(),
            CORE_AI_ERROR_CAPACITY as u32,
        )
    };
    NonNull::new(raw_handle)
        .ok_or_else(|| CoreAiError::Bookmark(decode_error_buffer(&error_buffer)))
}

pub(super) fn delete_bookmark_entry(bookmark: &[u8]) -> Result<(), CoreAiError> {
    if bookmark.is_empty() {
        return Err(CoreAiError::Bookmark(
            "bookmark bytes cannot be empty".into(),
        ));
    }
    let mut error_buffer = [0 as c_char; CORE_AI_ERROR_CAPACITY];
    // SAFETY: `bookmark` slice and `error_buffer` remain valid across the call.
    let status = unsafe {
        ffi::astronomical_core_ai_delete_cached_bookmark(
            bookmark.as_ptr(),
            bookmark.len() as u64,
            error_buffer.as_mut_ptr(),
            CORE_AI_ERROR_CAPACITY as u32,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(CoreAiError::Bookmark(decode_error_buffer(&error_buffer)))
    }
}

pub(super) fn read_model_function_names_json(
    model_handle: NonNull<c_void>,
) -> Result<String, CoreAiError> {
    let mut needed = 0_u64;
    // SAFETY: querying required byte count with null buffer and zero capacity.
    let probe = unsafe {
        ffi::astronomical_core_ai_model_function_names_json(
            model_handle.as_ptr(),
            std::ptr::null_mut(),
            0,
            &mut needed,
        )
    };
    if probe == -1 || needed == 0 {
        return Err(CoreAiError::MetadataDecode(
            "CoreAI could not serialize model function names".into(),
        ));
    }
    let capacity = usize::try_from(needed).unwrap_or(0);
    let mut buffer = vec![0 as c_char; capacity];
    // SAFETY: `buffer` has `capacity == needed` writable bytes.
    let status = unsafe {
        ffi::astronomical_core_ai_model_function_names_json(
            model_handle.as_ptr(),
            buffer.as_mut_ptr(),
            u32::try_from(capacity).unwrap_or(u32::MAX),
            &mut needed,
        )
    };
    if status != 0 {
        return Err(CoreAiError::MetadataDecode(
            "CoreAI function names buffer read failed".into(),
        ));
    }
    Ok(decode_error_buffer(&buffer))
}

pub(super) fn read_function_descriptor_json(
    model_handle: NonNull<c_void>,
    function_name: &str,
) -> Result<String, CoreAiError> {
    let c_name = c_string_from_text(function_name)?;
    let mut needed = 0_u64;
    // SAFETY: querying required byte count with null output buffer.
    let probe = unsafe {
        ffi::astronomical_core_ai_model_function_descriptor_json(
            model_handle.as_ptr(),
            c_name.as_ptr(),
            std::ptr::null_mut(),
            0,
            &mut needed,
        )
    };
    if probe == -1 || needed == 0 {
        return Err(CoreAiError::Function(format!(
            "CoreAI model has no descriptor for function `{function_name}`"
        )));
    }
    let capacity = usize::try_from(needed).unwrap_or(0);
    let mut buffer = vec![0 as c_char; capacity];
    // SAFETY: `buffer` has `capacity == needed` writable bytes.
    let status = unsafe {
        ffi::astronomical_core_ai_model_function_descriptor_json(
            model_handle.as_ptr(),
            c_name.as_ptr(),
            buffer.as_mut_ptr(),
            u32::try_from(capacity).unwrap_or(u32::MAX),
            &mut needed,
        )
    };
    if status != 0 {
        return Err(CoreAiError::MetadataDecode(
            "CoreAI function descriptor buffer read failed".into(),
        ));
    }
    Ok(decode_error_buffer(&buffer))
}

pub(super) fn release_model_handle(model_handle: NonNull<c_void>) {
    // SAFETY: called once from `CoreAiModel::drop`.
    unsafe { ffi::astronomical_core_ai_model_release(model_handle.as_ptr()) };
}

pub(super) fn load_function_handle(
    model_handle: NonNull<c_void>,
    function_name: &str,
) -> Result<NonNull<c_void>, CoreAiError> {
    let c_name = c_string_from_text(function_name)?;
    let mut error_buffer = [0 as c_char; CORE_AI_ERROR_CAPACITY];
    // SAFETY: `model_handle` is live and `c_name` + `error_buffer` are valid.
    let raw_handle = unsafe {
        ffi::astronomical_core_ai_function_load(
            model_handle.as_ptr(),
            c_name.as_ptr(),
            error_buffer.as_mut_ptr(),
            CORE_AI_ERROR_CAPACITY as u32,
        )
    };
    NonNull::new(raw_handle)
        .ok_or_else(|| CoreAiError::Function(decode_error_buffer(&error_buffer)))
}

pub(super) fn reset_function_states(function_handle: NonNull<c_void>) -> Result<(), CoreAiError> {
    // SAFETY: `function_handle` is owned by `CoreAiFunction`.
    let status =
        unsafe { ffi::astronomical_core_ai_function_reset_states(function_handle.as_ptr()) };
    if status == 0 {
        Ok(())
    } else {
        Err(CoreAiError::Function(
            "failed to zero persistent CoreAI function states".into(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_function_fp16(
    function_handle: NonNull<c_void>,
    input_name_ptrs: &[*const c_char],
    input_shapes_flat: &[i64],
    input_ranks: &[u32],
    input_buffer_ptrs: &[*const u16],
    input_element_counts: &[u64],
    output_name_ptrs: &[*const c_char],
    output_buffer_ptrs: &[*mut u16],
    output_element_counts: &[u64],
) -> Result<Duration, CoreAiError> {
    let mut elapsed_nanos = 0_u64;
    let mut error_buffer = [0 as c_char; CORE_AI_ERROR_CAPACITY];
    // SAFETY: caller holds CStrings and fp16 slices alive across this synchronous call.
    let status = unsafe {
        ffi::astronomical_core_ai_function_run_fp16(
            function_handle.as_ptr(),
            input_name_ptrs.as_ptr(),
            input_shapes_flat.as_ptr(),
            input_ranks.as_ptr(),
            input_buffer_ptrs.as_ptr(),
            input_element_counts.as_ptr(),
            u32::try_from(input_name_ptrs.len()).unwrap_or(u32::MAX),
            output_name_ptrs.as_ptr(),
            output_buffer_ptrs.as_ptr(),
            output_element_counts.as_ptr(),
            u32::try_from(output_name_ptrs.len()).unwrap_or(u32::MAX),
            &mut elapsed_nanos,
            error_buffer.as_mut_ptr(),
            CORE_AI_ERROR_CAPACITY as u32,
        )
    };
    if status == 0 {
        Ok(Duration::from_nanos(elapsed_nanos))
    } else {
        Err(CoreAiError::Function(decode_error_buffer(&error_buffer)))
    }
}

pub(super) fn release_function_handle(function_handle: NonNull<c_void>) {
    // SAFETY: called once from `CoreAiFunction::drop`.
    unsafe { ffi::astronomical_core_ai_function_release(function_handle.as_ptr()) };
}
