//! Raw C ABI declarations for `native/core_ai_bridge.swift` and
//! `native/core_ai_unavailable.c`.

#![allow(unsafe_code)]

use std::ffi::{c_char, c_void};

unsafe extern "C" {
    pub fn astronomical_core_ai_is_available() -> i32;

    pub fn astronomical_core_ai_has_neural_engine_compute() -> i32;

    pub fn astronomical_core_ai_device_architecture_name(buffer: *mut c_char, capacity: u32)
    -> i32;

    pub fn astronomical_core_ai_load_model(
        model_path: *const c_char,
        prefer_neural_engine: i32,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> *mut c_void;

    #[allow(clippy::too_many_arguments)]
    pub fn astronomical_core_ai_specialize_model(
        model_path: *const c_char,
        app_group_id: *const c_char,
        persistent_policy: i32,
        prefer_neural_engine: i32,
        bookmark_buffer: *mut u8,
        bookmark_capacity: u32,
        bookmark_length_out: *mut u64,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> *mut c_void;

    pub fn astronomical_core_ai_resolve_bookmark(
        bookmark_bytes: *const u8,
        bookmark_length: u64,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> *mut c_void;

    pub fn astronomical_core_ai_delete_cached_bookmark(
        bookmark_bytes: *const u8,
        bookmark_length: u64,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> i32;

    pub fn astronomical_core_ai_model_function_names_json(
        model_handle: *const c_void,
        out_buffer: *mut c_char,
        out_capacity: u32,
        needed_length_out: *mut u64,
    ) -> i32;

    pub fn astronomical_core_ai_model_function_descriptor_json(
        model_handle: *const c_void,
        function_name: *const c_char,
        out_buffer: *mut c_char,
        out_capacity: u32,
        needed_length_out: *mut u64,
    ) -> i32;

    pub fn astronomical_core_ai_model_release(model_handle: *mut c_void);

    pub fn astronomical_core_ai_function_load(
        model_handle: *const c_void,
        function_name: *const c_char,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> *mut c_void;

    pub fn astronomical_core_ai_function_reset_states(function_handle: *mut c_void) -> i32;

    #[allow(clippy::too_many_arguments)]
    pub fn astronomical_core_ai_function_run_fp16(
        function_handle: *mut c_void,
        input_names: *const *const c_char,
        input_shapes_flat: *const i64,
        input_ranks: *const u32,
        input_buffers: *const *const u16,
        input_element_counts: *const u64,
        input_count: u32,
        output_names: *const *const c_char,
        output_buffers: *const *mut u16,
        output_element_counts: *const u64,
        output_count: u32,
        elapsed_nanoseconds_out: *mut u64,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> i32;

    pub fn astronomical_core_ai_function_release(function_handle: *mut c_void);
}
