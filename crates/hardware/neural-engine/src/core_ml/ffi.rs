//! Raw declarations of the Objective-C Core ML bridge.
//!
//! Only the safe owners in this crate call these. The one raw pointer that
//! leaves the crate is `LockedOutputSurface`'s, because handing a surface to
//! MLX without a copy is the point of that guard.

// Declares the native C/Objective-C bridge symbols wrapped by the core_ml owners.
#![allow(unsafe_code)]

use std::ffi::{c_char, c_void};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeComputeDeviceReport {
    pub neural_engine_count: i32,
    pub neural_engine_core_count: i32,
    pub gpu_count: i32,
    pub cpu_count: i32,
}

/// Opaque owner of a loaded Core ML graph program and its IOSurfaces.
#[repr(C)]
pub struct NativeCoreMlGraphProgram {
    _opaque: [u8; 0],
}

/// Opaque owner of a Core ML `MLState` instance.
#[repr(C)]
pub struct NativeCoreMlState {
    _opaque: [u8; 0],
}

/// Opaque owner of a two-slot ping-pong IOSurface pair for overlapped
/// multi-tile ANE execution (#3661).
#[repr(C)]
pub struct NativeCoreMlTiledSurfaces {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    pub fn astronomical_core_ml_report_compute_devices(
        report: *mut NativeComputeDeviceReport,
    ) -> i32;

    pub fn astronomical_core_ml_compile_model_to(
        package_path: *const c_char,
        destination_path: *const c_char,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    pub fn astronomical_core_ml_graph_load_function(
        model_path: *const c_char,
        function_name: *const c_char,
        compute_units_code: i32,
        feature_names: *const *const c_char,
        feature_channels: *const i32,
        feature_widths: *const i32,
        input_count: i32,
        output_count: i32,
        int32_input_names: *const *const c_char,
        int32_input_lengths: *const i32,
        int32_input_count: i32,
        state_names: *const *const c_char,
        state_channels: *const i32,
        state_widths: *const i32,
        state_count: i32,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> *mut NativeCoreMlGraphProgram;

    // Its only caller is the macOS-only graph test; on other hosts the declaration
    // would be unused in the test build and fail the denied-warnings hook.
    #[cfg(all(test, target_os = "macos"))]
    pub fn astronomical_core_ml_graph_load(
        model_path: *const c_char,
        compute_units_code: i32,
        feature_names: *const *const c_char,
        feature_channels: *const i32,
        feature_widths: *const i32,
        input_count: i32,
        output_count: i32,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> *mut NativeCoreMlGraphProgram;

    pub fn astronomical_core_ml_graph_write_input(
        program: *mut NativeCoreMlGraphProgram,
        input_index: i32,
        fp16_values: *const u16,
        element_count: u64,
    ) -> i32;

    pub fn astronomical_core_ml_graph_write_input_rows(
        program: *mut NativeCoreMlGraphProgram,
        input_index: i32,
        row_offset: i32,
        row_count: i32,
        fp16_values: *const u16,
        element_count: u64,
    ) -> i32;

    pub fn astronomical_core_ml_graph_write_int32_input(
        program: *mut NativeCoreMlGraphProgram,
        int32_input_index: i32,
        int32_values: *const i32,
        element_count: u64,
    ) -> i32;

    pub fn astronomical_core_ml_graph_alias_input_to_output(
        consumer: *mut NativeCoreMlGraphProgram,
        consumer_input_index: i32,
        producer: *const NativeCoreMlGraphProgram,
        producer_output_index: i32,
    ) -> i32;

    pub fn astronomical_core_ml_state_create(
        program: *const NativeCoreMlGraphProgram,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> *mut NativeCoreMlState;

    pub fn astronomical_core_ml_state_zero(
        state: *mut NativeCoreMlState,
        state_names: *const *const c_char,
        state_count: i32,
    ) -> i32;

    pub fn astronomical_core_ml_state_read_fp16(
        state: *const NativeCoreMlState,
        state_name: *const c_char,
        fp16_values: *mut u16,
        channel_count: i32,
        width: i32,
    ) -> i32;

    pub fn astronomical_core_ml_state_write_fp16(
        state: *mut NativeCoreMlState,
        state_name: *const c_char,
        fp16_values: *const u16,
        channel_count: i32,
        width: i32,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    pub fn astronomical_core_ml_state_commit_deltanet_recurrent_fp16(
        state: *mut NativeCoreMlState,
        state_name: *const c_char,
        head_count: i32,
        value_dim: i32,
        key_dim: i32,
        accepted_count: i32,
        state_decays: *const f32,
        decayed_keys: *const f32,
        corrected_values: *const f32,
    ) -> i32;

    pub fn astronomical_core_ml_state_read_fp16_rows(
        state: *const NativeCoreMlState,
        state_name: *const c_char,
        row_offset: i32,
        row_count: i32,
        fp16_values: *mut u16,
        expected_width: i32,
    ) -> i32;

    pub fn astronomical_core_ml_state_write_fp16_rows(
        state: *mut NativeCoreMlState,
        state_name: *const c_char,
        row_offset: i32,
        row_count: i32,
        fp16_values: *const u16,
        expected_width: i32,
    ) -> i32;

    pub fn astronomical_core_ml_state_copy_rows(
        source_state: *const NativeCoreMlState,
        source_name: *const c_char,
        source_row_offset: i32,
        destination_state: *mut NativeCoreMlState,
        destination_name: *const c_char,
        destination_row_offset: i32,
        row_count: i32,
    ) -> i32;

    pub fn astronomical_core_ml_state_release(state: *mut NativeCoreMlState);

    pub fn astronomical_core_ml_graph_predict_with_state(
        program: *mut NativeCoreMlGraphProgram,
        state: *mut NativeCoreMlState,
        elapsed_nanoseconds: *mut u64,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> i32;

    pub fn astronomical_core_ml_graph_read_output(
        program: *const NativeCoreMlGraphProgram,
        output_index: i32,
        fp16_values: *mut u16,
        element_count: u64,
    ) -> i32;

    pub fn astronomical_core_ml_graph_lock_output(
        program: *const NativeCoreMlGraphProgram,
        output_index: i32,
        base_address: *mut *const c_void,
        bytes_per_row: *mut u64,
    ) -> i32;

    pub fn astronomical_core_ml_graph_unlock_output(
        program: *const NativeCoreMlGraphProgram,
        output_index: i32,
    );

    pub fn astronomical_core_ml_graph_predict(
        program: *mut NativeCoreMlGraphProgram,
        elapsed_nanoseconds: *mut u64,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> i32;

    pub fn astronomical_core_ml_graph_begin_predict(program: *mut NativeCoreMlGraphProgram) -> i32;

    pub fn astronomical_core_ml_graph_finish_predict(
        program: *mut NativeCoreMlGraphProgram,
        timeout_nanoseconds: u64,
        elapsed_nanoseconds: *mut u64,
    ) -> i32;

    pub fn astronomical_core_ml_graph_copy_asynchronous_error(
        program: *const NativeCoreMlGraphProgram,
        error_buffer: *mut c_char,
        error_capacity: u32,
    );

    pub fn astronomical_core_ml_graph_compiled_model_path(
        program: *const NativeCoreMlGraphProgram,
        path_buffer: *mut c_char,
        path_capacity: u32,
    ) -> i32;

    pub fn astronomical_core_ml_graph_discard_compiled_model(
        program: *mut NativeCoreMlGraphProgram,
    );

    pub fn astronomical_core_ml_graph_placement_report(
        program: *mut NativeCoreMlGraphProgram,
        report: *mut c_char,
        report_capacity: u32,
        needed_capacity: *mut u64,
    ) -> i32;

    pub fn astronomical_core_ml_graph_compile_seconds(
        program: *const NativeCoreMlGraphProgram,
    ) -> f64;

    pub fn astronomical_core_ml_graph_model_load_seconds(
        program: *const NativeCoreMlGraphProgram,
    ) -> f64;

    pub fn astronomical_core_ml_graph_release(program: *mut NativeCoreMlGraphProgram);

    pub fn astronomical_core_ml_tiled_surfaces_create(
        input_name: *const c_char,
        input_channels: i32,
        output_name: *const c_char,
        output_channels: i32,
        width: i32,
    ) -> *mut NativeCoreMlTiledSurfaces;

    pub fn astronomical_core_ml_tiled_surfaces_release(surfaces: *mut NativeCoreMlTiledSurfaces);

    pub fn astronomical_core_ml_graph_release_default_surfaces(
        program: *mut NativeCoreMlGraphProgram,
    );

    pub fn astronomical_core_ml_graph_run_tiled_fp16(
        program: *mut NativeCoreMlGraphProgram,
        surfaces: *mut NativeCoreMlTiledSurfaces,
        input_tiles: *const u16,
        output_tiles: *mut u16,
        tile_count: u64,
        write_nanoseconds: *mut u64,
        predict_nanoseconds: *mut u64,
        read_nanoseconds: *mut u64,
        error_message: *mut c_char,
        error_capacity: u32,
    ) -> i32;
}
