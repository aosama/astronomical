//! Reusable two-slot ping-pong IOSurface pair shared across all layers of a
//! single-input/single-output ANE runner so multi-tile execution overlaps CPU
//! IOSurface copies with ANE prediction (issue #3661).

// Owns and drives a native Core ML ping-pong surface pair across C FFI.
#![allow(unsafe_code)]

use std::ffi::{CString, c_char};
use std::ptr::NonNull;

use super::error::{CoreMlProgramError, NATIVE_ERROR_CAPACITY, nul_terminated_text};
use super::ffi::{
    NativeCoreMlTiledSurfaces, astronomical_core_ml_graph_run_tiled_fp16,
    astronomical_core_ml_tiled_surfaces_create, astronomical_core_ml_tiled_surfaces_release,
};
use super::graph_program::CoreMlGraphProgram;

/// Per-stage nanosecond breakdown returned by one pipelined multi-tile ANE run.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TiledPipelineTimings {
    pub write_input_nanoseconds: u64,
    pub predict_nanoseconds: u64,
    pub read_output_nanoseconds: u64,
}

/// Owns two pre-bound Core ML input/output IOSurface pairs (`slot 0` and `slot 1`)
/// shared across layers of identical shape.
pub struct CoreMlTiledSurfacePair {
    native_surfaces: NonNull<NativeCoreMlTiledSurfaces>,
    input_channels: usize,
    output_channels: usize,
    width: usize,
}

// SAFETY: Exclusively owned handle with no thread affinity; every call takes `&mut self`.
unsafe impl Send for CoreMlTiledSurfacePair {}

impl std::fmt::Debug for CoreMlTiledSurfacePair {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CoreMlTiledSurfacePair")
            .field("input_channels", &self.input_channels)
            .field("output_channels", &self.output_channels)
            .field("width", &self.width)
            .finish()
    }
}

impl CoreMlTiledSurfacePair {
    pub fn new(
        input_name: &str,
        input_channels: usize,
        output_name: &str,
        output_channels: usize,
        width: usize,
    ) -> Result<Self, CoreMlProgramError> {
        let input_c = CString::new(input_name)
            .map_err(|_| CoreMlProgramError::FeatureName(input_name.to_owned()))?;
        let output_c = CString::new(output_name)
            .map_err(|_| CoreMlProgramError::FeatureName(output_name.to_owned()))?;
        // SAFETY: both C strings are NUL-terminated and live for this call.
        let handle = unsafe {
            astronomical_core_ml_tiled_surfaces_create(
                input_c.as_ptr(),
                input_channels as i32,
                output_c.as_ptr(),
                output_channels as i32,
                width as i32,
            )
        };
        let native_surfaces = NonNull::new(handle).ok_or(CoreMlProgramError::SurfaceCopy)?;
        Ok(Self {
            native_surfaces,
            input_channels,
            output_channels,
            width,
        })
    }

    /// Executes `tile_count` tiles through `program` using two-slot ping-pong
    /// overlap between CPU IOSurface copies and asynchronous ANE predictions.
    pub fn run_tiled_fp16(
        &mut self,
        program: &mut CoreMlGraphProgram,
        input_tiles: &[u16],
        output_tiles: &mut [u16],
        tile_count: usize,
    ) -> Result<TiledPipelineTimings, CoreMlProgramError> {
        let expected_input = tile_count
            .saturating_mul(self.input_channels)
            .saturating_mul(self.width);
        let expected_output = tile_count
            .saturating_mul(self.output_channels)
            .saturating_mul(self.width);
        if input_tiles.len() != expected_input {
            return Err(CoreMlProgramError::ElementCountMismatch {
                expected: expected_input,
                actual: input_tiles.len(),
            });
        }
        if output_tiles.len() != expected_output {
            return Err(CoreMlProgramError::ElementCountMismatch {
                expected: expected_output,
                actual: output_tiles.len(),
            });
        }
        let mut write_ns = 0_u64;
        let mut predict_ns = 0_u64;
        let mut read_ns = 0_u64;
        let mut error_bytes = [0 as c_char; NATIVE_ERROR_CAPACITY];
        // SAFETY: both handles are uniquely borrowed (`&mut`), slice lengths
        // match `tile_count * channels * width`, and `error_bytes` is writable.
        let status = unsafe {
            astronomical_core_ml_graph_run_tiled_fp16(
                program.native_program.as_ptr(),
                self.native_surfaces.as_ptr(),
                input_tiles.as_ptr(),
                output_tiles.as_mut_ptr(),
                tile_count as u64,
                &mut write_ns,
                &mut predict_ns,
                &mut read_ns,
                error_bytes.as_mut_ptr(),
                NATIVE_ERROR_CAPACITY as u32,
            )
        };
        if status == 0 {
            Ok(TiledPipelineTimings {
                write_input_nanoseconds: write_ns,
                predict_nanoseconds: predict_ns,
                read_output_nanoseconds: read_ns,
            })
        } else {
            Err(CoreMlProgramError::Prediction(nul_terminated_text(
                &error_bytes,
            )))
        }
    }
}

impl Drop for CoreMlTiledSurfacePair {
    fn drop(&mut self) {
        // SAFETY: handle came from `astronomical_core_ml_tiled_surfaces_create`
        // and is released once here.
        unsafe { astronomical_core_ml_tiled_surfaces_release(self.native_surfaces.as_ptr()) };
    }
}
