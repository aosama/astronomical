//! Persistent Core ML `MLState` buffers shared across sequential predictions
//! and across functions of the same multifunction `.mlmodelc` package.

// Owns and accesses a native Core ML `MLState` handle across C FFI.
#![allow(unsafe_code)]

use std::ffi::{CString, c_char};
use std::ptr::NonNull;

use super::error::{CoreMlProgramError, NATIVE_ERROR_CAPACITY, nul_terminated_text};
use super::graph_program::CoreMlGraphProgram;
use crate::core_ml::ffi::{
    NativeCoreMlState, astronomical_core_ml_state_copy_rows, astronomical_core_ml_state_create,
    astronomical_core_ml_state_read_fp16, astronomical_core_ml_state_release,
    astronomical_core_ml_state_write_fp16, astronomical_core_ml_state_zero,
};
use crate::graph_interface::GraphState;

/// Owned `MLState` buffers for a stateful Core ML program (macOS 15+).
pub struct CoreMlState {
    pub(super) native_state: NonNull<NativeCoreMlState>,
    states: Vec<GraphState>,
}

// SAFETY: `MLState` is declared `NS_SWIFT_SENDABLE` by Apple; exclusive `&mut`
// access in Rust enforces Core ML's requirement that stateful predictions and
// state buffer accesses are serialized.
unsafe impl Send for CoreMlState {}

impl std::fmt::Debug for CoreMlState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CoreMlState")
            .field("states", &self.states)
            .finish_non_exhaustive()
    }
}

impl CoreMlState {
    /// Allocates fresh state buffers matching `program.interface().states()`
    /// and zeroes them so a new request starts from a clean state.
    pub fn new_for_program(program: &CoreMlGraphProgram) -> Result<Self, CoreMlProgramError> {
        let mut native_error = [0 as c_char; NATIVE_ERROR_CAPACITY];
        // SAFETY: `program.native_program` is live and `native_error` is writable
        // for `NATIVE_ERROR_CAPACITY` bytes.
        let raw_state = unsafe {
            astronomical_core_ml_state_create(
                program.native_program.as_ptr().cast_const(),
                native_error.as_mut_ptr(),
                NATIVE_ERROR_CAPACITY as u32,
            )
        };
        let Some(native_state) = NonNull::new(raw_state) else {
            return Err(CoreMlProgramError::StateAllocation(nul_terminated_text(
                &native_error,
            )));
        };
        let mut state = Self {
            native_state,
            states: program.interface().states().to_vec(),
        };
        state.zero_all()?;
        Ok(state)
    }

    #[must_use]
    pub fn states(&self) -> &[GraphState] {
        &self.states
    }

    /// Zeroes every declared state buffer in-place without reallocating.
    pub fn zero_all(&mut self) -> Result<(), CoreMlProgramError> {
        let all_names: Vec<String> = self
            .states
            .iter()
            .map(|spec| spec.name().to_owned())
            .collect();
        let name_refs: Vec<&str> = all_names.iter().map(String::as_str).collect();
        self.zero_named(&name_refs)
    }

    /// Zeroes only the specified state buffers in-place, leaving untouched
    /// buffers (such as unpopulated long-context archive banks) un-faulted.
    pub fn zero_named(&mut self, state_names: &[&str]) -> Result<(), CoreMlProgramError> {
        let mut name_texts = Vec::with_capacity(state_names.len());
        for &state_name in state_names {
            let Ok(name_text) = CString::new(state_name) else {
                return Err(CoreMlProgramError::FeatureName(state_name.to_owned()));
            };
            name_texts.push(name_text);
        }
        let mut name_pointers = Vec::with_capacity(name_texts.len());
        for name_text in &name_texts {
            name_pointers.push(name_text.as_ptr());
        }
        let names_ptr = if name_pointers.is_empty() {
            std::ptr::null()
        } else {
            name_pointers.as_ptr()
        };
        let native_count = i32::try_from(name_pointers.len())
            .map_err(|_| CoreMlProgramError::StateAccess("zero_named count overflow".to_owned()))?;
        // SAFETY: `native_state` is live and `name_texts` outlives the call.
        let status = unsafe {
            astronomical_core_ml_state_zero(self.native_state.as_ptr(), names_ptr, native_count)
        };
        if status == 0 {
            Ok(())
        } else {
            Err(CoreMlProgramError::StateAccess("zero_named".to_owned()))
        }
    }

    /// Copies the full contents of `source_state_name` into
    /// `destination_state_name` inside this `MLState`.
    pub fn copy_buffer(
        &mut self,
        source_state_name: &str,
        destination_state_name: &str,
    ) -> Result<(), CoreMlProgramError> {
        let source_spec = self.find_state(source_state_name)?;
        let row_count = source_spec.channel_count();
        self.copy_rows_within(source_state_name, 0, destination_state_name, 0, row_count)
    }

    /// Copies `row_count` fp16 rows from `source_state_name` (starting at
    /// `source_row_offset`) into `destination_state_name` (starting at
    /// `destination_row_offset`) within the same `MLState` (used on KV bank
    /// rollover into single or packed-pair archive banks).
    pub fn copy_rows_within(
        &mut self,
        source_state_name: &str,
        source_row_offset: usize,
        destination_state_name: &str,
        destination_row_offset: usize,
        row_count: usize,
    ) -> Result<(), CoreMlProgramError> {
        validate_row_copy_bounds(
            self.find_state(source_state_name)?,
            source_row_offset,
            self.find_state(destination_state_name)?,
            destination_row_offset,
            row_count,
        )?;
        let source_ptr = self.native_state.as_ptr().cast_const();
        let destination_ptr = self.native_state.as_ptr();
        invoke_native_copy_rows(
            source_ptr,
            source_state_name,
            source_row_offset,
            destination_ptr,
            destination_state_name,
            destination_row_offset,
            row_count,
        )
    }

    /// Copies `row_count` fp16 rows from another [`CoreMlState`]'s
    /// `source_state_name` into this state's `destination_state_name` (used
    /// when dynamically promoting a conversation to a larger context tier).
    pub fn copy_rows_from(
        &mut self,
        source: &CoreMlState,
        source_state_name: &str,
        source_row_offset: usize,
        destination_state_name: &str,
        destination_row_offset: usize,
        row_count: usize,
    ) -> Result<(), CoreMlProgramError> {
        validate_row_copy_bounds(
            source.find_state(source_state_name)?,
            source_row_offset,
            self.find_state(destination_state_name)?,
            destination_row_offset,
            row_count,
        )?;
        invoke_native_copy_rows(
            source.native_state.as_ptr().cast_const(),
            source_state_name,
            source_row_offset,
            self.native_state.as_ptr(),
            destination_state_name,
            destination_row_offset,
            row_count,
        )
    }

    /// Copies the fp16 contents of `state_name` out in channel-major order.
    pub fn read_fp16(
        &self,
        state_name: &str,
        fp16_values: &mut [u16],
    ) -> Result<(), CoreMlProgramError> {
        let state_spec = self.find_state(state_name)?;
        if fp16_values.len() != state_spec.element_count() {
            return Err(CoreMlProgramError::ElementCountMismatch {
                expected: state_spec.element_count(),
                actual: fp16_values.len(),
            });
        }
        let Ok(name_text) = CString::new(state_name) else {
            return Err(CoreMlProgramError::FeatureName(state_name.to_owned()));
        };
        let native_channels = checked_native_i32(state_spec.channel_count(), state_name)?;
        let native_width = checked_native_i32(state_spec.width(), state_name)?;
        // SAFETY: `native_state` is live and `fp16_values` holds `channel_count * width` entries.
        let status = unsafe {
            astronomical_core_ml_state_read_fp16(
                self.native_state.as_ptr().cast_const(),
                name_text.as_ptr(),
                fp16_values.as_mut_ptr(),
                native_channels,
                native_width,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(CoreMlProgramError::StateAccess(state_name.to_owned()))
        }
    }

    /// Writes channel-major fp16 values into `state_name`.
    pub fn write_fp16(
        &mut self,
        state_name: &str,
        fp16_values: &[u16],
    ) -> Result<(), CoreMlProgramError> {
        let state_spec = self.find_state(state_name)?;
        if fp16_values.len() != state_spec.element_count() {
            return Err(CoreMlProgramError::ElementCountMismatch {
                expected: state_spec.element_count(),
                actual: fp16_values.len(),
            });
        }
        let Ok(name_text) = CString::new(state_name) else {
            return Err(CoreMlProgramError::FeatureName(state_name.to_owned()));
        };
        let native_channels = checked_native_i32(state_spec.channel_count(), state_name)?;
        let native_width = checked_native_i32(state_spec.width(), state_name)?;
        // SAFETY: `native_state` is live and `fp16_values` holds `channel_count * width` entries.
        let status = unsafe {
            astronomical_core_ml_state_write_fp16(
                self.native_state.as_ptr(),
                name_text.as_ptr(),
                fp16_values.as_ptr(),
                native_channels,
                native_width,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(CoreMlProgramError::StateAccess(state_name.to_owned()))
        }
    }

    fn find_state(&self, state_name: &str) -> Result<&GraphState, CoreMlProgramError> {
        for state_spec in &self.states {
            if state_spec.name() == state_name {
                return Ok(state_spec);
            }
        }
        Err(CoreMlProgramError::UnknownFeature(state_name.to_owned()))
    }
}

fn validate_row_copy_bounds(
    source_spec: &GraphState,
    source_row_offset: usize,
    destination_spec: &GraphState,
    destination_row_offset: usize,
    row_count: usize,
) -> Result<(), CoreMlProgramError> {
    if row_count == 0
        || source_spec.width() != destination_spec.width()
        || source_row_offset.saturating_add(row_count) > source_spec.channel_count()
        || destination_row_offset.saturating_add(row_count) > destination_spec.channel_count()
    {
        return Err(CoreMlProgramError::StateAccess(format!(
            "invalid row copy {}[{}..+{}] -> {}[{}..+{}]",
            source_spec.name(),
            source_row_offset,
            row_count,
            destination_spec.name(),
            destination_row_offset,
            row_count
        )));
    }
    Ok(())
}

fn invoke_native_copy_rows(
    source_state: *const NativeCoreMlState,
    source_state_name: &str,
    source_row_offset: usize,
    destination_state: *mut NativeCoreMlState,
    destination_state_name: &str,
    destination_row_offset: usize,
    row_count: usize,
) -> Result<(), CoreMlProgramError> {
    let Ok(source_cstr) = CString::new(source_state_name) else {
        return Err(CoreMlProgramError::FeatureName(
            source_state_name.to_owned(),
        ));
    };
    let Ok(destination_cstr) = CString::new(destination_state_name) else {
        return Err(CoreMlProgramError::FeatureName(
            destination_state_name.to_owned(),
        ));
    };
    let native_source_offset = checked_native_i32(source_row_offset, source_state_name)?;
    let native_destination_offset =
        checked_native_i32(destination_row_offset, destination_state_name)?;
    let native_row_count = checked_native_i32(row_count, source_state_name)?;
    // SAFETY: caller validated both state handles and bounds; CStrings outlive the call.
    let status = unsafe {
        astronomical_core_ml_state_copy_rows(
            source_state,
            source_cstr.as_ptr(),
            native_source_offset,
            destination_state,
            destination_cstr.as_ptr(),
            native_destination_offset,
            native_row_count,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(CoreMlProgramError::StateAccess(format!(
            "copy {source_state_name} -> {destination_state_name}"
        )))
    }
}

fn checked_native_i32(dimension: usize, state_name: &str) -> Result<i32, CoreMlProgramError> {
    i32::try_from(dimension)
        .map_err(|_| CoreMlProgramError::StateAccess(format!("{state_name} dimension overflow")))
}

impl Drop for CoreMlState {
    fn drop(&mut self) {
        // SAFETY: `native_state` came from `astronomical_core_ml_state_create`
        // and is released once here.
        unsafe { astronomical_core_ml_state_release(self.native_state.as_ptr()) }
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "state_tests.rs"]
mod tests;
