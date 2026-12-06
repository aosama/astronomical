//! Persistent Core ML `MLState` buffers shared across sequential predictions
//! and across functions of the same multifunction `.mlmodelc` package.

// Owns and accesses a native Core ML `MLState` handle across C FFI.
#![allow(unsafe_code)]

use std::ffi::{CString, c_char};
use std::ptr::NonNull;

use super::error::{CoreMlProgramError, NATIVE_ERROR_CAPACITY, nul_terminated_text};
use super::graph_program::CoreMlGraphProgram;
use crate::core_ml::ffi::{
    NativeCoreMlState, astronomical_core_ml_state_create, astronomical_core_ml_state_read_fp16,
    astronomical_core_ml_state_release, astronomical_core_ml_state_write_fp16,
    astronomical_core_ml_state_zero,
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
        let mut name_texts = Vec::with_capacity(self.states.len());
        for state_spec in &self.states {
            let Ok(name_text) = CString::new(state_spec.name()) else {
                return Err(CoreMlProgramError::FeatureName(
                    state_spec.name().to_owned(),
                ));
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
        // SAFETY: `native_state` is live and `name_texts` outlives the call.
        let status = unsafe {
            astronomical_core_ml_state_zero(
                self.native_state.as_ptr(),
                names_ptr,
                name_pointers.len() as i32,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(CoreMlProgramError::StateAccess("zero_all".to_owned()))
        }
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
        // SAFETY: `native_state` is live and `fp16_values` holds `channel_count * width` entries.
        let status = unsafe {
            astronomical_core_ml_state_read_fp16(
                self.native_state.as_ptr().cast_const(),
                name_text.as_ptr(),
                fp16_values.as_mut_ptr(),
                state_spec.channel_count() as i32,
                state_spec.width() as i32,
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
        // SAFETY: `native_state` is live and `fp16_values` holds `channel_count * width` entries.
        let status = unsafe {
            astronomical_core_ml_state_write_fp16(
                self.native_state.as_ptr(),
                name_text.as_ptr(),
                fp16_values.as_ptr(),
                state_spec.channel_count() as i32,
                state_spec.width() as i32,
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

impl Drop for CoreMlState {
    fn drop(&mut self) {
        // SAFETY: `native_state` came from `astronomical_core_ml_state_create`
        // and is released once here.
        unsafe { astronomical_core_ml_state_release(self.native_state.as_ptr()) }
    }
}
