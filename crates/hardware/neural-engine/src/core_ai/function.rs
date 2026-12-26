//! Safe Rust owner of a loaded `CoreAI.InferenceFunction` and its persistent
//! state buffers.

use std::ffi::{CString, c_char, c_void};
use std::ptr::NonNull;
use std::time::Duration;

use super::error::CoreAiError;
use super::native_calls::{
    c_string_from_text, release_function_handle, reset_function_states, run_function_fp16,
};

/// Borrowed fp16 input tensor passed to [`CoreAiFunction::run_fp16`].
pub struct CoreAiFp16Input<'tensor> {
    pub name: &'tensor str,
    pub shape: &'tensor [usize],
    pub fp16_elements: &'tensor [u16],
}

/// Mutable fp16 output tensor destination filled by [`CoreAiFunction::run_fp16`].
pub struct CoreAiFp16Output<'tensor> {
    pub name: &'tensor str,
    pub fp16_elements: &'tensor mut [u16],
}

/// Loaded `CoreAI.InferenceFunction` with owned persistent state slots.
pub struct CoreAiFunction {
    native_handle: NonNull<c_void>,
}

#[allow(unsafe_code)]
unsafe impl Send for CoreAiFunction {}

impl CoreAiFunction {
    pub(super) fn from_native_handle(native_handle: NonNull<c_void>) -> Self {
        Self { native_handle }
    }

    /// Zeroes all persistent state tensors attached to this function.
    pub fn reset_states(&mut self) -> Result<(), CoreAiError> {
        reset_function_states(self.native_handle)
    }

    /// Runs one synchronous fp16 inference pass across `inputs`, mutating any
    /// internal persistent states in place and copying outputs into `outputs`.
    pub fn run_fp16(
        &mut self,
        inputs: &[CoreAiFp16Input<'_>],
        outputs: &mut [CoreAiFp16Output<'_>],
    ) -> Result<Duration, CoreAiError> {
        let prepared_inputs = prepare_fp16_inputs(inputs)?;
        let (out_c_names, out_name_ptrs, out_buf_ptrs, out_counts) = prepare_fp16_outputs(outputs)?;
        let duration = run_function_fp16(
            self.native_handle,
            &prepared_inputs.name_ptrs,
            &prepared_inputs.shapes_flat,
            &prepared_inputs.ranks,
            &prepared_inputs.buffer_ptrs,
            &prepared_inputs.element_counts,
            &out_name_ptrs,
            &out_buf_ptrs,
            &out_counts,
        )?;
        drop(prepared_inputs.c_names);
        drop(out_c_names);
        Ok(duration)
    }
}

pub(super) struct PreparedFp16Inputs {
    pub(super) c_names: Vec<CString>,
    pub(super) name_ptrs: Vec<*const c_char>,
    pub(super) shapes_flat: Vec<i64>,
    pub(super) ranks: Vec<u32>,
    pub(super) buffer_ptrs: Vec<*const u16>,
    pub(super) element_counts: Vec<u64>,
}

pub(super) fn prepare_fp16_inputs(
    inputs: &[CoreAiFp16Input<'_>],
) -> Result<PreparedFp16Inputs, CoreAiError> {
    let mut c_names = Vec::with_capacity(inputs.len());
    let mut shapes_flat = Vec::new();
    let mut ranks = Vec::with_capacity(inputs.len());
    let mut buffer_ptrs = Vec::with_capacity(inputs.len());
    let mut element_counts = Vec::with_capacity(inputs.len());

    for input in inputs {
        let expected: usize = input.shape.iter().copied().product();
        if input.shape.is_empty() || expected != input.fp16_elements.len() {
            return Err(CoreAiError::TensorElementCount {
                name: input.name.to_owned(),
                expected,
                actual: input.fp16_elements.len(),
            });
        }
        c_names.push(c_string_from_text(input.name)?);
        ranks.push(u32::try_from(input.shape.len()).unwrap_or(u32::MAX));
        for &dim in input.shape {
            shapes_flat.push(i64::try_from(dim).unwrap_or(i64::MAX));
        }
        buffer_ptrs.push(input.fp16_elements.as_ptr());
        element_counts.push(input.fp16_elements.len() as u64);
    }
    let name_ptrs = c_names.iter().map(|s| s.as_ptr()).collect();
    Ok(PreparedFp16Inputs {
        c_names,
        name_ptrs,
        shapes_flat,
        ranks,
        buffer_ptrs,
        element_counts,
    })
}

type PreparedFp16Outputs = (Vec<CString>, Vec<*const c_char>, Vec<*mut u16>, Vec<u64>);

fn prepare_fp16_outputs(
    outputs: &mut [CoreAiFp16Output<'_>],
) -> Result<PreparedFp16Outputs, CoreAiError> {
    let mut c_names = Vec::with_capacity(outputs.len());
    let mut buffer_ptrs = Vec::with_capacity(outputs.len());
    let mut element_counts = Vec::with_capacity(outputs.len());
    for output in outputs {
        c_names.push(c_string_from_text(output.name)?);
        buffer_ptrs.push(output.fp16_elements.as_mut_ptr());
        element_counts.push(output.fp16_elements.len() as u64);
    }
    let name_ptrs = c_names.iter().map(|s| s.as_ptr()).collect();
    Ok((c_names, name_ptrs, buffer_ptrs, element_counts))
}

impl Drop for CoreAiFunction {
    fn drop(&mut self) {
        release_function_handle(self.native_handle);
    }
}
