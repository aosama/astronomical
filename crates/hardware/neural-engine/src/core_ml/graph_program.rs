//! A Core ML program with one or many named fp16 inputs and outputs, loaded for
//! chosen compute units (issues #2900, #2999).
//!
//! This owner binds an IOSurface to every feature of a [`GraphInterface`],
//! validates the model's declared interface at load time, and exposes
//! synchronous or asynchronous prediction, zero-copy output locking, compiled
//! model file management, and per-operation `MLComputePlan` reporting.

// Owns and drives a native Core ML graph handle across C FFI.
#![allow(unsafe_code)]

use std::ffi::{CString, c_char};
use std::path::Path;
use std::ptr::NonNull;

use super::compute_units::CoreMlComputeUnits;
use super::error::{CoreMlProgramError, NATIVE_ERROR_CAPACITY, nul_terminated_text};
use super::graph_placement::GraphPlacementReport;
use super::native_calls::{loaded_handle, native_path_text};
use crate::core_ml::ffi::{
    NativeCoreMlGraphProgram, astronomical_core_ml_graph_compile_seconds,
    astronomical_core_ml_graph_load, astronomical_core_ml_graph_model_load_seconds,
    astronomical_core_ml_graph_placement_report, astronomical_core_ml_graph_read_output,
    astronomical_core_ml_graph_release, astronomical_core_ml_graph_write_input,
};
use crate::graph_interface::GraphInterface;

// A 24-layer program reports a few thousand operations at about 60 bytes each;
// the bridge says how much it needs when this is not enough.
const INITIAL_PLACEMENT_REPORT_CAPACITY: usize = 1 << 20;

/// The two phases of a load. Compilation is zero for an already compiled model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphLoadPhaseSeconds {
    pub compile_seconds: f64,
    pub model_load_seconds: f64,
}

pub struct CoreMlGraphProgram {
    pub(super) native_program: NonNull<NativeCoreMlGraphProgram>,
    pub(super) interface: GraphInterface,
    /// An asynchronous prediction never returned within its timeout, so the
    /// native program is still in flight and must not be released. Leaking it
    /// is far safer than freeing active IOSurfaces or hanging a request.
    pub(super) is_abandoned: bool,
}

// SAFETY: the handle has one owner and moves between threads with it; Core ML
// models and the bridge's serial dispatch queue have no thread affinity, and
// every call takes this owner by reference or mutable reference, so calls
// cannot overlap without `Sync`, which this type does not implement.
unsafe impl Send for CoreMlGraphProgram {}

impl std::fmt::Debug for CoreMlGraphProgram {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CoreMlGraphProgram")
            .field("interface", &self.interface)
            .finish_non_exhaustive()
    }
}

impl CoreMlGraphProgram {
    /// Loads a written `.mlpackage` or a compiled `.mlmodelc`, checking that the
    /// model declares exactly the features of `interface`.
    pub fn load(
        model_path: &Path,
        interface: GraphInterface,
        compute_units: CoreMlComputeUnits,
    ) -> Result<Self, CoreMlProgramError> {
        let model_path_text = native_path_text(model_path)?;
        let mut feature_name_texts = Vec::new();
        let mut feature_channels = Vec::new();
        let mut feature_widths = Vec::new();
        for feature in interface.inputs().iter().chain(interface.outputs()) {
            let Ok(feature_name_text) = CString::new(feature.name()) else {
                return Err(CoreMlProgramError::FeatureName(feature.name().to_owned()));
            };
            feature_name_texts.push(feature_name_text);
            // GraphFeature guarantees both fit in i32.
            feature_channels.push(feature.channel_count() as i32);
            feature_widths.push(feature.width() as i32);
        }
        let mut feature_name_pointers = Vec::new();
        for feature_name_text in &feature_name_texts {
            feature_name_pointers.push(feature_name_text.as_ptr());
        }
        let mut native_error = [0 as c_char; NATIVE_ERROR_CAPACITY];
        // SAFETY: every string is NUL-terminated and outlives the call, the three
        // feature arrays hold inputs-then-outputs in the counts passed, and the
        // error buffer is writable for its stated capacity.
        let native_program = unsafe {
            astronomical_core_ml_graph_load(
                model_path_text.as_ptr(),
                compute_units.native_code(),
                feature_name_pointers.as_ptr(),
                feature_channels.as_ptr(),
                feature_widths.as_ptr(),
                interface.inputs().len() as i32,
                interface.outputs().len() as i32,
                native_error.as_mut_ptr(),
                NATIVE_ERROR_CAPACITY as u32,
            )
        };
        Ok(Self {
            native_program: loaded_handle(native_program, &native_error)?,
            interface,
            is_abandoned: false,
        })
    }

    #[must_use]
    pub fn interface(&self) -> &GraphInterface {
        &self.interface
    }

    /// Copies fp16 values, channel-major, into the named input's surface.
    pub fn write_input(
        &mut self,
        name: &str,
        fp16_values: &[u16],
    ) -> Result<(), CoreMlProgramError> {
        let input_index = known_feature_index(self.interface.input_index(name), name)?;
        let expected_element_count = self.interface.inputs()[input_index].element_count();
        if fp16_values.len() != expected_element_count {
            return Err(CoreMlProgramError::ElementCountMismatch {
                expected: expected_element_count,
                actual: fp16_values.len(),
            });
        }
        // SAFETY: the handle is live, the index is in range and the slice holds
        // exactly the feature's element count.
        let copy_status = unsafe {
            astronomical_core_ml_graph_write_input(
                self.native_program.as_ptr(),
                input_index as i32,
                fp16_values.as_ptr(),
                fp16_values.len() as u64,
            )
        };
        if copy_status == 0 {
            Ok(())
        } else {
            Err(CoreMlProgramError::SurfaceCopy)
        }
    }

    /// Copies the named output's surface, channel-major, into `fp16_values`.
    pub fn read_output(
        &self,
        name: &str,
        fp16_values: &mut [u16],
    ) -> Result<(), CoreMlProgramError> {
        let output_index = known_feature_index(self.interface.output_index(name), name)?;
        let expected_element_count = self.interface.outputs()[output_index].element_count();
        if fp16_values.len() != expected_element_count {
            return Err(CoreMlProgramError::ElementCountMismatch {
                expected: expected_element_count,
                actual: fp16_values.len(),
            });
        }
        // SAFETY: the handle is live and not Sync (and any PendingPrediction
        // borrows &mut self), the index is in range, and the writable slice
        // holds the exact feature element count.
        let copy_status = unsafe {
            astronomical_core_ml_graph_read_output(
                self.native_program.as_ptr().cast_const(),
                output_index as i32,
                fp16_values.as_mut_ptr(),
                fp16_values.len() as u64,
            )
        };
        if copy_status == 0 {
            Ok(())
        } else {
            Err(CoreMlProgramError::SurfaceCopy)
        }
    }

    /// How long Core ML spent compiling the package and then loading it.
    #[must_use]
    pub fn load_phase_seconds(&self) -> GraphLoadPhaseSeconds {
        let native_program = self.native_program.as_ptr().cast_const();
        // SAFETY: the handle is valid for this borrow and these only read two doubles.
        unsafe {
            GraphLoadPhaseSeconds {
                compile_seconds: astronomical_core_ml_graph_compile_seconds(native_program),
                model_load_seconds: astronomical_core_ml_graph_model_load_seconds(native_program),
            }
        }
    }

    /// Builds the compute plan (about as long as a load) and names every working
    /// operation's device.
    pub fn placement_report(&mut self) -> Result<GraphPlacementReport, CoreMlProgramError> {
        let mut report_capacity = INITIAL_PLACEMENT_REPORT_CAPACITY;
        loop {
            let mut report_bytes = vec![0 as c_char; report_capacity];
            let mut needed_capacity = 0_u64;
            // SAFETY: the handle is live, the buffer is writable for its stated
            // capacity, and the bridge NUL-terminates whatever it writes.
            let report_status = unsafe {
                astronomical_core_ml_graph_placement_report(
                    self.native_program.as_ptr(),
                    report_bytes.as_mut_ptr(),
                    report_capacity as u32,
                    &mut needed_capacity,
                )
            };
            match report_status {
                0 => {
                    return GraphPlacementReport::from_native_lines(&nul_terminated_text(
                        &report_bytes,
                    ));
                }
                -2 => report_capacity = needed_capacity as usize,
                _ => {
                    return Err(CoreMlProgramError::PlacementReport(nul_terminated_text(
                        &report_bytes,
                    )));
                }
            }
        }
    }
}

pub(super) fn known_feature_index(
    feature_index: Option<usize>,
    name: &str,
) -> Result<usize, CoreMlProgramError> {
    match feature_index {
        Some(feature_index) => Ok(feature_index),
        None => Err(CoreMlProgramError::UnknownFeature(name.to_owned())),
    }
}

impl Drop for CoreMlGraphProgram {
    fn drop(&mut self) {
        if self.is_abandoned {
            return;
        }
        // SAFETY: the handle came from the bridge's load function and is
        // released exactly once, here.
        unsafe { astronomical_core_ml_graph_release(self.native_program.as_ptr()) }
    }
}

#[cfg(test)]
#[path = "graph_program_tests.rs"]
mod tests;
