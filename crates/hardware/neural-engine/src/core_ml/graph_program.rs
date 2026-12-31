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
use std::sync::atomic::{AtomicUsize, Ordering};

use super::compute_units::CoreMlComputeUnits;
use super::error::{
    CoreMlProgramError, NATIVE_ERROR_CAPACITY, enrich_load_error_with_slot_diagnostics,
    nul_terminated_text,
};
use super::graph_placement::GraphPlacementReport;
use super::native_calls::{loaded_handle, native_path_text};
use super::state::CoreMlState;
use crate::core_ml::ffi::{
    NativeCoreMlGraphProgram, astronomical_core_ml_graph_alias_input_to_output,
    astronomical_core_ml_graph_compile_seconds, astronomical_core_ml_graph_load_function,
    astronomical_core_ml_graph_model_load_seconds, astronomical_core_ml_graph_placement_report,
    astronomical_core_ml_graph_read_output, astronomical_core_ml_graph_release,
    astronomical_core_ml_graph_write_input, astronomical_core_ml_graph_write_input_rows,
    astronomical_core_ml_graph_write_int32_input,
};
use crate::graph_interface::GraphInterface;

// A 24-layer program reports a few thousand operations at about 60 bytes each;
// the bridge says how much it needs when this is not enough.
const INITIAL_PLACEMENT_REPORT_CAPACITY: usize = 1 << 20;

/// Process-local count of live [`CoreMlGraphProgram`] handles currently holding
/// Core ML / Apple Neural Engine program slots (issue #3468).
static ACTIVE_LOADED_CORE_ML_PROGRAMS: AtomicUsize = AtomicUsize::new(0);

/// Number of live [`CoreMlGraphProgram`] instances currently loaded in this process.
#[must_use]
pub fn active_loaded_program_count() -> usize {
    ACTIVE_LOADED_CORE_ML_PROGRAMS.load(Ordering::Relaxed)
}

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
        Self::load_function(model_path, None, interface, compute_units)
    }

    /// Loads one named function from a multifunction `.mlpackage` or `.mlmodelc`
    /// (or the default function when `function_name` is `None`), checking that
    /// the function declares the exact inputs, int32 inputs, states, and outputs
    /// of `interface`.
    pub fn load_function(
        model_path: &Path,
        function_name: Option<&str>,
        interface: GraphInterface,
        compute_units: CoreMlComputeUnits,
    ) -> Result<Self, CoreMlProgramError> {
        let model_path_text = native_path_text(model_path)?;
        let function_name_text = match function_name {
            Some(name) => match CString::new(name) {
                Ok(text) => Some(text),
                Err(_) => return Err(CoreMlProgramError::FeatureName(name.to_owned())),
            },
            None => None,
        };
        let function_name_ptr = match &function_name_text {
            Some(text) => text.as_ptr(),
            None => std::ptr::null(),
        };
        let fp16_arrays = NativeFeatureArrays::from_fp16(&interface)?;
        let int32_arrays = NativeInt32Arrays::from_interface(&interface)?;
        let state_arrays = NativeFeatureArrays::from_states(&interface)?;
        let mut native_error = [0 as c_char; NATIVE_ERROR_CAPACITY];
        // SAFETY: every C string array outlives the FFI call and matches its
        // passed count; `native_error` is writable for `NATIVE_ERROR_CAPACITY`.
        let native_program = unsafe {
            astronomical_core_ml_graph_load_function(
                model_path_text.as_ptr(),
                function_name_ptr,
                compute_units.native_code(),
                fp16_arrays.name_pointers_ptr(),
                fp16_arrays.channels_ptr(),
                fp16_arrays.widths_ptr(),
                interface.inputs().len() as i32,
                interface.outputs().len() as i32,
                int32_arrays.name_pointers_ptr(),
                int32_arrays.lengths_ptr(),
                interface.int32_inputs().len() as i32,
                state_arrays.name_pointers_ptr(),
                state_arrays.channels_ptr(),
                state_arrays.widths_ptr(),
                interface.states().len() as i32,
                native_error.as_mut_ptr(),
                NATIVE_ERROR_CAPACITY as u32,
            )
        };
        let native_handle = match loaded_handle(native_program, &native_error) {
            Ok(handle) => handle,
            Err(CoreMlProgramError::Load(message)) => {
                return Err(CoreMlProgramError::Load(
                    enrich_load_error_with_slot_diagnostics(message, active_loaded_program_count()),
                ));
            }
            Err(other_error) => return Err(other_error),
        };
        ACTIVE_LOADED_CORE_ML_PROGRAMS.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            native_program: native_handle,
            interface,
            is_abandoned: false,
        })
    }

    /// Allocates a fresh zero-initialized `MLState` for this program's declared
    /// state tensors.
    pub fn new_state(&self) -> Result<CoreMlState, CoreMlProgramError> {
        CoreMlState::new_for_program(self)
    }

    /// Copies int32 values into the named rank-1 int32 input.
    pub fn write_int32_input(
        &mut self,
        name: &str,
        int32_values: &[i32],
    ) -> Result<(), CoreMlProgramError> {
        let input_index = known_feature_index(self.interface.int32_input_index(name), name)?;
        let expected_length = self.interface.int32_inputs()[input_index].length();
        if int32_values.len() != expected_length {
            return Err(CoreMlProgramError::ElementCountMismatch {
                expected: expected_length,
                actual: int32_values.len(),
            });
        }
        // SAFETY: the handle is live, `input_index` is valid, and `int32_values`
        // holds `expected_length` elements.
        let copy_status = unsafe {
            astronomical_core_ml_graph_write_int32_input(
                self.native_program.as_ptr(),
                input_index as i32,
                int32_values.as_ptr(),
                int32_values.len() as u64,
            )
        };
        if copy_status == 0 {
            Ok(())
        } else {
            Err(CoreMlProgramError::SurfaceCopy)
        }
    }

    /// Binds `consumer_input_name` on this program directly to the IOSurface
    /// backing `producer_output_name` on `producer`, eliminating host copies
    /// between chained Neural Engine programs.
    pub fn alias_input_to_output(
        &mut self,
        consumer_input_name: &str,
        producer: &CoreMlGraphProgram,
        producer_output_name: &str,
    ) -> Result<(), CoreMlProgramError> {
        let consumer_input_index = known_feature_index(
            self.interface.input_index(consumer_input_name),
            consumer_input_name,
        )?;
        let producer_output_index = known_feature_index(
            producer.interface.output_index(producer_output_name),
            producer_output_name,
        )?;
        // SAFETY: both program handles are live and neither has a prediction in
        // flight because `self` is borrowed mutably and `producer` immutably.
        let alias_status = unsafe {
            astronomical_core_ml_graph_alias_input_to_output(
                self.native_program.as_ptr(),
                consumer_input_index as i32,
                producer.native_program.as_ptr().cast_const(),
                producer_output_index as i32,
            )
        };
        if alias_status == 0 {
            Ok(())
        } else {
            Err(CoreMlProgramError::SurfaceAlias {
                input_name: consumer_input_name.to_owned(),
                output_name: producer_output_name.to_owned(),
            })
        }
    }

    #[must_use]
    pub fn interface(&self) -> &GraphInterface {
        &self.interface
    }

    /// Stable native handle address used to memoize one-time IOSurface aliasing
    /// between a producer and consumer program pair.
    #[must_use]
    pub fn native_handle_address(&self) -> usize {
        self.native_program.as_ptr() as usize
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

    /// Overwrites a contiguous slice of channel rows `[row_offset, row_offset + row_count)`
    /// on the named fp16 input's IOSurface without touching other rows.
    ///
    /// Used during autoregressive decode to patch only newly filled slots of
    /// `context_mask` (`[1, bank_slots, 1, 1]`) instead of copying all 8,192
    /// padded IOSurface rows on every token (`#3000`).
    pub fn write_input_rows(
        &mut self,
        name: &str,
        row_offset: usize,
        row_count: usize,
        fp16_values: &[u16],
    ) -> Result<(), CoreMlProgramError> {
        let input_index = known_feature_index(self.interface.input_index(name), name)?;
        let feature = &self.interface.inputs()[input_index];
        let Some(row_end) = row_offset.checked_add(row_count) else {
            return Err(CoreMlProgramError::SurfaceCopy);
        };
        if row_end > feature.channel_count() {
            return Err(CoreMlProgramError::SurfaceCopy);
        }
        let expected_element_count = row_count.saturating_mul(feature.width());
        if fp16_values.len() != expected_element_count {
            return Err(CoreMlProgramError::ElementCountMismatch {
                expected: expected_element_count,
                actual: fp16_values.len(),
            });
        }
        if row_count == 0 {
            return Ok(());
        }
        // SAFETY: the handle is live, `row_offset + row_count <= channel_count`,
        // and `fp16_values` holds `row_count * width` elements.
        let copy_status = unsafe {
            astronomical_core_ml_graph_write_input_rows(
                self.native_program.as_ptr(),
                input_index as i32,
                row_offset as i32,
                row_count as i32,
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

    /// Releases this program's own per-feature IOSurfaces when all predictions
    /// run through a shared [`super::CoreMlTiledSurfacePair`] instead (#3661).
    /// Calling `write_input`/`read_output`/`predict` directly on this handle
    /// afterwards is invalid; only tiled execution and placement queries remain.
    pub fn release_default_surfaces(&mut self) {
        // SAFETY: `&mut self` guarantees no prediction is in flight.
        unsafe {
            crate::core_ml::ffi::astronomical_core_ml_graph_release_default_surfaces(
                self.native_program.as_ptr(),
            );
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

struct NativeFeatureArrays {
    _name_texts: Vec<CString>,
    name_pointers: Vec<*const c_char>,
    channels: Vec<i32>,
    widths: Vec<i32>,
}

impl NativeFeatureArrays {
    fn from_fp16(interface: &GraphInterface) -> Result<Self, CoreMlProgramError> {
        let mut name_texts = Vec::new();
        let mut channels = Vec::new();
        let mut widths = Vec::new();
        for feature in interface.inputs().iter().chain(interface.outputs()) {
            let Ok(name_text) = CString::new(feature.name()) else {
                return Err(CoreMlProgramError::FeatureName(feature.name().to_owned()));
            };
            name_texts.push(name_text);
            channels.push(feature.channel_count() as i32);
            widths.push(feature.width() as i32);
        }
        Ok(Self::finish(name_texts, channels, widths))
    }

    fn from_states(interface: &GraphInterface) -> Result<Self, CoreMlProgramError> {
        let mut name_texts = Vec::new();
        let mut channels = Vec::new();
        let mut widths = Vec::new();
        for state in interface.states() {
            let Ok(name_text) = CString::new(state.name()) else {
                return Err(CoreMlProgramError::FeatureName(state.name().to_owned()));
            };
            name_texts.push(name_text);
            channels.push(state.channel_count() as i32);
            widths.push(state.width() as i32);
        }
        Ok(Self::finish(name_texts, channels, widths))
    }

    fn finish(name_texts: Vec<CString>, channels: Vec<i32>, widths: Vec<i32>) -> Self {
        let mut name_pointers = Vec::with_capacity(name_texts.len());
        for name_text in &name_texts {
            name_pointers.push(name_text.as_ptr());
        }
        Self {
            _name_texts: name_texts,
            name_pointers,
            channels,
            widths,
        }
    }

    fn name_pointers_ptr(&self) -> *const *const c_char {
        if self.name_pointers.is_empty() {
            std::ptr::null()
        } else {
            self.name_pointers.as_ptr()
        }
    }

    fn channels_ptr(&self) -> *const i32 {
        if self.channels.is_empty() {
            std::ptr::null()
        } else {
            self.channels.as_ptr()
        }
    }

    fn widths_ptr(&self) -> *const i32 {
        if self.widths.is_empty() {
            std::ptr::null()
        } else {
            self.widths.as_ptr()
        }
    }
}

struct NativeInt32Arrays {
    _name_texts: Vec<CString>,
    name_pointers: Vec<*const c_char>,
    lengths: Vec<i32>,
}

impl NativeInt32Arrays {
    fn from_interface(interface: &GraphInterface) -> Result<Self, CoreMlProgramError> {
        let mut name_texts = Vec::new();
        let mut lengths = Vec::new();
        for input in interface.int32_inputs() {
            let Ok(name_text) = CString::new(input.name()) else {
                return Err(CoreMlProgramError::FeatureName(input.name().to_owned()));
            };
            name_texts.push(name_text);
            lengths.push(input.length() as i32);
        }
        let mut name_pointers = Vec::with_capacity(name_texts.len());
        for name_text in &name_texts {
            name_pointers.push(name_text.as_ptr());
        }
        Ok(Self {
            _name_texts: name_texts,
            name_pointers,
            lengths,
        })
    }

    fn name_pointers_ptr(&self) -> *const *const c_char {
        if self.name_pointers.is_empty() {
            std::ptr::null()
        } else {
            self.name_pointers.as_ptr()
        }
    }

    fn lengths_ptr(&self) -> *const i32 {
        if self.lengths.is_empty() {
            std::ptr::null()
        } else {
            self.lengths.as_ptr()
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
        ACTIVE_LOADED_CORE_ML_PROGRAMS.fetch_sub(1, Ordering::Relaxed);
        // SAFETY: the handle came from the bridge's load function and is
        // released exactly once, here.
        unsafe { astronomical_core_ml_graph_release(self.native_program.as_ptr()) }
    }
}

#[cfg(test)]
#[path = "graph_program_tests.rs"]
mod tests;
