//! Shared physical/logical tensor descriptor and exact name-set verification
//! for image generation component inventories.

use std::collections::BTreeSet;

use ::safetensors::Dtype;
use artifact_validation::{RawSafetensorsInventory, RawSafetensorsTensorDescriptor};

/// One validated tensor descriptor with its source file and byte interval.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageTensorDescriptor {
    source_file_name: String,
    tensor_name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    data_start_offset_bytes: u64,
    data_end_offset_bytes: u64,
    payload_bytes: u64,
}

impl ImageTensorDescriptor {
    /// Builds a validated descriptor directly from a parsed safetensors header entry.
    #[must_use]
    pub fn from_raw_descriptor(
        source_file_name: &str,
        raw_descriptor: RawSafetensorsTensorDescriptor,
    ) -> Self {
        Self {
            source_file_name: source_file_name.to_owned(),
            tensor_name: raw_descriptor.tensor_name,
            dtype: raw_descriptor.dtype,
            shape: raw_descriptor.shape,
            data_start_offset_bytes: raw_descriptor.data_start_offset_bytes,
            data_end_offset_bytes: raw_descriptor.data_end_offset_bytes,
            payload_bytes: raw_descriptor.tensor_payload_bytes,
        }
    }

    #[must_use]
    pub fn source_file_name(&self) -> &str {
        &self.source_file_name
    }

    #[must_use]
    pub fn tensor_name(&self) -> &str {
        &self.tensor_name
    }

    #[must_use]
    pub const fn dtype(&self) -> Dtype {
        self.dtype
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[must_use]
    pub const fn data_start_offset_bytes(&self) -> u64 {
        self.data_start_offset_bytes
    }

    #[must_use]
    pub const fn data_end_offset_bytes(&self) -> u64 {
        self.data_end_offset_bytes
    }

    #[must_use]
    pub const fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }
}

/// Discrepancy between a component's actual safetensors names and its reviewed set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExactTensorNameMismatch {
    MissingTensor(String),
    UnsupportedTensor(String),
}

/// Verifies that `actual_names` equals `expected_names` with neither missing nor extra tensors.
pub fn verify_exact_tensor_names<'expected>(
    actual_names: &BTreeSet<&str>,
    expected_names: impl IntoIterator<Item = &'expected str>,
) -> Result<(), ExactTensorNameMismatch> {
    let expected_set: BTreeSet<&str> = expected_names.into_iter().collect();
    if let Some(missing_name) = expected_set
        .iter()
        .find(|expected_name| !actual_names.contains(**expected_name))
    {
        return Err(ExactTensorNameMismatch::MissingTensor(
            (*missing_name).to_owned(),
        ));
    }
    if let Some(extra_name) = actual_names
        .iter()
        .find(|actual_name| !expected_set.contains(**actual_name))
    {
        return Err(ExactTensorNameMismatch::UnsupportedTensor(
            (*extra_name).to_owned(),
        ));
    }
    Ok(())
}

/// Verifies that a raw safetensors inventory's tensor names match
/// `expected_names` exactly, mapping any discrepancy through caller-supplied
/// constructors.
pub fn verify_raw_inventory_tensor_names<'expected, Error>(
    inventory: &RawSafetensorsInventory,
    expected_names: impl IntoIterator<Item = &'expected str>,
    on_missing: impl FnOnce(String) -> Error,
    on_unsupported: impl FnOnce(String) -> Error,
) -> Result<(), Error> {
    let actual_names = inventory
        .tensor_descriptors
        .iter()
        .map(|descriptor| descriptor.tensor_name.as_str())
        .collect::<BTreeSet<_>>();
    verify_exact_tensor_names(&actual_names, expected_names).map_err(|mismatch| match mismatch {
        ExactTensorNameMismatch::MissingTensor(tensor_name) => on_missing(tensor_name),
        ExactTensorNameMismatch::UnsupportedTensor(tensor_name) => on_unsupported(tensor_name),
    })
}

/// Validates and converts every raw tensor descriptor in `raw_descriptors`
/// through `validate_descriptor`, preserving their original order.
pub fn validate_raw_inventory_descriptors<Descriptor, Error>(
    raw_descriptors: Vec<RawSafetensorsTensorDescriptor>,
    mut validate_descriptor: impl FnMut(RawSafetensorsTensorDescriptor) -> Result<Descriptor, Error>,
) -> Result<Vec<Descriptor>, Error> {
    raw_descriptors
        .into_iter()
        .map(&mut validate_descriptor)
        .collect()
}

#[cfg(test)]
#[path = "image_tensor_inventory_tests.rs"]
mod image_tensor_inventory_tests;
