//! Physical tensor inventory validation for the three Qwen-Image-2.1 weight components.
//!
//! Each component validates its retained safetensors header against the exact expected profile
//! (name, dtype, shape) produced from the validated component config: a package passes only if
//! its physical tensors are exactly the reviewed set — no missing, no extra, no re-shape.

use std::collections::{BTreeMap, BTreeSet};

use ::safetensors::Dtype;

use artifact_validation::{RawSafetensorsInventory, RawSafetensorsTensorDescriptor};
use image_generation::image_tensor_inventory::{
    ExactTensorNameMismatch, ImageTensorDescriptor, verify_exact_tensor_names,
};

use super::artifact::QwenImage21ArtifactError;
use super::configuration::{
    QwenImage21TextEncoderConfig, QwenImage21TransformerConfig, QwenImage21VaeConfig,
};
use super::tensor_profiles::{
    QwenImage21TensorProfile, text_encoder_tensor_profiles, transformer_tensor_profiles,
    vae_tensor_profiles,
};

/// One exact physical tensor source interval retained for native loading.
pub type QwenImage21TensorDescriptor = ImageTensorDescriptor;

/// Validated physical inventory of one weight component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QwenImage21TensorInventory {
    descriptors: Vec<QwenImage21TensorDescriptor>,
    payload_bytes: u64,
}

impl QwenImage21TensorInventory {
    pub fn descriptors(&self) -> &[QwenImage21TensorDescriptor] {
        &self.descriptors
    }
    pub const fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }
    pub fn tensor_count(&self) -> usize {
        self.descriptors.len()
    }
}

fn expected_dtype(
    component: &'static str,
    tensor_name: &str,
    declared_dtype: &str,
) -> Result<Dtype, QwenImage21ArtifactError> {
    match declared_dtype {
        "U32" => Ok(Dtype::U32),
        "BF16" => Ok(Dtype::BF16),
        "F32" => Ok(Dtype::F32),
        unsupported => Err(QwenImage21ArtifactError::UnsupportedProfileDtype {
            component,
            tensor_name: tensor_name.to_owned(),
            declared_dtype: unsupported.to_owned(),
        }),
    }
}

fn validate_component(
    component: &'static str,
    file_name: &str,
    inventory: RawSafetensorsInventory,
    expected: Vec<QwenImage21TensorProfile>,
) -> Result<QwenImage21TensorInventory, QwenImage21ArtifactError> {
    let expected_by_name = expected
        .iter()
        .map(|profile| (profile.tensor_name.as_str(), profile))
        .collect::<BTreeMap<_, _>>();
    let actual_names = inventory
        .tensor_descriptors
        .iter()
        .map(|descriptor| descriptor.tensor_name.as_str())
        .collect::<BTreeSet<_>>();
    verify_exact_tensor_names(&actual_names, expected_by_name.keys().copied()).map_err(
        |mismatch| match mismatch {
            ExactTensorNameMismatch::MissingTensor(tensor_name) => {
                QwenImage21ArtifactError::MissingTensor {
                    component,
                    tensor_name,
                }
            }
            ExactTensorNameMismatch::UnsupportedTensor(tensor_name) => {
                QwenImage21ArtifactError::UnsupportedTensor {
                    component,
                    tensor_name,
                }
            }
        },
    )?;
    let descriptors = inventory
        .tensor_descriptors
        .into_iter()
        .map(|descriptor| {
            validated_tensor_descriptor(component, file_name, &expected_by_name, descriptor)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(QwenImage21TensorInventory {
        payload_bytes: inventory.shard_payload_bytes,
        descriptors,
    })
}

pub(super) fn validate_transformer_inventory(
    file_name: &str,
    inventory: RawSafetensorsInventory,
    config: &QwenImage21TransformerConfig,
) -> Result<QwenImage21TensorInventory, QwenImage21ArtifactError> {
    let expected = transformer_tensor_profiles(config);
    validate_component("transformer", file_name, inventory, expected)
}

pub(super) fn validate_text_encoder_inventory(
    file_name: &str,
    inventory: RawSafetensorsInventory,
    config: &QwenImage21TextEncoderConfig,
) -> Result<QwenImage21TensorInventory, QwenImage21ArtifactError> {
    let expected = text_encoder_tensor_profiles(config);
    validate_component("text_encoder", file_name, inventory, expected)
}

pub(super) fn validate_vae_inventory(
    file_name: &str,
    inventory: RawSafetensorsInventory,
    config: &QwenImage21VaeConfig,
) -> Result<QwenImage21TensorInventory, QwenImage21ArtifactError> {
    let expected = vae_tensor_profiles(config);
    validate_component("vae", file_name, inventory, expected)
}

/// Validates one parsed descriptor against the component's expected profile
/// and converts it to the inventory's typed descriptor.
///
/// The lookup's missing-tensor arm is unreachable after the exact-name checks
/// the caller ran first; reporting the missing tensor again still beats
/// panicking if that invariant ever regresses.
fn validated_tensor_descriptor(
    component: &'static str,
    file_name: &str,
    expected_by_name: &BTreeMap<&str, &QwenImage21TensorProfile>,
    descriptor: RawSafetensorsTensorDescriptor,
) -> Result<QwenImage21TensorDescriptor, QwenImage21ArtifactError> {
    let expected_profile = expected_by_name
        .get(descriptor.tensor_name.as_str())
        .ok_or_else(|| QwenImage21ArtifactError::MissingTensor {
            component,
            tensor_name: descriptor.tensor_name.clone(),
        })?;
    if descriptor.dtype
        != expected_dtype(component, &descriptor.tensor_name, expected_profile.dtype)?
    {
        return Err(QwenImage21ArtifactError::TensorDtype {
            component,
            tensor_name: descriptor.tensor_name,
        });
    }
    if descriptor.shape != expected_profile.shape {
        return Err(QwenImage21ArtifactError::TensorShape {
            component,
            tensor_name: descriptor.tensor_name,
        });
    }
    Ok(QwenImage21TensorDescriptor::from_raw_descriptor(
        file_name, descriptor,
    ))
}
