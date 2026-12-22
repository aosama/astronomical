use std::collections::BTreeSet;

use ::safetensors::Dtype;
use artifact_validation::RawSafetensorsTensorDescriptor;

use super::{ExactTensorNameMismatch, ImageTensorDescriptor, verify_exact_tensor_names};

#[test]
fn should_preserve_every_raw_safetensors_descriptor_field() {
    let descriptor = ImageTensorDescriptor::from_raw_descriptor(
        "transformer/model.safetensors",
        RawSafetensorsTensorDescriptor {
            tensor_name: "proj_out.weight".to_owned(),
            dtype: Dtype::BF16,
            shape: vec![64, 128],
            data_start_offset_bytes: 128,
            data_end_offset_bytes: 16_512,
            tensor_payload_bytes: 16_384,
        },
    );
    assert_eq!(
        descriptor.source_file_name(),
        "transformer/model.safetensors"
    );
    assert_eq!(descriptor.tensor_name(), "proj_out.weight");
    assert_eq!(descriptor.dtype(), Dtype::BF16);
    assert_eq!(descriptor.shape(), &[64, 128]);
    assert_eq!(descriptor.data_start_offset_bytes(), 128);
    assert_eq!(descriptor.data_end_offset_bytes(), 16_512);
    assert_eq!(descriptor.payload_bytes(), 16_384);
}

#[test]
fn should_verify_exact_tensor_names_and_report_missing_before_extra() {
    let actual_tensor_names = BTreeSet::from(["a.weight", "b.weight"]);
    assert_eq!(
        verify_exact_tensor_names(&actual_tensor_names, ["a.weight", "b.weight"]),
        Ok(())
    );
    assert_eq!(
        verify_exact_tensor_names(&actual_tensor_names, ["a.weight", "b.weight", "c.weight"]),
        Err(ExactTensorNameMismatch::MissingTensor(
            "c.weight".to_owned()
        ))
    );
    assert_eq!(
        verify_exact_tensor_names(&actual_tensor_names, ["a.weight"]),
        Err(ExactTensorNameMismatch::UnsupportedTensor(
            "b.weight".to_owned()
        ))
    );
}

#[test]
fn should_verify_raw_inventory_names_and_map_validated_descriptors() {
    let raw_inventory = artifact_validation::RawSafetensorsInventory {
        tensor_descriptors: vec![RawSafetensorsTensorDescriptor {
            tensor_name: "a.weight".to_owned(),
            dtype: Dtype::BF16,
            shape: vec![4, 4],
            data_start_offset_bytes: 0,
            data_end_offset_bytes: 32,
            tensor_payload_bytes: 32,
        }],
        shard_payload_bytes: 32,
    };

    assert_eq!(
        super::verify_raw_inventory_tensor_names(
            &raw_inventory,
            ["a.weight"],
            |missing| format!("missing:{missing}"),
            |extra| format!("extra:{extra}"),
        ),
        Ok(())
    );
    assert_eq!(
        super::verify_raw_inventory_tensor_names(
            &raw_inventory,
            ["a.weight", "b.weight"],
            |missing| format!("missing:{missing}"),
            |extra| format!("extra:{extra}"),
        ),
        Err("missing:b.weight".to_owned())
    );
    assert_eq!(
        super::verify_raw_inventory_tensor_names(
            &raw_inventory,
            std::iter::empty(),
            |missing| format!("missing:{missing}"),
            |extra| format!("extra:{extra}"),
        ),
        Err("extra:a.weight".to_owned())
    );

    let mapped = super::validate_raw_inventory_descriptors(
        raw_inventory.tensor_descriptors.clone(),
        |descriptor| {
            Ok::<_, &'static str>(ImageTensorDescriptor::from_raw_descriptor(
                "model.safetensors",
                descriptor,
            ))
        },
    )
    .expect("valid descriptor should map");
    assert_eq!(mapped.len(), 1);
    assert_eq!(mapped[0].tensor_name(), "a.weight");

    let rejected =
        super::validate_raw_inventory_descriptors(raw_inventory.tensor_descriptors, |_| {
            Err::<ImageTensorDescriptor, _>("bad dtype")
        });
    assert_eq!(rejected, Err("bad dtype"));
}
